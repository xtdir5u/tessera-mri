from __future__ import annotations

import argparse
import csv
from collections.abc import Iterable, Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from .archive import Match
from .evaluation import Analysis, discrimination, retrospective
from .external import ContextArm, context_study, read_descriptions
from .folds import split_by_course
from .panels import Condition, Encounter, ReaderCall, ReaderPanel, monthly_record, window_record
from .parameters import settings
from .persistence import write_json
from .readings import load_comparison, paired_comparison
from .records import read_courses
from .regimes import PatternMix
from .stratification import Covariates, Subtype, subgroup_indices
from .study import portable


def rows(path: Path, names: set[str]) -> Iterable[dict[str, str]]:
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        if (
            not reader.fieldnames
            or set(reader.fieldnames) != names
            or len(reader.fieldnames) != len(names)
        ):
            raise ValueError("Unexpected retrospective table schema")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed retrospective table row")
            yield row


def flag(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError("Binary table fields require 0 or 1")
    return value == "1"


def optional_real(value: str) -> float | None:
    if not value.strip():
        return None
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("Invalid numeric table field")
    return result


def readers(path: Path) -> ReaderPanel:
    calls = []
    for row in rows(path, {field.name for field in fields(ReaderCall)}):
        calls.append(
            ReaderCall(
                int(row["case"]),
                int(row["reader"]),
                Condition(row["condition"]),
                int(row["period"]),
                int(row["day"]),
                flag(row["complete"]),
                float(row["path_mm"]),
                float(row["read_mm"]),
                int(row["path_class"]),
                int(row["read_class"]),
            )
        )
    return ReaderPanel(calls)


def operating_records(path: Path) -> tuple[Encounter, ...]:
    records = []
    for row in rows(path, {field.name for field in fields(Encounter)}):
        pcr = flag(row["pcr"]) if row["pcr"] else None
        records.append(
            Encounter(
                int(row["site"]),
                int(row["month"]),
                row["window"],
                int(row["pattern"]),
                flag(row["scored"]),
                optional_real(row["probability"]),
                optional_real(row["size"]),
                optional_real(row["pathological_size"]),
                pcr,
                optional_real(row["seconds"]),
                optional_real(row["headroom_days"]),
                optional_real(row["action_hours"]),
                optional_real(row["reading_minutes"]),
                flag(row["biopsy"]),
                flag(row["benign"]),
                flag(row["changed"]),
            )
        )
    return tuple(records)


def covariate_table(path: Path) -> tuple[Covariates, ...]:
    cohort = []
    for row in rows(path, {f.name for f in fields(Covariates)}):
        cohort.append(
            Covariates(
                int(row["key"]),
                Subtype(row["subtype"]),
                int(row["age"]),
                row["density"],
                float(row["tesla"]),
                int(row["stage"]),
                flag(row["female"]),
            )
        )
    return tuple(cohort)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="tessera-panels")
    actions = cli.add_subparsers(dest="panel", required=True)
    reading = actions.add_parser("readers")
    reading.add_argument("table", type=Path)
    reading.add_argument("output", type=Path)
    reading.add_argument("--seed", type=int, default=173)
    reading.add_argument("--draws", type=int, default=2000)
    audit = actions.add_parser("windows")
    audit.add_argument("table", type=Path)
    audit.add_argument("development", type=Path)
    audit.add_argument("output", type=Path)
    for name in ("context", "paired", "subgroups"):
        comparison = actions.add_parser(name)
        comparison.add_argument("development", type=Path)
        comparison.add_argument("configuration", type=Path)
        comparison.add_argument("directory", type=Path)
        comparison.add_argument("table", type=Path)
        comparison.add_argument("output", type=Path)
        comparison.add_argument("--device", default="cpu")
        comparison.add_argument("--training-workers", type=int, default=1)
        comparison.add_argument("--draws", type=int, default=2000)
        if name == "context":
            comparison.add_argument("--archive", type=Path, required=True)
            comparison.add_argument(
                "--size", type=int, nargs="+", default=[0, 4, 8, 16, 32, 64, 128]
            )
            comparison.add_argument("--match", type=Match, default=Match.PROTOCOL)
    return cli


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.panel == "readers":
        panel = readers(args.table)
        result: dict[str, object] = {"crossover": panel.order_balance()}
        for condition in Condition:
            result[condition.value] = {
                key: panel.metrics(condition, complete)
                for key, complete in (("all", None), ("complete", True), ("incomplete", False))
                if complete is None or complete in panel.complete.values()
            }
        result["paired"] = {
            ref.value: panel.paired_error(Condition.TESSERA, ref, args.seed, args.draws)
            for ref in (Condition.UNAIDED, Condition.FILLED)
        }
        write_json(args.output, portable(result))
        return
    courses = read_courses(args.development)
    if args.panel == "windows":
        encounters = operating_records(args.table)
        mix = PatternMix.observe(v.pattern for course in courses for v in course.visits)
        result = {
            window: window_record([e for e in encounters if e.window == window])
            for window in sorted({e.window for e in encounters})
        }
        result["months"] = monthly_record(encounters, mix)
        write_json(args.output, portable(result))
        return
    config = settings(args.configuration)
    design = split_by_course(
        courses, config.schedule.seed, config.schedule.folds, config.schedule.holdout
    )
    analysis = Analysis(config.schedule.seed, args.draws)
    device = torch.device(args.device)
    if args.panel == "context":
        arms = [ContextArm(k, args.match) for k in args.size]
        study = context_study(
            courses,
            read_courses(args.table),
            read_descriptions(args.archive),
            design,
            config,
            args.directory,
            device,
            args.training_workers,
            arms,
            analysis,
        )
        write_json(args.output, portable(study))
        return
    aligned = retrospective(
        courses, design, args.directory, config, device, args.training_workers, False
    )
    if args.panel == "paired":
        result = paired_comparison(aligned, load_comparison(args.table))
    else:
        groups = subgroup_indices(aligned, covariate_table(args.table))
        result = {}
        for group, indices in groups.items():
            mask = np.zeros(len(aligned.courses), dtype=bool)
            mask[indices] = True
            result[group] = discrimination(aligned.subset(mask), analysis)
    write_json(args.output, portable(result))


if __name__ == "__main__":
    main()
