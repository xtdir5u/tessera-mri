from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from .agreement import Interval, percentile_interval, stratified_draws
from .archive import Archive
from .batches import Courses, Sample, pack_courses
from .comparators import ComparisonNetwork
from .dynamics import Estimator
from .evaluation import read_member
from .folds import split_by_course
from .parameters import Experiment, settings
from .persistence import write_json
from .records import Course, read_courses, select_courses
from .reliability import Scores, auroc
from .study import portable


@dataclass(frozen=True)
class VisitReading:
    owner: int
    visit: int
    pattern: int
    response: bool
    probability: float

    def __post_init__(self) -> None:
        if self.visit not in range(3) or self.pattern not in range(1, 8):
            raise ValueError("Invalid observation lattice location")
        if not 0 <= self.probability <= 1:
            raise ValueError("Invalid prefix probability")


def prefixes(
    dataset: Courses, batch_size: int
) -> Iterator[tuple[list[Sample], list[tuple[int, int]]]]:
    group: list[Sample] = []
    visits: list[tuple[int, int]] = []
    for i, course in enumerate(dataset.courses):
        sample = dataset[i]
        for visit in course.visits:
            group.append(sample.prefix(visit.kind))
            visits.append((int(visit.kind), visit.pattern))
            if len(group) == batch_size:
                yield group, visits
                group, visits = [], []
    if group:
        yield group, visits


def collect_visits(
    courses: Sequence[Course],
    archive: Archive,
    model: Estimator | ComparisonNetwork,
    config: Experiment,
    device: torch.device,
) -> list[VisitReading]:
    data = Courses(courses, archive, config.data, False, config.schedule.seed)
    result = []
    model.eval()
    with torch.no_grad():
        for samples, visits in prefixes(data, config.schedule.batch):
            batch = pack_courses(samples).to(device)
            probabilities = model(batch).logits.sigmoid().cpu().tolist()
            for sample, (visit, pattern), p in zip(samples, visits, probabilities, strict=True):
                result.append(VisitReading(sample.key, visit, pattern, sample.response, p))
    return result


def cluster_samples(
    rows: Sequence[VisitReading], seed: int, replicates: int
) -> Iterator[NDArray[np.int64]]:
    outcomes: dict[int, bool] = {}
    grouped: dict[int, list[int]] = defaultdict(list)
    lattice = set()
    for i, row in enumerate(rows):
        if outcomes.setdefault(row.owner, row.response) != row.response:
            raise ValueError("Surgical outcome changes within a course")
        if (row.owner, row.visit) in lattice:
            raise ValueError("Repeated visit in out-of-fold predictions")
        lattice.add((row.owner, row.visit))
        grouped[row.owner].append(i)
    owners = sorted(outcomes)
    groups = [np.asarray(grouped[key], dtype=np.int64) for key in owners]
    for positions in stratified_draws([outcomes[key] for key in owners], seed, replicates):
        yield np.concatenate([groups[i] for i in positions])


def visit_auc(rows: Sequence[VisitReading], seed: int, replicates: int) -> Interval:
    scores = Scores.pair([r.response for r in rows], [r.probability for r in rows])
    values = []
    for indices in cluster_samples(rows, seed, replicates):
        values.append(auroc(scores.subset(indices)))
    return percentile_interval(auroc(scores), values)


def pattern_panel(rows: Sequence[VisitReading], seed: int, replicates: int) -> dict[str, object]:
    grouped: dict[int, list[VisitReading]] = defaultdict(list)
    for row in rows:
        grouped[row.pattern].append(row)
    result: dict[str, object] = {}
    for code in range(1, 8):
        records = grouped[code]
        item: dict[str, object] = {
            "examinations": len(records),
            "courses": len({r.owner for r in records}),
        }
        if len({r.response for r in records}) == 2:
            item["discrimination"] = visit_auc(records, seed, replicates)
        else:
            item["discrimination"] = None
        result[str(code)] = item
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="tessera-visit-panel")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--training-workers", type=int, default=1)
    args = parser.parse_args()
    config = settings(args.configuration)
    courses = read_courses(args.manifest)
    design = split_by_course(
        courses, config.schedule.seed, config.schedule.folds, config.schedule.holdout
    )
    measured: list[VisitReading] = []
    device = torch.device(args.device)
    for fold in design.folds:
        member = read_member(
            args.directory / f"member-{fold.number}.pt",
            config,
            design.digest,
            fold,
            args.training_workers,
            device,
        )
        archive = Archive.from_courses(
            select_courses(courses, fold.fit), config.schedule.seed + fold.number
        )
        measured.extend(
            collect_visits(select_courses(courses, fold.validate), archive, member, config, device)
        )
    result = pattern_panel(measured, config.schedule.seed, args.draws)
    write_json(args.output, portable(result))


if __name__ == "__main__":
    main()
