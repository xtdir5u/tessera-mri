from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

from .contours import Annotation, contour_folds, fit_contours
from .evaluation import Analysis, report, retrospective
from .fitting import train_fold, worker_group
from .folds import split_by_course
from .parameters import settings
from .persistence import write_json
from .records import integer, object_fields, read_courses, relative_file
from .regimes import distributions


def portable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return portable(asdict(value))
    if isinstance(value, dict):
        return {str(key): portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(item) for item in value]
    return value


def contour_run(
    index: Path,
    directory: Path,
    epochs: int,
    width: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> None:
    data = object_fields(
        json.loads(index.read_text(encoding="utf8")), {"annotations", "held_courses"}
    )
    raw, held = data["annotations"], data["held_courses"]
    if not isinstance(raw, list) or not isinstance(held, list):
        raise ValueError("Invalid contour annotation index")
    records = []
    for row in raw:
        fields = object_fields(row, {"course", "site", "volume"})
        records.append(
            Annotation(
                integer(fields["course"], "course"),
                integer(fields["site"], "site"),
                relative_file(index.parent, fields["volume"], ".npz"),
            )
        )
    folds = contour_folds(records, {integer(key, "course") for key in held}, 5, seed)
    for fold in folds:
        output = directory / f"contour-{fold.number}.pt"
        if output.exists():
            raise FileExistsError("Select a new directory for contour fitting")
        observed = fit_contours(fold, epochs, width, lr, seed, device, output)
        write_json(directory / f"contour-{fold.number}-validation.json", portable(observed))


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tessera-study")
    commands = parser.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("acquisitions")
    inspect.add_argument("manifest", type=Path)
    inspect.add_argument("output", type=Path)
    convert = commands.add_parser("convert-series")
    convert.add_argument("index", type=Path)
    convert.add_argument("volume", type=Path)
    contours = commands.add_parser("fit-contours")
    contours.add_argument("index", type=Path)
    contours.add_argument("directory", type=Path)
    contours.add_argument("--epochs", type=int, required=True)
    contours.add_argument("--width", type=int, default=16)
    contours.add_argument("--lr", type=float, default=0.0003)
    contours.add_argument("--seed", type=int, default=173)
    contours.add_argument("--device", default="cpu")
    for name in ("fit", "assess"):
        experiment = commands.add_parser(name)
        experiment.add_argument("manifest", type=Path)
        experiment.add_argument("configuration", type=Path)
        experiment.add_argument("directory", type=Path)
        experiment.add_argument("--set", action="append", default=[])
        experiment.add_argument("--device", default="cpu")
        if name == "fit":
            experiment.add_argument("--fold", type=int)
            experiment.add_argument("--resume", action="store_true")
        else:
            experiment.add_argument("output", type=Path)
            experiment.add_argument("--out-of-fold", action="store_true")
            experiment.add_argument("--training-workers", type=int, default=1)
            experiment.add_argument("--bootstrap", type=int, default=2000)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = argument_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.action == "convert-series":
        from .slices import convert_series

        convert_series(args.index, args.volume)
        return
    if args.action == "fit-contours":
        contour_run(
            args.index,
            args.directory,
            args.epochs,
            args.width,
            args.lr,
            args.seed,
            torch.device(args.device),
        )
        return
    courses = read_courses(args.manifest)
    if args.action == "acquisitions":
        sites, visits = distributions(courses)
        write_json(
            args.output, portable({"courses": len(courses), "by_site": sites, "by_visit": visits})
        )
        return
    config = settings(args.configuration, args.set)
    design = split_by_course(
        courses, config.schedule.seed, config.schedule.folds, config.schedule.holdout
    )
    if args.action == "fit":
        if args.fold is not None and args.fold not in range(len(design.folds)):
            raise ValueError("Selected fold outside the design")
        with worker_group(args.device) as workers:
            for fold in design.folds:
                if args.fold is None or args.fold == fold.number:
                    train_fold(courses, design, fold, config, args.directory, workers, args.resume)
        return
    panel = retrospective(
        courses,
        design,
        args.directory,
        config,
        torch.device(args.device),
        args.training_workers,
        args.out_of_fold,
    )
    result = report(
        panel, Analysis(config.schedule.seed, args.bootstrap), config.model.days_per_month
    )
    write_json(args.output, portable(result))


if __name__ == "__main__":
    main()
