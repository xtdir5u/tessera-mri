from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .archive import Archive
from .batches import Courses, pack_courses
from .comparators import ComparisonNetwork, Family
from .evaluation import Analysis, read_member, report
from .filling import AdversarialFill, Chain, Features, Filling, FillOptions
from .folds import split_by_course
from .parameters import Experiment, settings
from .persistence import write_json
from .readings import Aligned, Reading, average_members
from .records import Course, read_courses, select_courses
from .study import portable


@dataclass(frozen=True)
class VisitFeatures:
    image: Features
    order: tuple[tuple[int, int], ...]


def encode_visits(
    courses: Sequence[Course], model: ComparisonNetwork, config: Experiment, device: torch.device
) -> VisitFeatures:
    model.eval()
    data = Courses(courses, Archive([], 0), config.data, False, config.schedule.seed)
    owners, order, matrices, descriptions = [], [], [], []
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=config.schedule.batch, collate_fn=pack_courses):
            moved = batch.to(device)
            image = model.stem(moved.cubes, moved.cube_counts)
            meta = model.description(moved.visits, moved.kinds, moved.vendors, moved.coordinates)
            features = model.project(torch.cat([image, meta], dim=-1)).cpu().numpy()
            offset = 0
            for key, count in zip(batch.keys, batch.course_counts):
                section = slice(offset, offset + count)
                visits = batch.visits[section].numpy()
                for visit in np.unique(visits):
                    idx = np.flatnonzero(visits == visit) + offset
                    kinds = batch.kinds[idx].numpy()
                    channels = np.full((3, features.shape[1]), np.nan)
                    channels[kinds] = features[idx]
                    vendors = batch.vendors[idx].clamp_max(config.model.vendors)
                    histogram = np.bincount(
                        vendors.numpy(), minlength=config.model.vendors + 1
                    ) / len(idx)
                    description = np.r_[
                        np.eye(3)[visit],
                        histogram,
                        batch.coordinates[idx].mean(dim=0).numpy(),
                        batch.days[idx[0]].item() / config.model.days_per_month,
                    ]
                    owners.append(key)
                    order.append((key, int(visit)))
                    matrices.append(channels.flatten())
                    descriptions.append(description)
                offset += count
    return VisitFeatures(
        Features(np.stack(matrices), np.stack(descriptions), np.asarray(owners)), tuple(order)
    )


def read_filled(
    courses: Sequence[Course],
    panel: VisitFeatures,
    filled: np.ndarray,
    model: ComparisonNetwork,
    device: torch.device,
) -> tuple[Reading, ...]:
    if model.family != Family.COMPLETE or filled.shape != panel.image.signal.shape:
        raise ValueError("A complete-case readout and aligned filled features are required")
    if not np.isfinite(filled).all():
        raise ValueError("Filling did not resolve every missing feature")
    index = {item: i for i, item in enumerate(panel.order)}
    readings = []
    with torch.no_grad():
        for course in courses:
            rows = [index[course.key, int(v.kind)] for v in course.visits]
            inputs = model.fusion(torch.tensor(filled[rows], dtype=torch.float32, device=device))
            state = torch.zeros_like(inputs[0])
            trajectory: list[float | None] = [None, None, None]
            for visit, value in zip(course.visits, inputs):
                state = model.recurrent(value, state)
                size = float(torch.nn.functional.softplus(model.metric(state)).item())
                trajectory[int(visit.kind)] = size
            mm = trajectory[int(course.visits[-1].kind)]
            if mm is None:
                raise ValueError("Missing terminal readout")
            probability = float(model.binary(state).sigmoid().item())
            readings.append(
                Reading(course.key, probability, mm, (trajectory[0], trajectory[1], trajectory[2]))
            )
    return tuple(readings)


def evaluate_filling(
    courses: Sequence[Course],
    config: Experiment,
    directory: Path,
    method: Filling,
    options: FillOptions,
    device: torch.device,
    workers: int,
    draws: int,
) -> Aligned:
    if config.family != Family.COMPLETE or draws < 1:
        raise ValueError("Use complete_case member weights and positive imputation draws")
    design = split_by_course(
        courses, config.schedule.seed, config.schedule.folds, config.schedule.holdout
    )
    held = select_courses(courses, design.holdout)
    members = []
    for fold in design.folds:
        member = read_member(
            directory / f"member-{fold.number}.pt", config, design.digest, fold, workers, device
        )
        if not isinstance(member, ComparisonNetwork):
            raise ValueError("Invalid comparator weights")
        dev = encode_visits(select_courses(courses, fold.fit), member, config, device)
        target = encode_visits(held, member, config, device)
        dev.image.holdout(target.image)
        seed = config.schedule.seed + fold.number
        imputer = (
            AdversarialFill.fit(dev.image, options, seed)
            if method == Filling.GAIN
            else Chain.fit(dev.image, method, options, seed)
        )
        count = 1 if method == Filling.FOREST else draws
        for draw in range(count):
            filled = imputer.transform(target.image, draw)
            members.append(read_filled(held, target, filled, member, device))
    return Aligned(held, average_members(held, members))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tessera-filling")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("method", type=Filling)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--training-workers", type=int, default=1)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    config = settings(args.configuration, ["family=complete_case"])
    results = evaluate_filling(
        read_courses(args.manifest),
        config,
        args.directory,
        args.method,
        FillOptions(),
        torch.device(args.device),
        args.training_workers,
        args.draws,
    )
    statistics = report(
        results, Analysis(config.schedule.seed, args.bootstrap), config.model.days_per_month
    )
    write_json(args.output, portable(statistics))


if __name__ == "__main__":
    main()
