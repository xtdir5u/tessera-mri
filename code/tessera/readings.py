from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .agreement import categories, cohen_kappa, size_agreement
from .records import Course
from .reliability import Scores, Vector, auroc, binary_labels, delong, finite_vector


@dataclass(frozen=True)
class Reading:
    course: int
    probability: float
    residual_mm: float
    trajectory: tuple[float | None, float | None, float | None]

    def __post_init__(self) -> None:
        if (
            not 0 <= self.probability <= 1
            or not np.isfinite(self.residual_mm)
            or self.residual_mm < 0
        ):
            raise ValueError("Invalid offline reading")
        if not any(value is not None for value in self.trajectory):
            raise ValueError("A trajectory needs an observed size")
        valid = [v for v in self.trajectory if v is not None]
        if any(v < 0 or not np.isfinite(v) for v in valid) or not np.isclose(
            valid[-1], self.residual_mm
        ):
            raise ValueError("Visit and terminal size estimates disagree")


class Aligned:
    def __init__(self, courses: Sequence[Course], readings: Iterable[Reading]) -> None:
        index = {}
        for row in readings:
            if row.course in index:
                raise ValueError("Duplicate prediction for a course")
            index[row.course] = row
        if not courses or set(index) != {c.key for c in courses} or len(courses) != len(index):
            raise ValueError("Offline estimates must cover exactly the reference courses")
        self.courses = tuple(courses)
        self.readings = tuple(index[course.key] for course in courses)
        for course, reading in zip(self.courses, self.readings):
            present = {int(visit.kind) for visit in course.visits}
            matched = {i for i, size in enumerate(reading.trajectory) if size is not None}
            if present != matched:
                raise ValueError("Visit-level sizes do not align with acquired time points")

    @property
    def scores(self) -> Scores:
        return Scores.pair(
            [c.endpoints.pcr for c in self.courses], [r.probability for r in self.readings]
        )

    def dimensions(self) -> tuple[Vector, Vector, Vector]:
        truth = np.asarray([c.endpoints.residual_mm for c in self.courses], dtype=float)
        estimated = np.asarray([r.residual_mm for r in self.readings], dtype=float)
        base = np.asarray([c.endpoints.baseline_mm for c in self.courses], dtype=float)
        return truth, estimated, base

    def subset(self, include: ArrayLike) -> Aligned:
        mask = binary_labels(include)
        if len(mask) != len(self.courses):
            raise ValueError("Invalid course selection mask")
        indices = np.flatnonzero(mask)
        return Aligned([self.courses[i] for i in indices], [self.readings[i] for i in indices])

    def case_agreement(self, threshold: float) -> dict[str, object]:
        if not 0 < threshold < 1:
            raise ValueError("Invalid response probability threshold")
        y, p, base = self.dimensions()
        scores = self.scores
        reference = categories(scores.truth, y, base)
        predicted = categories(scores.p >= threshold, p, base)
        return {
            "size": size_agreement(y, p),
            "category_kappa": cohen_kappa(reference, predicted),
            "category_accuracy": float((reference == predicted).mean()),
        }


def average_members(
    courses: Sequence[Course], members: Sequence[Sequence[Reading]]
) -> tuple[Reading, ...]:
    if not members:
        raise ValueError("An ensemble needs fitted members")
    aligned = [Aligned(courses, member) for member in members]
    combined = []
    for i, course in enumerate(courses):
        rows = [member.readings[i] for member in aligned]
        per_visit = []
        for visit in range(3):
            values = [r.trajectory[visit] for r in rows]
            present = [v for v in values if v is not None]
            per_visit.append(float(np.mean(present)) if present else None)
        combined.append(
            Reading(
                course.key,
                float(np.mean([r.probability for r in rows])),
                float(np.mean([r.residual_mm for r in rows])),
                (per_visit[0], per_visit[1], per_visit[2]),
            )
        )
    return tuple(combined)


@dataclass(frozen=True)
class Comparator:
    course: int
    probability: float
    residual_mm: float | None


def load_comparison(path: Path) -> tuple[Comparator, ...]:
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["course", "probability", "residual_mm"]:
            raise ValueError("Unexpected comparator table fields")
        records = []
        keys = set()
        for row in reader:
            key = int(row["course"])
            p = float(row["probability"])
            size = float(row["residual_mm"]) if row["residual_mm"] else None
            if (
                key in keys
                or not 0 <= p <= 1
                or (size is not None and (size < 0 or not np.isfinite(size)))
            ):
                raise ValueError("Invalid comparator prediction")
            keys.add(key)
            records.append(Comparator(key, p, size))
    return tuple(records)


def paired_comparison(reference: Aligned, alternative: Sequence[Comparator]) -> dict[str, object]:
    lookup = {item.course: item for item in alternative}
    keys = [item.key for item in reference.courses]
    if len(lookup) != len(alternative) or lookup.keys() != set(keys):
        raise ValueError("Comparators must have identical patient coverage")
    scores = reference.scores
    matched = Scores.pair(scores.truth, [lookup[k].probability for k in keys])
    report: dict[str, object] = {
        "auroc": auroc(matched),
        "paired_difference": delong(scores, matched),
    }
    raw_sizes = [lookup[k].residual_mm for k in keys]
    if all(v is not None for v in raw_sizes):
        y, _, _ = reference.dimensions()
        report["size"] = size_agreement(
            y, finite_vector([v for v in raw_sizes if v is not None], "alternative sizes")
        )
    return report
