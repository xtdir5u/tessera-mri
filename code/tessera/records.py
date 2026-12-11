from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import TypeGuard


class SequenceKind(IntEnum):
    DCE = 0
    ADC = 1
    T2 = 2


class VisitKind(IntEnum):
    BASELINE = 0
    MID = 1
    PRESURGICAL = 2


def object_fields(
    value: object, required: set[str], optional: set[str] | None = None
) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("Expected a record with named fields")
    fields = set(value)
    if not required <= fields or fields - required - (optional or set()):
        raise ValueError("Missing or unexpected fields in record")
    return dict(value)


def sequence_of_objects(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def integer(value: object, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid integer in {field}")
    return value


def real(value: object, field: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"Expected a numeric value in {field}")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"Value outside the supported range in {field}")
    return result


def relative_file(root: Path, name: object, suffix: str) -> Path:
    if not isinstance(name, str):
        raise ValueError("Expected a relative data filename")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.suffix != suffix:
        raise ValueError("Invalid relative data filename")
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError("Source must belong to the data root")
    return candidate


@dataclass(frozen=True)
class Protocol:
    site: int
    vendor: int
    protocol: int
    tesla: float
    thickness: float
    dose: float

    @classmethod
    def read(cls, value: object, site: int) -> Protocol:
        fields = object_fields(value, {"vendor", "protocol", "tesla", "thickness", "dose"})
        tesla = real(fields["tesla"], "tesla")
        thickness = real(fields["thickness"], "thickness")
        if tesla not in (1.5, 3.0) or thickness <= 0:
            raise ValueError("Unsupported field strength or slice thickness")
        return cls(
            site,
            integer(fields["vendor"], "vendor"),
            integer(fields["protocol"], "protocol"),
            tesla,
            thickness,
            real(fields["dose"], "dose", 0),
        )

    def coordinates(self) -> tuple[float, float, float]:
        return self.tesla / 3, self.thickness / 5, self.dose / 0.1


@dataclass(frozen=True)
class Acquisition:
    kind: SequenceKind
    volume: Path
    scanner: Protocol


@dataclass(frozen=True)
class Visit:
    kind: VisitKind
    day: float
    scans: tuple[Acquisition, ...]

    @property
    def pattern(self) -> int:
        return sum(1 << item.kind for item in self.scans)

    @classmethod
    def read(cls, root: Path, value: object, site: int) -> Visit:
        data = object_fields(value, {"visit", "day", "sequences"})
        kind = VisitKind(integer(data["visit"], "visit"))
        day = real(data["day"], "day", 0)
        sequences = data["sequences"]
        if not sequence_of_objects(sequences) or not 1 <= len(sequences) <= 3:
            raise ValueError("An observed visit has between one and three acquisitions")
        items = []
        for sequence in sequences:
            fields = object_fields(sequence, {"kind", "volume", "scanner"})
            sequence_kind = fields["kind"]
            if not isinstance(sequence_kind, str) or sequence_kind not in SequenceKind.__members__:
                raise ValueError("Unknown acquisition kind")
            items.append(
                Acquisition(
                    SequenceKind[sequence_kind],
                    relative_file(root, fields["volume"], ".npz"),
                    Protocol.read(fields["scanner"], site),
                )
            )
        items.sort(key=lambda item: item.kind)
        if len({item.kind for item in items}) != len(items):
            raise ValueError("A visit contains a repeated acquisition")
        return cls(kind, day, tuple(items))


@dataclass(frozen=True)
class Endpoints:
    pcr: bool
    residual_mm: float
    baseline_mm: float

    @classmethod
    def read(cls, value: object) -> Endpoints:
        f = object_fields(value, {"pcr", "residual_mm", "baseline_mm"})
        if type(f["pcr"]) is not bool:
            raise ValueError("pcr must encode a reviewed surgical endpoint")
        base = real(f["baseline_mm"], "baseline_mm", 0)
        if base == 0:
            raise ValueError("Baseline lesion diameter must be positive")
        return cls(bool(f["pcr"]), real(f["residual_mm"], "residual_mm", 0), base)


@dataclass(frozen=True)
class Course:
    key: int
    site: int
    visits: tuple[Visit, ...]
    endpoints: Endpoints

    @property
    def span_days(self) -> float:
        return self.visits[-1].day - self.visits[0].day

    @property
    def presurgical_pattern(self) -> int:
        last = self.visits[-1]
        return last.pattern if last.kind == VisitKind.PRESURGICAL else 0

    def acquired(self) -> Iterator[tuple[Visit, Acquisition]]:
        for visit in self.visits:
            for acquisition in visit.scans:
                yield visit, acquisition

    @classmethod
    def read(cls, root: Path, value: object) -> Course:
        fields = object_fields(value, {"course", "site", "visits", "endpoints"})
        site = integer(fields["site"], "site")
        visits = fields["visits"]
        if not sequence_of_objects(visits) or not 1 <= len(visits) <= 3:
            raise ValueError("Expected between one and three observed visits")
        ordered = sorted((Visit.read(root, v, site) for v in visits), key=lambda visit: visit.kind)
        if ordered[0].kind != VisitKind.BASELINE:
            raise ValueError("Development protocol requires a baseline examination")
        for a, b in zip(ordered, ordered[1:]):
            if a.kind >= b.kind or a.day >= b.day:
                raise ValueError("Visit indices and elapsed time must increase together")
        return cls(
            integer(fields["course"], "course"),
            site,
            tuple(ordered),
            Endpoints.read(fields["endpoints"]),
        )


def read_courses(manifest: Path) -> tuple[Course, ...]:
    courses: list[Course] = []
    keys: set[int] = set()
    used_volumes: set[Path] = set()
    with manifest.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            course = Course.read(manifest.parent, json.loads(line))
            paths = [s.volume for _, s in course.acquired()]
            if (
                course.key in keys
                or len(paths) != len(set(paths))
                or used_volumes.intersection(paths)
            ):
                raise ValueError("Repeated course or image source in manifest")
            courses.append(course)
            keys.add(course.key)
            used_volumes.update(paths)
    if not courses:
        raise ValueError("Empty longitudinal cohort")
    return tuple(courses)


def select_courses(courses: Sequence[Course], selected: Sequence[int]) -> tuple[Course, ...]:
    index: Mapping[int, Course] = {course.key: course for course in courses}
    if len(set(selected)) != len(selected) or not set(selected) <= index.keys():
        raise ValueError("Invalid course selection")
    return tuple(index[key] for key in selected)
