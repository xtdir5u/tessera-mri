from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .agreement import fleiss_kappa, percentile_interval
from .regimes import PatternMix
from .reliability import Scores, auroc, confusion


class Condition(StrEnum):
    UNAIDED = "unaided"
    FILLED = "filled"
    TESSERA = "tessera"


@dataclass(frozen=True)
class ReaderCall:
    case: int
    reader: int
    condition: Condition
    period: int
    day: int
    complete: bool
    path_mm: float
    read_mm: float
    path_class: int
    read_class: int

    def __post_init__(self) -> None:
        if min(self.reader, self.case, self.day) < 0 or self.period not in (1, 2, 3):
            raise ValueError("Invalid reader, case or crossover period")
        if self.path_class not in range(4) or self.read_class not in range(4):
            raise ValueError("Invalid response category")
        if (
            min(self.path_mm, self.read_mm) < 0
            or not np.isfinite([self.path_mm, self.read_mm]).all()
        ):
            raise ValueError("Invalid reader measurement")


class ReaderPanel:
    def __init__(self, calls: Iterable[ReaderCall], washout_days: int = 28) -> None:
        self.by_cell: dict[tuple[int, int, Condition], ReaderCall] = {}
        reference: dict[int, tuple[float, int, bool]] = {}
        for call in calls:
            key = (call.reader, call.case, call.condition)
            if key in self.by_cell:
                raise ValueError("Repeated reader-case-condition observation")
            truth = (call.path_mm, call.path_class, call.complete)
            if reference.setdefault(call.case, truth) != truth:
                raise ValueError("Reader conditions have different reference values")
            self.by_cell[key] = call
        self.readers = sorted({key[0] for key in self.by_cell})
        self.cases = sorted(reference)
        self.complete = {key: value[2] for key, value in reference.items()}
        if not self.cases or len(self.readers) < 2:
            raise ValueError("Reader study requires cases and multiple readers")
        for reader in self.readers:
            for case in self.cases:
                rows = [self.by_cell.get((reader, case, condition)) for condition in Condition]
                panel = sorted((r for r in rows if r is not None), key=lambda r: r.period)
                if [r.period for r in panel] != [1, 2, 3]:
                    raise ValueError("Incomplete three-period crossover")
                if min(b.day - a.day for a, b in zip(panel, panel[1:])) < washout_days:
                    raise ValueError("Readings violate the washout interval")

    def metrics(self, condition: Condition, completeness: bool | None = None) -> dict[str, object]:
        cases = [c for c in self.cases if completeness is None or self.complete[c] == completeness]
        if not cases:
            raise ValueError("Empty reader-study stratum")
        categories: list[list[int]] = []
        errors: list[float] = []
        hits: list[bool] = []
        for case in cases:
            rows = [self.by_cell[reader, case, condition] for reader in self.readers]
            categories.append([r.read_class for r in rows])
            errors.extend(abs(r.read_mm - r.path_mm) for r in rows)
            hits.extend(r.read_class == r.path_class for r in rows)
        return {
            "cases": len(cases),
            "readers": len(self.readers),
            "mae": float(np.mean(errors)),
            "accuracy": float(np.mean(hits)),
            "interreader_kappa": fleiss_kappa(categories),
        }

    def paired_error(
        self, condition: Condition, reference: Condition, seed: int, draws: int
    ) -> dict[str, object]:
        difference = np.empty((len(self.cases), len(self.readers)))
        for i, case in enumerate(self.cases):
            for j, reader in enumerate(self.readers):
                a = self.by_cell[reader, case, condition]
                b = self.by_cell[reader, case, reference]
                difference[i, j] = abs(a.read_mm - a.path_mm) - abs(b.read_mm - b.path_mm)
        rng = np.random.default_rng(seed)
        sample = []
        for _ in range(draws):
            cases = rng.integers(0, len(self.cases), len(self.cases))
            readers = rng.integers(0, len(self.readers), len(self.readers))
            sample.append(float(difference[np.ix_(cases, readers)].mean()))
        return {"difference": percentile_interval(float(difference.mean()), sample), "unit": "mm"}

    def order_balance(self) -> dict[str, tuple[int, ...]]:
        orders: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for reader in self.readers:
            for condition in Condition:
                positions = {self.by_cell[reader, c, condition].period for c in self.cases}
                if len(positions) != 1:
                    raise ValueError("Order is not assigned at reader level")
                position = next(iter(positions))
                orders[condition.value][position - 1] += 1
        return {condition: tuple(counts) for condition, counts in orders.items()}


@dataclass(frozen=True)
class Encounter:
    site: int
    month: int
    window: str
    pattern: int
    scored: bool
    probability: float | None
    size: float | None
    pathological_size: float | None
    pcr: bool | None
    seconds: float | None
    headroom_days: float | None
    action_hours: float | None
    reading_minutes: float | None
    biopsy: bool
    benign: bool
    changed: bool

    def __post_init__(self) -> None:
        if self.window not in ("silent", "open") or self.pattern not in range(1, 8):
            raise ValueError("Invalid retrospective window or sequence set")
        measured = (self.probability is not None, self.size is not None, self.seconds is not None)
        if any(value != self.scored for value in measured):
            raise ValueError("Coverage and recorded measurements disagree")
        if self.probability is not None and not 0 <= self.probability <= 1:
            raise ValueError("Invalid stored response probability")
        for value in (
            self.size,
            self.pathological_size,
            self.seconds,
            self.action_hours,
            self.reading_minutes,
        ):
            if value is not None and (value < 0 or not np.isfinite(value)):
                raise ValueError("Invalid time or size in operating record")
        if self.benign and not self.biopsy:
            raise ValueError("Benign biopsy requires a recorded biopsy")
        if self.headroom_days is not None and not np.isfinite(self.headroom_days):
            raise ValueError("Invalid review interval")


def quartiles(values: Iterable[float | None]) -> dict[str, float] | None:
    vector = [value for value in values if value is not None]
    if not vector:
        return None
    q1, median, q3 = np.quantile(vector, [0.25, 0.5, 0.75])
    return {"median": float(median), "q1": float(q1), "q3": float(q3)}


def window_record(encounters: Sequence[Encounter], cutoff: float = 25.0) -> dict[str, object]:
    if not encounters or len({e.window for e in encounters}) != 1:
        raise ValueError("Expected a single nonempty operating window")
    scored = [e for e in encounters if e.scored]
    flags = [e for e in scored if e.size is not None and e.size >= cutoff]
    timed = [e.seconds for e in scored if e.seconds is not None]
    pathology = [e for e in scored if e.pcr is not None]
    dimensions = [e for e in scored if e.pathological_size is not None and e.size is not None]
    early = [e.headroom_days for e in flags if e.headroom_days is not None]
    result: dict[str, object] = {
        "eligible": len(encounters),
        "scored": len(scored),
        "coverage": len(scored) / len(encounters),
        "latency_seconds": quartiles(timed),
        "within_five_minutes": float(np.mean(np.array(timed) <= 300)) if timed else None,
        "flags": len(flags),
        "flags_per_100_scored": 100 * len(flags) / len(scored) if scored else None,
        "flags_with_measured_headroom": len(early),
        "at_least_seven_days": float(np.mean(np.array(early) >= 7)) if early else None,
        "benign_biopsies": sum(e.benign for e in encounters),
        "biopsies": sum(e.biopsy for e in encounters),
        "plan_changes_flagged": sum(e.changed for e in flags),
        "pathology_available": len(pathology),
        "hours_to_action": quartiles(e.action_hours for e in flags),
        "extra_minutes": quartiles(e.reading_minutes for e in flags),
    }
    if dimensions:
        y = [e.pathological_size >= cutoff for e in dimensions if e.pathological_size is not None]
        p = [e.size >= cutoff for e in dimensions if e.size is not None]
        result["size_threshold"] = confusion(y, p).rates()
    if len({e.pcr for e in pathology}) == 2:
        result["pcr_auroc"] = auroc(
            Scores.pair(
                [e.pcr for e in pathology if e.pcr is not None],
                [e.probability for e in pathology if e.probability is not None],
            )
        )
    return result


def monthly_record(
    encounters: Sequence[Encounter], development: PatternMix
) -> list[dict[str, object]]:
    groups: dict[tuple[str, int], list[Encounter]] = defaultdict(list)
    for encounter in encounters:
        groups[encounter.window, encounter.month].append(encounter)
    rows = []
    for (window, month), items in sorted(groups.items(), key=lambda item: item[0][1]):
        mix = PatternMix.observe(e.pattern for e in items)
        row = window_record(items)
        counts = Counter(e.site for e in items if e.scored)
        row.update(
            window=window,
            month=month,
            scored_by_site=dict(counts),
            distance=mix.distance(development),
        )
        rows.append(row)
    return rows
