from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .persistence import write_json
from .records import VisitKind, integer, object_fields, real


class Reason(StrEnum):
    SHORT = "shortened"
    MOTION = "motion"
    UNREQUESTED = "not_requested"
    CONTRAST = "contraindication"
    ARTEFACT = "artefact"


@dataclass(frozen=True)
class AcquisitionLog:
    visit: VisitKind
    day: float
    pattern: int
    missing_reason: Reason | None
    cycle: int | None

    @classmethod
    def read(cls, row: object) -> AcquisitionLog:
        fields = object_fields(row, {"visit", "day", "pattern", "missing_reason", "cycle"})
        pattern = integer(fields["pattern"], "pattern", 1)
        if pattern > 7:
            raise ValueError("Invalid observed sequence pattern")
        reason = (
            Reason(str(fields["missing_reason"])) if fields["missing_reason"] is not None else None
        )
        if (reason is None) != (pattern == 7):
            raise ValueError("Record one acquisition reason for each incomplete examination")
        cycle = integer(fields["cycle"], "cycle", 0) if fields["cycle"] is not None else None
        return cls(
            VisitKind(integer(fields["visit"], "visit")),
            real(fields["day"], "day"),
            pattern,
            reason,
            cycle,
        )


@dataclass(frozen=True)
class Screened:
    code: int
    site: int
    region: int
    stage: int
    invasive: bool
    completed_therapy: bool
    surgery_day: float | None
    pathology: bool
    invasive_tumour: bool | None
    metastasis: bool | None
    first_cycle: float
    examinations: tuple[AcquisitionLog, ...]

    def exclusions(self) -> tuple[str, ...]:
        reasons = []
        if not self.invasive:
            reasons.append("noninvasive_or_other_lesion")
        if self.stage not in (1, 2, 3):
            reasons.append("outside_stage_range")
        if not self.completed_therapy:
            reasons.append("therapy_incomplete")
        if self.surgery_day is None:
            reasons.append("no_operation")
        if not self.pathology:
            reasons.append("no_treated_breast_pathology")
        if not self.examinations:
            reasons.append("no_examination")
        return tuple(reasons)

    def complete_response(self) -> bool | None:
        if not self.pathology or self.surgery_day is None:
            return None
        if self.invasive_tumour is True or self.metastasis is True:
            return False
        if self.invasive_tumour is None or self.metastasis is None:
            return None
        return True

    def schedule_flags(self) -> tuple[str, ...]:
        flags = []
        observed = {exam.visit: exam for exam in self.examinations}
        baseline = observed.get(VisitKind.BASELINE)
        if baseline is None:
            flags.append("baseline_absent")
        elif not 0 <= self.first_cycle - baseline.day <= 14:
            flags.append("baseline_outside_window")
        mid = observed.get(VisitKind.MID)
        if mid is not None and mid.cycle not in (2, 3):
            flags.append("mid_cycle_unconfirmed")
        last = observed.get(VisitKind.PRESURGICAL)
        if (
            last is not None
            and self.surgery_day is not None
            and not 0 <= self.surgery_day - last.day <= 21
        ):
            flags.append("presurgical_outside_window")
        return tuple(flags)


def indicator(value: object, allow_missing: bool = False) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None and allow_missing:
        return None
    raise ValueError("Clinical indicators require explicit Boolean values")


def candidate(row: object) -> Screened:
    f = object_fields(
        row,
        {
            "course",
            "site",
            "region",
            "stage",
            "invasive",
            "completed_therapy",
            "surgery_day",
            "pathology",
            "invasive_tumour",
            "metastasis",
            "first_cycle",
            "examinations",
        },
    )
    exams = f["examinations"]
    if not isinstance(exams, list):
        raise ValueError("Expected acquisition log array")
    items = tuple(sorted((AcquisitionLog.read(entry) for entry in exams), key=lambda x: x.visit))
    for a, b in zip(items, items[1:]):
        if a.visit == b.visit or a.day >= b.day:
            raise ValueError("Duplicate or out-of-order examination")
    return Screened(
        integer(f["course"], "course"),
        integer(f["site"], "site"),
        integer(f["region"], "region"),
        integer(f["stage"], "stage"),
        bool(indicator(f["invasive"])),
        bool(indicator(f["completed_therapy"])),
        real(f["surgery_day"], "surgery_day") if f["surgery_day"] is not None else None,
        bool(indicator(f["pathology"])),
        indicator(f["invasive_tumour"], True),
        indicator(f["metastasis"], True),
        real(f["first_cycle"], "first_cycle"),
        items,
    )


def cohort_flow(records: Iterable[Screened]) -> dict[str, object]:
    seen = set()
    sites: dict[int, int] = {}
    exclusions: Counter[str] = Counter()
    site_counts: dict[int, Counter[str]] = defaultdict(Counter)
    patterns: Counter[int] = Counter()
    visit_counts: dict[int, Counter[str]] = defaultdict(Counter)
    reasons: Counter[str] = Counter()
    scheduling: Counter[str] = Counter()
    surgery_intervals = []
    excluded = 0
    for row in records:
        if row.code in seen:
            raise ValueError("Repeated screening record")
        seen.add(row.code)
        if sites.setdefault(row.site, row.region) != row.region:
            raise ValueError("Site assigned to more than one region")
        causes = row.exclusions()
        if causes:
            excluded += 1
            exclusions.update(causes)
            continue
        pcr = row.complete_response()
        group = site_counts[row.site]
        group["courses"] += 1
        group["known_response"] += int(pcr is not None)
        group["pcr"] += int(pcr is True)
        scheduling.update(row.schedule_flags())
        if row.surgery_day is not None:
            surgery_intervals.append(row.surgery_day - row.examinations[-1].day)
        for exam in row.examinations:
            patterns[exam.pattern] += 1
            group["examinations"] += 1
            group["incomplete"] += int(exam.pattern != 7)
            counts = visit_counts[int(exam.visit)]
            counts["observed"] += 1
            counts["incomplete"] += int(exam.pattern != 7)
            for bit, name in enumerate(("dce_absent", "adc_absent", "t2_absent")):
                counts[name] += int(not exam.pattern & (1 << bit))
            if exam.missing_reason is not None:
                reasons[exam.missing_reason.value] += 1
    if not seen:
        raise ValueError("Empty screening register")
    return {
        "screened": len(seen),
        "included": len(seen) - excluded,
        "excluded": excluded,
        "nonexclusive_exclusions": dict(exclusions),
        "site": {str(s): dict(c) for s, c in site_counts.items()},
        "visit": {str(v): dict(c) for v, c in visit_counts.items()},
        "patterns": dict(patterns),
        "reasons": dict(reasons),
        "schedule_flags": dict(scheduling),
        "last_to_surgery_quartiles_days": (
            np.quantile(surgery_intervals, [0.25, 0.5, 0.75]).tolist()
            if surgery_intervals
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="tessera-accrual")
    parser.add_argument("register", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.register.open(encoding="utf8") as stream:
        results = cohort_flow(candidate(json.loads(line)) for line in stream if line.strip())
    write_json(args.output, results)


if __name__ == "__main__":
    main()
