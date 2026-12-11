from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .archive import Archive, Description, Match
from .cohort_identity import check_external_images
from .evaluation import Analysis, collect_member, discrimination, read_member
from .folds import Design
from .parameters import Experiment
from .readings import Aligned, average_members
from .records import Course, Protocol, VisitKind, integer, object_fields


def read_descriptions(path: Path) -> tuple[Description, ...]:
    entries = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = object_fields(json.loads(line), {"course", "site", "visit", "sequences"})
            owner = integer(fields["course"], "course")
            site = integer(fields["site"], "site")
            visit = VisitKind(integer(fields["visit"], "visit"))
            sequences = object_fields(fields["sequences"], {"DCE", "ADC", "T2"})
            a, b, c = [Protocol.read(sequences[name], site) for name in ("DCE", "ADC", "T2")]
            entries.append(Description(owner, visit, (a, b, c)))
    return tuple(entries)


def separate_cohorts(
    development: Sequence[Course], external: Sequence[Course], support: Sequence[Description]
) -> None:
    internal_keys = {c.key for c in development}
    target_keys = {c.key for c in external}
    archive_keys = {entry.owner for entry in support}
    if internal_keys & target_keys or archive_keys & (internal_keys | target_keys):
        raise ValueError("Development, external and support courses must have disjoint study codes")
    check_external_images(development, external)


@dataclass(frozen=True)
class ContextArm:
    count: int
    match: Match


def context_study(
    development: Sequence[Course],
    external: Sequence[Course],
    support: Sequence[Description],
    design: Design,
    config: Experiment,
    directory: Path,
    device: torch.device,
    training_workers: int,
    arms: Iterable[ContextArm],
    analysis: Analysis,
) -> list[dict[str, object]]:
    separate_cohorts(development, external, support)
    results: list[dict[str, object]] = []
    seen = set()
    for arm in arms:
        if arm in seen or arm.count < 0:
            raise ValueError("Invalid or repeated context arm")
        seen.add(arm)
        reading = replace(
            config, data=replace(config.data, context_size=arm.count, match=arm.match)
        )
        members = []
        retrieved = []
        for fold in design.folds:
            model = read_member(
                directory / f"member-{fold.number}.pt",
                config,
                design.digest,
                fold,
                training_workers,
                device,
            )
            archive = Archive(support, config.schedule.seed + fold.number)
            if fold.number == 0:
                for course in external:
                    for visit in course.visits:
                        group = archive.retrieve(
                            visit.scans[0].scanner, course.key, arm.count, arm.match
                        )
                        retrieved.append(len(group.descriptions))
            members.append(collect_member(external, archive, model, reading, device))
        panel = Aligned(external, average_members(external, members))
        results.append(
            {
                "requested": arm.count,
                "match": arm.match.value,
                "min_retrieved": min(retrieved),
                "max_retrieved": max(retrieved),
                "visits_short_of_request": sum(n < arm.count for n in retrieved),
                "discrimination": discrimination(panel, analysis),
            }
        )
    return results
