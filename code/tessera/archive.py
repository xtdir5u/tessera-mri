from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor

from .records import Course, Protocol, VisitKind


class Match(StrEnum):
    SITE = "site"
    VENDOR = "site_vendor"
    PROTOCOL = "site_vendor_protocol"


@dataclass(frozen=True)
class Description:
    owner: int
    visit: VisitKind
    scanners: tuple[Protocol, Protocol, Protocol]

    @property
    def route(self) -> Protocol:
        return self.scanners[0]


@dataclass(frozen=True)
class ReferenceSet:
    descriptions: tuple[Description, ...]

    def arrays(self) -> tuple[Tensor, Tensor, Tensor]:
        visits = []
        vendors = []
        coordinates = []
        for entry in self.descriptions:
            visits.append(int(entry.visit))
            vendors.append([scanner.vendor for scanner in entry.scanners])
            coordinates.append([scanner.coordinates() for scanner in entry.scanners])
        return (
            torch.tensor(visits, dtype=torch.long),
            torch.tensor(vendors, dtype=torch.long).reshape(-1, 3),
            torch.tensor(coordinates, dtype=torch.float32).reshape(-1, 3, 3),
        )


class Archive:
    def __init__(self, entries: Iterable[Description], seed: int) -> None:
        self.entries = tuple(entries)
        self.seed = seed
        indices = {(entry.owner, entry.visit) for entry in self.entries}
        if len(indices) != len(self.entries):
            raise ValueError("Repeated examination in reference archive")

    @classmethod
    def from_courses(cls, courses: Iterable[Course], seed: int) -> Archive:
        entries = []
        for course in courses:
            for visit in course.visits:
                if visit.pattern == 7:
                    contrast, diffusion, t2 = visit.scans
                    entries.append(
                        Description(
                            course.key,
                            visit.kind,
                            (contrast.scanner, diffusion.scanner, t2.scanner),
                        )
                    )
        return cls(entries, seed)

    def retrieve(self, query: Protocol, owner: int, size: int, match: Match) -> ReferenceSet:
        if size < 0:
            raise ValueError("Context size cannot be negative")

        def rank(item: Description) -> tuple[bool, bool, bytes]:
            vendor_differs = match != Match.SITE and item.route.vendor != query.vendor
            protocol_differs = match == Match.PROTOCOL and item.route.protocol != query.protocol
            salt = f"{self.seed}/{owner}/{item.owner}/{item.visit}".encode("ascii")
            return (
                vendor_differs,
                protocol_differs,
                hashlib.blake2s(salt, digest_size=8).digest(),
            )

        eligible = (
            item for item in self.entries if item.route.site == query.site and item.owner != owner
        )
        ordered = sorted(eligible, key=rank)[:size]
        return ReferenceSet(tuple(ordered))
