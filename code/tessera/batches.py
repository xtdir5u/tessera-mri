from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .archive import Archive, Match, ReferenceSet
from .records import Course
from .volumes import Distortion, TissueVolume


@dataclass(frozen=True)
class Sample:
    key: int
    patches: tuple[Tensor, ...]
    visit: Tensor
    modality: Tensor
    vendor: Tensor
    coordinates: Tensor
    day: Tensor
    context: tuple[ReferenceSet, ...]
    response: bool
    size: float | None
    baseline: float | None

    def prefix(self, last_visit: int) -> Sample:
        count = int((self.visit <= last_visit).sum())
        if count == 0:
            raise ValueError("Prefix has no observed time point")
        return Sample(
            self.key,
            self.patches[:count],
            self.visit[:count],
            self.modality[:count],
            self.vendor[:count],
            self.coordinates[:count],
            self.day[:count],
            self.context[:count],
            self.response,
            self.size,
            self.baseline,
        )


@dataclass(frozen=True)
class LoadOptions:
    edge: int = 16
    stride: int = 8
    bandwidth_mm: float = 20
    context_size: int = 32
    match: Match = Match.PROTOCOL
    intensity: float = 0.08
    deformation_mm: float = 0.5
    correlation_mm: float = 4


class Courses(Dataset[Sample]):
    def __init__(
        self,
        courses: Sequence[Course],
        archive: Archive,
        options: LoadOptions,
        training: bool,
        seed: int,
    ) -> None:
        self.courses = tuple(courses)
        self.archive = archive
        self.options = options
        self.training = training
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.courses)

    def __getitem__(self, index: int) -> Sample:
        course = self.courses[index]
        opt = self.options
        salt = f"{self.seed}/{self.epoch}/{course.key}".encode("ascii")
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(salt).digest()[:8], "big"))
        patches, visits, kinds, vendors, metadata, days, contexts = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for visit in course.visits:
            reference = self.archive.retrieve(
                visit.scans[0].scanner, course.key, opt.context_size, opt.match
            )
            for scan in visit.scans:
                prepared = TissueVolume.load(scan).prepare(opt.bandwidth_mm)
                if self.training:
                    motion = Distortion.draw(
                        prepared.grid,
                        rng,
                        opt.intensity,
                        opt.deformation_mm,
                        opt.correlation_mm,
                    )
                    prepared = motion.apply(prepared)
                patches.append(prepared.cubes(opt.edge, opt.stride))
                visits.append(int(visit.kind))
                kinds.append(int(scan.kind))
                vendors.append(scan.scanner.vendor)
                metadata.append(scan.scanner.coordinates())
                days.append(visit.day)
                contexts.append(reference)
        return Sample(
            course.key,
            tuple(patches),
            torch.tensor(visits),
            torch.tensor(kinds),
            torch.tensor(vendors),
            torch.tensor(metadata, dtype=torch.float32),
            torch.tensor(days, dtype=torch.float32),
            tuple(contexts),
            course.endpoints.pcr,
            course.endpoints.residual_mm,
            course.endpoints.baseline_mm,
        )


@dataclass(frozen=True)
class Packed:
    cubes: Tensor
    cube_counts: tuple[int, ...]
    course_counts: tuple[int, ...]
    visits: Tensor
    kinds: Tensor
    vendors: Tensor
    coordinates: Tensor
    days: Tensor
    context_visits: Tensor
    context_vendors: Tensor
    context_coords: Tensor
    context_counts: tuple[int, ...]
    response: Tensor
    size: Tensor
    baseline: Tensor
    keys: tuple[int, ...]

    def to(self, device: torch.device) -> Packed:
        return Packed(
            self.cubes.to(device),
            self.cube_counts,
            self.course_counts,
            self.visits.to(device),
            self.kinds.to(device),
            self.vendors.to(device),
            self.coordinates.to(device),
            self.days.to(device),
            self.context_visits.to(device),
            self.context_vendors.to(device),
            self.context_coords.to(device),
            self.context_counts,
            self.response.to(device),
            self.size.to(device),
            self.baseline.to(device),
            self.keys,
        )


def pack_courses(samples: Sequence[Sample]) -> Packed:
    if not samples:
        raise ValueError("Cannot collate an empty course batch")
    patches = [cubes for sample in samples for cubes in sample.patches]
    counts = tuple(len(sample.patches) for sample in samples)
    contexts = [context.arrays() for s in samples for context in s.context]
    visits, vendors, coordinates = zip(*contexts, strict=True)
    return Packed(
        torch.cat(patches),
        tuple(len(cube) for cube in patches),
        counts,
        torch.cat([s.visit for s in samples]),
        torch.cat([s.modality for s in samples]),
        torch.cat([s.vendor for s in samples]),
        torch.cat([s.coordinates for s in samples]),
        torch.cat([s.day for s in samples]),
        torch.cat(visits),
        torch.cat(vendors),
        torch.cat(coordinates),
        tuple(len(v) for v in visits),
        torch.tensor([s.response for s in samples], dtype=torch.float32),
        torch.tensor(
            [float("nan") if s.size is None else s.size for s in samples], dtype=torch.float32
        ),
        torch.tensor(
            [float("nan") if s.baseline is None else s.baseline for s in samples],
            dtype=torch.float32,
        ),
        tuple(s.key for s in samples),
    )
