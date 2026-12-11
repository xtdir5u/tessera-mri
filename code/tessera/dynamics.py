from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .batches import Packed
from .stem import PatchStem


class Removal(StrEnum):
    NONE = "none"
    ELAPSED = "elapsed"
    GATE = "gate"
    CONTEXT = "context"
    SELECTIVITY = "selectivity"
    DESCRIPTION = "description"


@dataclass(frozen=True)
class Architecture:
    widths: tuple[int, int, int] = (48, 96, 200)
    embedding: int = 128
    state: int = 96
    descriptor: int = 16
    rank: int = 16
    vendors: int = 4
    chunk: int = 32
    days_per_month: float = 30.4375
    removal: Removal = Removal.NONE


class Descriptors(nn.Module):
    def __init__(self, space: Architecture) -> None:
        super().__init__()
        d = space.descriptor
        self.visit = nn.Embedding(3, d)
        self.modality = nn.Embedding(3, d)
        self.vendor = nn.Embedding(space.vendors + 1, d)
        self.analog = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.mix = nn.Sequential(nn.Linear(d * 4, d), nn.LayerNorm(d), nn.SiLU())

    def forward(self, visits: Tensor, kinds: Tensor, vendors: Tensor, coords: Tensor) -> Tensor:
        unknown = self.vendor.num_embeddings - 1
        vendors = vendors.clamp(0, unknown)
        parts = [
            self.visit(visits),
            self.modality(kinds),
            self.vendor(vendors),
            self.analog(coords),
        ]
        combined: Tensor = self.mix(torch.cat(parts, dim=-1))
        return combined


class Modulation(nn.Module):
    def __init__(self, space: Architecture) -> None:
        super().__init__()
        self.state = space.state
        self.factor = nn.Sequential(
            nn.Linear(space.descriptor, space.rank, bias=False),
            nn.Tanh(),
            nn.Linear(space.rank, 2 * space.state, bias=False),
        )

    def forward(self, description: Descriptors, batch: Packed) -> Tensor:
        counts = batch.context_counts
        if len(batch.context_visits) == 0:
            return batch.coordinates.new_zeros((len(counts), 2 * self.state))
        n = len(batch.context_visits)
        kinds = torch.arange(3, device=batch.cubes.device).expand(n, -1)
        features = description(
            batch.context_visits[:, None].expand_as(kinds),
            kinds,
            batch.context_vendors,
            batch.context_coords,
        ).mean(dim=1)
        zero = features.new_zeros(features.shape[-1])
        pooled = [
            part.mean(dim=0) if count else zero
            for count, part in zip(counts, torch.split(features, list(counts)))
        ]
        adjustment: Tensor = self.factor(torch.stack(pooled))
        return adjustment


class SelectiveCell(nn.Module):
    def __init__(self, space: Architecture) -> None:
        super().__init__()
        d = space.state
        self.fixed = space.removal == Removal.SELECTIVITY
        self.base_rate = nn.Parameter(torch.zeros(d))
        self.base_step = nn.Parameter(torch.zeros(d))
        self.drive = nn.Linear(d, d)
        if not self.fixed:
            self.selection = nn.Linear(d, 3 * d)
        self.gating = space.removal != Removal.GATE
        if self.gating:
            self.gate = nn.Linear(d, d)

    def coefficients(self, x: Tensor, elapsed: Tensor, modulation: Tensor) -> tuple[Tensor, Tensor]:
        step_bias, shift_rate = modulation.chunk(2, dim=-1)
        select_step, select_rate, select_input = (
            self.selection(x).chunk(3, dim=-1) if not self.fixed else (0.0, 0.0, 1.0)
        )
        rate = F.softplus(self.base_rate + select_rate + shift_rate) + 1e-5
        step = F.softplus(self.base_step + select_step + step_bias)
        decay = torch.exp(-rate * step * elapsed[:, None])
        drive = self.drive(x) * select_input
        if self.gating:
            drive = drive * torch.sigmoid(self.gate(x))
        return decay, drive


@dataclass(frozen=True)
class Outputs:
    logits: Tensor
    residual: Tensor
    visit_sizes: Tensor
    observed: Tensor


class Estimator(nn.Module):
    def __init__(self, space: Architecture) -> None:
        super().__init__()
        self.space = space
        self.stem = PatchStem(space.widths, space.embedding, space.chunk)
        self.use_descriptions = space.removal != Removal.DESCRIPTION
        self.adapt = space.removal != Removal.CONTEXT
        if self.use_descriptions or self.adapt:
            self.descriptions = Descriptors(space)
        if self.adapt:
            self.modulation = Modulation(space)
        incoming = space.embedding + space.descriptor * int(self.use_descriptions)
        self.token = nn.Sequential(
            nn.Linear(incoming, space.state), nn.LayerNorm(space.state), nn.SiLU()
        )
        self.cell = SelectiveCell(space)
        self.output_selection = nn.Linear(space.state, space.state)
        self.readout = nn.Sequential(nn.Linear(space.state + 9, space.state), nn.SiLU())
        self.binary = nn.Linear(space.state, 1)
        self.metric = nn.Linear(space.state, 1)

    def forward(self, batch: Packed) -> Outputs:
        image = self.stem(batch.cubes, batch.cube_counts)
        if self.use_descriptions:
            desc = self.descriptions(batch.visits, batch.kinds, batch.vendors, batch.coordinates)
            image = torch.cat([image, desc], dim=-1)
        x = self.token(image)
        mod = (
            self.modulation(self.descriptions, batch)
            if self.adapt
            else x.new_zeros((len(x), 2 * self.space.state))
        )
        intervals = []
        for days in torch.split(batch.days, list(batch.course_counts)):
            if self.space.removal == Removal.ELAPSED:
                intervals.append(torch.ones_like(days))
            else:
                intervals.append(torch.diff(days, prepend=days[:1]) / self.space.days_per_month)
        decay, drive = self.cell.coefficients(x, torch.cat(intervals), mod)
        slots = F.one_hot(batch.visits * 3 + batch.kinds, num_classes=9).to(x.dtype)
        course_states = []
        last_rows = []
        visit_rows = []
        available = []
        offset = 0
        for count in batch.course_counts:
            state = x.new_zeros(self.space.state)
            for i in range(offset, offset + count):
                state = state * decay[i] + drive[i]
                course_states.append(state)
            section = batch.visits[offset : offset + count]
            row = torch.arange(offset, offset + count, device=x.device)
            matches = section[:, None] == torch.arange(3, device=x.device)
            visit_rows.append(torch.where(matches, row[:, None], -1).amax(dim=0))
            available.append(slots[offset : offset + count].cumsum(dim=0))
            offset += count
            last_rows.append(offset - 1)
        fused = self.readout(
            torch.cat(
                [
                    torch.stack(course_states) * torch.sigmoid(self.output_selection(x)),
                    torch.cat(available),
                ],
                dim=-1,
            )
        )
        sizes = F.softplus(self.metric(fused).squeeze(-1))
        locations = torch.stack(visit_rows)
        present = locations >= 0
        visit_sizes = torch.where(
            present,
            sizes[locations.clamp_min(0)],
            torch.zeros_like(locations, dtype=sizes.dtype),
        )
        return Outputs(
            self.binary(fused[last_rows]).squeeze(-1),
            sizes[last_rows],
            visit_sizes,
            present,
        )
