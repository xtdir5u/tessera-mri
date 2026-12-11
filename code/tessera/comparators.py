from __future__ import annotations

from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .batches import Packed
from .dynamics import Architecture, Descriptors, Estimator, Outputs
from .stem import PatchStem


class Family(StrEnum):
    SELECTIVE = "selective"
    COMPLETE = "complete_case"
    DROPOUT = "modality_dropout"
    TRANSFORMER = "mask_token_transformer"
    DECAY = "decayed_recurrent"
    ODE = "latent_differential_equation"


class TokenAttention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        heads = next(n for n in (4, 2, 1) if width % n == 0)
        block = nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.attention = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.absent = nn.Parameter(torch.empty(3, width))
        self.position = nn.Embedding(3, width)
        self.clock = nn.Sequential(nn.Linear(1, width), nn.Tanh())
        nn.init.normal_(self.absent, std=0.02)

    def forward(
        self, observations: Tensor, present: Tensor, visits: Tensor, months: Tensor
    ) -> Tensor:
        observed = torch.where(present[..., None], observations, self.absent[None, :, :])
        coordinates = self.position(visits) + self.clock(months[:, None])
        tokens = (observed + coordinates[:, None, :]).flatten(0, 1)
        time = torch.arange(len(visits), device=tokens.device).repeat_interleave(3)
        forbidden = time[:, None] < time[None, :]
        encoded: Tensor = self.attention(tokens.unsqueeze(0), mask=forbidden)
        return encoded.reshape(len(visits), 3, -1).mean(dim=1)


class DecayedMemory(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.base = nn.Parameter(torch.zeros(3, width))
        self.measurement_rate = nn.Parameter(torch.zeros(3, width))
        self.state_rate = nn.Parameter(torch.zeros(width))
        self.recurrent = nn.GRUCell(3 * width + 3, width)

    def forward(self, observations: Tensor, present: Tensor, months: Tensor) -> Tensor:
        previous: Tensor = self.base
        last_seen = months.new_zeros(3)
        last_visit = months[0]
        memory = observations.new_zeros(self.base.shape[-1])
        states = []
        for signal, mask, now in zip(observations, present, months):
            elapsed = (now - last_seen)[:, None]
            decay = torch.exp(-F.softplus(self.measurement_rate) * elapsed)
            imputed = self.base + decay * (previous - self.base)
            current = torch.where(mask[:, None], signal, imputed)
            prior = memory * torch.exp(-F.softplus(self.state_rate) * (now - last_visit))
            memory = self.recurrent(torch.cat([current.flatten(), mask.to(signal.dtype)]), prior)
            previous = torch.where(mask[:, None], signal, previous)
            last_seen = torch.where(mask, now, last_seen)
            last_visit = now
            states.append(memory)
        return torch.stack(states)


class ContinuousMemory(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gradient = nn.Sequential(
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh()
        )
        self.update = nn.GRUCell(width, width)

    def integrate(self, state: Tensor, months: Tensor) -> Tensor:
        steps = max(1, int(torch.ceil(months.detach() * 4).item()))
        dt = months / steps
        for _ in range(steps):
            a = self.gradient(state)
            b = self.gradient(state + a * dt / 2)
            c = self.gradient(state + b * dt / 2)
            d = self.gradient(state + c * dt)
            state = state + dt * (a + 2 * b + 2 * c + d) / 6
        return state

    def forward(self, observations: Tensor, present: Tensor, months: Tensor) -> Tensor:
        mean = (observations * present[..., None]).sum(dim=1) / present.sum(dim=1, keepdim=True)
        state = torch.zeros_like(mean[0])
        prior = months[0]
        sequence = []
        for x, now in zip(mean, months):
            state = self.update(x, self.integrate(state, now - prior))
            sequence.append(state)
            prior = now
        return torch.stack(sequence)


class ComparisonNetwork(nn.Module):
    def __init__(self, space: Architecture, family: Family) -> None:
        super().__init__()
        if family == Family.SELECTIVE:
            raise ValueError("Selective comparison uses the primary estimator")
        self.family = family
        self.space = space
        self.stem = PatchStem(space.widths, space.embedding, space.chunk)
        self.description = Descriptors(space)
        self.project = nn.Linear(space.embedding + space.descriptor, space.state)
        if family == Family.TRANSFORMER:
            self.attention = TokenAttention(space.state)
        elif family == Family.DECAY:
            self.decayed = DecayedMemory(space.state)
        elif family == Family.ODE:
            self.continuous = ContinuousMemory(space.state)
        else:
            self.fusion = nn.Sequential(nn.Linear(3 * space.state, space.state), nn.SiLU())
            self.recurrent = nn.GRUCell(space.state, space.state)
        self.binary = nn.Linear(space.state, 1)
        self.metric = nn.Linear(space.state, 1)

    def course_states(
        self, features: Tensor, visits: Tensor, kinds: Tensor, days: Tensor
    ) -> tuple[Tensor, Tensor]:
        visit_ids, rows = torch.unique_consecutive(visits, return_inverse=True)
        n = len(visit_ids)
        addresses = rows * 3 + kinds
        matrix = (
            features.new_zeros(n * 3, features.shape[-1])
            .index_copy(0, addresses, features)
            .reshape(n, 3, -1)
        )
        seen = torch.zeros(n * 3, dtype=torch.bool, device=features.device)
        present = seen.scatter(0, addresses, True).reshape(n, 3)
        beginnings = torch.cat(
            [torch.ones(1, device=visits.device, dtype=torch.bool), visits[1:] != visits[:-1]]
        )
        months = (days[beginnings] - days[0]) / self.space.days_per_month
        if self.family == Family.TRANSFORMER:
            states = self.attention(matrix, present, visit_ids, months)
        elif self.family == Family.DECAY:
            states = self.decayed(matrix, present, months)
        elif self.family == Family.ODE:
            states = self.continuous(matrix, present, months)
        else:
            if self.family == Family.DROPOUT and self.training:
                draw = torch.rand(present.shape, device=matrix.device).masked_fill(~present, -1)
                keep = present & (draw >= 0.25)
                keep.scatter_(1, draw.argmax(dim=1, keepdim=True), True)
                matrix = matrix * keep[..., None]
            inputs = self.fusion(matrix.flatten(1))
            state = torch.zeros_like(inputs[0])
            history = []
            for x in inputs:
                state = self.recurrent(x, state)
                history.append(state)
            states = torch.stack(history)
        return states, visit_ids

    def forward(self, batch: Packed) -> Outputs:
        images = self.stem(batch.cubes, batch.cube_counts)
        description = self.description(batch.visits, batch.kinds, batch.vendors, batch.coordinates)
        features = self.project(torch.cat([images, description], dim=-1))
        logits, sizes, trajectories, observed = [], [], [], []
        offset = 0
        for count in batch.course_counts:
            section = slice(offset, offset + count)
            states, ids = self.course_states(
                features[section], batch.visits[section], batch.kinds[section], batch.days[section]
            )
            mm = F.softplus(self.metric(states).squeeze(-1))
            logits.append(self.binary(states[-1]).squeeze(-1))
            sizes.append(mm[-1])
            trajectories.append(mm.new_zeros(3).index_copy(0, ids, mm))
            observed.append(
                torch.zeros(3, dtype=torch.bool, device=mm.device).scatter(0, ids, True)
            )
            offset += count
        return Outputs(
            torch.stack(logits),
            torch.stack(sizes),
            torch.stack(trajectories),
            torch.stack(observed),
        )


def build_network(space: Architecture, family: Family) -> Estimator | ComparisonNetwork:
    if family == Family.SELECTIVE:
        return Estimator(space)
    return ComparisonNetwork(space, family)
