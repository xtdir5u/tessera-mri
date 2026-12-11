from __future__ import annotations

import torch
from torch import Tensor, nn


def norm_channels(width: int) -> nn.GroupNorm:
    groups = next(g for g in (8, 4, 2, 1) if width % g == 0)
    return nn.GroupNorm(groups, width)


class ResidualCube(nn.Module):
    def __init__(self, source: int, width: int, stride: int) -> None:
        super().__init__()
        self.first = nn.Conv3d(source, width, 3, stride=stride, padding=1, bias=False)
        self.second = nn.Conv3d(width, width, 3, padding=1, bias=False)
        self.source_norm = norm_channels(width)
        self.target_norm = norm_channels(width)
        self.shortcut: nn.Module = nn.Identity()
        if source != width or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv3d(source, width, 1, stride=stride, bias=False),
                norm_channels(width),
            )

    def forward(self, cube: Tensor) -> Tensor:
        features = torch.nn.functional.silu(self.source_norm(self.first(cube)))
        features = self.target_norm(self.second(features))
        return torch.nn.functional.silu(features + self.shortcut(cube))


class PatchStem(nn.Module):
    def __init__(self, widths: tuple[int, int, int], embedding: int, chunk: int) -> None:
        super().__init__()
        a, b, c = widths
        self.chunk = chunk
        self.features = nn.Sequential(
            nn.Conv3d(1, a, 3, stride=2, padding=1, bias=False),
            norm_channels(a),
            nn.SiLU(),
            ResidualCube(a, a, 1),
            ResidualCube(a, b, 2),
            ResidualCube(b, b, 1),
            ResidualCube(b, c, 2),
            ResidualCube(c, c, 1),
            nn.AdaptiveAvgPool3d(1),
        )
        self.projection = nn.Linear(c, embedding)

    def forward(self, cubes: Tensor, counts: tuple[int, ...]) -> Tensor:
        if len(cubes) != sum(counts) or not counts or min(counts) < 1:
            raise ValueError("Patch ownership does not match the cube tensor")
        encoded = [
            self.projection(self.features(block).flatten(1))
            for block in torch.split(cubes, self.chunk)
        ]
        pooled = [part.mean(dim=0) for part in torch.split(torch.cat(encoded), list(counts))]
        return torch.stack(pooled)
