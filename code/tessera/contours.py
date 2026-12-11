from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .geometry import Grid, binary_volume, floating_volume, symmetric_surface_distances
from .persistence import atomic_destination, set_seed
from .stem import norm_channels


class Convolutions(nn.Module):
    def __init__(self, incoming: int, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(incoming, width, 3, padding=1, bias=False),
            norm_channels(width),
            nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            norm_channels(width),
            nn.SiLU(),
        )

    def forward(self, volume: Tensor) -> Tensor:
        features: Tensor = self.layers(volume)
        return features


class LesionUNet(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.high = Convolutions(1, width)
        self.mid = Convolutions(width, width * 2)
        self.low = Convolutions(width * 2, width * 4)
        self.fuse_mid = Convolutions(width * 6, width * 2)
        self.fuse_high = Convolutions(width * 3, width)
        self.mask = nn.Conv3d(width, 1, 1)

    def forward(self, volume: Tensor) -> Tensor:
        high = self.high(volume)
        mid = self.mid(F.max_pool3d(high, 2, ceil_mode=True))
        low = self.low(F.max_pool3d(mid, 2, ceil_mode=True))
        a = F.interpolate(low, size=mid.shape[2:], mode="trilinear", align_corners=False)
        decoded = self.fuse_mid(torch.cat([mid, a], dim=1))
        b = F.interpolate(decoded, size=high.shape[2:], mode="trilinear", align_corners=False)
        logits: Tensor = self.mask(self.fuse_high(torch.cat([high, b], dim=1)))
        return logits


@dataclass(frozen=True)
class Annotation:
    course: int
    site: int
    path: Path

    def tensors(self, device: torch.device) -> tuple[Tensor, Tensor, Grid]:
        with np.load(self.path, allow_pickle=False) as pack:
            image = floating_volume(pack["signal"])
            mask = binary_volume(pack["lesion"], image.shape, "lesion")
            x, y, z = image.shape
            grid = Grid((x, y, z), np.asarray(pack["affine"], dtype=float))
        scale = float(image.std())
        if scale <= 0:
            raise ValueError("Flat acquisition in contour training")
        signal = (image - image.mean()) / scale
        return (
            torch.from_numpy(signal)[None, None].to(device),
            torch.from_numpy(mask.astype(np.float32))[None, None].to(device),
            grid,
        )


def overlap_loss(logits: Tensor, reference: Tensor) -> Tensor:
    if logits.shape != reference.shape:
        raise ValueError("Contour logits and masks must share a grid")
    probability = logits.sigmoid()
    intersection = (probability * reference).flatten(1).sum(dim=1)
    denominator = (probability + reference).flatten(1).sum(dim=1)
    dice_loss = (1 - (2 * intersection + 1) / (denominator + 1)).mean()
    return dice_loss + F.binary_cross_entropy_with_logits(logits, reference)


@dataclass(frozen=True)
class BoundaryMetrics:
    dice: float
    mean_surface_mm: float | None
    hd95_mm: float | None
    missed: bool


def boundary_metrics(logits: Tensor, reference: Tensor, grid: Grid) -> BoundaryMetrics:
    ref = reference.detach().cpu().numpy().reshape(grid.shape).astype(bool)
    pred = logits.detach().cpu().numpy().reshape(grid.shape) >= 0
    if not ref.any():
        raise ValueError("An annotated lesion is required")
    dice = float(2 * np.count_nonzero(pred & ref) / (pred.sum() + ref.sum()))
    if not pred.any():
        return BoundaryMetrics(dice, None, None, True)
    distances = symmetric_surface_distances(ref, pred, grid)
    return BoundaryMetrics(
        dice, float(distances.mean()), float(np.quantile(distances, 0.95)), False
    )


@dataclass(frozen=True)
class MaskFold:
    number: int
    train: tuple[Annotation, ...]
    validation: tuple[Annotation, ...]


def contour_folds(
    annotations: Sequence[Annotation], held: set[int], n: int, seed: int
) -> tuple[MaskFold, ...]:
    if n < 2 or not held:
        raise ValueError("Require cross-validation and a separate annotation holdout")
    sites: dict[int, int] = {}
    paths = set()
    for item in annotations:
        if item.path in paths or sites.setdefault(item.course, item.site) != item.site:
            raise ValueError("Duplicated image or cross-site course key")
        paths.add(item.path)
    if not held <= sites.keys():
        raise ValueError("Unknown annotation holdout")
    pool = [item for item in annotations if item.course not in held]
    rng = np.random.default_rng(seed)
    by_fold: list[set[int]] = [set() for _ in range(n)]
    for site in sorted(set(sites.values())):
        ids = sorted({item.course for item in pool if item.site == site})
        if len(ids) < n:
            raise ValueError("Too few annotation courses per site for this fold count")
        for i, key in enumerate(rng.permutation(ids)):
            by_fold[i % n].add(int(key))
    folds = []
    for i, valid in enumerate(by_fold):
        folds.append(
            MaskFold(
                i,
                tuple(r for r in pool if r.course not in valid),
                tuple(r for r in pool if r.course in valid),
            )
        )
    return tuple(folds)


def fit_contours(
    fold: MaskFold,
    epochs: int,
    width: int,
    lr: float,
    seed: int,
    device: torch.device,
    destination: Path,
) -> list[BoundaryMetrics]:
    if epochs < 1 or lr <= 0:
        raise ValueError("Invalid contour training schedule")
    set_seed(seed + fold.number)
    model = LesionUNet(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed + fold.number)
    model.train()
    for _ in range(epochs):
        for index in rng.permutation(len(fold.train)):
            image, target, _ = fold.train[index].tensors(device)
            optimizer.zero_grad(set_to_none=True)
            objective = overlap_loss(model(image), target)
            torch.autograd.backward(objective)
            optimizer.step()
    model.eval()
    result = []
    with torch.no_grad():
        for item in fold.validation:
            image, target, grid = item.tensors(device)
            result.append(boundary_metrics(model(image), target, grid))
    with atomic_destination(destination) as path:
        torch.save(
            {
                "mask": model.state_dict(),
                "width": width,
                "fold": fold.number,
                "epochs": epochs,
                "seed": seed,
            },
            path,
        )
    return result
