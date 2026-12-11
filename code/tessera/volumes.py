from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter, map_coordinates
from torch import Tensor

from .geometry import (
    BooleanImage,
    Crop,
    FloatImage,
    Grid,
    binary_volume,
    correct_bias,
    floating_volume,
    normalise_tissue,
    patch_origins,
)
from .records import Acquisition, SequenceKind


def adc_map(signal: ArrayLike, b_values: ArrayLike) -> FloatImage:
    stack = np.asarray(signal, dtype=np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    if stack.ndim != 4 or b.ndim != 1 or stack.shape[0] != len(b):
        raise ValueError("Diffusion signal and b-value axes disagree")
    if (
        not np.isfinite(stack).all()
        or (stack < 0).any()
        or not np.isfinite(b).all()
        or (b < 0).any()
    ):
        raise ValueError("Invalid diffusion measurements")
    if np.unique(b).size < 3 or not np.isclose(b, 0).any() or not np.isclose(b, 800).any():
        raise ValueError("Expected three b-values including 0 and 800")
    valid = (stack > 0).all(axis=0)
    centred = b - b.mean()
    slope = np.tensordot(centred, np.log(np.maximum(stack, 1e-12)), axes=(0, 0)) / np.dot(
        centred, centred
    )
    return np.where(valid, np.maximum(-slope, 0), 0).astype(np.float32)


def contrast_summary(signal: ArrayLike) -> FloatImage:
    phases = np.asarray(signal, dtype=np.float32)
    if phases.ndim != 4 or phases.shape[0] < 6:
        raise ValueError("Expected precontrast and at least five postcontrast phases")
    if not np.isfinite(phases).all() or (phases < 0).any():
        raise ValueError("Invalid contrast signal")
    return floating_volume(phases[1:].max(axis=0))


@dataclass(frozen=True)
class Prepared:
    voxels: FloatImage
    lesion: BooleanImage
    grid: Grid

    def cubes(self, edge: int, stride: int) -> Tensor:
        size = self.voxels.shape
        padded = [max(edge, edge + int(np.ceil(max(n - edge, 0) / stride)) * stride) for n in size]
        padding = [(0, p - n) for n, p in zip(size, padded)]
        array = np.pad(self.voxels, padding, mode="edge")
        nx, ny, nz = array.shape
        origins = patch_origins((nx, ny, nz), edge, stride)
        patches = np.stack([array[x : x + edge, y : y + edge, z : z + edge] for x, y, z in origins])
        return torch.from_numpy(patches).unsqueeze(1)


@dataclass(frozen=True)
class TissueVolume:
    signal: FloatImage
    reference: BooleanImage
    lesion: BooleanImage
    grid: Grid

    def prepare(self, bandwidth: float, margin: float = 15.0) -> Prepared:
        corrected = correct_bias(self.signal, self.reference, self.grid, bandwidth)
        target = self.grid.isotropic()
        lesion = self.grid.mask_on_grid(self.lesion, target)
        tissue = self.grid.mask_on_grid(self.reference, target) & ~lesion
        image = normalise_tissue(self.grid.transform(corrected, target, 1), tissue)
        crop = Crop.around(lesion, target, margin)
        lesion_crop = crop.extract(lesion.astype(np.float32)).astype(bool)
        return Prepared(crop.extract(image), lesion_crop, crop.crop_grid(target))

    @classmethod
    def load(cls, acquisition: Acquisition) -> TissueVolume:
        with np.load(acquisition.volume, allow_pickle=False) as pack:
            signal = pack["signal"]
            if acquisition.kind == SequenceKind.DCE and signal.ndim == 4:
                image = contrast_summary(signal)
            elif acquisition.kind == SequenceKind.ADC and signal.ndim == 4:
                image = adc_map(signal, pack["b_values"])
            else:
                image = floating_volume(signal)
            reference = binary_volume(pack["reference"], image.shape, "fibroglandular")
            lesion = binary_volume(pack["lesion"], image.shape, "lesion")
            if np.any(reference & lesion):
                raise ValueError("Breast tissue reference overlaps the target lesion")
            x, y, z = image.shape
            grid = Grid((x, y, z), np.asarray(pack["affine"], dtype=float))
        return cls(image, reference, lesion, grid)


@dataclass(frozen=True)
class Distortion:
    gain: float
    displacement_mm: FloatImage

    @classmethod
    def draw(
        cls,
        grid: Grid,
        rng: np.random.Generator,
        intensity: float,
        magnitude: float,
        correlation: float,
    ) -> Distortion:
        if min(intensity, magnitude) < 0 or correlation <= 0:
            raise ValueError("Invalid augmentation range")
        displacement = np.empty((3, *grid.shape), dtype=np.float32)
        for field in displacement:
            noise = rng.standard_normal(grid.shape).astype(np.float32)
            smooth = gaussian_filter(noise, sigma=correlation / grid.spacing, mode="reflect")
            smooth -= smooth.mean()
            scale = float(np.max(np.abs(smooth)))
            field[:] = smooth * (magnitude / scale if scale else 0.0)
        return cls(float(np.exp(rng.uniform(-intensity, intensity))), displacement)

    def apply(self, data: Prepared) -> Prepared:
        if self.displacement_mm.shape != (3, *data.grid.shape):
            raise ValueError("Deformation field belongs to another image grid")
        lattice = np.indices(data.grid.shape, dtype=np.float32)
        offsets = self.displacement_mm / data.grid.spacing.reshape(3, 1, 1, 1)
        coords = lattice + offsets
        image = map_coordinates(data.voxels, coords, order=1, mode="nearest") * self.gain
        mask = map_coordinates(data.lesion.astype(np.uint8), coords, order=0, mode="nearest")
        return Prepared(np.asarray(image, dtype=np.float32), mask.astype(bool), data.grid)
