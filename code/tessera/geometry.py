from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import (
    affine_transform,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
)

FloatImage = NDArray[np.float32]
BooleanImage = NDArray[np.bool_]
Matrix = NDArray[np.float64]
SpatialShape = tuple[int, int, int]


def floating_volume(values: ArrayLike) -> FloatImage:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 3 or any(size < 1 for size in array.shape) or not np.isfinite(array).all():
        raise ValueError("Expected a finite three-dimensional image")
    return array


def binary_volume(values: ArrayLike, shape: tuple[int, ...], name: str) -> BooleanImage:
    array = np.asarray(values)
    if array.shape != shape or not np.isin(array, [0, 1]).all():
        raise ValueError(f"Incompatible {name} mask")
    mask = array.astype(bool)
    if not mask.any():
        raise ValueError(f"Empty {name} mask")
    return mask


@dataclass(frozen=True)
class Grid:
    shape: SpatialShape
    affine: Matrix

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("Invalid voxel array dimensions")
        if self.affine.shape != (4, 4) or not np.isfinite(self.affine).all():
            raise ValueError("Expected a finite voxel-to-world affine")
        if not np.allclose(self.affine[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous coordinate")
        if abs(np.linalg.det(self.affine[:3, :3])) < 1e-10:
            raise ValueError("Singular image grid")

    @property
    def spacing(self) -> Matrix:
        return np.asarray(np.linalg.norm(self.affine[:3, :3], axis=0), dtype=np.float64)

    def isotropic(self, mm: float = 1.0) -> Grid:
        if mm <= 0 or not np.isfinite(mm):
            raise ValueError("Invalid target spacing")
        direction = self.affine[:3, :3] / self.spacing
        if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
            raise ValueError("Sheared acquisition requires prior rectification")
        extents = (np.array(self.shape) - 1) * self.spacing
        nx, ny, nz = np.ceil(extents / mm - 1e-8).astype(int) + 1
        affine = self.affine.copy()
        affine[:3, :3] = direction * mm
        return Grid((int(nx), int(ny), int(nz)), affine)

    def coordinates(self, points: ArrayLike) -> Matrix:
        voxels = np.asarray(points, dtype=float)
        if voxels.shape[-1] != 3:
            raise ValueError("Expected voxel triples")
        return np.asarray(voxels @ self.affine[:3, :3].T + self.affine[:3, 3], dtype=float)

    def transform(self, image: FloatImage, target: Grid, order: int) -> FloatImage:
        if image.shape != self.shape or order not in (0, 1, 3):
            raise ValueError("Invalid image or interpolation order")
        mapping = np.linalg.solve(self.affine, target.affine)
        return np.asarray(
            affine_transform(
                image,
                mapping[:3, :3],
                mapping[:3, 3],
                output_shape=target.shape,
                order=order,
                mode="nearest",
                prefilter=order > 1,
            ),
            dtype=np.float32,
        )

    def mask_on_grid(self, mask: BooleanImage, target: Grid) -> BooleanImage:
        result = self.transform(mask.astype(np.float32), target, 0) > 0.5
        if np.any(target.spacing > self.spacing + 1e-6):
            indices = np.column_stack(np.nonzero(mask))
            point_map = np.linalg.solve(target.affine, self.affine)
            projected = np.floor(indices @ point_map[:3, :3].T + point_map[:3, 3] + 0.5).astype(int)
            inside = np.all((projected >= 0) & (projected < target.shape), axis=1)
            x, y, z = projected[inside].T
            result[x, y, z] = True
        return result


@dataclass(frozen=True)
class Crop:
    start: SpatialShape
    stop: SpatialShape

    @classmethod
    def around(cls, lesion: BooleanImage, grid: Grid, margin_mm: float) -> Crop:
        if (
            lesion.shape != grid.shape
            or not lesion.any()
            or not np.isfinite(margin_mm)
            or margin_mm < 0
        ):
            raise ValueError("Cannot locate lesion crop")
        voxels = np.nonzero(lesion)
        padding = np.ceil(margin_mm / grid.spacing).astype(int)
        lo = [max(0, int(axis.min() - pad)) for axis, pad in zip(voxels, padding)]
        hi = [
            min(n, int(axis.max() + 1 + pad)) for axis, pad, n in zip(voxels, padding, grid.shape)
        ]
        return cls((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))

    def extract(self, image: FloatImage) -> FloatImage:
        slices = tuple(slice(a, b) for a, b in zip(self.start, self.stop))
        return np.ascontiguousarray(image[slices])

    def crop_grid(self, grid: Grid) -> Grid:
        x, y, z = (b - a for a, b in zip(self.start, self.stop))
        affine = grid.affine.copy()
        affine[:3, 3] = grid.coordinates(self.start)
        return Grid((x, y, z), affine)


def correct_bias(
    image: FloatImage, reference: BooleanImage, grid: Grid, sigma_mm: float
) -> FloatImage:
    if not np.isfinite(sigma_mm) or sigma_mm <= 0:
        raise ValueError("Bias bandwidth must be positive")
    good = reference & (image > 0)
    if not good.any():
        raise ValueError("Reference tissue needs positive signal")
    median = float(np.median(image[good]))
    relative = np.zeros_like(image)
    relative[good] = np.log(image[good] / median)
    sigma = sigma_mm / grid.spacing
    support = gaussian_filter(good.astype(np.float32), sigma, mode="nearest")
    numerator = gaussian_filter(relative, sigma, mode="nearest")
    field = np.divide(numerator, support, where=support > 1e-5, out=np.zeros_like(numerator))
    return np.asarray(image * np.exp(-field), dtype=np.float32)


def normalise_tissue(image: FloatImage, reference: BooleanImage) -> FloatImage:
    signal = image[reference]
    if not signal.size:
        raise ValueError("No reference tissue on the isotropic grid")
    median = float(np.median(signal))
    if median <= 0 or not np.isfinite(median):
        raise ValueError("The tissue intensity reference must be positive")
    return np.asarray(image / median, dtype=np.float32)


def symmetric_surface_distances(first: BooleanImage, second: BooleanImage, grid: Grid) -> Matrix:
    if (
        first.shape != grid.shape
        or second.shape != grid.shape
        or not first.any()
        or not second.any()
    ):
        raise ValueError("Surface distances need two nonempty masks on one grid")
    left = first & ~binary_erosion(first, border_value=0)
    right = second & ~binary_erosion(second, border_value=0)
    forward = distance_transform_edt(~right, sampling=grid.spacing)[left]
    backward = distance_transform_edt(~left, sampling=grid.spacing)[right]
    return np.concatenate([forward, backward]).astype(float)


def patch_origins(shape: SpatialShape, edge: int, stride: int) -> tuple[SpatialShape, ...]:
    if not 0 < stride <= edge or min(shape) < edge:
        raise ValueError("Patch grid must fit in a padded crop")
    axes = [range(0, n - edge + 1, stride) for n in shape]
    return tuple(product(axes[0], axes[1], axes[2]))
