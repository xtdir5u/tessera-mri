from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from pydicom import dcmread
from pydicom.dataset import Dataset

from .geometry import FloatImage, Grid, Matrix, binary_volume
from .persistence import atomic_destination
from .records import SequenceKind, object_fields, relative_file
from .volumes import adc_map, contrast_summary


class DiffusionFields(TypedDict, total=False):
    b_values: Matrix


def vector_field(record: Dataset, key: str, size: int) -> Matrix:
    values = np.asarray(getattr(record, key, None), dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid spatial attribute {key}")
    return values


@dataclass(frozen=True)
class Plane:
    pixels: FloatImage
    direction: Matrix
    position: Matrix
    spacing: Matrix
    series: str
    frame: str
    instance: str
    thickness: float | None

    @classmethod
    def read(cls, path: Path) -> Plane:
        record = dcmread(path)
        if record.get("Modality") != "MR" or int(record.get("NumberOfFrames", 1)) != 1:
            raise ValueError("Expected one classic MR slice per file")
        if (
            int(record.get("SamplesPerPixel", 1)) != 1
            or record.get("PhotometricInterpretation") != "MONOCHROME2"
        ):
            raise ValueError("Expected monochrome MRI")
        orientation = vector_field(record, "ImageOrientationPatient", 6).reshape(2, 3)
        if not np.allclose(orientation @ orientation.T, np.eye(2), atol=1e-4):
            raise ValueError("Invalid in-plane direction cosines")
        location = vector_field(record, "ImagePositionPatient", 3)
        spacing = vector_field(record, "PixelSpacing", 2)
        if np.any(spacing <= 0):
            raise ValueError("Pixel spacing must be positive")
        slope = float(record.get("RescaleSlope", 1))
        intercept = float(record.get("RescaleIntercept", 0))
        pixels = np.asarray(record.pixel_array, dtype=np.float32) * slope + intercept
        if not np.isfinite(pixels).all() or pixels.ndim != 2:
            raise ValueError("Invalid decoded pixel plane")
        ids = [
            str(record.get(tag, ""))
            for tag in ("SeriesInstanceUID", "FrameOfReferenceUID", "SOPInstanceUID")
        ]
        if not all(ids):
            raise ValueError("Unresolved acquisition or spatial frame")
        width = record.get("SliceThickness")
        return cls(
            pixels,
            orientation,
            location,
            spacing,
            ids[0],
            ids[1],
            ids[2],
            float(width) if width else None,
        )


@dataclass(frozen=True)
class Series:
    image: FloatImage
    grid: Grid
    frame: str

    @classmethod
    def assemble(cls, planes: Sequence[Plane]) -> Series:
        if not planes:
            raise ValueError("No images in acquisition")
        first = planes[0]
        normal = np.cross(first.direction[0], first.direction[1])
        normal /= np.linalg.norm(normal)
        instances = set()
        for plane in planes:
            if plane.instance in instances or (plane.series, plane.frame) != (
                first.series,
                first.frame,
            ):
                raise ValueError("Repeated instance or mixed spatial series")
            if (
                not np.allclose(first.direction, plane.direction, atol=1e-4)
                or plane.pixels.shape != first.pixels.shape
            ):
                raise ValueError("Inconsistent slice orientation or shape")
            if not np.allclose(first.spacing, plane.spacing, rtol=1e-4):
                raise ValueError("Variable pixel spacing within acquisition")
            instances.add(plane.instance)
        ordered = sorted(planes, key=lambda plane: float(plane.position @ normal))
        positions = np.stack([plane.position for plane in ordered])
        if len(ordered) == 1:
            if first.thickness is None or first.thickness <= 0:
                raise ValueError("Single plane requires a through-plane spacing")
            step = normal * first.thickness
        else:
            offsets = np.diff(positions, axis=0)
            step = np.median(offsets, axis=0)
            distance = float(step @ normal)
            if distance <= 1e-4 or not np.allclose(offsets, step, atol=0.02, rtol=1e-3):
                raise ValueError("Duplicate, missing or nonuniform slices")
            if np.linalg.norm(step - distance * normal) > 0.02:
                raise ValueError("Unsupported oblique shear between slices")
        affine = np.eye(4)
        affine[:3, 0] = first.direction[1] * first.spacing[0]
        affine[:3, 1] = first.direction[0] * first.spacing[1]
        affine[:3, 2] = step
        affine[:3, 3] = positions[0]
        image = np.stack([plane.pixels for plane in ordered], axis=-1)
        height, width, depth = image.shape
        return cls(image, Grid((height, width, depth), affine), first.frame)

    @classmethod
    def load(cls, paths: Iterable[Path]) -> Series:
        return cls.assemble([Plane.read(path) for path in paths])


def phase_stack(series: Sequence[Series]) -> NDArray[np.float32]:
    if not series:
        raise ValueError("An acquisition needs at least one series")
    fixed = series[0]
    for volume in series[1:]:
        if volume.frame != fixed.frame or volume.grid.shape != fixed.grid.shape:
            raise ValueError("Phases require coregistered volumes")
        if not np.allclose(volume.grid.affine, fixed.grid.affine, atol=0.01):
            raise ValueError("Mismatched phase grids require prior registration")
    return np.stack([volume.image for volume in series])


def write_acquisition(
    output: Path,
    kind: SequenceKind,
    series: Sequence[Series],
    masks: Path,
    b_values: Sequence[float] | None,
) -> None:
    signal = phase_stack(series)
    grid = series[0].grid
    if kind == SequenceKind.DCE:
        contrast_summary(signal)
    elif kind == SequenceKind.ADC:
        if b_values is None:
            raise ValueError("Raw diffusion series require b-values")
        adc_map(signal, b_values)
    elif len(series) != 1:
        raise ValueError("T2 acquisition has one image volume")
    else:
        signal = signal[0]
    with np.load(masks, allow_pickle=False) as source:
        if not np.allclose(source["affine"], grid.affine, atol=0.01):
            raise ValueError("Annotation affine differs from the acquired grid")
        lesion = binary_volume(source["lesion"], grid.shape, "lesion")
        reference = binary_volume(source["reference"], grid.shape, "tissue")
        if np.any(lesion & reference):
            raise ValueError("Reference overlaps lesion")
    fields: DiffusionFields = {}
    if b_values is not None:
        if kind != SequenceKind.ADC:
            raise ValueError("Only raw diffusion uses b-values")
        fields["b_values"] = np.asarray(b_values, dtype=float)
    with atomic_destination(output) as destination, destination.open("wb") as stream:
        np.savez_compressed(
            stream, signal=signal, lesion=lesion, reference=reference, affine=grid.affine, **fields
        )


def convert_series(index: Path, output: Path) -> None:
    record = object_fields(
        json.loads(index.read_text(encoding="utf8")), {"kind", "series", "masks"}, {"b_values"}
    )
    kind = SequenceKind[str(record["kind"])]
    groups = record["series"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected explicitly ordered lists of DICOM slices for each phase")
    series = []
    for group in groups:
        if not isinstance(group, list) or not group:
            raise ValueError("Empty DICOM series list")
        paths = [relative_file(index.parent, name, ".dcm") for name in group]
        series.append(Series.load(paths))
    b = record.get("b_values")
    if b is not None and not isinstance(b, list):
        raise ValueError("b_values must be a list")
    write_acquisition(output, kind, series, relative_file(index.parent, record["masks"], ".npz"), b)
