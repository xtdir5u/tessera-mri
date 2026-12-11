from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from pydicom import dcmread
from pydicom.dataset import Dataset

from .duke_registry import Registry, link_key, normal_header
from .geometry import BooleanImage, FloatImage, Grid, Matrix, binary_volume
from .persistence import atomic_destination
from .slices import Series


@dataclass(frozen=True)
class Phase:
    patient: str
    study: str
    series: str
    description: str
    files: tuple[Path, ...]
    numbered_slices: dict[str, int]
    instances: tuple[str, ...]
    manufacturer: str
    tesla: float
    thickness: float

    @classmethod
    def read(cls, directory: Path, registry: Registry) -> Phase:
        files = sorted(directory.rglob("*.dcm"))
        if not files:
            raise ValueError("A Duke phase directory must contain DICOM files")
        indices: list[tuple[float, str, Path]] = []
        named: dict[str, int] = {}
        first: Dataset | None = None
        for path in files:
            ds = dcmread(
                path,
                stop_before_pixels=True,
                specific_tags=[
                    "PatientID",
                    "StudyInstanceUID",
                    "SeriesInstanceUID",
                    "SOPInstanceUID",
                    "Modality",
                    "ImageType",
                    "SeriesDescription",
                    "Manufacturer",
                    "MagneticFieldStrength",
                    "SliceThickness",
                    "ImagePositionPatient",
                    "ImageOrientationPatient",
                ],
            )
            if first is None:
                first = ds
            if (
                ds.Modality != "MR"
                or ds.SeriesInstanceUID != first.SeriesInstanceUID
                or ds.PatientID != first.PatientID
                or ds.StudyInstanceUID != first.StudyInstanceUID
            ):
                raise ValueError("Mixed Duke patients, studies or series in one phase")
            if "DERIVED" in ds.get("ImageType", []):
                raise ValueError("Expected an acquired DCE phase")
            direction = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
            z = float(np.cross(*direction) @ np.asarray(ds.ImagePositionPatient, dtype=float))
            uid = str(ds.SOPInstanceUID)
            match = re.fullmatch(r"\d+-(\d+)\.dcm", path.name, re.I)
            if match is not None:
                named[uid] = int(match[1])
            indices.append((z, uid, path))
        assert first is not None
        native = registry.mr.get(str(first.SeriesInstanceUID))
        if (
            native is None
            or native.patient != first.PatientID
            or native.study != first.StudyInstanceUID
        ):
            raise ValueError("DICOM identity does not match the original Duke collection")
        ordered = sorted(indices)
        if len(ordered) != native.instances or len({row[1] for row in ordered}) != len(ordered):
            raise ValueError("Incomplete or repeated DICOM instances in Duke phase")
        return cls(
            str(first.PatientID),
            str(first.StudyInstanceUID),
            str(first.SeriesInstanceUID),
            str(first.SeriesDescription),
            tuple(row[2] for row in ordered),
            named,
            tuple(row[1] for row in ordered),
            str(first.Manufacturer),
            float(first.MagneticFieldStrength),
            float(first.SliceThickness),
        )


def known_phase(description: str) -> int:
    label = description.casefold().strip().replace("_", " ")
    if re.search(r"non[ -]?fs|\btse\b|\bfse\b|\bsub(?:tract(?:ed|ion)?)?\b", label):
        raise ValueError("Anatomical MRI cannot supply a DCE phase")
    prefix = re.search(r"^ph(\d+)\s*/|\b(\d+)(?:st|nd|rd|th)\b", label)
    if prefix:
        return int(prefix[1] or prefix[2])
    if re.search(r"\bpre(?:contrast)?\b", label) or label in {
        "ax 3d dyn",
        "ax 3d dyn mp",
        "ax dynamic",
        "ax dyn",
        "ax vibrant multiphase",
    }:
        return 0
    raise ValueError("Unrecognized DCE description or anatomical MRI")


def peak_signal(phases: list[Phase]) -> tuple[FloatImage, Grid]:
    if len(phases) < 2 or len({p.series for p in phases}) != len(phases):
        raise ValueError(
            "Supply one distinct precontrast series and at least one acquired postcontrast series"
        )
    first = phases[0]
    if len({(p.patient, p.study) for p in phases}) != 1:
        raise ValueError("Duke DCE phases must belong to the same examination")
    labels = [known_phase(p.description) for p in phases]
    post_ids = labels[1:]
    if labels[0] != 0 or 0 in post_ids or post_ids != sorted(set(post_ids)):
        raise ValueError("DCE phase order conflicts with the series descriptions")
    baseline = Series.load(first.files)
    grid = baseline.grid
    del baseline
    peak: FloatImage | None = None
    for phase in phases[1:]:
        volume = Series.load(phase.files)
        if volume.grid.shape != grid.shape or not np.allclose(
            volume.grid.affine, grid.affine, atol=0.01, rtol=0
        ):
            raise ValueError("Duke DCE series need physically registered grids")
        if not np.isfinite(volume.image).all() or volume.image.min() < 0:
            raise ValueError("Invalid postcontrast signal")
        if peak is None:
            peak = volume.image.copy()
        else:
            np.maximum(peak, volume.image, out=peak)
    assert peak is not None
    return peak, grid


def place_frame(
    frame: BooleanImage, position: Matrix, directions: Matrix, spacing: Matrix, grid: Grid
) -> tuple[int, BooleanImage]:
    source_axes = directions.reshape(2, 3)[::-1].T * spacing
    steps = np.linalg.solve(grid.affine[:3, :3], source_axes)
    origin = np.linalg.solve(grid.affine[:3, :3], position - grid.affine[:3, 3])
    discrete = np.rint(steps).astype(int)
    start = np.rint(origin).astype(int)
    if not np.allclose(origin, start, atol=0.02, rtol=0) or not np.allclose(
        steps, discrete, atol=1e-5, rtol=0
    ):
        raise ValueError("Segmentation frame does not lie on the acquired voxel lattice")
    directions2d = discrete[:2]
    if (
        np.any(discrete[2])
        or not np.all(np.abs(directions2d).sum(0) == 1)
        or not np.all(np.abs(directions2d).sum(1) == 1)
    ):
        raise ValueError("Segmentation has incompatible through-plane direction or pixel spacing")
    aligned = frame.transpose(tuple(np.abs(directions2d).argmax(axis=1)))
    if aligned.shape != grid.shape[:2] or not 0 <= start[2] < grid.shape[2]:
        raise ValueError("Segmentation frame falls outside the acquired grid")
    for axis in range(2):
        reverse = directions2d[axis].min() < 0
        if start[axis] != (aligned.shape[axis] - 1 if reverse else 0):
            raise ValueError("Segmentation in-plane origin differs from the DCE extent")
        if reverse:
            aligned = np.flip(aligned, axis)
    return int(start[2]), aligned


def segment_mask(
    path: Path, number: int, phases: list[Phase], grid: Grid, role: str
) -> BooleanImage:
    ds = dcmread(path)
    if (
        ds.Modality != "SEG"
        or ds.PatientID != phases[0].patient
        or ds.StudyInstanceUID != phases[0].study
    ):
        raise ValueError("Segmentation and DCE must share the same patient and study")
    if ds.SegmentationType != "BINARY" or number not in {
        int(s.SegmentNumber) for s in ds.SegmentSequence
    }:
        raise ValueError("Unknown segment or unsupported segmentation type")
    label = next(
        str(s.SegmentLabel).casefold() for s in ds.SegmentSequence if int(s.SegmentNumber) == number
    )
    if role == "tissue" and "fibroglandular" not in label:
        raise ValueError("Selected reference segment is not labeled fibroglandular tissue")
    if role == "lesion" and not any(
        word in label for word in ("mass", "lesion", "tumor", "tumour", "neoplasm")
    ):
        raise ValueError("Selected crop segment is not labeled as a breast lesion")
    referenced = {str(s.SeriesInstanceUID) for s in ds.get("ReferencedSeriesSequence", [])}
    if not referenced.intersection(p.series for p in phases):
        raise ValueError("Segmentation does not reference a selected DCE series")
    sources = {uid: i for p in phases for i, uid in enumerate(p.instances)}
    frames = ds.pixel_array.reshape(-1, ds.Rows, ds.Columns)
    result = np.zeros(grid.shape, dtype=bool)
    shared = ds.SharedFunctionalGroupsSequence[0]
    occupied = set()
    for frame, fg in zip(frames, ds.PerFrameFunctionalGroupsSequence, strict=True):
        if int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber) != number:
            continue
        ipp = np.asarray(fg.PlanePositionSequence[0].ImagePositionPatient, dtype=float)
        orientation = fg if "PlaneOrientationSequence" in fg else shared
        measures = fg if "PixelMeasuresSequence" in fg else shared
        idx, aligned = place_frame(
            frame.astype(bool),
            ipp,
            np.asarray(
                orientation.PlaneOrientationSequence[0].ImageOrientationPatient, dtype=float
            ),
            np.asarray(measures.PixelMeasuresSequence[0].PixelSpacing, dtype=float),
            grid,
        )
        if idx in occupied:
            raise ValueError("Repeated segmentation frame for the same slice and segment")
        referenced_slices = [
            str(s.ReferencedSOPInstanceUID)
            for deriv in fg.get("DerivationImageSequence", [])
            for s in deriv.get("SourceImageSequence", [])
        ]
        if referenced_slices and not any(sources.get(uid) == idx for uid in referenced_slices):
            raise ValueError("Segmentation instance reference conflicts with the physical slice")
        occupied.add(idx)
        result[:, :, idx] = aligned
    return binary_volume(result, grid.shape, "selected segment")


def box_support(path: Path, base: int, phase: Phase, grid: Grid) -> BooleanImage:
    if base not in (0, 1):
        raise ValueError("Row and column index base must be 0 or 1")
    names = [phase.numbered_slices.get(uid) for uid in phase.instances]
    if set(names) != set(range(1, grid.shape[2] + 1)) or len(names) != grid.shape[2]:
        raise ValueError("Duke box slice coordinates require original NBIA numbered filenames")
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(workbook.active.values)
        fields = [normal_header(v) for v in next(rows)]
        positions = []
        for nameset in (
            ("patientid",),
            ("startrow",),
            ("endrow",),
            ("startcolumn", "startcol"),
            ("endcolumn", "endcol"),
            ("startslice",),
            ("endslice",),
        ):
            matches = [i for i, h in enumerate(fields) if h in nameset]
            if len(matches) != 1:
                raise ValueError("Duke annotation table has missing or ambiguous headers")
            positions.append(matches[0])
        entries = [
            [row[i] for i in positions[1:]] for row in rows if row[positions[0]] == phase.patient
        ]
    finally:
        workbook.close()
    if len(entries) != 1:
        raise ValueError("Expected one Duke box for the linked participant")
    if any(
        not isinstance(v, (int, float)) or isinstance(v, bool) or not float(v).is_integer()
        for v in entries[0]
    ):
        raise ValueError("Expected integer annotation box coordinates")
    r0, r1, c0, c1, z0, z1 = [int(v) for v in entries[0]]
    r0, r1, c0, c1 = r0 - base, r1 - base, c0 - base, c1 - base
    if not (
        0 <= r0 <= r1 < grid.shape[0]
        and 0 <= c0 <= c1 < grid.shape[1]
        and 1 <= z0 <= z1 <= grid.shape[2]
    ):
        raise ValueError("Annotation box outside the original image grid")
    selected = [i for i, n in enumerate(names) if n is not None and z0 <= n <= z1]
    mask = np.zeros(grid.shape, dtype=bool)
    mask[r0 : r1 + 1, c0 : c1 + 1, selected] = True
    return mask


def write_duke_volume(
    path: Path,
    signal: FloatImage,
    grid: Grid,
    lesion: BooleanImage,
    tissue: BooleanImage,
    phases: list[Phase],
) -> None:
    lesion = binary_volume(lesion, grid.shape, "lesion support")
    tissue = binary_volume(tissue, grid.shape, "fibroglandular tissue")
    reference = binary_volume(
        tissue & ~lesion, grid.shape, "fibroglandular tissue outside lesion support"
    )
    if signal.shape != grid.shape or not np.isfinite(signal).all():
        raise ValueError("Invalid Duke DCE grid")
    with atomic_destination(path) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            signal=signal,
            affine=grid.affine,
            reference=reference,
            lesion=lesion,
            duke_record=link_key(phases[0].patient, phases[0].study),
            postcontrast_count=len(phases) - 1,
            manufacturer=phases[0].manufacturer,
            tesla=phases[0].tesla,
            thickness=phases[0].thickness,
        )
