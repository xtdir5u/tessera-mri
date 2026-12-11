from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .agreement import bootstrap_auc
from .archive import ReferenceSet
from .batches import Sample, pack_courses
from .cohort_identity import image_digest, image_digests
from .duke_dce import Phase, box_support, peak_signal, segment_mask, write_duke_volume
from .duke_registry import Registry, link_key
from .evaluation import read_member
from .folds import split_by_course
from .parameters import Experiment, settings
from .persistence import write_json
from .records import Acquisition, Course, Protocol, SequenceKind, read_courses, select_courses
from .reliability import Scores, auprc, brier, calibration_error
from .volumes import TissueVolume


@dataclass(frozen=True)
class Exam:
    volume: Path
    record: str
    pcr: bool
    manufacturer: str
    tesla: float
    thickness: float
    postcontrast_count: int


def eligible_images(directory: Path, registry: Registry) -> tuple[list[Exam], dict[str, int]]:
    identities = {link_key(s.patient, s.study): s.patient for s in registry.mr.values()}
    seen = set()
    exams = []
    indeterminate = 0
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as pack:
            key = str(pack["duke_record"].item())
            if key not in identities or identities[key] not in registry.cases:
                raise ValueError(
                    "Prepared Duke volume does not match the clinical and image releases"
                )
            patient = identities[key]
            if patient in seen:
                raise ValueError("Repeated participant in a single-examination analysis")
            seen.add(patient)
            label = registry.cases[patient].pcr
            if label is None:
                indeterminate += 1
                continue
            count = int(pack["postcontrast_count"].item())
            if count < 1:
                raise ValueError("No acquired postcontrast phase")
            exams.append(
                Exam(
                    path,
                    key,
                    label,
                    str(pack["manufacturer"].item()),
                    float(pack["tesla"]),
                    float(pack["thickness"]),
                    count,
                )
            )
    if not exams:
        raise ValueError("No prepared Duke examination with an eligible surgical response")
    return exams, {
        "prepared_subjects": len(seen),
        "prepared_ineligible": indeterminate,
        "evaluated_subjects": len(exams),
    }


class DukeInputs(Dataset[Sample]):
    def __init__(
        self, exams: Sequence[Exam], config: Experiment, dose: float, vendors: dict[str, int]
    ) -> None:
        self.exams = exams
        self.config = config
        self.vendors = {name.strip().casefold(): idx for name, idx in vendors.items()}
        if not np.isfinite(dose) or dose < 0:
            raise ValueError("Invalid training-fold contrast dose")
        if any(
            type(idx) is not int or not 0 <= idx < config.model.vendors
            for idx in self.vendors.values()
        ):
            raise ValueError("Vendor map must use codes in the development vocabulary")
        self.dose = dose

    def __len__(self) -> int:
        return len(self.exams)

    def __getitem__(self, index: int) -> Sample:
        exam = self.exams[index]
        if (
            not np.isfinite([exam.tesla, exam.thickness]).all()
            or min(exam.tesla, exam.thickness) <= 0
        ):
            raise ValueError("Invalid MRI field strength or slice thickness")
        vendor = self.vendors.get(exam.manufacturer.strip().casefold(), self.config.model.vendors)
        description = Protocol(0, vendor, 0, exam.tesla, exam.thickness, self.dose)
        volume = TissueVolume.load(Acquisition(SequenceKind.DCE, exam.volume, description))
        data = self.config.data
        cubes = volume.prepare(data.bandwidth_mm).cubes(data.edge, data.stride)
        return Sample(
            index,
            (cubes,),
            torch.tensor([0]),
            torch.tensor([SequenceKind.DCE]),
            torch.tensor([vendor]),
            torch.tensor([description.coordinates()], dtype=torch.float32),
            torch.tensor([0.0]),
            (ReferenceSet(()),),
            exam.pcr,
            None,
            None,
        )


def training_dose(courses: Sequence[Course]) -> float:
    observed = [
        scan.scanner.dose
        for course in courses
        for _, scan in course.acquired()
        if scan.kind == SequenceKind.DCE
    ]
    if not observed:
        raise ValueError("The development training fold has no DCE dose reference")
    return float(np.median(observed))


def assess(
    exams: Sequence[Exam],
    development: Sequence[Course],
    config: Experiment,
    directory: Path,
    vendors: dict[str, int],
    device: torch.device,
    workers: int,
    draws: int,
) -> dict[str, object]:
    external_bytes = {image_digest(e.volume) for e in exams}
    if external_bytes.intersection(image_digests(development).values()):
        raise ValueError("Duke evaluation and development volumes overlap")
    plan = split_by_course(
        development, config.schedule.seed, config.schedule.folds, config.schedule.holdout
    )
    members = []
    for fold in plan.folds:
        model = read_member(
            directory / f"member-{fold.number}.pt", config, plan.digest, fold, workers, device
        )
        dataset = DukeInputs(
            exams, config, training_dose(select_courses(development, fold.fit)), vendors
        )
        outputs = []
        model.eval()
        with torch.no_grad():
            for batch in DataLoader(
                dataset, batch_size=config.schedule.batch, collate_fn=pack_courses
            ):
                outputs.extend(model(batch.to(device)).logits.sigmoid().cpu().tolist())
        members.append(outputs)
    scores = Scores.pair([e.pcr for e in exams], np.mean(members, axis=0))
    known = {name.strip().casefold() for name in vendors}
    result: dict[str, object] = {
        "cases": len(exams),
        "pcr_cases": int(scores.truth.sum()),
        "acquisitions_per_course": 1,
        "context_cases": 0,
        "dose_source": "median DCE dose of each member's training fold",
        "unknown_vendor_cases": sum(e.manufacturer.strip().casefold() not in known for e in exams),
        "brier": brier(scores),
        "ece": calibration_error(scores),
    }
    if len(np.unique(scores.truth)) == 2:
        result["auroc"] = asdict(bootstrap_auc(scores, config.schedule.seed, draws))
        result["auprc"] = auprc(scores)
    else:
        result["auroc"] = None
        result["auprc"] = None
    return result


def main(argv: Sequence[str] | None = None) -> None:
    import json

    cli = argparse.ArgumentParser(prog="tessera-duke")
    cli.add_argument("--clinical", type=Path, required=True)
    cli.add_argument("--dictionary", type=Path, required=True)
    cli.add_argument("--index", type=Path, required=True)
    actions = cli.add_subparsers(dest="action", required=True)
    audit = actions.add_parser("inventory")
    audit.add_argument("output", type=Path)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--pre", type=Path, required=True)
    prepare.add_argument("--post", type=Path, nargs="+", required=True)
    support = prepare.add_mutually_exclusive_group(required=True)
    support.add_argument("--lesion-seg", type=Path)
    support.add_argument("--boxes", type=Path)
    prepare.add_argument("--lesion-number", type=int)
    prepare.add_argument("--box-index-base", type=int, choices=(0, 1))
    prepare.add_argument("--tissue-seg", type=Path, required=True)
    prepare.add_argument("--tissue-number", type=int, required=True)
    test = actions.add_parser("assess-pcr")
    test.add_argument("volumes", type=Path)
    test.add_argument("development", type=Path)
    test.add_argument("configuration", type=Path)
    test.add_argument("members", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--vendor-map", type=Path)
    test.add_argument("--training-workers", type=int, default=1)
    test.add_argument("--bootstrap", type=int, default=2000)
    test.add_argument("--device", default="cpu")
    args = cli.parse_args(argv)
    registry = Registry.load(args.clinical, args.dictionary, args.index)
    if args.action == "inventory":
        write_json(args.output, registry.counts())
    elif args.action == "prepare":
        phases = [Phase.read(folder, registry) for folder in [args.pre, *args.post]]
        signal, grid = peak_signal(phases)
        if args.boxes is not None:
            if args.box_index_base is None:
                cli.error("Specify the row and column index origin for the acquired box table")
            lesion = box_support(args.boxes, args.box_index_base, phases[0], grid)
        else:
            if args.lesion_number is None:
                cli.error("The lesion segment number is required with a SEG file")
            lesion = segment_mask(args.lesion_seg, args.lesion_number, phases, grid, "lesion")
        tissue = segment_mask(args.tissue_seg, args.tissue_number, phases, grid, "tissue")
        write_duke_volume(args.output, signal, grid, lesion, tissue, phases)
    else:
        exams, coverage = eligible_images(args.volumes, registry)
        vendors = json.loads(args.vendor_map.read_text()) if args.vendor_map else {}
        result = assess(
            exams,
            read_courses(args.development),
            settings(args.configuration),
            args.members,
            vendors,
            torch.device(args.device),
            args.training_workers,
            args.bootstrap,
        )
        result["coverage"] = {
            **coverage,
            "registry_pcr_evaluable": registry.counts()["pcr_evaluable"],
        }
        write_json(args.output, result)


if __name__ == "__main__":
    main()
