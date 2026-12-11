from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .agreement import bootstrap_auc, bootstrap_pairs
from .archive import Archive
from .batches import Courses, pack_courses
from .comparators import ComparisonNetwork, build_network
from .dynamics import Estimator
from .folds import Design, Fold
from .parameters import Experiment
from .persistence import signature
from .readings import Aligned, Reading, average_members
from .records import Course, select_courses
from .reliability import auprc, brier, calibration_error, calibration_line, confusion, net_benefit
from .trajectory import Convention, band_rates, shrinkage, size_matched


def collect_member(
    courses: Sequence[Course],
    archive: Archive,
    model: Estimator | ComparisonNetwork,
    config: Experiment,
    device: torch.device,
) -> tuple[Reading, ...]:
    dataset = Courses(courses, archive, config.data, False, config.schedule.seed)
    loader = DataLoader(dataset, batch_size=config.schedule.batch, collate_fn=pack_courses)
    model.eval()
    readings = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch.to(device))
            probs = out.logits.sigmoid().cpu().tolist()
            sizes = out.residual.cpu().tolist()
            times = out.visit_sizes.cpu().tolist()
            available = out.observed.cpu().tolist()
            for i, key in enumerate(batch.keys):
                values = [v if present else None for v, present in zip(times[i], available[i])]
                readings.append(Reading(key, probs[i], sizes[i], (values[0], values[1], values[2])))
    return tuple(readings)


def read_member(
    path: Path, config: Experiment, digest: str, fold: Fold, replicas: int, device: torch.device
) -> Estimator | ComparisonNetwork:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("signature") != signature(config, digest, fold.number, replicas):
        raise ValueError("Incompatible fold state for retrospective evaluation")
    if record.get("next_epoch") != config.schedule.epochs:
        raise ValueError("Fold has not completed its configured training schedule")
    model = build_network(config.model, config.family).to(device)
    model.load_state_dict(record["model"])
    return model


def retrospective(
    courses: Sequence[Course],
    design: Design,
    directory: Path,
    config: Experiment,
    device: torch.device,
    replicas: int,
    out_of_fold: bool,
) -> Aligned:
    held = select_courses(courses, design.holdout)
    members = []
    all_readings: list[Reading] = []
    for fold in design.folds:
        model = read_member(
            directory / f"member-{fold.number}.pt", config, design.digest, fold, replicas, device
        )
        selected = select_courses(courses, fold.validate) if out_of_fold else held
        archive = Archive.from_courses(
            select_courses(courses, fold.fit), config.schedule.seed + fold.number
        )
        rows = collect_member(selected, archive, model, config, device)
        members.append(rows)
        all_readings.extend(rows)
    if out_of_fold:
        return Aligned(select_courses(courses, design.development), all_readings)
    return Aligned(held, average_members(held, members))


@dataclass(frozen=True)
class Analysis:
    seed: int
    replicates: int = 2000
    bins: int = 10
    threshold: float = 0.2


def discrimination(panel: Aligned, settings: Analysis) -> dict[str, object]:
    scores = panel.scores
    result: dict[str, object] = {
        "courses": len(panel.courses),
        "events": int(scores.truth.sum()),
        "brier": brier(scores),
        "ece": calibration_error(scores, settings.bins),
        "operating_point": confusion(scores.truth, scores.p >= settings.threshold).rates(),
        "decision_curve": net_benefit(scores, [0.15, 0.2, 0.3, 0.4, 0.5]),
    }
    if len(np.unique(scores.truth)) < 2:
        result.update(auc=None, auprc=None, calibration=None)
        return result
    result["auc"] = bootstrap_auc(scores, settings.seed, settings.replicates)
    result["auprc"] = auprc(scores)
    try:
        intercept, slope = calibration_line(scores)
        result["calibration"] = {"intercept": intercept, "slope": slope}
    except ValueError:
        result["calibration"] = None
    return result


def phenotype(panel: Aligned, days_per_month: float) -> dict[str, object]:
    indices, labels, sizes = [], [], []
    for course, measure in zip(panel.courses, panel.readings):
        days = np.full(3, np.nan)
        for visit in course.visits:
            days[visit.kind] = visit.day
        observed = [v is not None for v in measure.trajectory]
        trajectory = shrinkage(
            days, np.asarray(measure.trajectory, dtype=float), observed, days_per_month
        )
        if trajectory is not None:
            indices.append(trajectory.index)
            labels.append(course.endpoints.pcr)
            sizes.append(measure.residual_mm)
    result: dict[str, object] = {"eligible": len(indices), "total": len(panel.courses)}
    if indices:
        for convention in Convention:
            result[convention.value] = {
                "all": band_rates(indices, labels, convention),
                "8_to_22_mm": size_matched(indices, labels, sizes, convention),
            }
    return result


def report(panel: Aligned, settings: Analysis, days_per_month: float) -> dict[str, object]:
    truth, estimate, _ = panel.dimensions()
    y = np.asarray([c.presurgical_pattern for c in panel.courses])
    result: dict[str, object] = {
        "all": discrimination(panel, settings),
        "trajectory": phenotype(panel, days_per_month),
    }
    if len(truth) >= 2:
        result["agreement"] = panel.case_agreement(settings.threshold)
        result["mae_interval"] = bootstrap_pairs(
            truth,
            estimate,
            lambda a, b: float(np.abs(a - b).mean()),
            settings.seed,
            settings.replicates,
        )
    by_pattern = {}
    for code in range(8):
        mask = y == code
        if mask.any():
            by_pattern[str(code)] = discrimination(panel.subset(mask), settings)
    result["presurgical_pattern"] = by_pattern
    for key, mask in (
        ("complete", y == 7),
        ("incomplete_including_absent_visit", y != 7),
        ("incomplete_with_presurgical_visit", (y != 7) & (y != 0)),
    ):
        if mask.any():
            result[key] = discrimination(panel.subset(mask), settings)
    by_site = {}
    for site in sorted({c.site for c in panel.courses}):
        mask = [c.site == site for c in panel.courses]
        by_site[str(site)] = discrimination(panel.subset(mask), settings)
    result["by_site"] = by_site
    return result
