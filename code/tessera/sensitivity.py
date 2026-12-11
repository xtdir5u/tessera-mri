from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .agreement import (
    Interval,
    bootstrap_auc,
    bootstrap_pairs,
    percentile_interval,
    stratified_draws,
)
from .evaluation import Analysis, retrospective
from .folds import split_by_course
from .offline import covariate_table
from .parameters import settings
from .persistence import write_json
from .readings import Aligned, Comparator, load_comparison
from .records import read_courses
from .reliability import Scores, auroc, confusion, delong
from .stratification import Covariates
from .study import portable


@dataclass(frozen=True)
class Success:
    auc: Interval
    mae_mm: float
    tested_courses: int
    adequate_auc: bool
    adequate_lower_bound: bool
    adequate_mean_error: bool

    @property
    def met(self) -> bool:
        return self.adequate_auc and self.adequate_lower_bound and self.adequate_mean_error


def endpoint(incomplete: Aligned, size_panel: Aligned, options: Analysis) -> Success:
    interval = bootstrap_auc(incomplete.scores, options.seed, options.replicates)
    truth, estimate, _ = size_panel.dimensions()
    mae = float(np.abs(truth - estimate).mean())
    return Success(
        interval,
        mae,
        len(incomplete.courses),
        interval.observed >= 0.88,
        interval.lower > 0.85,
        mae <= 8.0,
    )


def same_courses(panel: Aligned, predictions: Sequence[Comparator]) -> Scores:
    rows = {r.course: r for r in predictions}
    if len(rows) != len(predictions):
        raise ValueError("Duplicated comparator row")
    if any(c.key not in rows for c in panel.courses):
        raise ValueError("Missing comparator for selected analysis")
    return Scores.pair(panel.scores.truth, [rows[c.key].probability for c in panel.courses])


def paired_bootstrap(a: Scores, b: Scores, seed: int, samples: int) -> Interval:
    if not np.array_equal(a.truth, b.truth):
        raise ValueError("Case order and endpoint must agree across paired models")
    estimates = []
    for indices in stratified_draws(a.truth, seed, samples):
        estimates.append(auroc(a.subset(indices)) - auroc(b.subset(indices)))
    return percentile_interval(auroc(a) - auroc(b), estimates)


def operating_sizes(panel: Aligned, cutoffs: Sequence[float]) -> list[dict[str, object]]:
    path, estimate, _ = panel.dimensions()
    comparisons = []
    for cut in cutoffs:
        if cut <= 0 or not np.isfinite(cut):
            raise ValueError("Size threshold needs positive millimetres")
        called = estimate >= cut
        matrix = confusion(path >= cut, called)
        comparisons.append(
            {
                "cutoff_mm": cut,
                "n": len(called),
                "flagged": int(called.sum()),
                "rates": matrix.rates(),
            }
        )
    return comparisons


def paired_row(
    panel: Aligned, predictions: Sequence[Comparator], options: Analysis
) -> dict[str, object]:
    a, b = panel.scores, same_courses(panel, predictions)
    if len(np.unique(a.truth)) < 2:
        return {"courses": len(a.truth), "auroc": None, "reference_auroc": None, "delta": None}
    ci = bootstrap_auc(a, options.seed, options.replicates)
    difference = paired_bootstrap(a, b, options.seed, options.replicates)
    truth, estimate, _ = panel.dimensions()
    result: dict[str, object] = {
        "courses": len(a.truth),
        "auroc": ci,
        "reference_auroc": auroc(b),
        "delta": difference,
        "mae": bootstrap_pairs(
            truth,
            estimate,
            lambda y, p: float(np.abs(y - p).mean()),
            options.seed,
            options.replicates,
        ),
    }
    if min(int(a.truth.sum()), int((1 - a.truth).sum())) >= 2:
        result["delong"] = delong(a, b)
    return result


def sensitivity_rows(
    panel: Aligned,
    covariates: Sequence[Covariates],
    predictions: Sequence[Comparator],
    excluded_site: int,
    options: Analysis,
) -> dict[str, object]:
    by_key = {v.key: v for v in covariates}
    if len(by_key) != len(covariates) or any(c.key not in by_key for c in panel.courses):
        raise ValueError("Incomplete covariate linkage")
    include = np.asarray([c.presurgical_pattern != 7 for c in panel.courses])
    if not include.any():
        raise ValueError("No incomplete observations in holdout")
    incomplete = panel.subset(include)
    conditions = {
        "primary": np.ones(len(incomplete.courses), dtype=bool),
        "exclude_site": np.asarray([c.site != excluded_site for c in incomplete.courses]),
        "exclude_males": np.asarray([by_key[c.key].female for c in incomplete.courses]),
        "stage_three": np.asarray([by_key[c.key].stage == 3 for c in incomplete.courses]),
    }
    rows: dict[str, object] = {}
    for name, mask in conditions.items():
        if mask.any():
            rows[name] = paired_row(incomplete.subset(mask), predictions, options)
        else:
            rows[name] = {"courses": 0, "auroc": None, "reference_auroc": None, "delta": None}
    varied = Analysis(options.seed + 1, options.replicates, options.bins, options.threshold)
    rows["bootstrap_seed_varied"] = paired_row(incomplete, predictions, varied)
    rows["size_cutoffs"] = operating_sizes(incomplete, [20, 25])
    if len(np.unique(incomplete.scores.truth)) == 2:
        estimates = endpoint(incomplete, panel, options)
        rows["primary_joint_criteria"] = {
            "statistics": estimates,
            "met": estimates.met,
            "size_population": "entire paired holdout",
        }
        comparison = same_courses(incomplete, predictions)
        paired = paired_bootstrap(incomplete.scores, comparison, options.seed, options.replicates)
        rows["superiority_margins"] = {str(m): paired.lower > m for m in (0.025, 0.035)}
    return rows


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(prog="tessera-sensitivity")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("covariates", type=Path)
    parser.add_argument("comparator", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-site", type=int, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--training-workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = settings(args.configuration)
    courses = read_courses(args.manifest)
    split = split_by_course(
        courses, config.schedule.seed, config.schedule.folds, config.schedule.holdout
    )
    aligned = retrospective(
        courses,
        split,
        args.directory,
        config,
        torch.device(args.device),
        args.training_workers,
        False,
    )
    results = sensitivity_rows(
        aligned,
        covariate_table(args.covariates),
        load_comparison(args.comparator),
        args.exclude_site,
        Analysis(config.schedule.seed, args.draws),
    )
    write_json(args.output, portable(results))


if __name__ == "__main__":
    main()
