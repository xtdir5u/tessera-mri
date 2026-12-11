from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar

from .readings import Aligned
from .regimes import SpanLaw, Trend, trend
from .reliability import Scores, Vector, auroc, finite_vector


class Subtype(StrEnum):
    TN = "triple_negative"
    HER2 = "her2_positive"
    HR = "hr_positive_her2_negative"


@dataclass(frozen=True)
class Covariates:
    key: int
    subtype: Subtype
    age: int
    density: str
    tesla: float
    stage: int
    female: bool

    def __post_init__(self) -> None:
        if self.age < 1 or self.density not in ("a", "b", "c", "d") or self.stage not in (1, 2, 3):
            raise ValueError("Invalid subgroup covariates")
        if self.tesla not in (1.5, 3.0):
            raise ValueError("Unsupported field strength")

    def levels(self) -> dict[str, str]:
        return {
            "subtype": self.subtype.value,
            "age": "under_50" if self.age < 50 else "50_and_over",
            "density": "a_b" if self.density in ("a", "b") else "c_d",
            "tesla": str(self.tesla),
            "stage": str(self.stage),
            "sex": "female" if self.female else "male",
        }


def subgroup_indices(panel: Aligned, covariates: Sequence[Covariates]) -> dict[str, list[int]]:
    table = {entry.key: entry for entry in covariates}
    if len(table) != len(covariates) or any(c.key not in table for c in panel.courses):
        raise ValueError("Missing or repeated covariate record")
    groups: dict[str, list[int]] = {}
    for i, course in enumerate(panel.courses):
        if course.presurgical_pattern == 7:
            continue
        for axis, level in table[course.key].levels().items():
            groups.setdefault(f"{axis}/{level}", []).append(i)
    return groups


@dataclass(frozen=True)
class SpanEstimate:
    law: SpanLaw
    residual_variance: float
    site_variance: float
    random_intercepts: dict[int, float]
    likelihood: float


def fit_span(months: ArrayLike, error_mm: ArrayLike, site: ArrayLike) -> SpanEstimate:
    time = finite_vector(months, "observation spans")
    error = finite_vector(error_mm, "absolute errors")
    sites = np.asarray(site)
    if not time.shape == error.shape == sites.shape or min(time) < 0 or min(error) <= 0:
        raise ValueError("Semi-log fit needs positive errors and aligned sites")
    if np.ptp(time) == 0 or len(time) < 4 or len(np.unique(sites)) < 2:
        raise ValueError("Random-intercept fit requires multiple sites and spans")
    y = np.log(error)
    x = np.column_stack([np.ones(len(time)), time])
    groups = [np.flatnonzero(sites == level) for level in np.unique(sites)]

    def inverse_apply(values: Vector, ratio: float) -> Vector:
        result = values.copy()
        for idx in groups:
            weight = ratio / (1 + len(idx) * ratio)
            result[idx] -= weight * values[idx].sum(axis=0)
        return result

    def profile(ratio: float) -> tuple[float, Vector, float]:
        wx = inverse_apply(x, ratio)
        wy = inverse_apply(y, ratio)
        beta = np.linalg.solve(x.T @ wx, x.T @ wy)
        res = y - x @ beta
        variance = float(res @ inverse_apply(res, ratio) / len(y))
        variance = max(variance, np.finfo(float).tiny)
        log_det = float(sum(np.log1p(ratio * len(idx)) for idx in groups))
        objective = len(y) * (np.log(variance) + 1 + np.log(2 * np.pi)) + log_det
        return float(objective), np.asarray(beta, dtype=np.float64), variance

    fitted = minimize_scalar(
        lambda v: profile(float(np.exp(v)))[0], bounds=(-15, 15), method="bounded"
    )
    ratio = float(np.exp(fitted.x)) if fitted.success else 0
    if not fitted.success:
        raise ValueError("Variance ratio optimisation failed")
    if profile(0)[0] <= profile(ratio)[0]:
        ratio = 0
    objective, beta, var = profile(ratio)
    residual = y - x @ beta
    intercepts = {
        int(sites[idx[0]]): float(ratio * residual[idx].sum() / (1 + ratio * len(idx)))
        for idx in groups
    }
    return SpanEstimate(
        SpanLaw(float(np.exp(beta[0])), float(-beta[1])),
        var,
        ratio * var,
        intercepts,
        -objective / 2,
    )


@dataclass(frozen=True)
class Cluster:
    name: str
    distance: float
    adapted: Scores
    pooled: Scores

    def __post_init__(self) -> None:
        if not 0 <= self.distance <= 1 or not np.array_equal(self.adapted.truth, self.pooled.truth):
            raise ValueError("Invalid matched protocol cluster")


def regime_slopes(clusters: Sequence[Cluster], internal: Scores) -> dict[str, Trend]:
    base = auroc(internal)
    distance = [cluster.distance for cluster in clusters]
    if len({c.name for c in clusters}) != len(clusters):
        raise ValueError("Duplicate protocol cluster")
    return {
        "adapted": trend(distance, [base - auroc(c.adapted) for c in clusters]),
        "pooled": trend(distance, [base - auroc(c.pooled) for c in clusters]),
    }


def error_taxonomy(
    truth: ArrayLike, probability: ArrayLike, reasons: Iterable[str | None], threshold: float = 0.2
) -> dict[str, int]:
    scores = Scores.pair(truth, probability)
    categories = tuple(reasons)
    if len(categories) != len(scores.p):
        raise ValueError("Adjudication must cover each reviewed course")
    errors = (scores.p >= threshold) != scores.truth
    counts: Counter[str] = Counter()
    for wrong, reason in zip(errors, categories):
        if wrong:
            if reason is None or not reason.strip():
                raise ValueError("Missing adjudication for a misclassified course")
            counts[reason] += 1
        elif reason is not None:
            raise ValueError("Failure class assigned to a correctly classified course")
    return dict(counts)
