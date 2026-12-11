from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm, spearmanr

from .reliability import (
    Scores,
    Vector,
    auroc,
    binary_labels,
    finite_vector,
    logistic_fit,
)


class Convention(StrEnum):
    METHODS = "methods"
    TABLE_FOUR = "table_four"


class Band(StrEnum):
    SUSTAINED = "sustained"
    SLOWING = "slowing"
    ARRESTED = "arrested"


@dataclass(frozen=True)
class Trajectory:
    early: float
    late: float
    index: float
    span_months: float

    def band(self, convention: Convention) -> Band:
        below, above = (
            (Band.ARRESTED, Band.SUSTAINED)
            if convention == Convention.METHODS
            else (Band.SUSTAINED, Band.ARRESTED)
        )
        if self.index < 0.4:
            return below
        if self.index >= 0.65:
            return above
        return Band.SLOWING


def shrinkage(
    days: ArrayLike,
    millimetres: ArrayLike,
    observed: ArrayLike,
    days_per_month: float = 30.4375,
) -> Trajectory | None:
    t = np.asarray(days, dtype=float)
    size = np.asarray(millimetres, dtype=float)
    mask = np.asarray(observed)
    if (
        t.shape != (3,)
        or size.shape != t.shape
        or mask.shape != t.shape
        or not np.isin(mask, [0, 1]).all()
    ):
        raise ValueError("Expected three scheduled positions and observation indicators")
    if not mask.all():
        return None
    if (
        not np.isfinite(t).all()
        or not np.isfinite(size).all()
        or min(np.diff(t)) <= 0
        or days_per_month <= 0
    ):
        raise ValueError("Trajectory times and sizes must be finite and ordered")
    if min(size) < 0:
        raise ValueError("A size cannot be negative")
    span = float((t[-1] - t[0]) / days_per_month)
    if span < 3.1 or min(size) == 0:
        return None
    early, late = -np.diff(np.log(size)) / np.diff(t) * days_per_month
    index = float(np.clip(late / early, 0, 1)) if early > 0 else 1.0
    return Trajectory(float(early), float(late), index, span)


@dataclass(frozen=True)
class Rate:
    count: int
    events: int
    fraction: float | None


def band_rates(index: ArrayLike, truth: ArrayLike, convention: Convention) -> dict[str, Rate]:
    values = finite_vector(index, "trajectory indices")
    y = binary_labels(truth)
    if y.shape != values.shape or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid response index table")
    codes = np.asarray([Trajectory(0, 0, v, 0).band(convention).value for v in values])
    result = {}
    for band in Band:
        selected = y[codes == band.value]
        n = len(selected)
        result[band.value] = Rate(n, int(selected.sum()), float(selected.mean()) if n else None)
    return result


def size_matched(
    index: ArrayLike, truth: ArrayLike, size: ArrayLike, convention: Convention
) -> dict[str, Rate]:
    mm = finite_vector(size, "estimated diameters")
    idx = finite_vector(index, "index")
    y = binary_labels(truth)
    if not len(mm) == len(idx) == len(y):
        raise ValueError("Index, outcome and size must refer to the same courses")
    mask = (mm >= 8) & (mm <= 22)
    if not mask.any():
        return {band.value: Rate(0, 0, None) for band in Band}
    return band_rates(idx[mask], y[mask], convention)


def one_hot_covariate(values: ArrayLike) -> Vector:
    arr = np.asarray(values)
    if arr.ndim != 1 or not len(arr):
        raise ValueError("Expected one categorical value per course")
    levels = np.unique(arr)
    return np.asarray(arr[:, None] == levels[1:], dtype=np.float64)


@dataclass(frozen=True)
class Association:
    odds_per_quarter: float
    lower: float
    upper: float
    count: int


def adjusted_index(
    index: ArrayLike,
    truth: ArrayLike,
    subtype: ArrayLike,
    stage: ArrayLike,
    baseline: ArrayLike,
    age: ArrayLike,
) -> Association:
    x = finite_vector(index, "trajectory indices")
    continuous = []
    for v in (baseline, age):
        arr = finite_vector(v, "adjustment covariate")
        if arr.std() == 0:
            raise ValueError("Constant adjustment covariate")
        continuous.append((arr - arr.mean()) / arr.std())
    matrix = np.column_stack(
        [
            np.ones(len(x)),
            x / 0.25,
            one_hot_covariate(subtype),
            one_hot_covariate(stage),
            *continuous,
        ]
    )
    fit = logistic_fit(matrix, truth)
    beta = fit.coefficients[1]
    width = norm.ppf(0.975) * np.sqrt(fit.covariance[1, 1])
    return Association(
        float(np.exp(beta)),
        float(np.exp(beta - width)),
        float(np.exp(beta + width)),
        len(x),
    )


def burden_correlation(index: ArrayLike, burden: ArrayLike) -> float:
    x = finite_vector(index, "trajectory indices")
    burden_array = np.asarray(burden, dtype=float)
    if burden_array.shape != x.shape:
        raise ValueError("Burden classes do not align with trajectories")
    assigned = np.isfinite(burden_array)
    if not np.isin(burden_array[assigned], np.arange(4)).all():
        raise ValueError("Invalid residual cancer burden class")
    if min(len(np.unique(x[assigned])), len(np.unique(burden_array[assigned]))) < 2:
        raise ValueError("Correlation requires variation in both measurements")
    return float(spearmanr(x[assigned], burden_array[assigned]).statistic)


def added_discrimination(
    truth: ArrayLike, base_probability: ArrayLike, extended_probability: ArrayLike
) -> float:
    reduced = Scores.pair(truth, base_probability)
    extended = Scores.pair(truth, extended_probability)
    return auroc(extended) - auroc(reduced)
