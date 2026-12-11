from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .reliability import Labels, Scores, Vector, auroc, binary_labels, finite_vector


@dataclass(frozen=True)
class Interval:
    observed: float
    lower: float
    upper: float
    replicates: int


def percentile_interval(observed: float, draws: ArrayLike, confidence: float = 0.95) -> Interval:
    estimates = finite_vector(draws, "resampled statistics")
    if not 0 < confidence < 1 or len(estimates) < 2:
        raise ValueError("Invalid confidence level or number of draws")
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(estimates, [tail, 1 - tail])
    return Interval(float(observed), float(lo), float(hi), len(estimates))


def stratified_draws(truth: ArrayLike, seed: int, replicates: int) -> Iterator[Labels]:
    y = binary_labels(truth)
    positive, negative = np.flatnonzero(y), np.flatnonzero(1 - y)
    if min(len(positive), len(negative)) == 0 or replicates < 2:
        raise ValueError("Two classes and repeated sampling are required")
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        yield np.concatenate(
            [rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
        )


def bootstrap_auc(scores: Scores, seed: int, replicates: int = 2000) -> Interval:
    samples = [
        auroc(scores.subset(idx)) for idx in stratified_draws(scores.truth, seed, replicates)
    ]
    return percentile_interval(auroc(scores), samples)


def bootstrap_pairs(
    truth: ArrayLike,
    estimate: ArrayLike,
    statistic: Callable[[Vector, Vector], float],
    seed: int,
    replicates: int,
) -> Interval:
    y = finite_vector(truth, "reference values")
    p = finite_vector(estimate, "estimated values")
    if y.shape != p.shape:
        raise ValueError("Measurements must be paired")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        idx = rng.integers(0, len(y), len(y))
        values.append(statistic(y[idx], p[idx]))
    return percentile_interval(statistic(y, p), values)


@dataclass(frozen=True)
class SizeAgreement:
    n: int
    mae: float
    bias: float
    lower_limit: float
    upper_limit: float
    within_5_mm: float


def size_agreement(reference: ArrayLike, estimated: ArrayLike) -> SizeAgreement:
    y, p = finite_vector(reference, "surgical sizes"), finite_vector(estimated, "imaging sizes")
    if len(y) < 2 or y.shape != p.shape or min(y.min(), p.min()) < 0:
        raise ValueError("Size agreement needs at least two nonnegative paired measurements")
    residual = p - y
    bias = float(residual.mean())
    width = 1.96 * float(residual.std(ddof=1))
    return SizeAgreement(
        len(y),
        float(np.abs(residual).mean()),
        bias,
        bias - width,
        bias + width,
        float((np.abs(residual) <= 5).mean()),
    )


class Category(IntEnum):
    COMPLETE = 0
    NEAR_COMPLETE = 1
    PARTIAL = 2
    NO_RESPONSE = 3


def categories(pcr: ArrayLike, residual: ArrayLike, baseline: ArrayLike) -> Labels:
    complete = binary_labels(pcr)
    size = finite_vector(residual, "residual diameters")
    base = finite_vector(baseline, "baseline diameters")
    if size.shape != base.shape or len(complete) != len(base) or size.min() < 0 or base.min() <= 0:
        raise ValueError("Invalid measurements for response category")
    return np.select(
        [complete.astype(bool), size >= base, size <= 10],
        [Category.COMPLETE, Category.NO_RESPONSE, Category.NEAR_COMPLETE],
        default=Category.PARTIAL,
    ).astype(np.int64)


def contingency(reference: ArrayLike, estimates: ArrayLike, classes: int) -> NDArray[np.int64]:
    a = finite_vector(reference, "reference categories")
    b = finite_vector(estimates, "estimated categories")
    if a.shape != b.shape or classes < 2:
        raise ValueError("Incompatible category vectors")
    for vector in (a, b):
        if not ((vector == np.floor(vector)) & (vector >= 0) & (vector < classes)).all():
            raise ValueError("Invalid category index")
    return np.bincount(a.astype(int) * classes + b.astype(int), minlength=classes**2).reshape(
        classes, classes
    )


def cohen_kappa(reference: ArrayLike, estimates: ArrayLike, classes: int = 4) -> float | None:
    counts = contingency(reference, estimates, classes)
    mass = counts / counts.sum()
    observed = float(mass.trace())
    expected = float(mass.sum(axis=0) @ mass.sum(axis=1))
    if expected >= 1:
        return None
    return (observed - expected) / (1 - expected)


def fleiss_kappa(ratings: ArrayLike, classes: int = 4) -> float | None:
    matrix = np.asarray(ratings)
    if matrix.ndim != 2 or len(matrix) == 0 or matrix.shape[1] < 2:
        raise ValueError("Expected a case-by-reader panel")
    if not np.isin(matrix, np.arange(classes)).all():
        raise ValueError("Unexpected panel category")
    counts = np.stack([np.bincount(row.astype(int), minlength=classes) for row in matrix])
    readers = matrix.shape[1]
    observed = float(((counts * (counts - 1)).sum(axis=1) / (readers * (readers - 1))).mean())
    expected = float(((counts.sum(axis=0) / matrix.size) ** 2).sum())
    return (observed - expected) / (1 - expected) if expected < 1 else None
