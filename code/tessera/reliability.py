from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm, rankdata

Vector = NDArray[np.float64]
Labels = NDArray[np.int64]


def finite_vector(values: ArrayLike, name: str) -> Vector:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError(f"Expected a nonempty finite vector of {name}")
    return vector


def binary_labels(values: ArrayLike) -> Labels:
    vector = finite_vector(values, "outcomes")
    if not np.isin(vector, [0, 1]).all():
        raise ValueError("Outcome values must be binary")
    return vector.astype(np.int64)


@dataclass(frozen=True)
class Scores:
    truth: Labels
    p: Vector

    @classmethod
    def pair(cls, truth: ArrayLike, probability: ArrayLike) -> Scores:
        y = binary_labels(truth)
        p = finite_vector(probability, "probabilities")
        if p.shape != y.shape or np.any((p < 0) | (p > 1)):
            raise ValueError("One probability in the unit interval is required per outcome")
        return cls(y, p)

    def subset(self, indices: NDArray[np.int64] | NDArray[np.bool_]) -> Scores:
        return Scores(self.truth[indices], self.p[indices])

    def classes(self) -> tuple[Vector, Vector]:
        positive, negative = self.p[self.truth == 1], self.p[self.truth == 0]
        if not len(positive) or not len(negative):
            raise ValueError("Both surgical outcome classes are required")
        return positive, negative


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    def rates(self) -> dict[str, float | None]:
        pairs = {
            "sensitivity": (self.tp, self.tp + self.fn),
            "specificity": (self.tn, self.tn + self.fp),
            "ppv": (self.tp, self.tp + self.fp),
            "npv": (self.tn, self.tn + self.fn),
            "accuracy": (self.tp + self.tn, self.total),
        }
        return {name: a / b if b else None for name, (a, b) in pairs.items()}


def confusion(truth: ArrayLike, positive: ArrayLike) -> Confusion:
    y, calls = binary_labels(truth), binary_labels(positive)
    if y.shape != calls.shape:
        raise ValueError("Calls and outcomes must be aligned")
    tn, fp, fn, tp = np.bincount(2 * y + calls, minlength=4)
    return Confusion(int(tp), int(fp), int(tn), int(fn))


def auroc(scores: Scores) -> float:
    positive, negative = scores.classes()
    m, n = len(positive), len(negative)
    ranks = rankdata(scores.p, method="average")
    return float((ranks[scores.truth == 1].sum() - m * (m + 1) / 2) / (m * n))


def precision_recall(scores: Scores) -> tuple[Vector, Vector]:
    scores.classes()
    order = np.argsort(-scores.p, kind="stable")
    truth = scores.truth[order]
    boundaries = np.r_[np.flatnonzero(np.diff(scores.p[order])), len(order) - 1]
    positives = np.cumsum(truth)[boundaries]
    precision = positives / (boundaries + 1)
    recall = positives / truth.sum()
    return np.r_[1.0, precision], np.r_[0.0, recall]


def auprc(scores: Scores) -> float:
    precision, recall = precision_recall(scores)
    return float(np.dot(np.diff(recall), precision[1:]))


def brier(scores: Scores) -> float:
    return float(np.mean((scores.truth - scores.p) ** 2))


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_probability: float | None
    observed_rate: float | None


def reliability_bins(scores: Scores, bins: int) -> tuple[ReliabilityBin, ...]:
    if bins < 2:
        raise ValueError("Calibration needs at least two bins")
    groups = np.minimum(np.floor(scores.p * bins).astype(int), bins - 1)
    result = []
    for i in range(bins):
        mask = groups == i
        n = int(mask.sum())
        result.append(
            ReliabilityBin(
                i / bins,
                (i + 1) / bins,
                n,
                float(scores.p[mask].mean()) if n else None,
                float(scores.truth[mask].mean()) if n else None,
            )
        )
    return tuple(result)


def calibration_error(scores: Scores, bins: int = 10) -> float:
    total = 0.0
    for cell in reliability_bins(scores, bins):
        if cell.mean_probability is not None and cell.observed_rate is not None:
            total += cell.count * abs(cell.mean_probability - cell.observed_rate)
    return total / len(scores.p)


@dataclass(frozen=True)
class LogisticFit:
    coefficients: Vector
    covariance: Vector
    iterations: int


def logistic_fit(design: ArrayLike, truth: ArrayLike) -> LogisticFit:
    y = binary_labels(truth)
    x = np.asarray(design, dtype=float)
    if x.ndim != 2 or len(x) != len(y) or len(np.unique(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid logistic design matrix or outcomes")
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Logistic design is rank deficient")

    def objective(beta: Vector) -> tuple[float, Vector]:
        z = x @ beta
        loss = float(np.sum(np.logaddexp(0, z) - y * z))
        return loss, np.asarray(x.T @ (expit(z) - y), dtype=float)

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-7})
    if not fit.success and np.max(np.abs(fit.jac)) > 1e-5:
        raise ValueError("Logistic fit did not converge")
    beta = np.asarray(fit.x, dtype=float)
    p = expit(x @ beta)
    weights = p * (1 - p)
    fisher = (x.T * weights) @ x
    if np.linalg.eigvalsh(fisher).min() < 1e-7 or ((p >= 0.5) == y).all():
        raise ValueError("Logistic parameters are unidentified under separation")
    return LogisticFit(beta, np.asarray(np.linalg.inv(fisher)), int(fit.nit))


def calibration_line(scores: Scores) -> tuple[float, float]:
    z = logit(np.clip(scores.p, 1e-7, 1 - 1e-7))
    design = np.column_stack([np.ones(len(z)), z])
    result = logistic_fit(design, scores.truth)
    return float(result.coefficients[0]), float(result.coefficients[1])


@dataclass(frozen=True)
class Decision:
    threshold: float
    model: float
    all: float
    none: float


def net_benefit(scores: Scores, thresholds: Sequence[float]) -> tuple[Decision, ...]:
    rows = []
    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ValueError("Decision thresholds must lie inside the unit interval")
        table = confusion(scores.truth, scores.p >= threshold)
        odds = threshold / (1 - threshold)
        prevalence = float(scores.truth.mean())
        model = (table.tp - table.fp * odds) / table.total
        rows.append(Decision(threshold, model, prevalence - (1 - prevalence) * odds, 0.0))
    return tuple(rows)


@dataclass(frozen=True)
class Difference:
    delta: float
    standard_error: float
    lower: float
    upper: float
    p_value: float


def placements(scores: Scores) -> tuple[Vector, Vector]:
    positive, negative = scores.classes()
    p, n = np.sort(positive), np.sort(negative)
    win = (np.searchsorted(n, positive, "left") + np.searchsorted(n, positive, "right")) / (
        2 * len(n)
    )
    lose = (np.searchsorted(p, negative, "left") + np.searchsorted(p, negative, "right")) / (
        2 * len(p)
    )
    return win.astype(float), (1 - lose).astype(float)


def delong(first: Scores, second: Scores) -> Difference:
    if not np.array_equal(first.truth, second.truth):
        raise ValueError("Paired curves need the same ordered courses")
    a, b = placements(first)
    c, d = placements(second)
    if min(len(a), len(b)) < 2:
        raise ValueError("DeLong variance needs two observations in each class")
    var = np.var(a - c, ddof=1) / len(a) + np.var(b - d, ddof=1) / len(b)
    delta, se = float((a - c).mean()), float(np.sqrt(var))
    z = float(norm.ppf(0.975))
    pvalue = float(2 * norm.sf(abs(delta) / se)) if se else float(delta == 0)
    return Difference(delta, se, delta - z * se, delta + z * se, pvalue)
