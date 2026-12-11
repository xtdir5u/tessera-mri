from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import exp, sqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import linregress, wasserstein_distance

from .records import Course, VisitKind
from .reliability import Vector, finite_vector


@dataclass(frozen=True)
class PatternMix:
    counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.counts) != 7 or min(self.counts) < 0 or sum(self.counts) == 0:
            raise ValueError("A pattern law needs seven nonnegative counts and at least one visit")

    @classmethod
    def observe(cls, patterns: Iterable[int]) -> PatternMix:
        counts = [0] * 7
        for pattern in patterns:
            if not 1 <= pattern <= 7:
                raise ValueError("Only observed visits define the seven-set law")
            counts[pattern - 1] += 1
        return cls(tuple(counts))

    @property
    def probabilities(self) -> Vector:
        return np.asarray(self.counts, dtype=float) / sum(self.counts)

    def distance(self, other: PatternMix) -> float:
        return float(np.abs(self.probabilities - other.probabilities).sum() / 2)

    def absent(self, sequence: int) -> float:
        if sequence not in range(3):
            raise ValueError("Invalid breast MRI sequence")
        absent = [i for i in range(7) if not (i + 1) & (1 << sequence)]
        return float(self.probabilities[absent].sum())

    @property
    def incomplete(self) -> float:
        return 1 - float(self.probabilities[-1])


def distributions(
    courses: Sequence[Course],
) -> tuple[dict[int, PatternMix], dict[VisitKind, PatternMix]]:
    site: dict[int, list[int]] = {}
    visit: dict[VisitKind, list[int]] = {}
    for course in courses:
        for item in course.visits:
            site.setdefault(course.site, []).append(item.pattern)
            visit.setdefault(item.kind, []).append(item.pattern)
    return (
        {key: PatternMix.observe(value) for key, value in site.items()},
        {kind: PatternMix.observe(value) for kind, value in visit.items()},
    )


@dataclass(frozen=True)
class SpanLaw:
    scale: float
    decay_per_month: float

    def __post_init__(self) -> None:
        if (
            not np.isfinite([self.scale, self.decay_per_month]).all()
            or min(self.scale, self.decay_per_month) <= 0
        ):
            raise ValueError("Contraction scale and rate must be positive")

    def at(self, span_months: float) -> float:
        if span_months < 0 or not np.isfinite(span_months):
            raise ValueError("Invalid elapsed time")
        return self.scale * exp(-self.decay_per_month * span_months)

    def recall(self, before: float, after: float) -> float:
        if after <= before:
            raise ValueError("A recall must extend the observation span")
        return self.at(before) - self.at(after)


@dataclass(frozen=True)
class ErrorLaw:
    span: SpanLaw
    regime_scale: float
    context_scale: float

    def __post_init__(self) -> None:
        if (
            not np.isfinite([self.regime_scale, self.context_scale]).all()
            or self.regime_scale <= 0
            or self.context_scale < 0
        ):
            raise ValueError("Invalid regime or sampling coefficient")

    def context(self, size: int) -> float:
        if size < 1:
            raise ValueError("The context bound is undefined at zero context")
        return self.context_scale / sqrt(size)

    def bound(self, months: float, distance: float, size: int) -> float:
        if not 0 <= distance <= 1:
            raise ValueError("Total variation must lie in the unit interval")
        return self.span.at(months) + self.regime_scale * distance + self.context(size)

    def drift_budget(self, tolerated: float, months: float, size: int) -> float:
        if not np.isfinite(tolerated) or tolerated < 0:
            raise ValueError("Invalid tolerated loss")
        return (tolerated - self.span.at(months) - self.context(size)) / self.regime_scale


@dataclass(frozen=True)
class Trend:
    intercept: float
    slope: float
    r_squared: float
    maximum_residual: float


def trend(x: ArrayLike, y: ArrayLike) -> Trend:
    a, b = finite_vector(x, "axis values"), finite_vector(y, "estimates")
    if a.shape != b.shape or len(a) < 2 or a.std() == 0:
        raise ValueError("Trend requires matched observations along a varying axis")
    fit = linregress(a, b)
    return Trend(
        float(fit.intercept),
        float(fit.slope),
        float(fit.rvalue**2),
        float(np.abs(b - fit.intercept - fit.slope * a).max()),
    )


def context_exponent(sizes: ArrayLike, errors: ArrayLike) -> Trend:
    k = finite_vector(sizes, "context counts")
    error = finite_vector(errors, "excess errors")
    if min(k) <= 0 or min(error) <= 0 or np.any(k != np.floor(k)):
        raise ValueError("Log-log fit requires positive sample counts and errors")
    return trend(np.log(k), np.log(error))


def transport_bound(
    losses: ArrayLike, training_law: PatternMix, target_law: PatternMix
) -> tuple[float, float]:
    costs = finite_vector(losses, "pattern losses")
    if len(costs) != 7:
        raise ValueError("Expected a shared loss for each acquisition pattern")
    observed = abs(float((training_law.probabilities - target_law.probabilities) @ costs))
    upper = 2 * float(np.abs(costs).max()) * training_law.distance(target_law)
    return observed, upper


def imputation_transport(
    support: ArrayLike,
    p: ArrayLike,
    q: ArrayLike,
    response: ArrayLike,
    lipschitz: float,
) -> tuple[float, float, float]:
    x = finite_vector(support, "imputed support")
    f = finite_vector(response, "response on support")
    a, b = finite_vector(p, "reference masses"), finite_vector(q, "imputer masses")
    if not x.shape == f.shape == a.shape == b.shape or min(a.min(), b.min(), lipschitz) < 0:
        raise ValueError("Mismatched distributions or invalid Lipschitz constant")
    if not np.isclose(a.sum(), 1) or not np.isclose(b.sum(), 1):
        raise ValueError("Expected probability masses")
    order = np.argsort(x)
    if np.any(np.abs(np.diff(f[order])) > lipschitz * np.diff(x[order]) + 1e-10):
        raise ValueError("Response exceeds the supplied Lipschitz constant")
    shift = abs(float((a - b) @ f))
    w1 = float(wasserstein_distance(x, x, a, b))
    tv = float(np.abs(a - b).sum() / 2)
    return shift, lipschitz * w1, lipschitz * float(np.ptp(x)) * tv
