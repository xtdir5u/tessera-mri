from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .cohort_identity import split_fingerprint
from .records import Course


@dataclass(frozen=True)
class Fold:
    number: int
    fit: tuple[int, ...]
    validate: tuple[int, ...]


@dataclass(frozen=True)
class Design:
    development: tuple[int, ...]
    holdout: tuple[int, ...]
    folds: tuple[Fold, ...]
    digest: str

    def verify(self, courses: Sequence[Course]) -> None:
        all_keys = {course.key for course in courses}
        dev, held = set(self.development), set(self.holdout)
        if dev & held or dev | held != all_keys or not held:
            raise ValueError("Holdout and development sets must partition the cohort")
        validations: Counter[int] = Counter()
        for fold in self.folds:
            fit, valid = set(fold.fit), set(fold.validate)
            if fit & valid or fit | valid != dev or not valid:
                raise ValueError("Fold overlaps or omits development courses")
            validations.update(valid)
        if set(validations) != dev or set(validations.values()) != {1}:
            raise ValueError("A development course must be validated exactly once")


def split_by_course(
    courses: Sequence[Course], seed: int, n_folds: int = 5, held_fraction: float = 0.2
) -> Design:
    if not 0 < held_fraction < 1 or n_folds < 2:
        raise ValueError("Invalid fold design")
    ordered = sorted(courses, key=lambda course: course.key)
    if len({item.key for item in ordered}) != len(ordered):
        raise ValueError("Repeated courses in split input")
    strata = np.asarray([f"{item.site}/{int(item.endpoints.pcr)}" for item in ordered])
    positions = np.arange(len(ordered))
    split = StratifiedShuffleSplit(n_splits=1, test_size=held_fraction, random_state=seed)
    dev, test = next(split.split(positions, strata))
    if min(Counter(strata[dev]).values()) < n_folds or set(strata[dev]) != set(strata):
        raise ValueError("Insufficient courses per site and response stratum for cross-validation")

    def keys(indices: np.ndarray) -> tuple[int, ...]:
        return tuple(ordered[int(i)].key for i in indices)

    folds = []
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for number, (fit, valid) in enumerate(splitter.split(dev, strata[dev])):
        folds.append(Fold(number, keys(dev[fit]), keys(dev[valid])))
    partitions = [keys(test), *(f.validate for f in folds)]
    result = Design(keys(dev), keys(test), tuple(folds), split_fingerprint(ordered, partitions))
    result.verify(ordered)
    return result
