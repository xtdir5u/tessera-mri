from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import BayesianRidge
from torch import Tensor, nn
from torch.nn import functional as F

from .persistence import set_seed


class Filling(StrEnum):
    MICE = "mice"
    FOREST = "missforest"
    GAIN = "gain"


@dataclass(frozen=True)
class Features:
    signal: NDArray[np.float64]
    description: NDArray[np.float64]
    owners: NDArray[np.int64]

    def __post_init__(self) -> None:
        if self.signal.ndim != 2 or self.description.ndim != 2 or self.owners.ndim != 1:
            raise ValueError("Expected feature, acquisition description and course axes")
        if not len(self.signal) or not len(self.signal) == len(self.description) == len(
            self.owners
        ):
            raise ValueError("Missing rows in feature panel")
        if not self.signal.shape[1] or not self.description.shape[1]:
            raise ValueError("Missing feature columns")
        if np.any(np.isinf(self.signal)) or not np.isfinite(self.description).all():
            raise ValueError("Only absent image features may be missing")
        if np.isnan(self.signal).all(axis=1).any():
            raise ValueError("A visit must contain at least one observed acquisition")

    def holdout(self, other: Features) -> None:
        if np.intersect1d(self.owners, other.owners).size:
            raise ValueError("Development and evaluation feature panels overlap")
        if (
            self.signal.shape[1] != other.signal.shape[1]
            or self.description.shape[1] != other.description.shape[1]
        ):
            raise ValueError("Development and evaluation feature dimensions differ")


@dataclass(frozen=True)
class FillOptions:
    sweeps: int = 5
    trees: int = 32
    minimum_leaf: int = 2
    gain_steps: int = 200
    gain_batch: int = 64
    gain_width: int = 64
    gain_rate: float = 0.001
    hint: float = 0.9
    reconstruction: float = 10

    def __post_init__(self) -> None:
        if (
            min(
                self.sweeps,
                self.trees,
                self.minimum_leaf,
                self.gain_steps,
                self.gain_batch,
                self.gain_width,
            )
            < 1
        ):
            raise ValueError("Imputation iteration, capacity and batch limits must be positive")
        if self.gain_rate <= 0 or not 0 < self.hint < 1 or self.reconstruction <= 0:
            raise ValueError("Invalid adversarial imputation hyperparameters")


@dataclass(frozen=True)
class Conditional:
    column: int
    centre: NDArray[np.float64]
    regressor: BayesianRidge | RandomForestRegressor

    def predict(
        self,
        matrix: NDArray[np.float64],
        covariates: NDArray[np.float64],
        sample: bool,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        design = np.concatenate([np.delete(matrix, self.column, axis=1), covariates], axis=1)
        design -= self.centre
        if sample and isinstance(self.regressor, BayesianRidge):
            mu, sigma = self.regressor.predict(design, return_std=True)
            return np.asarray(rng.normal(mu, np.maximum(sigma, 0)), dtype=float)
        return np.asarray(self.regressor.predict(design), dtype=float)


class Chain:
    def __init__(
        self,
        means: NDArray[np.float64],
        conditionals: Sequence[Conditional],
        sample: bool,
        seed: int,
    ) -> None:
        self.means = means
        self.conditionals = tuple(conditionals)
        self.sample = sample
        self.seed = seed

    @classmethod
    def fit(cls, data: Features, method: Filling, options: FillOptions, seed: int) -> Chain:
        if method == Filling.GAIN:
            raise ValueError("An adversarial imputer has no conditional regression chain")
        missing = np.isnan(data.signal)
        counts = (~missing).sum(axis=0)
        if min(counts) < 2:
            raise ValueError("Every feature needs at least two development measurements")
        means = np.nanmean(data.signal, axis=0)
        filled = np.where(missing, means, data.signal)
        ordering = np.argsort(missing.sum(axis=0), kind="stable")
        steps: list[Conditional] = []
        rng = np.random.default_rng(seed)
        sample = method == Filling.MICE
        for _ in range(options.sweeps):
            for raw_column in ordering:
                column = int(raw_column)
                target = filled[:, column]
                observed = ~missing[:, column]
                cov = np.column_stack([np.delete(filled, column, axis=1), data.description])
                regressor: BayesianRidge | RandomForestRegressor
                if sample:
                    regressor = BayesianRidge()
                else:
                    regressor = RandomForestRegressor(
                        n_estimators=options.trees,
                        min_samples_leaf=options.minimum_leaf,
                        n_jobs=1,
                        random_state=int(rng.integers(2**31 - 1)),
                    )
                centre = cov[observed].mean(axis=0)
                regressor.fit(cov[observed] - centre, target[observed])
                stage = Conditional(column, centre, regressor)
                steps.append(stage)
                if not observed.all():
                    target[~observed] = stage.predict(
                        filled[~observed], data.description[~observed], sample, rng
                    )
        return cls(means, steps, sample, seed)

    def transform(self, panel: Features, draw: int = 0) -> NDArray[np.float64]:
        missing = np.isnan(panel.signal)
        filled = np.where(missing, self.means, panel.signal)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, draw]))
        for conditional in self.conditionals:
            select = missing[:, conditional.column]
            if select.any():
                filled[select, conditional.column] = conditional.predict(
                    filled[select], panel.description[select], self.sample, rng
                )
        return filled


class Generator(nn.Module):
    def __init__(self, variables: int, descriptions: int, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(2 * variables + descriptions, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, variables),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor, mask: Tensor, protocol: Tensor) -> Tensor:
        generated: Tensor = self.layers(torch.cat([x, mask, protocol], dim=1))
        return generated


class AdversarialFill:
    def __init__(
        self,
        generator: Generator,
        minimum: NDArray[np.float64],
        scale: NDArray[np.float64],
        centre: NDArray[np.float64],
        deviation: NDArray[np.float64],
        seed: int,
    ) -> None:
        self.generator = generator
        self.minimum = minimum
        self.scale = scale
        self.centre = centre
        self.deviation = deviation
        self.seed = seed

    def tensors(self, panel: Features) -> tuple[Tensor, Tensor, Tensor]:
        signal = (panel.signal - self.minimum) / self.scale
        x = torch.tensor(np.nan_to_num(signal), dtype=torch.float32)
        mask = torch.tensor(np.isfinite(panel.signal), dtype=torch.float32)
        cov = torch.tensor((panel.description - self.centre) / self.deviation, dtype=torch.float32)
        return x, mask, cov

    @classmethod
    def fit(cls, panel: Features, options: FillOptions, seed: int) -> AdversarialFill:
        if np.isnan(panel.signal).all(axis=0).any():
            raise ValueError("All-missing development feature cannot be trained")
        minimum = np.nanmin(panel.signal, axis=0)
        width = np.nanmax(panel.signal, axis=0) - minimum
        width[width == 0] = 1
        mean = panel.description.mean(axis=0)
        std = panel.description.std(axis=0)
        std[std == 0] = 1
        d, m = panel.signal.shape[1], panel.description.shape[1]
        set_seed(seed)
        generator = Generator(d, m, options.gain_width)
        model = cls(generator, minimum, width, mean, std, seed)
        critic = nn.Sequential(
            nn.Linear(2 * d + m, options.gain_width), nn.ReLU(), nn.Linear(options.gain_width, d)
        )
        opt_g = torch.optim.Adam(generator.parameters(), lr=options.gain_rate)
        opt_d = torch.optim.Adam(critic.parameters(), lr=options.gain_rate)
        raw, valid, descriptions = model.tensors(panel)
        for _ in range(options.gain_steps):
            index = torch.randint(len(raw), (min(options.gain_batch, len(raw)),))
            x, mask, cov = raw[index], valid[index], descriptions[index]
            mask = mask * (torch.rand_like(mask) >= 0.1)
            observed = mask * x + (1 - mask) * torch.rand_like(x) * 0.01
            reveal = (torch.rand_like(x) < options.hint).float()
            hints = reveal * mask + (1 - reveal) * 0.5
            imputed = generator(observed, mask, cov)
            completed = mask * x + (1 - mask) * imputed
            features = torch.cat([completed.detach(), hints, cov], dim=1)
            opt_d.zero_grad(set_to_none=True)
            critic_loss = F.binary_cross_entropy_with_logits(critic(features), mask)
            torch.autograd.backward(critic_loss)
            opt_d.step()
            critic.requires_grad_(False)
            logits = critic(torch.cat([completed, hints, cov], dim=1))
            adversarial = ((1 - mask) * F.softplus(-logits)).sum() / (1 - mask).sum().clamp_min(1)
            reconstruction = (mask * (imputed - x).square()).sum() / mask.sum().clamp_min(1)
            opt_g.zero_grad(set_to_none=True)
            (adversarial + options.reconstruction * reconstruction).backward()
            opt_g.step()
            critic.requires_grad_(True)
        generator.eval()
        return model

    def transform(self, panel: Features, draw: int = 0) -> NDArray[np.float64]:
        x, mask, cov = self.tensors(panel)
        rng = torch.Generator().manual_seed(self.seed + draw)
        noise = torch.rand(x.shape, generator=rng) * 0.01
        with torch.no_grad():
            generated = self.generator(mask * x + (1 - mask) * noise, mask, cov).numpy()
        values = generated * self.scale + self.minimum
        return np.where(np.isfinite(panel.signal), panel.signal, values)
