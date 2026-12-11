from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, distributed, nn
from torch.distributed.nn.functional import all_reduce
from torch.nn import functional as F

from .batches import Packed
from .dynamics import Outputs


@dataclass(frozen=True)
class Weights:
    size: float = 1
    calibration: float = 1
    huber_delta_mm: float = 1
    bins: int = 10


@dataclass(frozen=True)
class Terms:
    response: Tensor
    size: Tensor
    calibration: Tensor
    total: Tensor


def soft_reliability(probability: Tensor, response: Tensor, bins: int) -> Tensor:
    centres = (torch.arange(bins, device=probability.device) + 0.5) / bins
    distance = (probability[:, None] - centres[None, :]) * bins
    membership = torch.softmax(-0.5 * distance.square(), dim=1)
    mass = membership.sum(dim=0)
    signed = ((probability - response)[:, None] * membership).sum(dim=0)
    if distributed.is_initialized() and distributed.get_world_size() > 1:
        reduce_bins: Callable[[Tensor], Tensor] = all_reduce
        totals = reduce_bins(torch.stack([mass, signed]))
        mass, signed = totals.unbind()
    return (signed.square() / mass.clamp_min(torch.finfo(mass.dtype).eps)).sum() / mass.sum()


class ResponseLoss(nn.Module):
    def __init__(self, weights: Weights) -> None:
        super().__init__()
        self.weights = weights
        if (
            weights.bins < 2
            or weights.size <= 0
            or weights.calibration < 0
            or weights.huber_delta_mm <= 0
        ):
            raise ValueError("Invalid objective parameters")

    def forward(self, out: Outputs, batch: Packed) -> Terms:
        if not torch.isfinite(batch.size).all():
            raise ValueError("Joint training requires observed pathology diameters")
        binary = F.binary_cross_entropy_with_logits(out.logits.float(), batch.response)
        size = F.huber_loss(out.residual.float(), batch.size, delta=self.weights.huber_delta_mm)
        calibration = soft_reliability(
            torch.sigmoid(out.logits.float()), batch.response, self.weights.bins
        )
        total = binary + self.weights.size * size + self.weights.calibration * calibration
        return Terms(binary, size, calibration, total)
