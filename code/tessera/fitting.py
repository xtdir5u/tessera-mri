from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as distributed
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .archive import Archive
from .batches import Courses, Packed, Sample, pack_courses
from .comparators import Family, build_network
from .folds import Design, Fold
from .objective import ResponseLoss
from .parameters import Experiment
from .persistence import load_epoch, random_state, save_epoch, set_seed, signature
from .records import Course, select_courses

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Workers:
    device: torch.device
    rank: int
    replicas: int

    def gather_random(self) -> list[dict[str, Any]]:
        own = random_state()
        if self.replicas == 1:
            return [own]
        states: list[dict[str, Any]] = [{} for _ in range(self.replicas)]
        distributed.all_gather_object(states, own)
        return states


@contextmanager
def worker_group(accelerator: str) -> Iterator[Workers]:
    replicas = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(accelerator)
    if device.type == "cuda":
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    if replicas == 1:
        yield Workers(device, 0, 1)
        return
    distributed.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        yield Workers(device, distributed.get_rank(), replicas)
    finally:
        distributed.destroy_process_group()


@dataclass(frozen=True)
class EpochResult:
    samples: int
    steps: int
    mean_total: float
    mean_binary: float
    mean_size: float
    mean_calibration: float


def update_epoch(
    model: nn.Module,
    batches: Iterator[Packed],
    objective: ResponseLoss,
    optimizer: AdamW,
    workers: Workers,
    precision: str,
) -> EpochResult:
    model.train()
    sums = torch.zeros(5, device=workers.device, dtype=torch.float64)
    steps = 0
    for batch in batches:
        moved = batch.to(workers.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            workers.device.type, dtype=torch.bfloat16, enabled=precision == "bfloat16"
        ):
            out = model(moved)
            terms = objective(out, moved)
        if not bool(torch.isfinite(terms.total)):
            raise FloatingPointError("Nonfinite composite loss")
        terms.total.backward()
        if not all(
            bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
        ):
            raise FloatingPointError("Nonfinite parameter gradient")
        optimizer.step()
        n = len(batch.keys)
        sums[0] += n
        sums[1:] += n * torch.stack(
            [v.detach() for v in (terms.total, terms.response, terms.size, terms.calibration)]
        )
        steps += 1
    if steps == 0:
        raise ValueError("Training partition produced no batches")
    if workers.replicas > 1:
        distributed.all_reduce(sums)
    totals = (sums[1:] / sums[0]).tolist()
    return EpochResult(int(sums[0].item()), steps, *totals)


def train_fold(
    courses: Sequence[Course],
    design: Design,
    fold: Fold,
    config: Experiment,
    directory: Path,
    workers: Workers,
    resume: bool,
) -> list[EpochResult]:
    schedule = config.schedule
    if schedule.batch % workers.replicas:
        raise ValueError("The global batch size must be divisible by the worker count")
    seed = schedule.seed + fold.number
    set_seed(seed)
    model = build_network(config.model, config.family).to(workers.device)
    wrapped: nn.Module = model
    if workers.replicas > 1:
        ids = [workers.device.index] if workers.device.type == "cuda" else None
        wrapped = DistributedDataParallel(model, device_ids=ids, find_unused_parameters=True)
    optimizer = AdamW(model.parameters(), lr=schedule.lr, weight_decay=schedule.decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=schedule.epochs)
    objective = ResponseLoss(config.objective)
    fit = select_courses(courses, fold.fit)
    if config.family == Family.COMPLETE:
        fit = tuple(c for c in fit if all(v.pattern == 7 for v in c.visits))
        if not fit:
            raise ValueError("No fully observed courses in training fold")
    data = Courses(fit, Archive.from_courses(fit, seed), config.data, True, seed)
    sampler: DistributedSampler[Sample] = DistributedSampler(
        data, num_replicas=workers.replicas, rank=workers.rank, shuffle=True, seed=seed
    )
    loader = DataLoader(
        data,
        batch_size=schedule.batch // workers.replicas,
        sampler=sampler,
        collate_fn=pack_courses,
        num_workers=schedule.workers,
    )
    target = directory / f"member-{fold.number}.pt"
    identity = signature(config, design.digest, fold.number, workers.replicas)
    start = 0
    if target.exists():
        if not resume:
            raise FileExistsError(
                "A fold state already exists; choose resume or a new output directory"
            )
        start = load_epoch(target, model, optimizer, scheduler, identity, workers.rank)
    history = []
    for epoch in range(start, schedule.epochs):
        data.epoch = epoch
        sampler.set_epoch(epoch)
        result = update_epoch(
            wrapped, iter(loader), objective, optimizer, workers, schedule.precision
        )
        scheduler.step()
        states = workers.gather_random()
        if workers.rank == 0:
            save_epoch(target, model, optimizer, scheduler, epoch + 1, seed, identity, states)
            logger.info(
                "Fold %d epoch %d mean loss %.6f",
                fold.number,
                epoch + 1,
                result.mean_total,
            )
        if workers.replicas > 1:
            distributed.barrier()
        history.append(result)
    return history
