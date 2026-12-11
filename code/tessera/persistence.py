from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from .parameters import Experiment


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@contextmanager
def atomic_destination(target: Path) -> Iterator[Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix="." + target.name + ".")
    os.close(handle)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, values: object) -> None:
    with atomic_destination(path) as tmp:
        tmp.write_text(
            json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )


def signature(experiment: Experiment, split_digest: str, fold: int, replicas: int) -> str:
    record = {
        "configuration": asdict(experiment),
        "partition": split_digest,
        "fold": fold,
        "replicas": replicas,
    }
    content = json.dumps(record, sort_keys=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(content).hexdigest()


def random_state() -> dict[str, Any]:
    engine, array, position, cached, value = np.random.get_state(legacy=True)
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": [
            engine,
            torch.tensor(np.asarray(array, dtype=np.int64)),
            position,
            cached,
            value,
        ],
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random(record: Mapping[str, Any]) -> None:
    torch.set_rng_state(record["torch"].cpu())
    random.setstate(record["python"])
    engine, array, position, cached, value = record["numpy"]
    np.random.set_state((engine, array.cpu().numpy().astype(np.uint32), position, cached, value))
    if record["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in record["cuda"]])


def save_epoch(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    epoch: int,
    seed: int,
    identity: str,
    rank_states: list[dict[str, Any]],
) -> None:
    record = {
        "format": 1,
        "next_epoch": epoch,
        "seed": seed,
        "signature": identity,
        "random": rank_states,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    with atomic_destination(path) as target:
        torch.save(record, target)


def load_epoch(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    identity: str,
    rank: int,
) -> int:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("format") != 1 or record.get("signature") != identity:
        raise ValueError("Weights belong to a different fold, cohort or experiment")
    model.load_state_dict(record["model"], strict=True)
    optimizer.load_state_dict(record["optimizer"])
    scheduler.load_state_dict(record["scheduler"])
    restore_random(record["random"][rank])
    return int(record["next_epoch"])
