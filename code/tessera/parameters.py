from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from .archive import Match
from .batches import LoadOptions
from .comparators import Family
from .dynamics import Architecture, Removal
from .objective import Weights
from .records import integer, object_fields, real


@dataclass(frozen=True)
class Schedule:
    epochs: int
    batch: int
    lr: float
    decay: float
    seed: int
    folds: int
    holdout: float
    precision: str
    workers: int


@dataclass(frozen=True)
class Experiment:
    model: Architecture
    data: LoadOptions
    objective: Weights
    schedule: Schedule
    family: Family = Family.SELECTIVE


def settings(path: Path, overrides: Sequence[str] = ()) -> Experiment:
    raw = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides)))
    root = object_fields(
        OmegaConf.to_container(raw, resolve=True),
        {"model", "data", "objective", "schedule"},
        {"family"},
    )
    m = object_fields(
        root["model"],
        {
            "widths",
            "embedding",
            "state",
            "descriptor",
            "rank",
            "vendors",
            "chunk",
            "days_per_month",
            "removal",
        },
    )
    d = object_fields(
        root["data"],
        {
            "edge",
            "stride",
            "bandwidth_mm",
            "context_size",
            "match",
            "intensity",
            "deformation_mm",
            "correlation_mm",
        },
    )
    loss = object_fields(root["objective"], {"size", "calibration", "huber_delta_mm", "bins"})
    s = object_fields(
        root["schedule"],
        {
            "epochs",
            "batch",
            "lr",
            "decay",
            "seed",
            "folds",
            "holdout",
            "precision",
            "workers",
        },
    )
    widths = m["widths"]
    if not isinstance(widths, list) or len(widths) != 3:
        raise ValueError("The residual cube encoder requires three stage widths")
    a, b, c = [integer(i, "width", 2) for i in widths]
    model = Architecture(
        (a, b, c),
        integer(m["embedding"], "embedding", 2),
        integer(m["state"], "state", 2),
        integer(m["descriptor"], "descriptor", 2),
        integer(m["rank"], "rank", 1),
        integer(m["vendors"], "vendors", 1),
        integer(m["chunk"], "chunk", 1),
        real(m["days_per_month"], "days_per_month"),
        Removal(str(m["removal"])),
    )
    data = LoadOptions(
        integer(d["edge"], "edge", 8),
        integer(d["stride"], "stride", 1),
        real(d["bandwidth_mm"], "bandwidth_mm"),
        integer(d["context_size"], "context_size"),
        Match(str(d["match"])),
        real(d["intensity"], "intensity", 0),
        real(d["deformation_mm"], "deformation_mm", 0),
        real(d["correlation_mm"], "correlation_mm"),
    )
    objective = Weights(
        real(loss["size"], "size"),
        real(loss["calibration"], "calibration", 0),
        real(loss["huber_delta_mm"], "huber_delta_mm"),
        integer(loss["bins"], "bins", 2),
    )
    schedule = Schedule(
        integer(s["epochs"], "epochs", 1),
        integer(s["batch"], "batch", 1),
        real(s["lr"], "lr"),
        real(s["decay"], "decay", 0),
        integer(s["seed"], "seed"),
        integer(s["folds"], "folds", 2),
        real(s["holdout"], "holdout"),
        str(s["precision"]),
        integer(s["workers"], "workers"),
    )
    if (
        min(
            model.days_per_month,
            data.bandwidth_mm,
            data.correlation_mm,
            objective.size,
            objective.huber_delta_mm,
            schedule.lr,
        )
        <= 0
    ):
        raise ValueError("Scale, rate and bandwidth parameters must be positive")
    if data.stride > data.edge or not 0 < schedule.holdout < 1:
        raise ValueError("Invalid cube stride or split fraction")
    if schedule.precision not in ("float32", "bfloat16"):
        raise ValueError("Precision must be float32 or bfloat16")
    family = Family(str(root.get("family", "selective")))
    if family != Family.SELECTIVE and model.removal != Removal.NONE:
        raise ValueError("Selective-scan removals require the selective architecture")
    return Experiment(model, data, objective, schedule, family)
