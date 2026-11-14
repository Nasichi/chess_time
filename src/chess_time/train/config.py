"""Training run configuration (YAML ↔ dataclasses)."""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    train_index: str = "data/index/train"
    val_index: str | None = "data/index/val"
    batch_size: int = 1024
    workers: int = 4


@dataclass
class ModelConfig:
    preset: str = "s5m"
    overrides: dict = field(default_factory=dict)


@dataclass
class OptimConfig:
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    warmup_steps: int = 2000
    total_steps: int = 130_000
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0


@dataclass
class LossConfig:
    policy_weight: float = 1.0  # human move (human source); 0 in the engine-only arm A3
    value_weight: float = 0.1  # game result on the WDL head (human source)
    rating_weight: bool = False  # weight samples linearly by the mover's rating
    engine_policy_weight: float = 1.0  # Stockfish move(s) (engine source), if labels.engine_policy
    engine_value_weight: float = 0.1  # Stockfish expected score (engine source), if labels.engine_value
    topk_temperature_cp: float = 50.0  # soft top-k target: softmax over centipawns / this


ENGINE_POLICIES = ("none", "best", "topk")


@dataclass
class LabelConfig:
    """Stockfish targets for the RQ1 arms (plan.md §8). dir=None is the human-only arm A0.

    Labelled positions get an extra forward pass with the `engine` source embedding, trained on
    Stockfish's move (A2, A3) and/or expected score (A1-A3). The budget is the first
    `max_positions` labels, which are a random subset of the index (nested across budgets).
    """

    dir: str | None = None
    max_positions: int | None = None  # required with dir: fixes the label set of a run
    engine_value: bool = True
    engine_policy: str = "none"  # none | best | topk
    val_dir: str | None = None  # labels of validation positions, for engine metrics

    def check(self) -> None:
        if self.engine_policy not in ENGINE_POLICIES:
            raise ValueError(f"labels.engine_policy must be one of {ENGINE_POLICIES}")
        if self.dir is not None and not self.max_positions:
            raise ValueError("labels.max_positions is required with labels.dir (the run's label budget)")


@dataclass
class LoopConfig:
    amp: bool = True  # fp16 autocast + GradScaler on GPU (RDNA2 has no fast bf16)
    compile: bool = False
    log_every: int = 100
    val_every: int = 2000
    val_batches: int = 50
    ckpt_every: int = 2000
    keep_ckpts: int = 3  # full checkpoints (with optimizer state) for resuming; older ones are deleted
    snapshot_every: int = 10_000  # permanent model-only snapshots (never deleted); 0 = off


@dataclass
class TrainConfig:
    name: str = "run"
    seed: int = 0
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    train: LoopConfig = field(default_factory=LoopConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def identity_hash(self) -> str:
        """Hash of everything that must not change when a run is resumed."""
        d = self.to_dict()
        ident = {k: d[k] for k in ("seed", "data", "model", "loss")}
        ident["labels"] = {k: v for k, v in d["labels"].items() if k != "val_dir"}
        ident["data"] = {k: v for k, v in ident["data"].items() if k != "workers"}
        return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]


def _build(cls, values: dict):
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"unknown config key {cls.__name__}.{key}")
        default = known[key].default_factory() if callable(known[key].default_factory) else None
        if is_dataclass(default) and isinstance(value, dict):
            value = _build(type(default), value)
        elif isinstance(value, list) and key == "betas":
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(values: dict) -> TrainConfig:
    cfg = _build(TrainConfig, values)
    cfg.labels.check()
    return cfg


def load_config(path: Path) -> TrainConfig:
    return config_from_dict(yaml.safe_load(Path(path).read_text()) or {})
