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
    value_weight: float = 0.1
    rating_weight: bool = False  # weight samples linearly by the mover's rating


@dataclass
class LoopConfig:
    amp: bool = True  # fp16 autocast + GradScaler on GPU (RDNA2 has no fast bf16)
    compile: bool = False
    log_every: int = 100
    val_every: int = 2000
    val_batches: int = 50
    ckpt_every: int = 2000
    keep_ckpts: int = 3


@dataclass
class TrainConfig:
    name: str = "run"
    seed: int = 0
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: LoopConfig = field(default_factory=LoopConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def identity_hash(self) -> str:
        """Hash of everything that must not change when a run is resumed."""
        d = self.to_dict()
        ident = {k: d[k] for k in ("seed", "data", "model", "loss")}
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
    return _build(TrainConfig, values)


def load_config(path: Path) -> TrainConfig:
    return config_from_dict(yaml.safe_load(Path(path).read_text()) or {})
