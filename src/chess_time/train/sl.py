"""Supervised imitation training with exact resume.

A run lives in runs/<name>/: config.yaml, checkpoints/, metrics.jsonl, tb/ (TensorBoard), state.json.
Training stops when total_steps is reached, at a deadline, after max_steps, or when `should_stop()`
returns True; in every case a checkpoint is written first.
"""

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from chess_time.data import dataset, features
from chess_time.data import format as fmt
from chess_time.data.lichess import N_BINS
from chess_time.model.chessformer import Chessformer, config_from
from chess_time.train import checkpoint
from chess_time.train.config import TrainConfig, config_from_dict


def lr_lambda(cfg) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        is_matrix = p.ndim >= 2 and "rating" not in name and name not in ("square", "source.weight")
        (decay if is_matrix else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def losses(out: dict, batch: features.Batch, cfg) -> dict[str, torch.Tensor]:
    policy = F.cross_entropy(out["policy"].float(), batch.policy, reduction="none")
    value = F.cross_entropy(out["wdl"].float(), batch.wdl, reduction="none")
    w = torch.ones_like(policy)
    if cfg.rating_weight:
        w = batch.self_elo.float().clamp(400, 3000)
        w = w / w.mean()
    total = (w * (policy + cfg.value_weight * value)).mean()
    return {"loss": total, "policy_loss": policy.mean(), "value_loss": value.mean()}


class ValidationSet:
    """A fixed set of validation batches with precomputed legal-move masks (sparse)."""

    def __init__(self, index_dir: Path, batch_size: int, n_batches: int):
        stream = dataset.BatchStream(index_dir, batch_size, seed=0)
        per_epoch = len(dataset.SampleIndex(index_dir)) // batch_size
        self.batches = [stream.batch(b) for b in range(min(n_batches, per_epoch))]
        self.legal = []
        for raw in self.batches:
            rows, cols = [], []
            for i, rec in enumerate(raw["plies"][:, 0].numpy()):
                acts = np.flatnonzero(features.legal_mask(fmt.to_board(rec)))
                rows.append(np.full(len(acts), i))
                cols.append(acts)
            self.legal.append(
                (torch.from_numpy(np.concatenate(rows)), torch.from_numpy(np.concatenate(cols)))
            )

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, device, amp: bool) -> dict:
        model.eval()
        correct = np.zeros(N_BINS)
        total = np.zeros(N_BINS)
        policy_loss = value_loss = value_correct = n = 0.0
        for raw, (rows, cols) in zip(self.batches, self.legal, strict=True):
            batch = features.make_batch(raw, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(batch.features, batch.self_elo, batch.opp_elo)
            logits = out["policy"].float()
            mask = torch.zeros_like(logits, dtype=torch.bool)
            mask[rows.to(device), cols.to(device)] = True
            pred = logits.masked_fill(~mask, -torch.inf).argmax(-1)
            hit = (pred == batch.policy).cpu().numpy()
            bins = batch.bin.cpu().numpy()
            np.add.at(correct, bins, hit)
            np.add.at(total, bins, 1)
            policy_loss += F.cross_entropy(logits, batch.policy, reduction="sum").item()
            value_loss += F.cross_entropy(out["wdl"].float(), batch.wdl, reduction="sum").item()
            value_correct += (out["wdl"].argmax(-1) == batch.wdl).sum().item()
            n += len(batch.policy)
        model.train()
        per_bin = np.where(total > 0, correct / np.maximum(total, 1), np.nan)
        return {
            "move_matching": float(correct.sum() / max(total.sum(), 1)),
            "move_matching_per_bin": [None if np.isnan(x) else round(float(x), 4) for x in per_bin],
            "policy_loss": policy_loss / n,
            "value_loss": value_loss / n,
            "value_accuracy": value_correct / n,
            "positions": int(n),
        }


class Trainer:
    def __init__(self, cfg: TrainConfig, run_dir: Path, device: str | None = None, log=print):
        self.cfg, self.run_dir, self.log = cfg, Path(run_dir), log
        self.device = torch.device(device or cfg.device)
        self.amp = cfg.train.amp and self.device.type == "cuda"
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(cfg.seed)
        self.model = Chessformer(config_from(cfg.model.preset, **cfg.model.overrides)).to(self.device)
        self.opt = torch.optim.AdamW(
            param_groups(self.model, cfg.optim.weight_decay), lr=cfg.optim.lr, betas=cfg.optim.betas
        )
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(cfg.optim))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.step, self.positions, self.gpu_seconds, self.sessions = 0, 0, 0.0, 0
        self.forward = torch.compile(self.model) if cfg.train.compile else self.model

        if path := checkpoint.latest(self.ckpt_dir):
            self._restore(checkpoint.load(path, self.device))
            log(f"{cfg.name}: resumed from {path.name} (step {self.step:,})")
        else:
            (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        self.val = None
        if cfg.data.val_index:
            self.val = ValidationSet(Path(cfg.data.val_index), cfg.data.batch_size, cfg.train.val_batches)
        self._tb = None

    # ---- state ----

    def _restore(self, state: dict) -> None:
        saved = config_from_dict(state["config"])
        if saved.identity_hash() != self.cfg.identity_hash():
            raise ValueError(f"{self.run_dir}: config changed since the checkpoint (seed/data/model/loss)")
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optim"])
        self.sched.load_state_dict(state["sched"])
        self.scaler.load_state_dict(state["scaler"])
        self.step, self.positions = state["step"], state["positions"]
        self.gpu_seconds, self.sessions = state["gpu_seconds"], state["sessions"]
        checkpoint.set_rng_state(state["rng"])

    def save(self) -> Path:
        state = {
            "model": self.model.state_dict(),
            "optim": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "positions": self.positions,
            "gpu_seconds": self.gpu_seconds,
            "sessions": self.sessions,
            "rng": checkpoint.rng_state(),
            "config": self.cfg.to_dict(),
            "model_config": self.model.config_dict(),
            "git_commit": checkpoint.git_commit(),
        }
        path = checkpoint.save(self.ckpt_dir, self.step, state, self.cfg.train.keep_ckpts)
        self._write_state()
        return path

    def _write_state(self, reason: str | None = None) -> None:
        state = {
            "name": self.cfg.name,
            "step": self.step,
            "total_steps": self.cfg.optim.total_steps,
            "positions": self.positions,
            "gpu_hours": round(self.gpu_seconds / 3600, 3),
            "sessions": self.sessions,
            "done": self.step >= self.cfg.optim.total_steps,
        }
        if reason:
            state["last_stop_reason"] = reason
        (self.run_dir / "state.json").write_text(json.dumps(state, indent=1))

    # ---- logging ----

    def _record(self, kind: str, values: dict) -> None:
        entry = {"kind": kind, "step": self.step, "positions": self.positions, "time": time.time(), **values}
        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        if self._tb is None:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(self.run_dir / "tb")
        for key, value in values.items():
            if isinstance(value, int | float):
                self._tb.add_scalar(f"{kind}/{key}", value, self.step)

    def validate(self) -> dict | None:
        if self.val is None:
            return None
        result = self.val.evaluate(self.model, self.device, self.amp)
        self._record("val", result)
        self.log(
            f"{self.cfg.name} step {self.step:,}: val move-matching {result['move_matching']:.4f}, "
            f"value loss {result['value_loss']:.4f}"
        )
        return result

    # ---- training ----

    def train(
        self,
        max_steps: int | None = None,
        deadline: float | None = None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> str:
        cfg = self.cfg
        if self.step >= cfg.optim.total_steps:
            self._write_state("done")
            return "done"
        self.sessions += 1
        stream = dataset.BatchStream(Path(cfg.data.train_index), cfg.data.batch_size, cfg.seed, self.step)
        loader = dataset.make_loader(stream, cfg.data.workers, pin_memory=self.device.type == "cuda")
        start_step, session_start = self.step, time.time()
        window = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "accuracy": 0.0, "n": 0}
        window_start = time.time()
        reason = "done"
        self.model.train()
        for raw in loader:
            batch = features.make_batch(raw, self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                out = self.forward(batch.features, batch.self_elo, batch.opp_elo)
            parts = losses(out, batch, cfg.loss)
            self.opt.zero_grad(set_to_none=True)
            self.scaler.scale(parts["loss"]).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.sched.step()
            self.step += 1
            self.positions += len(batch.policy)

            for key in ("loss", "policy_loss", "value_loss"):
                window[key] += parts[key].item()
            window["accuracy"] += (out["policy"].argmax(-1) == batch.policy).float().mean().item()
            window["n"] += 1
            if self.step % cfg.train.log_every == 0:
                elapsed = time.time() - window_start
                n = window.pop("n")
                values = {k: v / n for k, v in window.items()}
                values["lr"] = self.sched.get_last_lr()[0]
                values["positions_per_s"] = n * cfg.data.batch_size / max(elapsed, 1e-9)
                if self.amp:
                    values["grad_scale"] = self.scaler.get_scale()
                if self.device.type == "cuda":
                    values["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                self._record("train", values)
                window = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "accuracy": 0.0, "n": 0}
                window_start = time.time()
            if self.step % cfg.train.val_every == 0:
                self.validate()
            if self.step % cfg.train.ckpt_every == 0:
                self._account(session_start)
                session_start = time.time()
                self.save()

            if self.step >= cfg.optim.total_steps:
                reason = "done"
                break
            if max_steps is not None and self.step - start_step >= max_steps:
                reason = "max_steps"
                break
            if deadline is not None and time.time() >= deadline:
                reason = "deadline"
                break
            if should_stop():
                reason = "stop"
                break
        self._account(session_start)
        if self.step % cfg.train.val_every != 0:
            self.validate()
        self.save()
        self._write_state(reason)
        if self._tb is not None:
            self._tb.flush()
        self.log(f"{cfg.name}: stopped at step {self.step:,} ({reason}), {self.gpu_seconds / 3600:.2f} GPU-h")
        return reason

    def _account(self, since: float) -> None:
        if self.device.type == "cuda":
            self.gpu_seconds += time.time() - since
