"""Supervised imitation training with exact resume.

A run lives in runs/<name>/: config.yaml, checkpoints/ (the last few full checkpoints, for resuming),
snapshots/ (permanent model-only backups every `snapshot_every` steps), metrics.jsonl, tb/
(TensorBoard), state.json.
Training stops when total_steps is reached, at a deadline, after max_steps, or when `should_stop()`
returns True; in every case a checkpoint is written first.

With Stockfish labels (config `labels`, arms A1-A3) the labelled positions of each batch get a
second forward pass with the `engine` source embedding at ENGINE_ELO, trained on Stockfish's
expected score (engine value head) and/or move (policy head). Engine terms are summed over the
labelled rows and divided by the batch size, so they count per position like the human terms.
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
from chess_time.data.lichess import BIN_LABELS, N_BINS
from chess_time.data.sf_label import budget_labels
from chess_time.model.chessformer import ENGINE, ENGINE_ELO, Chessformer, config_from, hl_gauss_targets
from chess_time.train import checkpoint
from chess_time.train.config import LabelConfig, LossConfig, TrainConfig, config_from_dict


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
    """Human targets: the move played (policy head) and the game result (WDL head)."""
    policy = F.cross_entropy(out["policy"].float(), batch.policy, reduction="none")
    value = F.cross_entropy(out["wdl"].float(), batch.wdl, reduction="none")
    w = torch.ones_like(policy)
    if cfg.rating_weight:
        w = batch.self_elo.float().clamp(400, 3000)
        w = w / w.mean()
    total = (w * (cfg.policy_weight * policy + cfg.value_weight * value)).mean()
    return {"loss": total, "policy_loss": policy.mean(), "value_loss": value.mean()}


def engine_policy_targets(batch: features.Batch, rows: torch.Tensor, temperature_cp: float):
    """(actions [R, K], weights [R, K]): softmax over the top-k scores; best move alone without MultiPV."""
    valid = batch.sf_topk_valid[rows]
    cp = batch.sf_topk_cp[rows].masked_fill(~valid, -torch.inf)
    weights = torch.softmax(cp / temperature_cp, dim=-1).nan_to_num(0.0)
    actions = batch.sf_topk_action[rows]
    no_topk = ~valid.any(-1)
    actions = torch.where(no_topk[:, None], batch.sf_action[rows, None].expand_as(actions), actions)
    one_hot = torch.zeros_like(weights)
    one_hot[:, 0] = 1.0
    return actions, torch.where(no_topk[:, None], one_hot, weights)


def engine_losses(
    out: dict, batch: features.Batch, rows: torch.Tensor, loss: LossConfig, labels: LabelConfig
) -> dict[str, torch.Tensor]:
    """Stockfish targets on the labelled `rows` (engine-source outputs); totals are sums over rows."""
    parts, total = {}, out["policy"].new_zeros((), dtype=torch.float32)
    if labels.engine_value:
        logits = out["engine_value"].float()
        target = hl_gauss_targets(batch.sf_score[rows], logits.shape[-1])
        value = -(target * F.log_softmax(logits, -1)).sum(-1)
        total = total + loss.engine_value_weight * value.sum()
        parts["engine_value_loss"] = value.mean()
    if labels.engine_policy != "none":
        logits = out["policy"].float()
        if labels.engine_policy == "best":
            policy = F.cross_entropy(logits, batch.sf_action[rows], reduction="none")
        else:
            actions, weights = engine_policy_targets(batch, rows, loss.topk_temperature_cp)
            policy = -(weights * F.log_softmax(logits, -1).gather(1, actions)).sum(-1)
        total = total + loss.engine_policy_weight * policy.sum()
        parts["engine_policy_loss"] = policy.mean()
        parts["engine_accuracy"] = (logits.argmax(-1) == batch.sf_action[rows]).float().mean()
    parts["engine_total"] = total
    return parts


def uses_engine(labels: LabelConfig) -> bool:
    return labels.dir is not None and (labels.engine_value or labels.engine_policy != "none")


def engine_forward(model, batch: features.Batch, rows: torch.Tensor) -> dict:
    n = len(rows)
    elo = torch.full((n,), ENGINE_ELO, dtype=torch.long, device=rows.device)
    source = torch.full((n,), ENGINE, dtype=torch.long, device=rows.device)
    return model(batch.features[rows], elo, elo, source)


class ValidationSet:
    """A fixed set of validation batches with precomputed legal-move masks (sparse)."""

    def __init__(self, index_dir: Path, batch_size: int, n_batches: int, labels: Path | None = None):
        stream = dataset.BatchStream(index_dir, batch_size, seed=0, labels=labels)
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
    def evaluate(self, model: torch.nn.Module, device, amp: bool, engine: bool = False) -> dict:
        """Human move-matching per rating bin and value metrics; with Stockfish labels on the
        validation positions also agreement with Stockfish's move; with `engine` also the
        engine-source outputs (move-matching with humans and with Stockfish, engine value loss)."""
        model.eval()
        correct = np.zeros(N_BINS)
        total = np.zeros(N_BINS)
        sums = {k: 0.0 for k in ("policy_loss", "value_loss", "value_correct", "n")}
        sums |= {k: 0.0 for k in ("sf_n", "sf_agree", "engine_match", "engine_sf_agree", "engine_value_loss")}
        for raw, (rows, cols) in zip(self.batches, self.legal, strict=True):
            batch = features.make_batch(raw, device)
            mask = torch.zeros(len(batch.policy), features.N_ACTIONS, dtype=torch.bool, device=device)
            mask[rows.to(device), cols.to(device)] = True
            labelled = batch.sf_mask if batch.sf_mask is not None else torch.zeros_like(mask[:, 0])
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(batch.features, batch.self_elo, batch.opp_elo)
            logits = out["policy"].float()
            pred = logits.masked_fill(~mask, -torch.inf).argmax(-1)
            hit = (pred == batch.policy).cpu().numpy()
            bins = batch.bin.cpu().numpy()
            np.add.at(correct, bins, hit)
            np.add.at(total, bins, 1)
            sums["policy_loss"] += F.cross_entropy(logits, batch.policy, reduction="sum").item()
            sums["value_loss"] += F.cross_entropy(out["wdl"].float(), batch.wdl, reduction="sum").item()
            sums["value_correct"] += (out["wdl"].argmax(-1) == batch.wdl).sum().item()
            sums["n"] += len(batch.policy)
            if labelled.any():
                sums["sf_n"] += labelled.sum().item()
                sums["sf_agree"] += ((pred == batch.sf_action) & labelled).sum().item()
            if engine:
                every = torch.arange(len(batch.policy), device=device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    eout = engine_forward(model, batch, every)
                epred = eout["policy"].float().masked_fill(~mask, -torch.inf).argmax(-1)
                sums["engine_match"] += (epred == batch.policy).sum().item()
                if labelled.any():
                    sums["engine_sf_agree"] += ((epred == batch.sf_action) & labelled).sum().item()
                    logits_v = eout["engine_value"].float()[labelled]
                    target = hl_gauss_targets(batch.sf_score[labelled], logits_v.shape[-1])
                    sums["engine_value_loss"] += -(target * F.log_softmax(logits_v, -1)).sum().item()
        model.train()
        n = sums["n"]
        per_bin = np.where(total > 0, correct / np.maximum(total, 1), np.nan)
        result = {
            "move_matching": float(correct.sum() / max(total.sum(), 1)),
            "move_matching_per_bin": [None if np.isnan(x) else round(float(x), 4) for x in per_bin],
            "policy_loss": sums["policy_loss"] / n,
            "value_loss": sums["value_loss"] / n,
            "value_accuracy": sums["value_correct"] / n,
            "positions": int(n),
        }
        sf_n = sums["sf_n"]
        if sf_n:
            result["sf_agreement"] = sums["sf_agree"] / sf_n
        if engine:
            result["engine_move_matching"] = sums["engine_match"] / n
            if sf_n:
                result["engine_sf_agreement"] = sums["engine_sf_agree"] / sf_n
                result["engine_value_loss"] = sums["engine_value_loss"] / sf_n
        return result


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
        self.engine = uses_engine(cfg.labels)
        self.labels = None
        if cfg.labels.dir is not None:
            self.labels = budget_labels(Path(cfg.labels.dir), cfg.labels.max_positions)
        self.val = None
        if cfg.data.val_index:
            val_labels = budget_labels(Path(cfg.labels.val_dir)) if cfg.labels.val_dir else None
            self.val = ValidationSet(
                Path(cfg.data.val_index), cfg.data.batch_size, cfg.train.val_batches, val_labels
            )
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

    def snapshot(self) -> Path:
        state = {
            "model": self.model.state_dict(),
            "model_config": self.model.config_dict(),
            "config": self.cfg.to_dict(),
            "step": self.step,
            "positions": self.positions,
            "git_commit": checkpoint.git_commit(),
        }
        return checkpoint.save_snapshot(self.run_dir / "snapshots" / f"step-{self.step:08d}.pt", state)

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

            self._tb = SummaryWriter(self.run_dir / "tb", flush_secs=30)
            config = yaml.safe_dump(self.cfg.to_dict(), sort_keys=False)
            self._tb.add_text("config", f"```\n{config}\n```", self.step)
        for key, value in values.items():
            if isinstance(value, int | float):
                self._tb.add_scalar(f"{kind}/{key}", value, self.step)
            elif key.endswith("_per_bin"):  # one curve per rating bin, e.g. val_move_matching_by_rating/1500
                for label, x in zip(BIN_LABELS, value, strict=True):
                    if x is not None:
                        self._tb.add_scalar(
                            f"{kind}_{key.removesuffix('_per_bin')}_by_rating/{label}", x, self.step
                        )

    def validate(self) -> dict | None:
        if self.val is None:
            return None
        result = self.val.evaluate(self.model, self.device, self.amp, engine=self.engine)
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
        stream = dataset.BatchStream(
            Path(cfg.data.train_index), cfg.data.batch_size, cfg.seed, self.step, labels=self.labels
        )
        loader = dataset.make_loader(stream, cfg.data.workers, pin_memory=self.device.type == "cuda")
        start_step, session_start = self.step, time.time()
        window: dict[str, list[float]] = {}
        window_start, window_steps = time.time(), 0
        reason = "done"
        self.model.train()
        for raw in loader:
            batch = features.make_batch(raw, self.device)
            parts = self.step_losses(batch)
            # A batch without anything to learn from (engine-only arm, no labelled rows) still counts
            # as a step, so the step number keeps addressing the batch stream for exact resume.
            if parts is not None:
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(parts["loss"]).backward()
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
            self.sched.step()
            self.step += 1
            self.positions += len(batch.policy)

            for key, value in (parts or {}).items():
                window.setdefault(key, []).append(value.item())
            window_steps += 1
            if self.step % cfg.train.log_every == 0:
                elapsed = time.time() - window_start
                values = {k: sum(v) / len(v) for k, v in window.items()}
                values["lr"] = self.sched.get_last_lr()[0]
                values["positions_per_s"] = window_steps * cfg.data.batch_size / max(elapsed, 1e-9)
                if self.amp:
                    values["grad_scale"] = self.scaler.get_scale()
                if self.device.type == "cuda":
                    values["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                self._record("train", values)
                window, window_start, window_steps = {}, time.time(), 0
            if self.step % cfg.train.val_every == 0:
                self.validate()
            if self.step % cfg.train.ckpt_every == 0:
                self._account(session_start)
                session_start = time.time()
                self.save()
            if cfg.train.snapshot_every and self.step % cfg.train.snapshot_every == 0:
                self.snapshot()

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

    def step_losses(self, batch: features.Batch) -> dict | None:
        """Losses for one batch: human targets on all rows, Stockfish targets on labelled rows."""
        cfg = self.cfg
        parts, total = {}, None
        if cfg.loss.policy_weight > 0 or cfg.loss.value_weight > 0:
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                out = self.forward(batch.features, batch.self_elo, batch.opp_elo)
            human = losses(out, batch, cfg.loss)
            total = human.pop("loss")
            parts.update(human)
            parts["accuracy"] = (out["policy"].argmax(-1) == batch.policy).float().mean()
        if self.engine and batch.sf_mask is not None:
            rows = torch.nonzero(batch.sf_mask).squeeze(1)
            parts["labelled"] = torch.tensor(len(rows) / len(batch.policy))
            if len(rows):
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    eout = engine_forward(self.forward, batch, rows)
                engine = engine_losses(eout, batch, rows, cfg.loss, cfg.labels)
                term = engine.pop("engine_total") / len(batch.policy)
                total = term if total is None else total + term
                parts.update(engine)
        if total is None:
            return None
        parts["loss"] = total
        return {k: v if k == "loss" else v.detach() for k, v in parts.items()}

    def _account(self, since: float) -> None:
        if self.device.type == "cuda":
            self.gpu_seconds += time.time() - since
