"""Session runner: works through jobs/queue.yaml until the session deadline or a stop request.

Sessions are always started by hand (`chess-time run`, optionally `--background`, `--hours` or
`--until`); nothing is scheduled. A session runs until `chess-time stop` (which creates runs/STOP),
the first Ctrl-C / SIGTERM, or its deadline if one was given; every stop writes a checkpoint, so the
next session continues where this one ended. A second Ctrl-C aborts immediately.
"""

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from chess_time.ops.report import write_report
from chess_time.train.config import load_config
from chess_time.train.sl import Trainer

RUNS_ROOT = Path("runs")
STOP_FILE = RUNS_ROOT / "STOP"


class StopRequest:
    """Callable stop flag set by SIGINT/SIGTERM or by the presence of the STOP file."""

    # `uv run` forwards SIGINT to the child, which also gets it from the terminal: signals this close
    # together are one Ctrl-C press.
    DEBOUNCE_S = 2.0

    def __init__(self, stop_file: Path = STOP_FILE):
        self.stop_file = stop_file
        self.requested = False
        self._first_signal = 0.0
        self._previous = {}

    def __enter__(self) -> "StopRequest":
        self.stop_file.unlink(missing_ok=True)  # a STOP file from an earlier session is stale
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._previous[sig] = signal.signal(sig, self._handle)
        return self

    def __exit__(self, *exc) -> None:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self.stop_file.unlink(missing_ok=True)

    def _handle(self, signum, frame) -> None:
        if self.requested:
            if signum == signal.SIGINT and time.monotonic() - self._first_signal > self.DEBOUNCE_S:
                raise KeyboardInterrupt
            return
        self.requested = True
        self._first_signal = time.monotonic()
        print("\nstop requested: finishing the current step and writing a checkpoint (Ctrl-C again to abort)")

    def __call__(self) -> bool:
        return self.requested or self.stop_file.exists()


@dataclass
class Job:
    id: str
    config: str
    priority: int = 0
    gpu_hours: float | None = None  # total GPU-hour budget for the job
    enabled: bool = True


def load_queue(path: Path) -> list[Job]:
    jobs = [Job(**j) for j in (yaml.safe_load(Path(path).read_text()) or {}).get("jobs", [])]
    return sorted((j for j in jobs if j.enabled), key=lambda j: -j.priority)


def parse_deadline(
    hours: float | None = None, until: str | None = None, now: float | None = None
) -> float | None:
    now = time.time() if now is None else now
    if hours is not None:
        return now + hours * 3600
    if until is not None:
        current = dt.datetime.fromtimestamp(now)
        h, m = (int(x) for x in until.split(":"))
        target = current.replace(hour=h, minute=m, second=0, microsecond=0)
        if target <= current:
            target += dt.timedelta(days=1)
        return target.timestamp()
    return None


def run_session(
    queue_path: Path,
    deadline: float | None,
    device: str | None = None,
    runs_root: Path = RUNS_ROOT,
    log=print,
) -> list[dict]:
    started = time.time()
    results = []
    with StopRequest(runs_root / "STOP") as stop:
        for job in load_queue(queue_path):
            if stop() or (deadline is not None and time.time() >= deadline):
                break
            cfg = load_config(Path(job.config))
            cfg.name = job.id
            trainer = Trainer(cfg, runs_root / job.id, device=device, log=log)
            job_deadline = deadline
            if job.gpu_hours is not None and trainer.device.type == "cuda":
                remaining = job.gpu_hours * 3600 - trainer.gpu_seconds
                if remaining <= 0:
                    results.append({"job": job.id, "reason": "budget"})
                    continue
                budget_deadline = time.time() + remaining
                job_deadline = budget_deadline if deadline is None else min(deadline, budget_deadline)
            log(f"session: running {job.id} from step {trainer.step:,}")
            reason = trainer.train(deadline=job_deadline, should_stop=stop)
            report = write_report(runs_root / job.id)
            results.append({"job": job.id, "reason": reason, "step": trainer.step, "report": str(report)})
            if reason != "done":
                break
    entry = {"start": started, "end": time.time(), "results": results}
    runs_root.mkdir(parents=True, exist_ok=True)
    with open(runs_root / "sessions.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return results


def start_background(args) -> int:
    """Re-runs this `chess-time run` detached from the terminal; returns the process id."""
    log = RUNS_ROOT / f"session-{dt.datetime.now():%Y%m%d-%H%M%S}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [a for a in sys.argv[1:] if a != "--background"]
    cmd = [sys.executable, "-m", "chess_time.ops.cli", *argv]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(log, "w") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env
        )
    print(f"session started in the background (pid {proc.pid}), log {log}")
    print("`chess-time status` shows progress; `chess-time stop` checkpoints and ends it.")
    return proc.pid


def running_sessions() -> list[str]:
    out = subprocess.run(
        ["pgrep", "-af", "chess_time.ops.cli run|chess-time run"], capture_output=True, text=True
    )
    return [line for line in out.stdout.splitlines() if "python" in line.split()[1]]


def status(runs_root: Path = RUNS_ROOT) -> str:
    lines = []
    sessions = running_sessions()
    lines.append(f"session: {'running (pid ' + sessions[0].split()[0] + ')' if sessions else 'not running'}")
    if STOP_FILE.exists():
        lines.append("stop requested: the session ends after the current step")
    runs = {p.parent for pattern in ("*/state.json", "*/metrics.jsonl") for p in runs_root.glob(pattern)}
    for run in sorted(runs):
        state_file, config_file, metrics_file = run / "state.json", run / "config.yaml", run / "metrics.jsonl"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        metrics = (
            [json.loads(x) for x in metrics_file.read_text().splitlines()] if metrics_file.exists() else []
        )
        train = [m for m in metrics if m["kind"] == "train"]
        val = [m for m in metrics if m["kind"] == "val"]
        step = max(state.get("step", 0), train[-1]["step"] if train else 0)
        total = state.get("total_steps")
        if total is None and config_file.exists():
            total = yaml.safe_load(config_file.read_text())["optim"]["total_steps"]
        total = total or step
        text = f"{run.name}: step {step:,}/{total:,} ({100 * step / max(total, 1):.1f} %)"
        if train:
            speed = train[-1].get("positions_per_s", 0)
            text += f", {speed:,.0f} positions/s"
            if speed and step < total:
                batch = train[-1]["positions"] / max(train[-1]["step"], 1)
                text += f", ~{(total - step) * batch / speed / 3600:.1f} h left"
        if val:
            text += f", val move-matching {val[-1]['move_matching']:.4f}"
        snaps = sorted((run / "snapshots").glob("step-*.pt"))
        if "gpu_hours" in state:
            text += f", {state['gpu_hours']:.2f} GPU-h"
        text += f", {len(snaps)} snapshot{'s' if len(snaps) != 1 else ''}"
        if train:
            text += f", last update {dt.datetime.fromtimestamp(train[-1]['time']):%H:%M}"
        lines.append(text)
    return "\n".join(lines)
