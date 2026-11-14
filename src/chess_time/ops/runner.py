"""Session runner: works through jobs/queue.yaml until the session deadline or a stop request.

Sessions are always started by hand (`chess-time run --hours 8`); nothing is scheduled. A session
stops gracefully on its deadline, on `chess-time stop` (which creates runs/STOP), or on the first
Ctrl-C / SIGTERM; every stop writes a checkpoint, so the next session continues where this one ended.
A second Ctrl-C aborts immediately.
"""

import datetime as dt
import json
import signal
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
