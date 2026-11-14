import json
import os
import random
import signal
import time

import pytest
import yaml
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import index, lichess
from chess_time.ops import runner


@pytest.fixture(scope="module")
def queue(tmp_path_factory):
    root = tmp_path_factory.mktemp("session")
    rng = random.Random(5)
    pgn = root / "sample.pgn"
    pgn.write_text("\n\n".join(to_pgn(random_game(rng, 50), blitz_headers(rng)) for _ in range(80)) + "\n")
    lichess.fetch_month(
        "2026-10", root / "packed", lichess.FetchConfig(threads=1, min_free_gb=0), source=str(pgn), log=print
    )
    index.build_index([root / "packed"], ["2026-10"], root / "train", index.IndexConfig(seed=1))
    config = {
        "name": "ignored",
        "device": "cpu",
        "data": {"train_index": str(root / "train"), "val_index": None, "batch_size": 16, "workers": 0},
        "model": {"preset": "tiny"},
        "optim": {"warmup_steps": 2, "total_steps": 12},
        "train": {"amp": False, "log_every": 4, "val_every": 1000, "ckpt_every": 1000},
    }
    (root / "job.yaml").write_text(yaml.safe_dump(config))
    jobs = {"jobs": [{"id": "tiny_job", "config": str(root / "job.yaml"), "priority": 1}]}
    (root / "queue.yaml").write_text(yaml.safe_dump(jobs))
    return root / "queue.yaml"


def test_deadline_then_resume_to_done(queue, tmp_path):
    runs = tmp_path / "runs"
    first = runner.run_session(queue, deadline=time.time(), runs_root=runs, log=lambda *_: None)
    # The deadline has already passed, so the queue is not even started.
    assert first == []
    first = runner.run_session(queue, deadline=time.time() + 0.01, runs_root=runs, log=lambda *_: None)
    assert first[0]["reason"] == "deadline" and first[0]["step"] >= 1
    second = runner.run_session(queue, deadline=None, runs_root=runs, log=lambda *_: None)
    assert second[0]["reason"] == "done" and second[0]["step"] == 12
    report = (runs / "tiny_job" / "report.md").read_text()
    assert "12 / 12" in report
    assert len((runs / "sessions.jsonl").read_text().splitlines()) == 3
    state = json.loads((runs / "tiny_job" / "state.json").read_text())
    assert state["sessions"] == 2


def test_stop_file_and_signals(tmp_path):
    stop_file = tmp_path / "STOP"
    stop_file.touch()
    with runner.StopRequest(stop_file) as stop:
        assert not stop()  # a STOP file left over from an earlier session is cleared
        stop_file.touch()
        assert stop()
        stop_file.unlink()
        assert not stop()
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop()
        os.kill(os.getpid(), signal.SIGINT)  # duplicate delivery right after: not an abort
        stop._first_signal -= runner.StopRequest.DEBOUNCE_S + 1
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)  # a genuine second Ctrl-C aborts
    assert signal.getsignal(signal.SIGTERM) is not stop._handle


def test_parse_deadline():
    now = time.mktime((2026, 11, 14, 22, 0, 0, 0, 0, -1))
    assert runner.parse_deadline(hours=2, now=now) == now + 7200
    assert runner.parse_deadline(until="07:00", now=now) == now + 9 * 3600
    assert runner.parse_deadline(until="23:30", now=now) == now + 1.5 * 3600
    assert runner.parse_deadline(now=now) is None
