import json
import random

import pytest
import torch
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import index, lichess
from chess_time.train import sl
from chess_time.train.config import TrainConfig, config_from_dict, load_config


@pytest.fixture(scope="module")
def indexes(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = random.Random(11)
    pgn = root / "sample.pgn"
    pgn.write_text("\n\n".join(to_pgn(random_game(rng, 60), blitz_headers(rng)) for _ in range(150)) + "\n")
    cfg = lichess.FetchConfig(threads=1, min_free_gb=0)
    lichess.fetch_month("2026-10", root / "packed", cfg, source=str(pgn), log=lambda *_: None)
    train, val = root / "train", root / "val"
    index.build_index([root / "packed"], ["2026-10"], train, index.IndexConfig(seed=1))
    index.build_index([root / "packed"], ["2026-10"], val, index.IndexConfig(balance=False, max_samples=128))
    return train, val


def tiny_config(indexes, **loop) -> TrainConfig:
    train, val = indexes
    return config_from_dict(
        {
            "name": "tiny",
            "device": "cpu",
            "data": {"train_index": str(train), "val_index": str(val), "batch_size": 32, "workers": 0},
            "model": {"preset": "tiny"},
            "optim": {"lr": 3e-3, "warmup_steps": 5, "total_steps": 40},
            "train": {
                "amp": False,
                "log_every": 5,
                "val_every": 10,
                "val_batches": 2,
                "ckpt_every": 1000,
                **loop,
            },
        }
    )


def quiet(*_):
    pass


def test_config_yaml_roundtrip(tmp_path):
    cfg = TrainConfig(name="x")
    path = tmp_path / "c.yaml"
    import yaml

    path.write_text(yaml.safe_dump(cfg.to_dict()))
    assert load_config(path) == cfg
    with pytest.raises(ValueError):
        config_from_dict({"optim": {"learning_rate": 1}})


@pytest.fixture
def deterministic():
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def test_exact_resume(indexes, tmp_path, deterministic):
    straight = sl.Trainer(tiny_config(indexes), tmp_path / "a", log=quiet)
    assert straight.train(max_steps=20) == "max_steps"

    first = sl.Trainer(tiny_config(indexes), tmp_path / "b", log=quiet)
    first.train(max_steps=10)
    resumed = sl.Trainer(tiny_config(indexes), tmp_path / "b", log=quiet)
    assert resumed.step == 10
    resumed.train(max_steps=10)

    a, b = straight.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert straight.opt.state_dict()["state"][0]["step"] == resumed.opt.state_dict()["state"][0]["step"]
    state = json.loads((tmp_path / "b" / "state.json").read_text())
    assert state["step"] == 20 and state["sessions"] == 2


def test_stop_callback_and_done(indexes, tmp_path):
    trainer = sl.Trainer(tiny_config(indexes), tmp_path, log=quiet)
    calls = iter([False, False, True])
    assert trainer.train(should_stop=lambda: next(calls)) == "stop"
    assert trainer.step == 3
    assert trainer.train() == "done"
    assert trainer.step == 40
    assert trainer.train() == "done"  # nothing left to do
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert "train" in kinds and "val" in kinds


def test_resume_rejects_changed_config(indexes, tmp_path):
    sl.Trainer(tiny_config(indexes), tmp_path, log=quiet).train(max_steps=2)
    changed = tiny_config(indexes)
    changed.loss.value_weight = 0.5
    with pytest.raises(ValueError):
        sl.Trainer(changed, tmp_path, log=quiet)


def test_learning_beats_uniform(indexes, tmp_path):
    cfg = tiny_config(indexes)
    trainer = sl.Trainer(cfg, tmp_path, log=quiet)
    before = trainer.validate()
    trainer.train()
    after = trainer.validate()
    assert after["policy_loss"] < before["policy_loss"] - 1.0
    # Random games: the best possible accuracy is ~1/(legal moves); beat a uniform legal guess.
    assert after["move_matching"] > 0.03


def test_snapshots_are_kept_and_playable(indexes, tmp_path):
    from chess_time.engine.net import Net

    trainer = sl.Trainer(tiny_config(indexes, snapshot_every=5, keep_ckpts=1), tmp_path, log=quiet)
    trainer.train(max_steps=12)
    snaps = sorted(p.name for p in (tmp_path / "snapshots").glob("*.pt"))
    assert snaps == ["step-00000005.pt", "step-00000010.pt"]
    net = Net(tmp_path / "snapshots" / "step-00000010.pt")
    assert net.step == 10
