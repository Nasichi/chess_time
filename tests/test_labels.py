"""Stockfish-label training (arms A1-A3) with synthetic labels, so no Stockfish is needed."""

import json
import random

import chess
import numpy as np
import pytest
import torch
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import dataset, features, index, lichess
from chess_time.data import format as fmt
from chess_time.data.sf_label import LABEL_DTYPE, budget_labels, label_order
from chess_time.engine.net import ENGINE, HUMAN, Net
from chess_time.engine.player import Player, PlayerConfig
from chess_time.train import sl
from chess_time.train.config import config_from_dict


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Packed games, a train index, and labels for the first 60 % of its distinct positions.

    Synthetic labels: the best move is the move actually played, top-2 adds another legal move,
    and the WDL leans towards the game's winner."""
    root = tmp_path_factory.mktemp("data")
    rng = random.Random(4)
    pgn = root / "sample.pgn"
    results = ["1-0", "0-1", "1/2-1/2"]
    games = [to_pgn(random_game(rng, 60), blitz_headers(rng, rng.choice(results))) for _ in range(150)]
    pgn.write_text("\n\n".join(games) + "\n")
    lichess.fetch_month(
        "2026-10", root / "packed", lichess.FetchConfig(threads=1, min_free_gb=0), source=str(pgn), log=print
    )
    train, val = root / "train", root / "val"
    index.build_index([root / "packed"], ["2026-10"], train, index.IndexConfig(seed=1))
    index.build_index([root / "packed"], ["2026-10"], val, index.IndexConfig(balance=False, max_samples=128))

    def write_labels(index_dir, out_dir, share):
        idx = dataset.SampleIndex(index_dir)
        plies = label_order(idx)  # the same positions, in the same order, as the real labeller
        plies = plies[: int(len(plies) * share)]
        data = dataset.PackedData(idx.info["shards"])
        recs = data.rows(plies)
        game = np.searchsorted(data.game_start, plies.astype(np.int64), side="right") - 1
        labels = np.zeros(len(plies), LABEL_DTYPE)
        labels["ply"] = plies
        labels["best"] = fmt.moves(recs)
        for i, rec in enumerate(recs):
            board = fmt.to_board(rec)
            result = int(data.games["result"][game[i]])
            labels["wdl"][i] = {1: (700, 200, 100), -1: (100, 200, 700), 0: (200, 600, 200)}[result]
            other = next((m for m in board.legal_moves if fmt.encode_move(m) != labels["best"][i]), None)
            labels["topk_move"][i, 0] = labels["best"][i]
            labels["topk_cp"][i, 0] = 30
            if other is not None:
                labels["topk_move"][i, 1] = fmt.encode_move(other)
                labels["topk_cp"][i, 1] = -20
        out_dir.mkdir()
        half = len(labels) // 2
        np.save(out_dir / "chunk-00000.npy", labels[:half])
        np.save(out_dir / "chunk-00001.npy", labels[half:])
        return len(labels)

    n = write_labels(train, root / "labels", 0.6)
    write_labels(val, root / "val_labels", 1.0)
    return {"root": root, "train": train, "val": val, "labels": root / "labels", "n": n}


def arm_config(setup, **labels):
    loss = labels.pop("loss", {})
    return config_from_dict(
        {
            "name": "arm",
            "device": "cpu",
            "data": {
                "train_index": str(labels.pop("train", setup["train"])),
                "val_index": str(setup["val"]),
                "batch_size": 32,
                "workers": 0,
            },
            "model": {"preset": "tiny"},
            "optim": {"lr": 3e-3, "warmup_steps": 5, "total_steps": 40},
            "loss": loss,
            "labels": {
                "dir": str(setup["labels"]),
                "max_positions": setup["n"],
                "val_dir": str(setup["root"] / "val_labels"),
                **labels,
            },
            "train": {"amp": False, "log_every": 5, "val_every": 10, "val_batches": 2, "ckpt_every": 1000},
        }
    )


def test_config_checks():
    with pytest.raises(ValueError, match="max_positions"):
        config_from_dict({"labels": {"dir": "data/labels/x"}})
    with pytest.raises(ValueError, match="engine_policy"):
        config_from_dict({"labels": {"engine_policy": "all"}})


def test_budgets_are_sorted_nested_subsets(setup):
    labels_dir, n = setup["labels"], setup["n"]
    full = np.load(budget_labels(labels_dir))
    small = np.load(budget_labels(labels_dir, n // 3))
    assert len(full) == n and len(small) == n // 3
    assert np.all(np.diff(full["ply"].astype(np.int64)) > 0)  # sorted, distinct
    assert np.isin(small["ply"], full["ply"]).all()
    assert budget_labels(labels_dir, n // 3).name == f"sorted-{n // 3}.npy"  # cached
    with pytest.raises(ValueError, match="fewer than the budget"):
        budget_labels(labels_dir, n + 1)


def test_batches_carry_labels(setup):
    path = budget_labels(setup["labels"])
    labelled = set(np.load(path)["ply"].tolist())
    stream = dataset.BatchStream(setup["train"], 64, seed=0, labels=path)
    raw = stream.batch(0)
    sel = dataset.batch_samples(len(stream._index), 64, 0, 0)
    plies = np.asarray(stream._index.samples["ply"][np.sort(sel)]).tolist()
    assert raw["sf_found"].tolist() == [p in labelled for p in plies]
    assert 0 < raw["sf_found"].float().mean() < 1

    batch = features.make_batch(raw)
    rows = batch.sf_mask
    # Synthetic labels: Stockfish's best move is the move played, in the same action encoding.
    assert torch.equal(batch.sf_action[rows], batch.policy[rows])
    assert torch.equal(batch.sf_topk_action[rows, 0], batch.policy[rows])
    stm_result = 1 - batch.wdl[rows]  # 1 win, 0 draw, -1 loss for the side to move
    expected = torch.tensor([0.8, 0.5, 0.2])[1 - stm_result]
    assert torch.allclose(batch.sf_score[rows], expected)
    assert not batch.sf_mask[~rows].any()  # targets on unlabelled rows are never used

    actions, weights = sl.engine_policy_targets(batch, torch.nonzero(rows).squeeze(1), 50.0)
    assert torch.allclose(weights.sum(-1), torch.ones(len(weights)))
    assert (weights[:, 0] > weights[:, 1]).all()  # +30 cp beats -20 cp


@pytest.fixture
def deterministic():
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def test_a2_trains_and_resumes_exactly(setup, tmp_path, deterministic):
    straight = sl.Trainer(arm_config(setup, engine_policy="topk"), tmp_path / "a", log=lambda *_: None)
    straight.train(max_steps=12)
    first = sl.Trainer(arm_config(setup, engine_policy="topk"), tmp_path / "b", log=lambda *_: None)
    first.train(max_steps=6)
    resumed = sl.Trainer(arm_config(setup, engine_policy="topk"), tmp_path / "b", log=lambda *_: None)
    resumed.train(max_steps=6)
    a, b = straight.model.state_dict(), resumed.model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)

    lines = [json.loads(x) for x in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()]
    train = [x for x in lines if x["kind"] == "train"][-1]
    val = [x for x in lines if x["kind"] == "val"][-1]
    for key in ("engine_policy_loss", "engine_value_loss", "engine_accuracy", "policy_loss", "labelled"):
        assert np.isfinite(train[key])
    for key in ("sf_agreement", "engine_move_matching", "engine_sf_agreement", "engine_value_loss"):
        assert key in val

    changed = arm_config(setup, engine_policy="best")  # another arm: refuses to resume this run
    with pytest.raises(ValueError):
        sl.Trainer(changed, tmp_path / "b", log=lambda *_: None)


def test_a1_learns_engine_value(setup, tmp_path):
    trainer = sl.Trainer(arm_config(setup), tmp_path, log=lambda *_: None)
    before = trainer.validate()["engine_value_loss"]
    trainer.train()
    after = trainer.validate()
    assert after["engine_value_loss"] < before
    assert "engine_sf_agreement" in after  # measured, though A1 doesn't train the engine policy


def test_a3_engine_only_on_labelled_subset(setup, tmp_path):
    path = budget_labels(setup["labels"])
    info = index.subset_index(setup["train"], path, tmp_path / "subset")
    subset = np.load(tmp_path / "subset" / "samples.npy")
    assert info["n_samples"] == len(subset) == len(np.unique(subset["ply"]))
    assert np.isin(subset["ply"], np.load(path)["ply"]).all()

    cfg = arm_config(
        setup, engine_policy="best", train=tmp_path / "subset", loss={"policy_weight": 0, "value_weight": 0}
    )
    trainer = sl.Trainer(cfg, tmp_path / "run", log=lambda *_: None)
    before = trainer.validate()["engine_sf_agreement"]
    assert trainer.train() == "done"
    train = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    last = [x for x in train if x["kind"] == "train"][-1]
    assert last["labelled"] == 1.0 and "policy_loss" not in last
    assert trainer.validate()["engine_sf_agreement"] > before


def test_players_use_the_engine_source_in_strength_mode(setup, tmp_path):
    sl.Trainer(arm_config(setup, engine_policy="best"), tmp_path, log=lambda *_: None).train(max_steps=2)
    net = Net(tmp_path, "cpu")
    assert net.engine_policy and net.engine_value
    strength = Player(net, PlayerConfig(nodes=1))
    assert strength.source() == ENGINE and strength.value_head() == "engine"
    target = Player(net, PlayerConfig(limit_strength=True, elo=1200, nodes=1))
    assert target.source() == HUMAN and target.value_head() == "human"
    assert Player(net, PlayerConfig(source="human")).source() == HUMAN
    _, wdl = net.evaluate_board(chess.Board(), 3000, 3000, ENGINE, "engine")
    assert np.isclose(wdl.sum(), 1.0, atol=1e-5) and (wdl >= -1e-6).all()
    choice = Player(net, PlayerConfig(nodes=16)).choose(chess.Board())
    assert choice.nodes >= 16
