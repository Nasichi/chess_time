import random

import numpy as np
import pytest
import torch
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import dataset, index, lichess


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = random.Random(3)
    pgn = root / "sample.pgn"
    pgn.write_text("\n\n".join(to_pgn(random_game(rng, 70), blitz_headers(rng)) for _ in range(200)) + "\n")
    cfg = lichess.FetchConfig(batch_games=50, shard_games=60, threads=1, min_free_gb=0)
    lichess.fetch_month("2026-10", root / "packed", cfg, source=str(pgn), log=lambda *_: None)
    out = root / "index"
    index.build_index([root / "packed"], ["2026-10"], out, index.IndexConfig(max_per_game=8, seed=1))
    return out


def test_index_samples_respect_limits(index_dir):
    info = dataset.SampleIndex(index_dir).info
    assert len(info["shards"]) >= 2
    raw, counts = np.array(info["raw_bin_counts"]), np.array(info["bin_counts"])
    target = np.median(raw[raw > 0])
    assert (counts <= np.minimum(target, raw * 4)).all()  # balance target and max_upsample
    data = dataset.PackedData(info["shards"])
    samples = np.load(index_dir / "samples.npy")
    unique_plies = np.unique(samples["ply"].astype(np.int64))
    game = np.searchsorted(data.game_start, unique_plies, side="right") - 1
    assert np.unique(game, return_counts=True)[1].max() <= 8  # max_per_game distinct positions


def test_batches_are_deterministic_and_resumable(index_dir):
    full = list(dataset.BatchStream(index_dir, 32, seed=5, stop_batch=12))
    resumed = list(dataset.BatchStream(index_dir, 32, seed=5, start_batch=7, stop_batch=12))
    for a, b in zip(full[7:], resumed, strict=True):
        assert torch.equal(a["plies"], b["plies"]) and a["batch_index"] == b["batch_index"]
    other_seed = next(iter(dataset.BatchStream(index_dir, 32, seed=6, stop_batch=1)))
    assert not torch.equal(full[0]["plies"], other_seed["plies"])


def test_workers_preserve_order(index_dir):
    stream = dataset.BatchStream(index_dir, 32, seed=5, stop_batch=10)
    single = [b["batch_index"].item() for b in dataset.make_loader(stream, workers=0)]
    multi = list(dataset.make_loader(dataset.BatchStream(index_dir, 32, seed=5, stop_batch=10), workers=3))
    assert single == [b["batch_index"].item() for b in multi] == list(range(10))
    direct = dataset.BatchStream(index_dir, 32, seed=5).batch(4)
    assert torch.equal(multi[4]["plies"], direct["plies"])


def test_epochs_cover_samples_with_new_grouping():
    n, bs = 1000, 64
    per_epoch = n // bs
    epoch0 = np.concatenate([dataset.batch_samples(n, bs, 0, b) for b in range(per_epoch)])
    assert len(np.unique(epoch0)) == per_epoch * bs
    first_epoch1 = dataset.batch_samples(n, bs, 0, per_epoch)
    assert not any(
        np.array_equal(np.sort(first_epoch1), np.sort(dataset.batch_samples(n, bs, 0, b)))
        for b in range(per_epoch)
    )
