import random

import numpy as np
import pytest
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import format as fmt
from chess_time.data import lichess


@pytest.fixture(scope="module")
def pgn_file(tmp_path_factory):
    rng = random.Random(7)
    parts = []
    for i in range(120):
        headers = blitz_headers(rng)
        if i % 10 == 0:
            headers["TimeControl"] = "60+0"  # filtered out
        if i % 15 == 0:
            headers["WhiteTitle"] = "BOT"  # filtered out
        parts.append(to_pgn(random_game(rng, max_plies=rng.randint(4, 60)), headers))
    path = tmp_path_factory.mktemp("pgn") / "sample.pgn"
    path.write_text("\n\n".join(parts) + "\n")
    return path


def load_all(month_dir):
    games, plies, offset = [], [], 0
    for d in sorted(month_dir.glob("part-*")):
        g = np.load(d / "games.npy")
        p = np.load(d / "plies.npy")
        assert (g["ply_start"][1:] == g["ply_start"][:-1] + g["n_plies"][:-1]).all()
        assert g["ply_start"][-1] + g["n_plies"][-1] == len(p)
        g["ply_start"] += offset  # shard-local → concatenated
        offset += len(p)
        games.append(g)
        plies.append(p)
    return np.concatenate(games), np.concatenate(plies)


def test_rating_bins():
    assert lichess.rating_bin(np.array([0, 599, 600, 1550, 2599, 2600, 3300])).tolist() == [
        0,
        0,
        1,
        10,
        20,
        21,
        21,
    ]


def test_fetch_from_local_pgn_filters_and_shards(pgn_file, tmp_path):
    cfg = lichess.FetchConfig(batch_games=25, shard_games=30, threads=2, min_free_gb=0)
    state = lichess.fetch_month("2026-10", tmp_path, cfg, source=str(pgn_file), log=lambda *_: None)
    assert state.done
    games, plies = load_all(tmp_path / "2026-10")
    assert state.n_shards >= 2
    assert (games["n_plies"] >= cfg.min_plies).all()
    assert (games["tc_base"] == 180).all() and (games["month"] == 202610).all()
    # Every game starts from the initial position.
    first = plies[games["ply_start"].astype(np.int64)]
    assert all(fmt.to_fen(r).startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq") for r in first)
    assert lichess.stats(tmp_path)["games"] == len(games)


def test_resume_gives_same_result(pgn_file, tmp_path):
    cfg = lichess.FetchConfig(batch_games=20, shard_games=1, threads=1, min_free_gb=0)
    full = tmp_path / "full"
    lichess.fetch_month("2026-10", full, cfg, source=str(pgn_file), log=lambda *_: None)

    partial = tmp_path / "partial"
    cfg_stop = lichess.FetchConfig(**{**cfg.__dict__, "max_source_games": 60})
    quiet = {"source": str(pgn_file), "log": lambda *_: None}
    assert not lichess.fetch_month("2026-10", partial, cfg_stop, **quiet).done
    assert lichess.fetch_month("2026-10", partial, cfg, **quiet).done

    g_full, p_full = load_all(full / "2026-10")
    g_part, p_part = load_all(partial / "2026-10")
    assert np.array_equal(g_full, g_part) and np.array_equal(p_full, p_part)


def test_bin_caps(pgn_file, tmp_path):
    cfg = lichess.FetchConfig(bin_cap=2, threads=1, min_free_gb=0, min_plies=0)
    state = lichess.fetch_month("2026-10", tmp_path, cfg, source=str(pgn_file), log=lambda *_: None)
    assert state.bin_counts.max() <= 2
