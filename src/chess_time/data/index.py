"""Sample index: which (game, ply) positions a training run sees.

An index is a directory with

    samples.npy   structured [("ply", u8), ("bin", u1)] in a pre-shuffled order
    index.json    shard list (defining global ply numbering), config, counts

Global ply numbers concatenate the shards in the order listed in index.json.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from chess_time.data import format as fmt
from chess_time.data.lichess import N_BINS, game_bins, shard_dirs

SAMPLE_DTYPE = np.dtype([("ply", "<u8"), ("bin", "u1")])


@dataclass
class IndexConfig:
    max_per_game: int = 32
    clock_cutoff: int = 30  # drop positions where the mover has less time left (seconds)
    balance: bool = True  # resample rating bins to equal size
    samples_per_bin: int | None = None  # balance target; default = median of non-empty bins
    max_upsample: float = 4.0  # never repeat a bin's samples more than this on average
    max_samples: int | None = None  # cap the total (e.g. for validation sets)
    seed: int = 0


def candidate_samples(games: np.ndarray, plies: np.ndarray, cfg: IndexConfig, rng) -> np.ndarray:
    """Shard-local ply numbers of the sampled positions (≤ max_per_game per game)."""
    n = games["n_plies"].astype(np.int64)
    game_of_ply = np.repeat(np.arange(len(games)), n)
    clock = fmt.clocks(plies)
    ok = (clock >= cfg.clock_cutoff) | (clock == fmt.CLOCK_UNKNOWN)
    plies_ok = np.flatnonzero(ok)
    # Random priority per ply; keep the max_per_game best per game.
    priority = rng.random(len(plies_ok))
    order = np.lexsort((priority, game_of_ply[plies_ok]))
    sorted_games = game_of_ply[plies_ok][order]
    first = np.searchsorted(sorted_games, sorted_games, side="left")
    rank = np.arange(len(order)) - first
    return np.sort(plies_ok[order[rank < cfg.max_per_game]])


def build_index(roots: list[Path], months: list[str], out_dir: Path, cfg: IndexConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    dirs = [d for root in roots for d in shard_dirs(root) if d.parent.name in months]
    if not dirs:
        raise ValueError(f"no shards for months {months} under {roots}")
    samples, offset, shards = [], 0, []
    for d in dirs:
        games = np.load(d / "games.npy")
        plies = np.load(d / "plies.npy", mmap_mode="r")
        local = candidate_samples(games, plies, cfg, rng)
        game_of = np.searchsorted(games["ply_start"].astype(np.int64), local, side="right") - 1
        s = np.zeros(len(local), dtype=SAMPLE_DTYPE)
        s["ply"] = local + offset
        s["bin"] = game_bins(games)[game_of]
        samples.append(s)
        shards.append({"path": str(d), "plies": len(plies), "games": len(games)})
        offset += len(plies)
    samples = np.concatenate(samples)
    raw_counts = np.bincount(samples["bin"], minlength=N_BINS)

    if cfg.balance:
        nonzero = raw_counts[raw_counts > 0]
        target = cfg.samples_per_bin or int(np.median(nonzero))
        parts = []
        for b in np.flatnonzero(raw_counts):
            members = samples[samples["bin"] == b]
            take = int(min(target, len(members) * cfg.max_upsample))
            parts.append(members[rng.choice(len(members), take, replace=take > len(members))])
        samples = np.concatenate(parts)
    rng.shuffle(samples)
    if cfg.max_samples is not None:
        samples = samples[: cfg.max_samples]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "samples.npy", samples)
    info = {
        "shards": shards,
        "months": months,
        "config": asdict(cfg),
        "n_samples": len(samples),
        "raw_bin_counts": raw_counts.tolist(),
        "bin_counts": np.bincount(samples["bin"], minlength=N_BINS).tolist(),
    }
    (out_dir / "index.json").write_text(json.dumps(info, indent=1))
    return info


def subset_index(src_dir: Path, labels_path: Path, out_dir: Path, seed: int = 0) -> dict:
    """An index of only the labelled positions of `src_dir` (engine-only arm A3), one sample each.

    Keeps the source's shard list, so global ply numbers and labels stay valid."""
    info = json.loads((Path(src_dir) / "index.json").read_text())
    samples = np.load(Path(src_dir) / "samples.npy")
    labelled = np.load(labels_path, mmap_mode="r")["ply"]
    _, first = np.unique(samples["ply"], return_index=True)
    unique = samples[first]
    keep = unique[np.isin(unique["ply"], labelled)]
    np.random.default_rng(seed).shuffle(keep)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "samples.npy", keep)
    out = {
        "shards": info["shards"],
        "months": info["months"],
        "config": {"subset_of": str(src_dir), "labels": str(labels_path), "seed": seed},
        "n_samples": len(keep),
        "bin_counts": np.bincount(keep["bin"], minlength=N_BINS).tolist(),
    }
    (out_dir / "index.json").write_text(json.dumps(out, indent=1))
    return out
