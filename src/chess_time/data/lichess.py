"""Lichess monthly dumps → packed shards.

The official dump (https://database.lichess.org) is streamed through `curl` straight into the
Rust reader, so no raw file ever touches the disk. Games are filtered on their headers, capped per
rating bin, packed into ply records and written as shards:

    data/packed/<YYYY-MM>/part-00000/{plies.npy, games.npy, meta.json}

Every shard records how many source games had been consumed when it was written, so an interrupted
month resumes after the last shard.
"""

import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chess_time_core
import numpy as np

from chess_time.data.format import GAME_DTYPE, PLY_BYTES

DB_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
N_BINS = 22
BIN_LABELS = ["<600"] + [f"{600 + 100 * i}" for i in range(20)] + ["2600+"]
SCHEMA_VERSION = 1


def rating_bin(avg_elo: np.ndarray) -> np.ndarray:
    """22 bins: <600, 600-699, ..., 2500-2599, >=2600."""
    return np.clip((np.asarray(avg_elo, dtype=np.int32) - 500) // 100, 0, N_BINS - 1).astype(np.uint8)


def game_bins(games: np.ndarray) -> np.ndarray:
    return rating_bin((games["white_elo"].astype(np.int32) + games["black_elo"]) // 2)


@dataclass
class FetchConfig:
    event_prefixes: list[str] = field(default_factory=lambda: ["Rated Blitz"])
    time_controls: list[str] = field(default_factory=lambda: ["180+0", "180+1", "180+2", "300+0", "300+3"])
    terminations: list[str] = field(default_factory=lambda: ["Normal", "Time forfeit"])
    skip_bots: bool = True
    bin_cap: int = 250_000  # max kept games per rating bin and month
    only_bins: list[int] | None = None  # e.g. [19, 20, 21] to collect only high-rated games
    min_plies: int = 10
    batch_games: int = 200_000  # source games read per batch
    shard_games: int = 500_000  # kept games per shard (approximate)
    threads: int = 0  # packing threads, 0 = all cores
    min_free_gb: float = 20.0
    max_source_games: int | None = None  # stop early (smoke tests)


@dataclass
class MonthState:
    consumed: int = 0  # source games consumed by written shards
    bin_counts: np.ndarray = field(default_factory=lambda: np.zeros(N_BINS, dtype=np.int64))
    n_shards: int = 0
    done: bool = False


def load_month_state(month_dir: Path) -> MonthState:
    state = MonthState(done=(month_dir / "done.json").exists())
    for meta_path in sorted(month_dir.glob("part-*/meta.json")):
        meta = json.loads(meta_path.read_text())
        state.consumed = max(state.consumed, meta["source_games_consumed"])
        state.bin_counts += np.asarray(meta["bin_counts"], dtype=np.int64)
        state.n_shards += 1
    return state


def select_games(headers: dict[str, np.ndarray], bin_counts: np.ndarray, cfg: FetchConfig) -> np.ndarray:
    """Indices of games to keep, honouring the per-bin caps (first come, first kept)."""
    bins = rating_bin((headers["white_elo"].astype(np.int32) + headers["black_elo"]) // 2)
    remaining = np.maximum(cfg.bin_cap - bin_counts, 0)
    if cfg.only_bins is not None:
        mask = np.zeros(N_BINS, dtype=bool)
        mask[cfg.only_bins] = True
        remaining = np.where(mask, remaining, 0)
    keep = [np.flatnonzero(bins == b)[: remaining[b]] for b in range(N_BINS) if remaining[b] > 0]
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, dtype=np.int64)


def caps_full(bin_counts: np.ndarray, cfg: FetchConfig) -> bool:
    bins = range(N_BINS) if cfg.only_bins is None else cfg.only_bins
    return all(bin_counts[b] >= cfg.bin_cap for b in bins)


def build_games(
    headers: dict[str, np.ndarray],
    keep: np.ndarray,
    plies: np.ndarray,
    offsets: np.ndarray,
    ok: np.ndarray,
    min_plies: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drops unparsable and short games; returns (games, plies) with shard-local ply_start = 0-based."""
    n = np.diff(offsets).astype(np.int64)
    valid = ok & (n >= min_plies)
    plies = plies[np.repeat(valid, n)]
    n_valid = n[valid]
    games = np.zeros(int(valid.sum()), dtype=GAME_DTYPE)
    games["ply_start"] = np.concatenate([[0], np.cumsum(n_valid)[:-1]]) if len(n_valid) else []
    games["n_plies"] = n_valid
    for name in ("white_elo", "black_elo", "tc_base", "tc_inc", "result", "termination", "month"):
        games[name] = headers[name][keep][valid]
    return games, plies


def write_shard(
    month_dir: Path, part: int, pieces: list[tuple[np.ndarray, np.ndarray]], consumed: int, cfg: FetchConfig
) -> dict:
    games = np.concatenate([g for g, _ in pieces])
    plies = np.concatenate([p for _, p in pieces]) if pieces else np.zeros((0, PLY_BYTES), np.uint8)
    starts = np.cumsum([0] + [len(p) for _, p in pieces[:-1]])
    games["ply_start"] += np.repeat(starts, [len(g) for g, _ in pieces]).astype(np.uint64)
    free_gb = shutil.disk_usage(month_dir.parent).free / 1e9
    if free_gb < cfg.min_free_gb:
        raise RuntimeError(f"only {free_gb:.1f} GB free (min_free_gb={cfg.min_free_gb}); not writing shard")
    final = month_dir / f"part-{part:05d}"
    tmp = month_dir / f".part-{part:05d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "plies.npy", plies)
    np.save(tmp / "games.npy", games)
    meta = {
        "schema": SCHEMA_VERSION,
        "month": month_dir.name,
        "part": part,
        "n_games": len(games),
        "n_plies": len(plies),
        "bin_counts": np.bincount(game_bins(games), minlength=N_BINS).tolist(),
        "source_games_consumed": consumed,
        "filter": asdict(cfg),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
    tmp.rename(final)
    return meta


def fetch_month(
    month: str, out_root: Path, cfg: FetchConfig, source: str | None = None, log=print
) -> MonthState:
    """Streams one month (or a local `source` PGN file) into shards under `out_root/month`."""
    month_dir = out_root / month
    month_dir.mkdir(parents=True, exist_ok=True)
    state = load_month_state(month_dir)
    if state.done:
        log(f"{month}: already complete ({state.n_shards} shards)")
        return state
    if caps_full(state.bin_counts, cfg):
        (month_dir / "done.json").write_text(json.dumps({"reason": "caps"}))
        state.done = True
        return state

    proc = None
    if source is None:
        proc = subprocess.Popen(["curl", "-sSfL", DB_URL.format(month=month)], stdout=subprocess.PIPE)
        path, zstd = f"/dev/fd/{proc.stdout.fileno()}", True
    else:
        path, zstd = source, source.endswith(".zst")
    reader = chess_time_core.PgnBatchReader(
        path, cfg.event_prefixes, cfg.time_controls, cfg.terminations, cfg.skip_bots, zstd
    )
    if state.consumed:
        log(f"{month}: resuming after {state.consumed:,} source games")
        reader.skip(state.consumed)

    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    consumed = state.consumed  # source games covered by `pieces` plus written shards
    finished, stopped_early = False, False
    started = time.time()
    try:
        while True:
            if caps_full(state.bin_counts, cfg):
                finished = stopped_early = True
                break
            n = cfg.batch_games
            if cfg.max_source_games is not None:
                n = min(n, cfg.max_source_games - reader.games_seen)
                if n <= 0:
                    stopped_early = True
                    break
            headers, movetexts, read = reader.next_batch(n)
            if read == 0:
                finished = True
                break
            keep = select_games(headers, state.bin_counts, cfg)
            if keep.size:
                plies, offsets, ok = chess_time_core.pack_movetexts([movetexts[i] for i in keep], cfg.threads)
                games, plies = build_games(headers, keep, plies, offsets, ok, cfg.min_plies)
                state.bin_counts += np.bincount(game_bins(games), minlength=N_BINS)
                pieces.append((games, plies))
            consumed = reader.games_seen
            if sum(len(g) for g, _ in pieces) >= cfg.shard_games:
                meta = write_shard(month_dir, state.n_shards, pieces, consumed, cfg)
                state.n_shards, state.consumed, pieces = state.n_shards + 1, consumed, []
                log(f"{month}: shard {meta['part']} ({meta['n_games']:,} games), {consumed:,} source games")
    finally:
        if pieces:
            write_shard(month_dir, state.n_shards, pieces, consumed, cfg)
            state.n_shards, state.consumed = state.n_shards + 1, consumed
        if proc is not None:
            if stopped_early or not finished:
                proc.kill()
            returncode = proc.wait()
            proc.stdout.close()
            if finished and not stopped_early and returncode != 0:
                raise RuntimeError(f"curl failed with exit code {returncode}; month {month} is incomplete")

    if finished:
        (month_dir / "done.json").write_text(json.dumps({"source_games": consumed}))
        state.done = True
    log(
        f"{month}: {int(state.bin_counts.sum()):,} games kept from {consumed:,} source games "
        f"in {time.time() - started:.0f}s ({'complete' if state.done else 'partial'})"
    )
    return state


def shard_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/part-*/meta.json"))


def stats(root: Path) -> dict:
    """Totals over all shards under `root`."""
    bins = np.zeros(N_BINS, dtype=np.int64)
    n_games = n_plies = size = 0
    months = set()
    for d in shard_dirs(root):
        meta = json.loads((d / "meta.json").read_text())
        bins += meta["bin_counts"]
        n_games += meta["n_games"]
        n_plies += meta["n_plies"]
        size += sum(f.stat().st_size for f in d.iterdir())
        months.add(meta["month"])
    return {
        "months": sorted(months),
        "games": n_games,
        "plies": n_plies,
        "gigabytes": round(size / 1e9, 2),
        "bin_counts": bins.tolist(),
    }
