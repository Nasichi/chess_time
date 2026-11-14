"""Opening books for engine matches: positions after 8-16 plies of strong human games (plan.md §6).

Each match plays every opening twice with colours swapped, so a slightly unbalanced position costs
nothing in expectation. Optionally, Stockfish drops positions that are already clearly decided.
"""

from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import numpy as np

from chess_time.data import format as fmt
from chess_time.data.lichess import shard_dirs


@dataclass
class BookConfig:
    n: int = 1000
    min_ply: int = 8
    max_ply: int = 16
    min_elo: int = 2000  # average rating of the game
    max_cp: int | None = None  # Stockfish filter: |eval| ≤ max_cp (None = no filter)
    sf_nodes: int = 200_000
    stockfish: str = "tools/stockfish"
    seed: int = 0


def candidates(shards: list[Path], cfg: BookConfig, rng: np.random.Generator) -> list[str]:
    """One random early position per eligible game, as EPD, deduplicated, in random order."""
    seen, out = set(), []
    for shard in shards:
        games = np.load(shard / "games.npy")
        plies = np.load(shard / "plies.npy", mmap_mode="r")
        avg = (games["white_elo"].astype(np.int32) + games["black_elo"]) // 2
        eligible = np.flatnonzero((avg >= cfg.min_elo) & (games["n_plies"] > cfg.max_ply + 1))
        offsets = rng.integers(cfg.min_ply, cfg.max_ply + 1, size=len(eligible))
        for g, k in zip(eligible, offsets, strict=True):
            epd = fmt.to_board(plies[int(games["ply_start"][g]) + int(k)]).epd()
            if epd not in seen:
                seen.add(epd)
                out.append(epd)
    rng.shuffle(out)
    return out


def balanced(epds: list[str], cfg: BookConfig, log=print) -> list[str]:
    kept = []
    with chess.engine.SimpleEngine.popen_uci(cfg.stockfish) as engine:
        for epd in epds:
            if len(kept) >= cfg.n:
                break
            board = chess.Board.from_epd(epd)[0]
            score = engine.analyse(board, chess.engine.Limit(nodes=cfg.sf_nodes))["score"].white()
            if not score.is_mate() and abs(score.score()) <= cfg.max_cp:
                kept.append(epd)
    log(f"book: {len(kept)} of {len(epds)} checked positions within ±{cfg.max_cp} cp")
    return kept


def build_book(packed_root: Path, months: list[str], out: Path, cfg: BookConfig, log=print) -> int:
    shards = [d for d in shard_dirs(packed_root) if d.parent.name in months]
    if not shards:
        raise FileNotFoundError(f"no packed shards for {months} under {packed_root}")
    epds = candidates(shards, cfg, np.random.default_rng(cfg.seed))
    epds = balanced(epds, cfg, log) if cfg.max_cp is not None else epds[: cfg.n]
    if len(epds) < cfg.n:
        log(f"book: only {len(epds)} positions available (asked for {cfg.n})")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{e}\n" for e in epds))
    log(f"book: wrote {len(epds)} positions to {out}")
    return len(epds)
