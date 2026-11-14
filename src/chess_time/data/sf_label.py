"""Stockfish labels for a subset of training positions (the "+SF" arms of the RQ1 ablation).

Positions are the index's distinct positions in a seeded random order (`label_order`), so the
first N form a random subset spread evenly over the training stream, and smaller label budgets are
nested in larger ones. Labels are keyed by the index's global ply numbers and written in resumable
chunks:

    data/labels/<name>/chunk-00000.npy   LABEL_DTYPE
    data/labels/<name>/meta.json         engine, nodes, multipv, index

CPU only. Each worker process runs one single-threaded Stockfish.
"""

import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine
import numpy as np

from chess_time.data import format as fmt

TOP_K = 4
LABEL_DTYPE = np.dtype(
    [
        ("ply", "<u8"),
        ("best", "<u2"),  # packed move (format.encode_move), absolute squares
        ("cp", "<i2"),  # White's view, mates as +-(MATE_BASE - n)
        ("wdl", "<u2", (3,)),  # White's win/draw/loss, permille
        ("depth", "u1"),
        ("topk_move", "<u2", (TOP_K,)),  # MultiPV moves (0 = none)
        ("topk_cp", "<i2", (TOP_K,)),  # their scores, side-to-move view
    ]
)


@dataclass
class LabelConfig:
    stockfish: str = "tools/stockfish"
    nodes: int = 5000
    multipv: int = 1  # >1 fills topk_* (costs extra search)
    workers: int = 6
    chunk: int = 100_000
    nice: int = 10
    seed: int = 0  # order in which positions get labelled (fixed, so labelling can resume)


_engine: chess.engine.SimpleEngine | None = None
_cfg: LabelConfig | None = None


def _init_worker(cfg: LabelConfig) -> None:
    global _engine, _cfg
    if cfg.nice:
        os.nice(cfg.nice)
    _cfg = cfg
    _engine = chess.engine.SimpleEngine.popen_uci(cfg.stockfish)
    _engine.configure({"Threads": 1, "Hash": 16, "UCI_ShowWDL": True})


def _score(score: chess.engine.PovScore, pov: chess.Color) -> int:
    value = score.pov(pov).score(mate_score=fmt.MATE_BASE)
    return int(np.clip(value, -fmt.MATE_BASE, fmt.MATE_BASE))


def _label(task: tuple[np.ndarray, list[str]]) -> np.ndarray:
    plies, fens = task
    out = np.zeros(len(plies), dtype=LABEL_DTYPE)
    out["ply"] = plies
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        infos = _engine.analyse(board, chess.engine.Limit(nodes=_cfg.nodes), multipv=_cfg.multipv)
        best = infos[0]
        out["best"][i] = fmt.encode_move(best["pv"][0])
        out["cp"][i] = _score(best["score"], chess.WHITE)
        wdl = best.get("wdl") or best["score"].wdl()
        out["wdl"][i] = tuple(wdl.white())
        out["depth"][i] = min(best.get("depth", 0), 255)
        if _cfg.multipv > 1:
            for k, info in enumerate(infos[:TOP_K]):
                out["topk_move"][i, k] = fmt.encode_move(info["pv"][0])
                out["topk_cp"][i, k] = _score(info["score"], board.turn)
    return out


def label_order(index, seed: int = 0) -> np.ndarray:
    """The index's distinct positions (global plies) in a seeded random order.

    Not the index's own order: batches are contiguous slices of the pre-shuffled index, so its first
    N positions would all land in the same batches instead of spreading over every batch."""
    plies = np.unique(np.asarray(index.samples["ply"]))
    return plies[np.random.default_rng(seed).permutation(len(plies))]


def label_index(index_dir: Path, out_dir: Path, max_positions: int, cfg: LabelConfig, log=print) -> int:
    # Imported here so that worker processes (which import this module) do not load torch.
    from chess_time.data.dataset import PackedData, SampleIndex

    index = SampleIndex(index_dir)
    plies = label_order(index, cfg.seed)[:max_positions]
    data = PackedData(index.info["shards"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"index": str(index_dir), "positions": len(plies), "config": asdict(cfg)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    n_chunks = (len(plies) + cfg.chunk - 1) // cfg.chunk
    done = 0
    ctx = mp.get_context("forkserver")
    with ctx.Pool(cfg.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        for c in range(n_chunks):
            path = out_dir / f"chunk-{c:05d}.npy"
            chunk = plies[c * cfg.chunk : (c + 1) * cfg.chunk]
            if path.exists():
                done += len(chunk)
                continue
            started = time.time()
            fens = [fmt.to_fen(r) for r in data.rows(chunk)]
            step = max(1, min(256, len(chunk) // (4 * cfg.workers)))
            tasks = [(chunk[i : i + step], fens[i : i + step]) for i in range(0, len(chunk), step)]
            labels = np.concatenate(list(pool.imap(_label, tasks)))
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, labels)
            os.replace(tmp, path)
            done += len(chunk)
            rate = len(chunk) / (time.time() - started)
            log(f"labels {out_dir.name}: chunk {c + 1}/{n_chunks}, {done:,} positions, {rate:,.0f}/s")
    return done


def load_labels(out_dir: Path) -> np.ndarray:
    chunks = sorted(Path(out_dir).glob("chunk-*.npy"))
    return np.concatenate([np.load(c) for c in chunks]) if chunks else np.zeros(0, LABEL_DTYPE)


def budget_labels(label_dir: Path, n: int | None = None) -> Path:
    """The first `n` labels (all if None), sorted by ply for lookups, cached as sorted-<n>.npy.

    Labels are written in the index's pre-shuffled order, so the first n are a random subset and
    smaller budgets are nested in larger ones. The file is memory-mapped by the data workers.
    """
    label_dir = Path(label_dir)
    labels = None
    if n is None:
        labels = load_labels(label_dir)
        n = len(labels)
    path = label_dir / f"sorted-{n}.npy"
    if path.exists():
        return path
    labels = load_labels(label_dir) if labels is None else labels
    if len(labels) < n:
        raise ValueError(f"{label_dir} has {len(labels):,} labels, fewer than the budget of {n:,}")
    chosen = np.sort(labels[:n], order="ply")
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, chosen)
    os.replace(tmp, path)
    return path
