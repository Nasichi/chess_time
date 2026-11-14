"""Benchmarks: data loader (CPU), Stockfish labelling (CPU) and GPU throughput (run by the user)."""

import time
from pathlib import Path

from chess_time.data import dataset, features


def bench_loader(index_dir: Path, batch_size: int, workers: int, batches: int) -> dict:
    """Positions/s delivered by the loader, with CPU featurization on top (worst case)."""
    stream = dataset.BatchStream(index_dir, batch_size, seed=0, stop_batch=batches)
    loader = dataset.make_loader(stream, workers)
    it = iter(loader)
    next(it)  # exclude worker start-up
    start, n = time.perf_counter(), 0
    for raw in it:
        n += len(raw["plies"])
    load_rate = n / (time.perf_counter() - start)
    raw = stream.batch(0)
    start = time.perf_counter()
    for _ in range(5):
        features.make_batch(raw)
    feat_rate = 5 * batch_size / (time.perf_counter() - start)
    return {"loader_positions_per_s": round(load_rate), "cpu_featurize_positions_per_s": round(feat_rate)}
