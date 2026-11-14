"""Deterministic batch stream over a sample index.

Batch `b` is a pure function of (index, seed, batch_size, b), so a run resumes exactly by
restarting the stream at the number of batches already consumed. Samples are stored pre-shuffled;
each epoch visits batch-sized chunks in a fresh random order with a random rotation, so batch
composition also changes between epochs. DataLoader workers take batches b ≡ k (mod W), which the
DataLoader returns in order.
"""

import json
from pathlib import Path

import numpy as np
import torch

from chess_time.data.format import PLY_BYTES
from chess_time.data.lichess import rating_bin

HISTORY = 8


class PackedData:
    """Read access to the shards of an index, addressed by global ply number."""

    def __init__(self, shards: list[dict]):
        self.plies = [np.load(Path(s["path"]) / "plies.npy", mmap_mode="r") for s in shards]
        self.shard_start = np.cumsum([0] + [len(p) for p in self.plies]).astype(np.int64)
        games = []
        for p, s in zip(self.shard_start[:-1], shards, strict=True):
            g = np.load(Path(s["path"]) / "games.npy")
            g["ply_start"] += np.uint64(p)
            games.append(g)
        self.games = np.concatenate(games)
        self.game_start = self.games["ply_start"].astype(np.int64)

    def rows(self, ply: np.ndarray) -> np.ndarray:
        ply = np.asarray(ply, dtype=np.int64)  # uint64 - int64 would silently become float64
        out = np.empty((len(ply), PLY_BYTES), dtype=np.uint8)
        shard = np.searchsorted(self.shard_start, ply, side="right") - 1
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self.plies[s][ply[sel] - self.shard_start[s]]
        return out

    def gather(self, ply: np.ndarray, history: int = HISTORY) -> dict[str, np.ndarray]:
        """Current + previous positions (earliest repeated when the game is shorter)."""
        ply = ply.astype(np.int64)
        game = np.searchsorted(self.game_start, ply, side="right") - 1
        start = self.game_start[game]
        hist = np.maximum(ply[:, None] - np.arange(history)[None, :], start[:, None])
        g = self.games[game]
        return {
            "plies": self.rows(hist.ravel()).reshape(len(ply), history, PLY_BYTES),
            "hist_len": np.minimum(ply - start + 1, history).astype(np.int64),
            "white_elo": g["white_elo"].astype(np.int64),
            "black_elo": g["black_elo"].astype(np.int64),
            "result": g["result"].astype(np.int64),
            "tc_base": g["tc_base"].astype(np.int64),
            "tc_inc": g["tc_inc"].astype(np.int64),
            "bin": rating_bin((g["white_elo"].astype(np.int32) + g["black_elo"]) // 2).astype(np.int64),
        }


class SampleIndex:
    def __init__(self, index_dir: Path):
        self.dir = Path(index_dir)
        self.info = json.loads((self.dir / "index.json").read_text())
        self.samples = np.load(self.dir / "samples.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.samples)


def batch_samples(n: int, batch_size: int, seed: int, b: int) -> np.ndarray:
    """Positions in the sample array that make up global batch `b`."""
    per_epoch = n // batch_size
    if per_epoch == 0:
        raise ValueError(f"index has {n} samples, fewer than one batch of {batch_size}")
    epoch, j = divmod(b, per_epoch)
    rng = np.random.default_rng([seed, epoch])
    chunk = rng.permutation(per_epoch)[j]
    shift = int(rng.integers(batch_size)) if epoch > 0 else 0
    return (chunk * batch_size + shift + np.arange(batch_size)) % n


class BatchStream(torch.utils.data.IterableDataset):
    def __init__(
        self,
        index_dir: Path,
        batch_size: int,
        seed: int,
        start_batch: int = 0,
        stop_batch: int | None = None,
        history: int = HISTORY,
    ):
        self.index_dir = Path(index_dir)
        self.batch_size, self.seed, self.history = batch_size, seed, history
        self.start_batch, self.stop_batch = start_batch, stop_batch
        self._index: SampleIndex | None = None
        self._data: PackedData | None = None

    def _open(self):
        if self._index is None:
            self._index = SampleIndex(self.index_dir)
            self._data = PackedData(self._index.info["shards"])

    def batch(self, b: int) -> dict[str, torch.Tensor]:
        self._open()
        sel = batch_samples(len(self._index), self.batch_size, self.seed, b)
        raw = self._data.gather(self._index.samples["ply"][np.sort(sel)], self.history)
        out = {k: torch.from_numpy(v) for k, v in raw.items()}
        out["batch_index"] = torch.tensor(b)
        return out

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        b = self.start_batch + worker
        while self.stop_batch is None or b < self.stop_batch:
            yield self.batch(b)
            b += workers


def make_loader(stream: BatchStream, workers: int, pin_memory: bool = False) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        stream,
        batch_size=None,
        num_workers=workers,
        pin_memory=pin_memory,
        prefetch_factor=4 if workers else None,
        persistent_workers=False,
        # fork() from a process that already runs torch threads can deadlock.
        multiprocessing_context="forkserver" if workers else None,
    )
