import random
from pathlib import Path

import numpy as np
import pytest
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import format as fmt
from chess_time.data import index, lichess
from chess_time.data.dataset import PackedData, SampleIndex
from chess_time.ops.bench import bench_gpu

STOCKFISH = Path(__file__).parents[1] / "tools" / "stockfish"


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = random.Random(21)
    pgn = root / "sample.pgn"
    pgn.write_text("\n\n".join(to_pgn(random_game(rng, 40), blitz_headers(rng)) for _ in range(30)) + "\n")
    lichess.fetch_month(
        "2026-10", root / "packed", lichess.FetchConfig(threads=1, min_free_gb=0), source=str(pgn), log=print
    )
    index.build_index([root / "packed"], ["2026-10"], root / "index", index.IndexConfig(seed=2))
    return root / "index"


@pytest.mark.skipif(not STOCKFISH.exists(), reason="run scripts/fetch_tools.sh first")
def test_stockfish_labels(index_dir, tmp_path):
    from chess_time.data.sf_label import LabelConfig, label_index, load_labels

    cfg = LabelConfig(stockfish=str(STOCKFISH), nodes=200, multipv=2, workers=2, chunk=8, nice=0)
    assert label_index(index_dir, tmp_path, 20, cfg, log=lambda *_: None) == 20
    assert label_index(index_dir, tmp_path, 20, cfg, log=lambda *_: None) == 20  # resumes: nothing to do
    labels = load_labels(tmp_path)
    assert len(labels) == 20 and len(np.unique(labels["ply"])) == 20
    data = PackedData(SampleIndex(index_dir).info["shards"])
    for label, rec in zip(labels, data.rows(labels["ply"]), strict=True):
        board = fmt.to_board(rec)
        assert fmt.decode_move(int(label["best"])) in board.legal_moves
        assert fmt.decode_move(int(label["topk_move"][0])) == fmt.decode_move(int(label["best"]))
        assert label["wdl"].sum() == 1000


def test_bench_gpu_quick_on_cpu(tmp_path):
    results = bench_gpu("cpu", quick=True, out_dir=tmp_path, log=lambda *_: None)
    assert results["train"][0]["positions_per_s"] > 0
    assert list(tmp_path.glob("gpu-*-quick.json"))
