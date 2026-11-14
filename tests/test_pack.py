import random

import chess
import chess_time_core
import numpy as np
import pytest
from pgn_helpers import clock_after, random_game, to_pgn

from chess_time.data import format as fmt


def movetext(pgn: str) -> str:
    return pgn.split("\n\n", 1)[1]


def expected_eval(text: str) -> int:
    if text.startswith("#"):
        n = int(text[1:])
        return fmt.MATE_BASE - abs(n) if n > 0 else -(fmt.MATE_BASE - abs(n))
    return round(float(text) * 100)


@pytest.fixture(scope="module")
def games():
    rng = random.Random(1234)
    return [random_game(rng) for _ in range(300)]


def test_rust_packer_matches_python_chess(games):
    from pgn_helpers import eval_after

    texts = [movetext(to_pgn(moves, {})) for moves in games]
    plies, offsets, ok = chess_time_core.pack_movetexts(texts, 2)
    assert ok.all()
    assert plies.shape == (sum(len(m) for m in games), fmt.PLY_BYTES)
    seen = {"castling": 0, "ep": 0, "promotion": 0}
    for g, moves in enumerate(games):
        board = chess.Board()
        for ply, move in enumerate(moves):
            rec = plies[offsets[g] + ply]
            assert fmt.to_fen(rec).split()[:5] == board.fen().split()[:5]
            assert fmt.decode_move(int(fmt.moves(rec))) == move
            clock = int(fmt.clocks(rec))
            assert clock == (clock_after(ply - 2) if ply >= 2 else fmt.CLOCK_UNKNOWN)
            ev = int(fmt.evals(rec))
            assert ev == (expected_eval(eval_after(ply - 1)) if ply >= 1 else fmt.EVAL_NONE)
            seen["castling"] += board.is_castling(move)
            seen["ep"] += board.is_en_passant(move)
            seen["promotion"] += move.promotion is not None
            board.push(move)
    assert all(v > 10 for v in seen.values()), seen


def test_encode_fen_matches_python_side():
    fen = "r3k2r/pp1n1ppp/8/2pP4/8/8/PPP2PPP/R3K2R w KQkq c6 0 12"
    rec = np.frombuffer(chess_time_core.encode_fen(fen), dtype=np.uint8)
    assert fmt.to_fen(rec).split()[:5] == chess.Board(fen).fen().split()[:5]


def test_move_codec_roundtrip():
    for move in chess.Board("8/P6k/8/8/8/8/6p1/K7 w - - 0 1").legal_moves:
        assert fmt.decode_move(fmt.encode_move(move)) == move
