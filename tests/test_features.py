import random

import chess
import chess_time_core
import numpy as np
import pytest
import torch
from pgn_helpers import random_game, to_pgn

from chess_time.data import features as F
from chess_time.data import format as fmt
from chess_time.data.dataset import PackedData

PIECES = [chess.Piece(t, c) for c in (chess.WHITE, chess.BLACK) for t in chess.PIECE_TYPES]


def pack(games: list[list[chess.Move]], tmp_path) -> PackedData:
    """Writes one shard for the given games and opens it."""
    texts = [to_pgn(m, {}).split("\n\n", 1)[1] for m in games]
    plies, offsets, ok = chess_time_core.pack_movetexts(texts, 1)
    assert ok.all()
    g = np.zeros(len(games), dtype=fmt.GAME_DTYPE)
    g["ply_start"], g["n_plies"] = offsets[:-1], np.diff(offsets)
    g["white_elo"], g["black_elo"], g["result"] = 1500, 1700, 1
    np.save(tmp_path / "plies.npy", plies)
    np.save(tmp_path / "games.npy", g)
    return PackedData([{"path": str(tmp_path)}])


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    rng = random.Random(99)
    games = [random_game(rng, max_plies=80) for _ in range(60)]
    data = pack(games, tmp_path_factory.mktemp("shard"))
    boards = []
    for moves in games:
        board = chess.Board()
        for move in moves:
            boards.append((board.copy(), move))
            board.push(move)
    return data, boards


def test_features_match_python_chess(sample):
    data, boards = sample
    idx = np.arange(len(boards))
    raw = {k: torch.from_numpy(v) for k, v in data.gather(idx).items()}
    batch = F.make_batch(raw)
    assert batch.features.shape == (len(boards), 64, F.N_FEATURES)
    for i, (board, move) in enumerate(boards):
        canon = board if board.turn == chess.WHITE else board.mirror()
        x = batch.features[i]
        for sq in range(64):
            piece = canon.piece_at(sq)
            expected = np.zeros(12)
            if piece is not None:
                expected[PIECES.index(piece)] = 1
            assert np.array_equal(x[sq, :12].numpy(), expected)
        castling = [
            canon.has_kingside_castling_rights(chess.WHITE),
            canon.has_queenside_castling_rights(chess.WHITE),
            canon.has_kingside_castling_rights(chess.BLACK),
            canon.has_queenside_castling_rights(chess.BLACK),
        ]
        assert x[0, 104:108].tolist() == [float(c) for c in castling]
        ep = canon.ep_square if canon.has_legal_en_passant() else None
        assert torch.nonzero(x[:, 108]).flatten().tolist() == ([ep] if ep is not None else [])
        assert x[0, 109].item() == pytest.approx(board.halfmove_clock / 100)
        action = int(batch.policy[i])
        assert F.move_to_action(move, board.turn) == action
        assert F.action_to_move(action, board) == move
        assert F.legal_mask(board)[action]
        assert int(batch.self_elo[i]) == (1500 if board.turn == chess.WHITE else 1700)
        assert int(batch.wdl[i]) == (0 if board.turn == chess.WHITE else 2)


def test_history_is_padded_with_the_first_position(sample):
    data, _ = sample
    raw = data.gather(np.array([0, 3]))
    assert raw["hist_len"].tolist() == [1, 4]
    assert all((raw["plies"][0, k] == raw["plies"][0, 0]).all() for k in range(8))
    assert (raw["plies"][1, 5] == raw["plies"][1, 3]).all()


def test_repetition_flags(tmp_path):
    board = chess.Board()
    moves = [board.parse_san(s) for s in []]
    for san in ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6"]:
        moves.append(board.push_san(san))
    data = pack([moves], tmp_path)
    raw = {k: torch.from_numpy(v) for k, v in data.gather(np.array([4, 5, 3])).items()}
    rep = F.make_batch(raw).features[:, 0, 96:104]
    # Ply 4 (after Nf3 Nf6 Ng1 Ng8) is the start position again: flag on the current position.
    assert rep[0].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    assert rep[1].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]  # ply 5 repeats ply 1; ply 4 repeats ply 0
    assert rep[2].sum() == 0


def test_underpromotion_actions():
    board = chess.Board("8/P6k/8/8/8/8/6p1/K7 w - - 0 1")
    for b in (board, chess.Board("8/P6k/8/8/8/8/6p1/K7 b - - 0 1")):
        mask = F.legal_mask(b)
        for move in b.legal_moves:
            assert F.action_to_move(F.move_to_action(move, b.turn), b) == move
        assert mask.sum() == b.legal_moves.count()
