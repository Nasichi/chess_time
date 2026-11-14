"""Packed ply and game format (mirrors rust/chess_time_core/src/format.rs).

A ply record is 40 bytes describing the position *before* a move:

    bytes 0..32   board: 4-bit piece code per square a1..h8 (low nibble = even square)
    bytes 32..34  move: from | to << 6 | promo << 12 (absolute squares, castling = king two squares)
    bytes 34..36  clock: seconds left for the mover before moving, CLOCK_UNKNOWN if absent
    bytes 36..38  eval: centipawns from White's view, mates +-(MATE_BASE - n), EVAL_NONE if absent
    bytes 38..40  misc: stm | castling KQkq << 1 | (ep file + 1) << 5 | rule50 << 9

Piece codes: 0 empty, 1..6 white P N B R Q K, 7..12 black P N B R Q K.
Promotion codes: 0 none, 1 knight, 2 bishop, 3 rook, 4 queen.
"""

import chess
import numpy as np

PLY_BYTES = 40
CLOCK_UNKNOWN = 0xFFFF
EVAL_NONE = -32768
MATE_BASE = 30000

PIECE_SYMBOLS = ".PNBRQKpnbrqk"
PROMO_PIECES = (None, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)

GAME_DTYPE = np.dtype(
    [
        ("ply_start", "<u8"),  # index of the game's first ply within its shard
        ("n_plies", "<u2"),
        ("white_elo", "<u2"),
        ("black_elo", "<u2"),
        ("tc_base", "<u2"),
        ("tc_inc", "u1"),
        ("result", "i1"),  # 1 white win, 0 draw, -1 black win
        ("termination", "u1"),  # index into the fetch config's terminations
        ("month", "<u4"),  # yyyymm
    ]
)


def _u16(plies: np.ndarray, at: int) -> np.ndarray:
    return plies[..., at].astype(np.uint16) | (plies[..., at + 1].astype(np.uint16) << 8)


def boards(plies: np.ndarray) -> np.ndarray:
    """Piece codes per square, shape [..., 64] (uint8)."""
    packed = plies[..., :32]
    out = np.empty(packed.shape[:-1] + (64,), dtype=np.uint8)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = packed >> 4
    return out


def moves(plies: np.ndarray) -> np.ndarray:
    return _u16(plies, 32)


def clocks(plies: np.ndarray) -> np.ndarray:
    return _u16(plies, 34)


def evals(plies: np.ndarray) -> np.ndarray:
    return _u16(plies, 36).view(np.int16)


def misc(plies: np.ndarray) -> np.ndarray:
    return _u16(plies, 38)


def decode_move(mv: int) -> chess.Move:
    return chess.Move(mv & 63, (mv >> 6) & 63, PROMO_PIECES[mv >> 12])


def encode_move(move: chess.Move) -> int:
    promo = PROMO_PIECES.index(move.promotion)
    return move.from_square | move.to_square << 6 | promo << 12


def to_board(rec: np.ndarray) -> chess.Board:
    """Rebuilds a python-chess board from one ply record (fullmove number is not stored)."""
    return chess.Board(to_fen(rec))


def to_fen(rec: np.ndarray) -> str:
    codes = boards(rec)
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for file in range(8):
            code = codes[rank * 8 + file]
            if code == 0:
                empty += 1
                continue
            if empty:
                row += str(empty)
                empty = 0
            row += PIECE_SYMBOLS[code]
        rows.append(row + (str(empty) if empty else ""))
    m = int(misc(rec))
    stm_black = m & 1
    castling = "".join(c for bit, c in enumerate("KQkq") if m >> (1 + bit) & 1) or "-"
    ep_file = (m >> 5) & 0xF
    ep = "-" if ep_file == 0 else chess.square_name(chess.square(ep_file - 1, 2 if stm_black else 5))
    return f"{'/'.join(rows)} {'b' if stm_black else 'w'} {castling} {ep} {m >> 9} 1"
