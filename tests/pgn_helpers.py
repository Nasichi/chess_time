"""Random legal games in Lichess PGN style, for cross-checking the packer against python-chess."""

import random

import chess
import chess.pgn


def random_game(rng: random.Random, max_plies: int = 120) -> list[chess.Move]:
    board = chess.Board()
    moves = []
    while len(moves) < max_plies and not board.is_game_over():
        legal = list(board.legal_moves)
        # Prefer promotions, castling and en passant so they show up often.
        special = [m for m in legal if m.promotion or board.is_castling(m) or board.is_en_passant(m)]
        move = rng.choice(special) if special and rng.random() < 0.5 else rng.choice(legal)
        moves.append(move)
        board.push(move)
    return moves


def clock_after(ply: int) -> int:
    return 180 - ply // 2


def eval_after(ply: int) -> str:
    return f"#{-3 if ply % 2 else 3}" if ply % 7 == 0 else f"{(ply % 11 - 5) / 4:.2f}"


def to_pgn(moves: list[chess.Move], headers: dict[str, str]) -> str:
    game = chess.pgn.Game()
    for key, value in headers.items():
        game.headers[key] = value
    node = game
    for ply, move in enumerate(moves):
        node = node.add_variation(move)
        minutes, seconds = divmod(clock_after(ply), 60)
        node.comment = f"[%eval {eval_after(ply)}] [%clk 0:{minutes:02d}:{seconds:02d}]"
    return str(game)


def blitz_headers(rng: random.Random, result: str = "1/2-1/2") -> dict[str, str]:
    return {
        "Event": "Rated Blitz game",
        "Result": result,
        "UTCDate": "2026.10.01",
        "WhiteElo": str(rng.randint(500, 2900)),
        "BlackElo": str(rng.randint(500, 2900)),
        "TimeControl": "180+0",
        "Termination": "Normal",
    }
