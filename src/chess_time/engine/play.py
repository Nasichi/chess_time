"""Play against a checkpoint in the terminal: `chess-time play`.

Moves are typed in SAN (Nf3, exd5, O-O, e8=Q) or UCI (g1f3). Commands: help, undo, resign, fen,
quit. With --tc the game has real clocks (yours runs while you type). Finished games are saved as
PGN under runs/play/.
"""

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from chess_time.engine.player import Player
from chess_time.search.timeman import Limits

HELP = """Type a move in SAN (Nf3, exd5, O-O, e8=Q) or UCI (g1f3, e7e8q).
Commands: undo (take back your last move), resign, fen, quit, help."""


def render(board: chess.Board, orientation: chess.Color) -> str:
    ranks = range(7, -1, -1) if orientation == chess.WHITE else range(8)
    files = list(range(8)) if orientation == chess.WHITE else list(range(7, -1, -1))
    lines = []
    for rank in ranks:
        cells = []
        for file in files:
            piece = board.piece_at(chess.square(file, rank))
            cells.append(piece.symbol() if piece else ".")
        lines.append(f"{rank + 1}  " + " ".join(cells))
    lines.append("   " + " ".join(chess.FILE_NAMES[f] for f in files))
    return "\n".join(lines)


def parse_tc(text: str | None) -> tuple[int, int] | None:
    """ "3+2" → (180_000, 2_000) milliseconds."""
    if not text:
        return None
    base, _, inc = text.partition("+")
    return round(float(base) * 60_000), round(float(inc or 0) * 1000)


def fmt_clock(ms: float) -> str:
    s = max(ms, 0) / 1000
    return f"{int(s // 60)}:{s % 60:04.1f}"


def parse_move(board: chess.Board, text: str) -> chess.Move | None:
    try:
        return board.parse_san(text)
    except ValueError:
        pass
    try:
        move = chess.Move.from_uci(text.lower())
    except ValueError:
        return None
    return move if move in board.legal_moves else None


def save_pgn(board: chess.Board, headers: dict, result: str, out_dir: Path) -> Path:
    game = chess.pgn.Game.from_board(board)
    game.headers.update(headers)
    game.headers["Result"] = result
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.pgn"
    path.write_text(str(game) + "\n")
    return path


def play(
    player: Player,
    human: chess.Color,
    tc: tuple[int, int] | None = None,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
    out_dir: Path = Path("runs/play"),
    engine_name: str = "chess_time",
) -> tuple[str, Path | None]:
    """Plays one game; returns the PGN result and where it was saved (None if quit unfinished)."""
    board = chess.Board()
    remaining = {chess.WHITE: tc[0], chess.BLACK: tc[0]} if tc else None
    inc = tc[1] if tc else 0
    result, reason = "*", ""
    write(f"You play {'White' if human == chess.WHITE else 'Black'} against {engine_name}. Type 'help'.")

    while not board.is_game_over(claim_draw=True):
        if board.turn == human:
            write("")
            write(render(board, human))
            if remaining:
                write(f"clock: you {fmt_clock(remaining[human])}, engine {fmt_clock(remaining[not human])}")
            started = clock()
            text = read("your move: ").strip()
            if remaining:
                remaining[human] -= (clock() - started) * 1000
                if remaining[human] <= 0:
                    result, reason = ("0-1" if human == chess.WHITE else "1-0"), "you lost on time"
                    break
            if text in ("quit", "exit", "q"):
                write("Game abandoned.")
                return "*", None
            if text == "help":
                write(HELP)
                continue
            if text == "fen":
                write(board.fen())
                continue
            if text == "resign":
                result, reason = ("0-1" if human == chess.WHITE else "1-0"), "you resigned"
                break
            if text in ("undo", "takeback"):
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                else:
                    write("Nothing to take back.")
                continue
            move = parse_move(board, text)
            if move is None:
                write(f"Not a legal move: {text!r}. Type 'help'.")
                continue
            board.push(move)
            if remaining:
                remaining[human] += inc
        else:
            limits = Limits()
            if remaining:
                limits = Limits(remaining[chess.WHITE], remaining[chess.BLACK], inc, inc)
            started = clock()
            choice = player.choose(board, limits)
            if remaining:
                remaining[not human] -= (clock() - started) * 1000
                if remaining[not human] <= 0:
                    result, reason = ("1-0" if human == chess.WHITE else "0-1"), "engine lost on time"
                    break
                remaining[not human] += inc
            write(f"{engine_name} plays {board.san(choice.move)}  (expects {choice.value:+.2f})")
            board.push(choice.move)

    if result == "*":
        outcome = board.outcome(claim_draw=True)
        result, reason = outcome.result(), outcome.termination.name.lower().replace("_", " ")
    write("")
    write(render(board, human))
    write(f"Game over: {result} ({reason})")
    cfg = player.cfg
    engine = f"{engine_name} ({cfg.mode}{f' {cfg.elo}' if cfg.limit_strength else ''})"
    headers = {
        "Event": "chess_time play",
        "Date": datetime.now().strftime("%Y.%m.%d"),
        "White": "You" if human == chess.WHITE else engine,
        "Black": engine if human == chess.WHITE else "You",
        "TimeControl": f"{tc[0] // 1000}+{tc[1] // 1000}" if tc else "-",
        "Termination": reason,
    }
    path = save_pgn(board, headers, result, out_dir)
    write(f"Saved {path}")
    return result, path
