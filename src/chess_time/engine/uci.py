"""UCI engine: `chess-time-uci [--checkpoint RUN_OR_FILE] [--device cpu|cuda]`.

Used by chess GUIs (via scripts/uci.sh), fastchess and lichess-bot. Options:

    UCI_LimitStrength, UCI_Elo  TargetElo mode and its target (standard options, shown by most GUIs)
    UCI_Opponent                sent by GUIs / lichess-bot as "<title> <elo> <computer|human> <name>";
                                its rating becomes the opponent conditioning in TargetElo mode
    UCI_ShowWDL                 add "wdl W D L" to info lines
    Nodes                       fixed search nodes per move (0 = by time in Strength mode, policy
                                only in TargetElo mode; 1 = always policy only)
    Temperature                 sampling temperature in percent (-1 = mode default)
    MoveOverhead                milliseconds kept in reserve for network lag
    StrengthElo                 rating conditioning in Strength mode
    Threads                     CPU threads for the network (0 = torch default)
    Source, ValueSource         auto | human | engine: policy source and value head in Strength mode
                                (auto: engine when the checkpoint was trained on Stockfish targets)
    Checkpoint                  run directory or checkpoint file

The network loads on the first `isready` or `go`. With `--device cpu` (the default) the GPU is hidden
from the process before torch is imported.
"""

import argparse
import math
import os
import sys
import threading
from dataclasses import dataclass
from typing import TextIO

import chess

from chess_time.search.timeman import Limits

NAME = "chess_time"
DEFAULT_CHECKPOINT = "runs/a0_s5m"


@dataclass
class Option:
    name: str
    kind: str  # check | spin | string | combo
    default: object
    lo: int | None = None
    hi: int | None = None
    choices: tuple[str, ...] = ()

    def declaration(self, current: object) -> str:
        default = str(current).lower() if self.kind == "check" else current
        text = f"option name {self.name} type {self.kind} default {default if default != '' else '<empty>'}"
        if self.kind == "spin":
            text += f" min {self.lo} max {self.hi}"
        if self.kind == "combo":
            text += "".join(f" var {c}" for c in self.choices)
        return text

    def parse(self, value: str) -> object:
        if self.kind == "check":
            return value.strip().lower() == "true"
        if self.kind == "spin":
            return max(self.lo, min(self.hi, int(value)))
        if self.kind == "combo":
            if value.strip().lower() not in self.choices:
                raise ValueError(value)
            return value.strip().lower()
        return "" if value.strip() == "<empty>" else value.strip()


OPTIONS = [
    Option("UCI_LimitStrength", "check", False),
    Option("UCI_Elo", "spin", 1500, 400, 3000),
    Option("UCI_Opponent", "string", ""),
    Option("UCI_ShowWDL", "check", False),
    Option("Nodes", "spin", 0, 0, 1_000_000),
    Option("Temperature", "spin", -1, -1, 300),
    Option("MoveOverhead", "spin", 300, 0, 5000),
    Option("StrengthElo", "spin", 2800, 400, 5000),
    Option("Threads", "spin", 0, 0, 64),
    Option("Source", "combo", "auto", choices=("auto", "human", "engine")),
    Option("ValueSource", "combo", "auto", choices=("auto", "human", "engine")),
    Option("Checkpoint", "string", DEFAULT_CHECKPOINT),
]


def value_to_cp(value: float) -> int:
    """Expected score W - L in [-1, 1] → centipawns (Lc0's mapping)."""
    v = max(-0.999, min(0.999, value))
    return round(111.714640912 * math.tan(1.5620688421 * v))


def opponent_elo(text: str) -> int | None:
    parts = text.split()
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return None


def parse_go(tokens: list[str]) -> Limits:
    limits = Limits()
    ints = {"wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes"}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ints and i + 1 < len(tokens):
            setattr(limits, tok, int(tokens[i + 1]))
            i += 2
            continue
        if tok in ("infinite", "ponder"):
            limits.infinite = True
        i += 1
    return limits


def parse_position(tokens: list[str]) -> chess.Board:
    if not tokens:
        raise ValueError("empty position command")
    if tokens[0] == "startpos":
        board, rest = chess.Board(), tokens[1:]
    elif tokens[0] == "fen":
        end = tokens.index("moves") if "moves" in tokens else len(tokens)
        board, rest = chess.Board(" ".join(tokens[1:end])), tokens[end:]
    else:
        raise ValueError(f"bad position command: {' '.join(tokens)}")
    if rest and rest[0] == "moves":
        for uci in rest[1:]:
            board.push_uci(uci)
    return board


class UciEngine:
    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str = "cpu",
        out: TextIO = sys.stdout,
        threads: int = 0,
    ):
        self.device, self.out = device, out
        self.values = {o.name: o.default for o in OPTIONS}
        self.values["Checkpoint"] = checkpoint
        self.values["Threads"] = threads
        self.board = chess.Board()
        self.player = None
        self._loaded_checkpoint = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def send(self, line: str) -> None:
        with self._lock:
            self.out.write(line + "\n")
            self.out.flush()

    # ---- player ----

    def ensure_player(self):
        from chess_time.engine.net import Net
        from chess_time.engine.player import Player, PlayerConfig
        from chess_time.search.timeman import TimeConfig

        v = self.values
        if v["Threads"] > 0:
            import torch

            torch.set_num_threads(v["Threads"])
        if self.player is None or self._loaded_checkpoint != v["Checkpoint"]:
            net = Net(v["Checkpoint"], self.device)
            self.player, self._loaded_checkpoint = Player(net), v["Checkpoint"]
        self.player.cfg = PlayerConfig(
            limit_strength=v["UCI_LimitStrength"],
            elo=v["UCI_Elo"],
            opponent_elo=opponent_elo(v["UCI_Opponent"]),
            strength_elo=v["StrengthElo"],
            temperature=None if v["Temperature"] < 0 else v["Temperature"] / 100.0,
            nodes=v["Nodes"],
            source=v["Source"],
            value=v["ValueSource"],
        )
        self.player.time_cfg = TimeConfig(overhead_ms=v["MoveOverhead"])
        return self.player

    # ---- commands ----

    def handle(self, line: str) -> bool:
        """Processes one command; returns False on `quit`."""
        tokens = line.split()
        if not tokens:
            return True
        cmd, args = tokens[0], tokens[1:]
        if cmd == "uci":
            self.send(f"id name {NAME}")
            self.send("id author chess_time")
            for option in OPTIONS:
                self.send(option.declaration(self.values[option.name]))
            self.send("uciok")
        elif cmd == "isready":
            if self._thread is None:  # never reconfigure a running search
                try:
                    self.ensure_player()
                except FileNotFoundError as e:
                    self.send(f"info string error: {e}")
            self.send("readyok")
        elif cmd == "setoption":
            self.set_option(args)
        elif cmd == "ucinewgame":
            self.wait(stop=True)
            self.board = chess.Board()
            if self.player is not None:
                self.player.searcher.reset()
        elif cmd == "position":
            self.wait(stop=True)
            try:
                self.board = parse_position(args)
            except ValueError as e:
                self.send(f"info string error: {e}")
        elif cmd == "go":
            self.wait(stop=True)
            self.go(parse_go(args))
        elif cmd == "stop":
            self.wait(stop=True)
        elif cmd == "quit":
            self.wait(stop=True)
            return False
        elif cmd == "d":
            self.send(str(self.board))
            self.send(f"Fen: {self.board.fen()}")
        return True

    def set_option(self, args: list[str]) -> None:
        if "name" not in args:
            return
        name_end = args.index("value") if "value" in args else len(args)
        name = " ".join(args[args.index("name") + 1 : name_end])
        value = " ".join(args[name_end + 1 :])
        option = next((o for o in OPTIONS if o.name.lower() == name.lower()), None)
        if option is None:
            self.send(f"info string unknown option {name}")
            return
        try:
            self.values[option.name] = option.parse(value)
        except ValueError:
            self.send(f"info string bad value for {option.name}: {value}")

    def go(self, limits: Limits) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._search, args=(self.board.copy(), limits), daemon=True)
        self._thread.start()

    def wait(self, stop: bool = False) -> None:
        if self._thread is None:
            return
        if stop:
            self._stop.set()
        self._thread.join()
        self._thread = None

    def send_info(self, choice) -> None:
        depth = max(1, len(choice.pv))
        info = f"info depth {depth} nodes {choice.nodes}"
        if choice.seconds > 0:
            info += f" time {round(choice.seconds * 1000)} nps {round(choice.nodes / choice.seconds)}"
        info += f" score cp {value_to_cp(choice.value)}"
        if self.values["UCI_ShowWDL"]:
            info += " wdl " + " ".join(str(round(1000 * x)) for x in choice.wdl)
        self.send(info + " pv " + " ".join(m.uci() for m in choice.pv))

    def _search(self, board: chess.Board, limits: Limits) -> None:
        try:
            if not any(board.legal_moves):
                self.send("info string no legal moves")
                self.send("bestmove 0000")
                return
            choice = self.ensure_player().choose(board, limits, self._stop, self.send_info)
            self.send_info(choice)
            if limits.infinite:
                self._stop.wait()  # UCI: no bestmove before `stop` in infinite mode
            self.send(f"bestmove {choice.move.uci()}")
        except BaseException as e:  # incl. Rust panics: keep the protocol alive, report the error
            if isinstance(e, KeyboardInterrupt | SystemExit):
                raise
            print(f"{NAME}: search failed: {e!r}", file=sys.stderr)
            self.send(f"info string error: {e}")
            move = next(iter(board.legal_moves), None)
            self.send(f"bestmove {move.uci() if move else '0000'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="chess-time-uci", description="chess_time UCI engine")
    parser.add_argument("--checkpoint", default=os.environ.get("CHESS_TIME_CHECKPOINT", DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="cpu", help="cpu (default; hides the GPU) or cuda")
    parser.add_argument(
        "--threads", type=int, default=0, help="CPU threads for the network (0 = torch default)"
    )
    args = parser.parse_args(argv)
    if args.device == "cpu":
        os.environ["HIP_VISIBLE_DEVICES"] = ""  # before torch is imported (ROCm rejects "-1")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    engine = UciEngine(args.checkpoint, args.device, threads=args.threads)
    for line in sys.stdin:
        if not engine.handle(line.strip()):
            break


if __name__ == "__main__":
    main()
