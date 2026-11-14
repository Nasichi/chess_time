"""Batched MCTS driver: the Rust tree (`chess_time_core.Mcts`) picks positions, the network evaluates them.

Rating conditioning follows the side to move: positions where the searching side is to move get
(own, opponent) ratings, the others (opponent, own). The tree is kept between moves of the same game
and re-rooted, so the visits already spent on the expected reply are reused.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import chess
import chess_time_core
import numpy as np

from chess_time.engine.net import HUMAN, Net


@dataclass
class SearchConfig:
    batch: int = 0  # leaves per network call; 0 = 64 on the GPU, 16 on the CPU
    cpuct: float = 1.75
    fpu_reduction: float = 0.33
    policy_temperature: float = 1.0
    info_every_s: float = 1.0
    max_reuse_plies: int = 4  # rebuild instead of replaying longer gaps


@dataclass
class SearchResult:
    move: chess.Move
    value: float  # expected score W - L for the side to move
    draw: float
    nodes: int  # playouts in this search
    pv: list[chess.Move]
    visits: list[tuple[chess.Move, int, float, float]]  # move, visits, q, prior
    seconds: float

    @property
    def wdl(self) -> tuple[float, float, float]:
        win = max(0.0, (1 - self.draw + self.value) / 2)
        loss = max(0.0, (1 - self.draw - self.value) / 2)
        return win, self.draw, loss


class Searcher:
    def __init__(self, net: Net, cfg: SearchConfig | None = None):
        self.net = net
        self.cfg = cfg or SearchConfig()
        self.batch = self.cfg.batch or (64 if net.device.type == "cuda" else 16)
        self._tree = None
        self._tree_moves: list[str] = []
        self._tree_key = None

    def _tree_for(self, board: chess.Board, key) -> "chess_time_core.Mcts":
        moves = [m.uci() for m in board.move_stack]
        key = (board.root().fen(), key)
        old = self._tree_moves
        gap = len(moves) - len(old)
        if self._tree is not None and key == self._tree_key and moves[: len(old)] == old:
            if 0 <= gap <= self.cfg.max_reuse_plies:
                for m in moves[len(old) :]:
                    self._tree.advance(m)
                self._tree_moves = moves
                return self._tree
        c = self.cfg
        self._tree = chess_time_core.Mcts(key[0], moves, c.cpuct, c.fpu_reduction, c.policy_temperature)
        self._tree_moves, self._tree_key = moves, key
        return self._tree

    def reset(self) -> None:
        self._tree = None

    def search(
        self,
        board: chess.Board,
        own_elo: int,
        opp_elo: int,
        time_ms: float | None = None,
        max_nodes: int | None = None,
        stop: threading.Event | None = None,
        on_info: Callable[[SearchResult], None] | None = None,
        source: int = HUMAN,
        value: str = "human",
    ) -> SearchResult:
        if time_ms is None and max_nodes is None and stop is None:
            raise ValueError("search needs a time, node or stop limit")
        tree = self._tree_for(board, (own_elo, opp_elo, source, value))
        start, start_visits = time.monotonic(), tree.visits
        deadline = None if time_ms is None else start + time_ms / 1000
        next_info = start + self.cfg.info_every_s
        black_root = board.turn == chess.BLACK
        while True:
            done = tree.visits - start_visits
            if (max_nodes is not None and done >= max_nodes) or (stop is not None and stop.is_set()):
                break
            if deadline is not None and time.monotonic() >= deadline and done > 0:
                break
            n = self.batch if max_nodes is None else max(1, min(self.batch, max_nodes - done))
            plies, hist_len, actions, offsets = tree.select(n)
            if len(hist_len):
                ours = ((plies[:, 0, 38] & 1) == 1) == black_root
                own = np.where(ours, own_elo, opp_elo)
                opp = np.where(ours, opp_elo, own_elo)
                sources = np.full(len(hist_len), source)
                logits, wdl = self.net.evaluate(plies, hist_len, own, opp, sources, value)
                rows = np.repeat(np.arange(len(hist_len)), np.diff(offsets))
                tree.expand(
                    logits[rows, actions].astype(np.float32),
                    (wdl[:, 0] - wdl[:, 2]).astype(np.float32),
                    wdl[:, 1].astype(np.float32),
                )
            if on_info is not None and time.monotonic() >= next_info:
                on_info(self._result(tree, board, start, start_visits))
                next_info += self.cfg.info_every_s
        return self._result(tree, board, start, start_visits)

    @staticmethod
    def _result(tree, board: chess.Board, start: float, start_visits: int) -> SearchResult:
        value, draw = tree.root_value()
        stats = [(chess.Move.from_uci(m), n, q, p) for m, n, q, p in tree.root_stats()]
        best = tree.best_move()
        return SearchResult(
            move=chess.Move.from_uci(best) if best else next(iter(board.legal_moves)),
            value=float(value),
            draw=float(draw),
            nodes=tree.visits - start_visits,
            pv=[chess.Move.from_uci(m) for m in tree.pv()],
            visits=stats,
            seconds=time.monotonic() - start,
        )
