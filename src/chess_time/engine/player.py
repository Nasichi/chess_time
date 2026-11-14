"""Move choice in the two modes (plan.md §10).

Strength:  rating conditioning at `strength_elo` for both sides, MCTS within the time budget,
           most-visited move (temperature 0). With a checkpoint trained on Stockfish targets
           (arms A1-A3), `auto` uses the engine source for moves and the engine value head.
TargetElo: conditioning at the target Elo (opponent: their real rating when known), moves sampled
           at temperature 1, no search unless `nodes` is set. A calibration table (RQ5) will map
           the requested Elo to these settings; until it exists the target is used as is.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass

import chess
import numpy as np

from chess_time.engine.net import ENGINE, ENGINE_ELO, HUMAN, Net, legal_actions
from chess_time.search.mcts import Searcher, SearchResult
from chess_time.search.timeman import Limits, TimeConfig, budget


@dataclass
class PlayerConfig:
    limit_strength: bool = False  # UCI_LimitStrength: TargetElo mode
    elo: int = 1500  # UCI_Elo: the target in TargetElo mode
    opponent_elo: int | None = None  # from UCI_Opponent; defaults to the own conditioning rating
    strength_elo: int = 2800  # conditioning for both sides in Strength mode
    temperature: float | None = None  # None: 0 in Strength mode, 1 in TargetElo mode
    nodes: int = 0  # fixed search nodes per move; 0 = by time (Strength) or policy only (TargetElo)
    seed: int | None = None
    source: str = "auto"  # policy source in Strength mode: auto | human | engine
    value: str = "auto"  # value head in Strength mode: auto | human | engine

    @property
    def mode(self) -> str:
        return "TargetElo" if self.limit_strength else "Strength"


@dataclass
class Choice:
    move: chess.Move
    wdl: tuple[float, float, float]  # side to move's view
    nodes: int
    pv: list[chess.Move]
    seconds: float = 0.0

    @property
    def value(self) -> float:
        return self.wdl[0] - self.wdl[2]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class Player:
    def __init__(self, net: Net, cfg: PlayerConfig | None = None, time_cfg: TimeConfig | None = None):
        self.net = net
        self.cfg = cfg or PlayerConfig()
        self.time_cfg = time_cfg or TimeConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.searcher = Searcher(net)

    def source(self) -> int:
        """ENGINE only in Strength mode with a checkpoint that learned Stockfish's moves."""
        if self.cfg.limit_strength or self.cfg.source == "human":
            return HUMAN
        if self.cfg.source == "engine" or self.net.engine_policy:
            return ENGINE
        return HUMAN

    def value_head(self) -> str:
        if self.cfg.limit_strength or self.cfg.value == "human":
            return "human"
        if self.cfg.value == "engine" or self.net.engine_value:
            return "engine"
        return "human"

    def ratings(self) -> tuple[int, int]:
        c = self.cfg
        if self.source() == ENGINE:
            return ENGINE_ELO, ENGINE_ELO
        if not c.limit_strength:
            return c.strength_elo, c.strength_elo
        return c.elo, c.opponent_elo or c.elo

    def temperature(self) -> float:
        if self.cfg.temperature is not None:
            return self.cfg.temperature
        return 1.0 if self.cfg.limit_strength else 0.0

    def policy(self, board: chess.Board) -> tuple[list[chess.Move], np.ndarray, np.ndarray]:
        """Legal moves, their probabilities, and the WDL estimate for the side to move."""
        own, opp = self.ratings()
        logits, wdl = self.net.evaluate_board(board, own, opp, self.source(), self.value_head())
        moves, actions = legal_actions(board)
        return moves, softmax(logits[actions]), wdl

    def pick(self, probs: np.ndarray) -> int:
        t = self.temperature()
        if t <= 0:
            return int(np.argmax(probs))
        p = probs ** (1.0 / t)
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def search_limits(self, limits: Limits, turn: chess.Color) -> tuple[float | None, int | None] | None:
        """(time_ms, max_nodes) for a search, or None to play from the policy alone."""
        b = budget(limits, turn, self.time_cfg)
        if b.policy_only:
            return None
        nodes = limits.nodes or self.cfg.nodes or None
        if nodes is None and self.cfg.limit_strength:
            return None  # TargetElo: no search unless asked for
        if b.max_nodes is not None:
            nodes = min(nodes or b.max_nodes, b.max_nodes)
        if nodes is not None and nodes <= 1:
            return None
        return b.time_ms, nodes

    def choose(
        self,
        board: chess.Board,
        limits: Limits | None = None,
        stop: threading.Event | None = None,
        on_info: Callable[[Choice], None] | None = None,
    ) -> Choice:
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError(f"no legal moves in {board.fen()}")
        plan = self.search_limits(limits or Limits(), board.turn)
        if plan is None or len(legal) == 1:
            moves, probs, wdl = self.policy(board)
            move = moves[self.pick(probs)]
            return Choice(move, tuple(float(x) for x in wdl), 1, [move])

        def report(r: SearchResult) -> None:
            on_info(Choice(r.move, r.wdl, r.nodes, r.pv, r.seconds))

        time_ms, nodes = plan
        own, opp = self.ratings()
        result = self.searcher.search(
            board,
            own,
            opp,
            time_ms,
            nodes,
            stop,
            report if on_info else None,
            self.source(),
            self.value_head(),
        )
        move = result.move
        if self.temperature() > 0:
            moves = [m for m, n, _, _ in result.visits if n > 0]
            visits = np.array([n for _, n, _, _ in result.visits if n > 0], dtype=np.float64)
            move = moves[self.pick(visits / visits.sum())]
        pv = result.pv if result.pv and result.pv[0] == move else [move]
        return Choice(move, result.wdl, result.nodes, pv, result.seconds)
