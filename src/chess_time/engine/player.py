"""Move choice in the two modes (plan.md §10).

Strength:  rating conditioning at `strength_elo` for both sides, best move (temperature 0).
TargetElo: conditioning at the target Elo (opponent: their real rating when known), moves sampled
           at temperature 1, no search unless `nodes` is set. A calibration table (RQ5) will map
           the requested Elo to these settings; until it exists the target is used as is.
"""

import threading
from dataclasses import dataclass

import chess
import numpy as np

from chess_time.engine.net import HUMAN, Net, legal_actions
from chess_time.search.timeman import Limits, TimeConfig


@dataclass
class PlayerConfig:
    limit_strength: bool = False  # UCI_LimitStrength: TargetElo mode
    elo: int = 1500  # UCI_Elo: the target in TargetElo mode
    opponent_elo: int | None = None  # from UCI_Opponent; defaults to the own conditioning rating
    strength_elo: int = 2800  # conditioning for both sides in Strength mode
    temperature: float | None = None  # None: 0 in Strength mode, 1 in TargetElo mode
    nodes: int = 0  # fixed search nodes per move; 0 = policy only
    seed: int | None = None

    @property
    def mode(self) -> str:
        return "TargetElo" if self.limit_strength else "Strength"


@dataclass
class Choice:
    move: chess.Move
    wdl: tuple[float, float, float]  # side to move's view
    nodes: int
    pv: list[chess.Move]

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

    def ratings(self) -> tuple[int, int]:
        c = self.cfg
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
        logits, wdl = self.net.evaluate_board(board, own, opp, HUMAN)
        moves, actions = legal_actions(board)
        return moves, softmax(logits[actions]), wdl

    def pick(self, probs: np.ndarray) -> int:
        t = self.temperature()
        if t <= 0:
            return int(np.argmax(probs))
        p = probs ** (1.0 / t)
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def choose(
        self, board: chess.Board, limits: Limits | None = None, stop: threading.Event | None = None
    ) -> Choice:
        if not any(board.legal_moves):
            raise ValueError(f"no legal moves in {board.fen()}")
        moves, probs, wdl = self.policy(board)
        move = moves[self.pick(probs)]
        return Choice(move, tuple(float(x) for x in wdl), 1, [move])
