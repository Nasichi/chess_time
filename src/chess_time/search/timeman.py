"""Search limits and the time budget per move, tuned for 3+0 and 3+2 (plan.md §10).

budget ≈ (remaining - overhead) / 30 + 0.75 × increment, capped at a share of the remaining time
below 10 s left: small search (node cap)
below 3 s left: play the policy move without search
"""

from dataclasses import dataclass

import chess


@dataclass
class Limits:
    """A UCI `go` command. Times in milliseconds."""

    wtime: int | None = None
    btime: int | None = None
    winc: int = 0
    binc: int = 0
    movestogo: int | None = None
    movetime: int | None = None
    nodes: int | None = None
    infinite: bool = False

    def clock(self, turn: chess.Color) -> tuple[int | None, int]:
        if turn == chess.WHITE:
            return self.wtime, self.winc
        return self.btime, self.binc


@dataclass
class TimeConfig:
    overhead_ms: int = 300  # lag reserve (Lichess), also lichess-bot's move_overhead
    moves_to_go: int = 30
    inc_share: float = 0.75
    max_share: float = 0.25  # never plan more than this share of the remaining time
    panic_ms: int = 10_000
    panic_nodes: int = 64
    policy_only_ms: int = 3_000
    untimed_ms: int = 1_000  # `go` without any limit


@dataclass
class Budget:
    time_ms: float | None  # None: until stopped (infinite) or until `max_nodes`
    max_nodes: int | None
    policy_only: bool = False


def budget(limits: Limits, turn: chess.Color, cfg: TimeConfig) -> Budget:
    if limits.infinite:
        return Budget(None, limits.nodes)
    if limits.movetime is not None:
        return Budget(max(limits.movetime - cfg.overhead_ms, 0), limits.nodes)
    remaining, inc = limits.clock(turn)
    if remaining is None:
        return Budget(None if limits.nodes else cfg.untimed_ms, limits.nodes)
    if remaining < cfg.policy_only_ms:
        return Budget(0, 1, policy_only=True)
    usable = max(remaining - cfg.overhead_ms, 0)
    moves = min(limits.movestogo or cfg.moves_to_go, cfg.moves_to_go)
    ms = min(usable / moves + cfg.inc_share * inc, usable * cfg.max_share)
    nodes = limits.nodes
    if remaining < cfg.panic_ms:
        nodes = min(nodes or cfg.panic_nodes, cfg.panic_nodes)
    return Budget(ms, nodes)
