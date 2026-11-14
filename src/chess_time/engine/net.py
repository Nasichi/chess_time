"""A trained Chessformer for play: checkpoint loading and batched position evaluation.

Positions come in as packed ply records (the training format), so the network sees exactly the
inputs it was trained on: the current position plus up to 7 earlier ones, earliest repeated.
"""

from pathlib import Path

import chess
import chess_time_core
import numpy as np
import torch

from chess_time.data import features as feat
from chess_time.data.features import HISTORY
from chess_time.data.format import PLY_BYTES
from chess_time.model.chessformer import (
    ENGINE,
    ENGINE_ELO,
    HUMAN,
    Chessformer,
    ChessformerConfig,
    hl_gauss_mean,
)
from chess_time.train import checkpoint

__all__ = ["ENGINE", "ENGINE_ELO", "HUMAN", "Net", "history_plies", "legal_actions", "resolve_checkpoint"]


def resolve_checkpoint(path: Path | str) -> Path:
    """A checkpoint file, or a run directory (its latest checkpoint)."""
    path = Path(path)
    if path.is_dir():
        found = checkpoint.latest(path / "checkpoints") or checkpoint.latest(path)
        if found is None:
            raise FileNotFoundError(f"{path}: no checkpoint (expected {path / 'checkpoints' / 'latest'})")
        return found
    if not path.exists():
        raise FileNotFoundError(f"{path}: no such checkpoint or run directory")
    return path


def history_plies(board: chess.Board, history: int = HISTORY) -> tuple[np.ndarray, int]:
    """Current position and up to `history - 1` earlier ones as uint8 [history, 40] (index 0 = now)."""
    b = board.copy(stack=history - 1)
    records = [chess_time_core.encode_fen(b.fen())]
    while len(records) < history and b.move_stack:
        b.pop()
        records.append(chess_time_core.encode_fen(b.fen()))
    n = len(records)
    records += [records[-1]] * (history - n)
    return np.frombuffer(b"".join(records), dtype=np.uint8).reshape(history, PLY_BYTES).copy(), n


def legal_actions(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    moves = list(board.legal_moves)
    return moves, np.array([feat.move_to_action(m, board.turn) for m in moves], dtype=np.int64)


class Net:
    def __init__(self, path: Path | str, device: str = "cpu"):
        self.path = resolve_checkpoint(path)
        self.device = torch.device(device)
        state = checkpoint.load(self.path, "cpu")
        self.cfg = ChessformerConfig(**state["model_config"])
        self.step = state.get("step")
        self.model = Chessformer(self.cfg)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.half = self.device.type == "cuda"
        labels = (state.get("config") or {}).get("labels") or {}
        trained = bool(labels.get("dir"))
        self.engine_policy = trained and labels.get("engine_policy", "none") != "none"
        self.engine_value = trained and bool(labels.get("engine_value", True))

    @torch.inference_mode()
    def evaluate(
        self,
        plies: np.ndarray,
        hist_len: np.ndarray,
        self_elo: np.ndarray,
        opp_elo: np.ndarray,
        source: np.ndarray | None = None,
        value: str = "human",
    ) -> tuple[np.ndarray, np.ndarray]:
        """plies uint8 [B, H, 40] → (policy logits float32 [B, N_ACTIONS], WDL probabilities [B, 3]).

        WDL is from the side to move's view; ratings are the side to move's own and its opponent's.
        value="engine" takes the expected score from the engine value head (Stockfish-trained) and
        keeps the draw share of the WDL head where it fits.
        """
        dev = self.device

        def t(x):
            return torch.as_tensor(np.asarray(x, dtype=np.int64), device=dev)

        x = feat.features(torch.as_tensor(plies, device=dev), t(hist_len))
        src = None if source is None else t(source)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=self.half):
            out = self.model(x, t(self_elo), t(opp_elo), src)
        wdl = out["wdl"].float().softmax(-1)
        if value == "engine":
            score = hl_gauss_mean(out["engine_value"].float())
            draw = torch.minimum(wdl[:, 1], 2 * torch.minimum(score, 1 - score))
            wdl = torch.stack([score - draw / 2, draw, 1 - score - draw / 2], dim=-1)
        return out["policy"].float().cpu().numpy(), wdl.cpu().numpy()

    def evaluate_board(
        self, board: chess.Board, self_elo: int, opp_elo: int, source: int = HUMAN, value: str = "human"
    ) -> tuple[np.ndarray, np.ndarray]:
        plies, n = history_plies(board)
        logits, wdl = self.evaluate(plies[None], [n], [self_elo], [opp_elo], [source], value)
        return logits[0], wdl[0]
