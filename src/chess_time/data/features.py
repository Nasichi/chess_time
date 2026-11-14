"""Model inputs and targets from packed plies, computed in torch (on the GPU during training).

Everything is in the side-to-move perspective: when Black is to move, all history boards are
mirrored vertically (square ^ 56) and colours are swapped, exactly like `chess.Board.mirror()`.

Per square (token) features, N_FEATURES = 110:
    12 piece planes x 8 history positions   (96)
    repetition flag per history position     (8)
    castling rights: us K, us Q, them K, them Q (4)
    en-passant target square                 (1)
    rule-50 counter / 100                    (1)

Actions (N_ACTIONS = 4288): from * 64 + to for normal moves and queen promotions, plus
4096 + piece * 64 + from_file * 8 + to_file for under-promotions (piece 0 knight, 1 bishop, 2 rook).

Stockfish labels (when the stream has them) become targets in the same side-to-move view: the best
move and top-k moves as actions, and the expected score W + D/2 for the side to move.
"""

from dataclasses import dataclass

import chess
import numpy as np
import torch

HISTORY = 8
N_PIECE_PLANES = 12
N_FEATURES = N_PIECE_PLANES * HISTORY + HISTORY + 4 + 1 + 1
N_ACTIONS = 4096 + 3 * 64
_FLIP = torch.arange(64) ^ 56


@dataclass
class Batch:
    features: torch.Tensor  # float [B, 64, N_FEATURES]
    policy: torch.Tensor  # long [B] action index
    wdl: torch.Tensor  # long [B] 0 win, 1 draw, 2 loss (side to move)
    self_elo: torch.Tensor  # long [B]
    opp_elo: torch.Tensor  # long [B]
    bin: torch.Tensor  # long [B] rating bin of the game
    # Stockfish targets (None without labels); rows without a label have sf_mask False.
    sf_mask: torch.Tensor | None = None  # bool [B]
    sf_action: torch.Tensor | None = None  # long [B] best move
    sf_score: torch.Tensor | None = None  # float [B] expected score for the side to move, 0..1
    sf_topk_action: torch.Tensor | None = None  # long [B, K] MultiPV moves
    sf_topk_cp: torch.Tensor | None = None  # float [B, K] their scores, side-to-move view
    sf_topk_valid: torch.Tensor | None = None  # bool [B, K]

    def to(self, device, non_blocking: bool = False) -> "Batch":
        return Batch(
            **{
                k: None if t is None else t.to(device, non_blocking=non_blocking)
                for k, t in self.__dict__.items()
            }
        )


def _u16(plies: torch.Tensor, at: int) -> torch.Tensor:
    return plies[..., at].long() | (plies[..., at + 1].long() << 8)


def piece_codes(plies: torch.Tensor) -> torch.Tensor:
    """[..., 40] uint8 → [..., 64] long piece codes (absolute, White's view)."""
    packed = plies[..., :32].long()
    return torch.stack([packed & 0x0F, packed >> 4], dim=-1).flatten(-2)


def canonical_codes(codes: torch.Tensor, stm_black: torch.Tensor) -> torch.Tensor:
    """Mirror boards [B, H, 64] where Black is to move (per sample)."""
    swapped = torch.where(codes == 0, codes, torch.where(codes <= 6, codes + 6, codes - 6))
    flipped = swapped[..., _FLIP.to(codes.device)]
    return torch.where(stm_black[:, None, None], flipped, codes)


def features(plies: torch.Tensor, hist_len: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """plies uint8 [B, H, 40] (index 0 = current position) → [B, 64, N_FEATURES]."""
    b, h, _ = plies.shape
    misc = _u16(plies[:, 0], 38)
    stm_black = (misc & 1).bool()
    codes = canonical_codes(piece_codes(plies), stm_black)  # [B, H, 64]

    planes = torch.nn.functional.one_hot(codes, 13)[..., 1:]  # [B, H, 64, 12]
    planes = planes.permute(0, 2, 1, 3).reshape(b, 64, h * N_PIECE_PLANES)

    # Position k repeats an older position j (same side to move) within the valid history.
    same = (codes[:, :, None, :] == codes[:, None, :, :]).all(-1)  # [B, H, H]
    k = torch.arange(h, device=plies.device)
    older_same_side = (k[None, :] > k[:, None]) & ((k[None, :] - k[:, None]) % 2 == 0)
    valid = k[None, :] < hist_len[:, None]  # [B, H]
    rep = (same & older_same_side & valid[:, None, :]).any(-1) & valid  # [B, H]

    rights = torch.stack([(misc >> (1 + i)) & 1 for i in range(4)], dim=-1)  # K Q k q
    castling = torch.where(stm_black[:, None], rights[:, [2, 3, 0, 1]], rights)  # us K, us Q, them K, them Q

    ep_file = (misc >> 5) & 0xF
    ep = torch.zeros(b, 64, device=plies.device)
    rows = torch.nonzero(ep_file > 0).squeeze(1)
    ep[rows, 40 + ep_file[rows] - 1] = 1.0  # target square on rank 6 in canonical view

    rule50 = (misc >> 9).float() / 100.0
    out = torch.cat(
        [
            planes.to(dtype),
            rep[:, None, :].expand(b, 64, h).to(dtype),
            castling[:, None, :].expand(b, 64, 4).to(dtype),
            ep[:, :, None].to(dtype),
            rule50[:, None, None].expand(b, 64, 1).to(dtype),
        ],
        dim=-1,
    )
    return out


def move_actions(mv: torch.Tensor, stm_black: torch.Tensor) -> torch.Tensor:
    """Packed moves (format.encode_move, absolute squares) → action indices in the side-to-move view.

    `stm_black` broadcasts against `mv` (e.g. [B, 1] for moves [B, K])."""
    frm, to, promo = mv & 63, (mv >> 6) & 63, mv >> 12
    frm = torch.where(stm_black, frm ^ 56, frm)
    to = torch.where(stm_black, to ^ 56, to)
    under = (promo >= 1) & (promo <= 3)
    return torch.where(under, 4096 + (promo - 1) * 64 + (frm % 8) * 8 + (to % 8), frm * 64 + to)


def actions(plies_now: torch.Tensor) -> torch.Tensor:
    """Action index of the move played from each current position ([B, 40] → [B])."""
    return move_actions(_u16(plies_now, 32), (_u16(plies_now, 38) & 1).bool())


def stockfish_targets(raw: dict[str, torch.Tensor], stm_black: torch.Tensor, device) -> dict:
    best = raw["sf_best"].to(device)
    wdl = raw["sf_wdl"].to(device).float() / 1000.0  # White's view
    win = torch.where(stm_black, wdl[:, 2], wdl[:, 0])
    topk = raw["sf_topk_move"].to(device)
    return {
        "sf_mask": raw["sf_found"].to(device),
        "sf_action": move_actions(best, stm_black),
        "sf_score": win + 0.5 * wdl[:, 1],
        "sf_topk_action": move_actions(topk, stm_black[:, None]),
        "sf_topk_cp": raw["sf_topk_cp"].to(device).float(),
        "sf_topk_valid": topk != 0,
    }


def make_batch(raw: dict[str, torch.Tensor], device="cpu", dtype=torch.float32) -> Batch:
    plies = raw["plies"].to(device, non_blocking=True)
    hist_len = raw["hist_len"].to(device, non_blocking=True)
    stm_black = (_u16(plies[:, 0], 38) & 1).bool()
    result = raw["result"].to(device)
    stm_result = torch.where(stm_black, -result, result)
    white, black = raw["white_elo"].to(device), raw["black_elo"].to(device)
    return Batch(
        features=features(plies, hist_len, dtype),
        policy=actions(plies[:, 0]),
        wdl=1 - stm_result,
        self_elo=torch.where(stm_black, black, white),
        opp_elo=torch.where(stm_black, white, black),
        bin=raw["bin"].to(device),
        **(stockfish_targets(raw, stm_black, device) if "sf_found" in raw else {}),
    )


# ---- python-chess helpers (evaluation, inference, tests) ----


def move_to_action(move: chess.Move, turn: chess.Color) -> int:
    frm, to = move.from_square, move.to_square
    if turn == chess.BLACK:
        frm, to = frm ^ 56, to ^ 56
    if move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        piece = (chess.KNIGHT, chess.BISHOP, chess.ROOK).index(move.promotion)
        return 4096 + piece * 64 + (frm % 8) * 8 + (to % 8)
    return frm * 64 + to


def action_to_move(action: int, board: chess.Board) -> chess.Move:
    if action >= 4096:
        piece, rest = divmod(action - 4096, 64)
        from_file, to_file = divmod(rest, 8)
        frm, to = 48 + from_file, 56 + to_file
        promo = (chess.KNIGHT, chess.BISHOP, chess.ROOK)[piece]
    else:
        frm, to = divmod(action, 64)
        promo = None
    if board.turn == chess.BLACK:
        frm, to = frm ^ 56, to ^ 56
    if promo is None and board.piece_type_at(frm) == chess.PAWN and chess.square_rank(to) in (0, 7):
        promo = chess.QUEEN
    return chess.Move(frm, to, promo)


def legal_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_action(move, board.turn)] = True
    return mask
