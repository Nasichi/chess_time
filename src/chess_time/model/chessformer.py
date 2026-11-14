"""Chessformer-style encoder (after Maia-3 / Chessformer, arXiv 2605.19091).

64 square tokens in the side-to-move perspective, conditioned on both players' ratings and on the
label source (human or engine). Self-attention gets a position-dependent Geometric Attention Bias
(GAB): a small per-layer network summarises the board into per-head mixing weights over a shared
set of 64x64 bias templates.

Heads:
    policy        4288 logits (from-to dot product + per-piece promotion biases)
    wdl           human game outcome, win/draw/loss for the side to move
    engine_value  HL-Gauss bins over the engine's win probability (trained only with Stockfish labels)
"""

import math
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from chess_time.data.features import N_FEATURES

MAX_ELO = 5000.0
HUMAN, ENGINE = 0, 1  # label source embedding
ENGINE_ELO = 3000  # rating conditioning (both sides) for the engine source, in training and play


@dataclass(frozen=True)
class ChessformerConfig:
    d_model: int = 256
    n_layers: int = 8
    head_dim: int = 32
    mlp_ratio: int = 2
    n_features: int = N_FEATURES
    rating_dim: int = 128
    n_sources: int = 2  # 0 human, 1 engine
    source_dim: int = 16
    gab: bool = True
    gab_d1: int = 16  # per-square compression
    gab_d2: int = 64  # board summary
    gab_d3: int = 64  # templates per head
    value_hidden: int = 128
    engine_value_bins: int = 64

    @property
    def n_heads(self) -> int:
        return self.d_model // self.head_dim


PRESETS = {
    "tiny": ChessformerConfig(
        d_model=64, n_layers=2, rating_dim=16, source_dim=8, gab_d1=4, gab_d2=16, gab_d3=8, value_hidden=32
    ),
    "s3m": ChessformerConfig(d_model=192),
    "s5m": ChessformerConfig(d_model=256),
    "m23m": ChessformerConfig(d_model=512, gab_d1=32, gab_d2=128, gab_d3=128),
}


def config_from(preset: str, **overrides) -> ChessformerConfig:
    return replace(PRESETS[preset], **overrides)


class RatingEmbedding(nn.Module):
    """Linear interpolation between a learned 'weak' (Elo 0) and 'strong' (Elo 5000) vector."""

    def __init__(self, dim: int):
        super().__init__()
        self.weak = nn.Parameter(torch.randn(dim) * 0.02)
        self.strong = nn.Parameter(torch.randn(dim) * 0.02)

    def forward(self, elo: torch.Tensor) -> torch.Tensor:
        t = (elo.float() / MAX_ELO).clamp(0.0, 1.0)[:, None]
        return self.weak + t * (self.strong - self.weak)


class GeometricAttentionBias(nn.Module):
    def __init__(self, cfg: ChessformerConfig, templates: nn.Linear):
        super().__init__()
        self.n_heads, self.d3 = cfg.n_heads, cfg.gab_d3
        self.compress = nn.Linear(cfg.d_model, cfg.gab_d1, bias=False)
        self.summary = nn.Sequential(
            nn.Linear(64 * cfg.gab_d1, cfg.gab_d2), nn.GELU(), nn.LayerNorm(cfg.gab_d2)
        )
        self.mix = nn.Sequential(
            nn.Linear(cfg.gab_d2, cfg.n_heads * cfg.gab_d3), nn.GELU(), nn.LayerNorm(cfg.n_heads * cfg.gab_d3)
        )
        self.templates = templates  # shared across layers: d3 → 64*64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        z = self.summary(self.compress(x).flatten(1))
        z = self.mix(z).view(b, self.n_heads, self.d3)
        return self.templates(z).view(b, self.n_heads, 64, 64)


class Block(nn.Module):
    def __init__(self, cfg: ChessformerConfig, templates: nn.Linear | None):
        super().__init__()
        d = cfg.d_model
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, cfg.mlp_ratio * d), nn.GELU(), nn.Linear(cfg.mlp_ratio * d, d))
        self.gab = GeometricAttentionBias(cfg, templates) if templates is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        bias = self.gab(h).to(q.dtype) if self.gab is not None else None
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.ln2(x))


class ValueHead(nn.Module):
    def __init__(self, d: int, hidden: int, outputs: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.mean(dim=1))


class PolicyHead(nn.Module):
    """From-square queries · to-square keys, plus promotion biases from last-rank keys."""

    def __init__(self, d: int):
        super().__init__()
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.promo = nn.Linear(d, 4)  # queen, knight, bishop, rook
        self.scale = 1.0 / math.sqrt(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k = self.query(x), self.key(x)
        logits = torch.einsum("bfd,btd->bft", q, k) * self.scale  # [B, 64 from, 64 to]
        promo = self.promo(k[:, 56:64])  # [B, 8 to-files, 4]
        rank7_to_8 = logits[:, 48:56, 56:64]  # [B, 8 from-files, 8 to-files]
        queen = rank7_to_8 + promo[:, None, :, 0]
        under = rank7_to_8[:, None] + promo[..., 1:].permute(0, 2, 1)[:, :, None, :]  # [B, 3, 8, 8]
        logits = torch.cat([logits[:, :48], torch.cat([logits[:, 48:56, :56], queen], 2), logits[:, 56:]], 1)
        return torch.cat([logits.flatten(1), under.flatten(1)], dim=1)


class Chessformer(nn.Module):
    def __init__(self, cfg: ChessformerConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.self_rating = RatingEmbedding(cfg.rating_dim)
        self.opp_rating = RatingEmbedding(cfg.rating_dim)
        self.source = nn.Embedding(cfg.n_sources, cfg.source_dim)
        self.embed = nn.Linear(cfg.n_features + 2 * cfg.rating_dim + cfg.source_dim, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        templates = None
        if cfg.gab:
            templates = nn.Linear(cfg.gab_d3, 64 * 64)
            nn.init.zeros_(templates.weight)  # start without attention bias
            nn.init.zeros_(templates.bias)
        self.templates = templates
        self.blocks = nn.ModuleList(Block(cfg, templates) for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(d)
        self.policy = PolicyHead(d)
        self.wdl = ValueHead(d, cfg.value_hidden, 3)
        self.engine_value = ValueHead(d, cfg.value_hidden, cfg.engine_value_bins)

    def forward(
        self,
        features: torch.Tensor,
        self_elo: torch.Tensor,
        opp_elo: torch.Tensor,
        source: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = features.shape[0]
        if source is None:
            source = torch.zeros(b, dtype=torch.long, device=features.device)
        cond = torch.cat([self.self_rating(self_elo), self.opp_rating(opp_elo), self.source(source)], dim=-1)
        x = torch.cat([features, cond[:, None, :].expand(b, 64, cond.shape[-1]).to(features.dtype)], -1)
        x = self.embed(x) + self.square
        for block in self.blocks:
            x = block(x)
        x = self.ln(x)
        return {"policy": self.policy(x), "wdl": self.wdl(x), "engine_value": self.engine_value(x)}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def hl_gauss_targets(p: torch.Tensor, bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    """Soft labels over `bins` uniform bins on [0, 1] for targets p in [0, 1] (HL-Gauss)."""
    edges = torch.linspace(0.0, 1.0, bins + 1, device=p.device)
    sigma = sigma_ratio / bins
    cdf = torch.special.ndtr((edges[None, :] - p[:, None]) / sigma)
    probs = cdf[:, 1:] - cdf[:, :-1]
    return probs / probs.sum(dim=1, keepdim=True)


def hl_gauss_mean(logits: torch.Tensor) -> torch.Tensor:
    bins = logits.shape[-1]
    centers = (torch.arange(bins, device=logits.device) + 0.5) / bins
    return (logits.softmax(-1) * centers).sum(-1)
