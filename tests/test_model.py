import pytest
import torch

from chess_time.data.features import N_ACTIONS, N_FEATURES
from chess_time.model.chessformer import Chessformer, config_from, hl_gauss_mean, hl_gauss_targets


def inputs(b: int = 3):
    torch.manual_seed(0)
    return (
        torch.rand(b, 64, N_FEATURES),
        torch.tensor([800, 1500, 2600][:b]),
        torch.tensor([900, 1500, 2400][:b]),
    )


@pytest.mark.parametrize(
    "preset,low,high", [("s3m", 2.5e6, 4.0e6), ("s5m", 4.5e6, 6.5e6), ("m23m", 18e6, 26e6)]
)
def test_preset_sizes(preset, low, high):
    n = Chessformer(config_from(preset)).n_params()
    assert low <= n <= high, n


@pytest.mark.parametrize("gab", [True, False])
def test_output_shapes_and_gradients(gab):
    model = Chessformer(config_from("tiny", gab=gab))
    out = model(*inputs())
    assert out["policy"].shape == (3, N_ACTIONS)
    assert out["wdl"].shape == (3, 3)
    assert out["engine_value"].shape == (3, model.cfg.engine_value_bins)
    (out["policy"].logsumexp(-1).sum() + out["wdl"].sum()).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None and "engine_value" not in n]
    assert not missing


def test_rating_and_source_change_the_output():
    model = Chessformer(config_from("tiny"))
    x, s, o = inputs()
    base = model(x, s, o)["policy"]
    assert not torch.allclose(base, model(x, s + 500, o)["policy"])
    assert not torch.allclose(base, model(x, s, o, source=torch.ones(3, dtype=torch.long))["policy"])


def test_promotion_logits_layout():
    model = Chessformer(config_from("tiny"))
    out = model(*inputs())["policy"]
    # Under-promotion slots exist only for rank-7 → rank-8 moves; queen promotions share the from-to slot.
    assert torch.isfinite(out).all()
    assert out[:, 4096:].shape[1] == 192


def test_hl_gauss_roundtrip():
    p = torch.tensor([0.05, 0.5, 0.93])
    t = hl_gauss_targets(p, 64)
    assert torch.allclose(t.sum(-1), torch.ones(3))
    assert torch.allclose(hl_gauss_mean(t.log()), p, atol=0.01)
