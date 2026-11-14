import chess_time_core
import torch


def test_gpu_hidden_from_tests():
    assert not torch.cuda.is_available()


def test_rust_extension_loads():
    assert chess_time_core.version() == "0.1.0"
