import random
import threading
import time
from dataclasses import asdict

import chess
import chess_time_core
import numpy as np
import pytest
import torch
from pgn_helpers import random_game

from chess_time.data import features as feat
from chess_time.engine.net import Net, history_plies, legal_actions
from chess_time.engine.player import Player, PlayerConfig
from chess_time.model.chessformer import Chessformer, config_from
from chess_time.search.mcts import SearchConfig, Searcher
from chess_time.search.timeman import Limits
from chess_time.train import checkpoint

MATE_IN_ONE = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    run = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    model = Chessformer(config_from("tiny"))
    checkpoint.save(
        run / "checkpoints", 0, {"model": model.state_dict(), "model_config": asdict(model.cfg)}, 1
    )
    return Net(run, "cpu")


def test_tree_leaves_match_python_encoding():
    """The tree's leaf positions and move indices agree with the python-chess path used in training."""
    rng = random.Random(3)
    for _ in range(20):
        board = chess.Board()
        for move in random_game(rng, rng.randint(0, 60)):
            board.push(move)
        if board.is_game_over():
            continue
        tree = chess_time_core.Mcts(chess.STARTING_FEN, [m.uci() for m in board.move_stack])
        plies, hist_len, actions, offsets = tree.select(1)  # the root itself
        ours, n = history_plies(board)
        assert hist_len[0] == n
        got = feat.features(torch.from_numpy(plies), torch.from_numpy(hist_len))
        assert torch.equal(got, feat.features(torch.from_numpy(ours[None]), torch.tensor([n])))
        _, expected = legal_actions(board)
        assert sorted(actions.tolist()) == sorted(expected.tolist())
        assert offsets.tolist() == [0, len(expected)]


def test_select_requires_expand():
    tree = chess_time_core.Mcts(chess.STARTING_FEN, [])
    tree.select(1)
    with pytest.raises(ValueError):
        tree.select(1)
    with pytest.raises(ValueError):
        tree.expand(np.zeros(3, np.float32), np.zeros(1, np.float32), np.zeros(1, np.float32))
    with pytest.raises(ValueError):
        chess_time_core.Mcts(chess.STARTING_FEN, ["e2e5"])


def test_search_finds_mate_in_one(net):
    board = chess.Board(MATE_IN_ONE)
    result = Searcher(net, SearchConfig(batch=16)).search(board, 1500, 1500, max_nodes=300)
    assert result.move == chess.Move.from_uci("a1a8")
    assert result.value > 0.5 and result.nodes >= 300
    assert result.pv[0] == result.move and sum(n for _, n, _, _ in result.visits) >= 300


def test_tree_is_reused_between_moves(net):
    searcher = Searcher(net, SearchConfig(batch=16))
    board = chess.Board()
    first = searcher.search(board, 1500, 1500, max_nodes=400)
    tree = searcher._tree
    board.push(first.move)
    board.push(first.pv[1] if len(first.pv) > 1 else next(iter(board.legal_moves)))
    second = searcher.search(board, 1500, 1500, max_nodes=50)
    assert searcher._tree is tree  # re-rooted, not rebuilt
    assert tree.visits >= second.nodes
    searcher.search(board, 1600, 1500, max_nodes=10)  # other conditioning: fresh tree
    assert searcher._tree is not tree


def test_stop_and_info(net):
    infos = []
    stop = threading.Event()
    searcher = Searcher(net, SearchConfig(batch=8, info_every_s=0.0))
    timer = threading.Timer(0.3, stop.set)
    timer.start()
    started = time.monotonic()
    result = searcher.search(chess.Board(), 1500, 1500, stop=stop, on_info=infos.append)
    assert time.monotonic() - started < 5 and result.nodes > 0 and infos


def test_player_search_and_modes(net):
    board = chess.Board()
    strength = Player(net, PlayerConfig(nodes=64))
    choice = strength.choose(board)
    assert 64 <= choice.nodes and choice.move in board.legal_moves and abs(sum(choice.wdl) - 1) < 1e-4
    assert strength.search_limits(Limits(wtime=2_000), chess.WHITE) is None  # under 3 s: policy only
    assert strength.search_limits(Limits(wtime=8_000), chess.WHITE)[1] == 64  # panic: node cap
    timed = Player(net).search_limits(Limits(wtime=180_000, winc=2_000), chess.WHITE)
    assert timed[1] is None and 5_000 < timed[0] < 8_000

    target = Player(net, PlayerConfig(limit_strength=True, elo=1300, seed=0))
    assert target.search_limits(Limits(wtime=180_000), chess.WHITE) is None  # policy only by default
    target.cfg.nodes = 32
    assert target.choose(board).nodes >= 32
    only = chess.Board("k7/8/8/8/8/8/1q6/K7 w - - 0 1")  # one legal move: no search
    assert Player(net).choose(only).nodes == 1
