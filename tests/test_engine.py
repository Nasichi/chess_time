import os
import random
import sys
from dataclasses import asdict

import chess
import chess.engine
import chess.pgn
import chess_time_core
import numpy as np
import pytest
import torch
from pgn_helpers import random_game, to_pgn

from chess_time.data import features as feat
from chess_time.engine import uci
from chess_time.engine.net import Net, history_plies, legal_actions
from chess_time.engine.play import parse_tc, play, render
from chess_time.engine.player import Player, PlayerConfig
from chess_time.model.chessformer import Chessformer, config_from
from chess_time.search.timeman import Limits, TimeConfig, budget
from chess_time.train import checkpoint


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A run directory with one checkpoint of an untrained tiny model."""
    run = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    model = Chessformer(config_from("tiny"))
    state = {"model": model.state_dict(), "model_config": asdict(model.cfg), "step": 0}
    checkpoint.save(run / "checkpoints", 0, state, keep=1)
    return run


@pytest.fixture(scope="module")
def net(run_dir):
    return Net(run_dir, "cpu")


def test_history_matches_training_inputs():
    """Positions encoded from python-chess give exactly the training features of the packed game."""
    rng = random.Random(5)
    for _ in range(4):
        moves = random_game(rng, 40)
        plies, offsets, ok = chess_time_core.pack_movetexts([to_pgn(moves, {}).split("\n\n", 1)[1]])
        assert ok[0] and offsets[-1] == len(moves)
        board = chess.Board()
        for k, move in enumerate(moves):
            rows = np.maximum(k - np.arange(feat.HISTORY), 0)
            packed = torch.from_numpy(plies[rows][None])
            ours, n = history_plies(board)
            assert n == min(k + 1, feat.HISTORY)
            expected = feat.features(packed, torch.tensor([n]))
            got = feat.features(torch.from_numpy(ours[None]), torch.tensor([n]))
            assert torch.equal(expected, got), f"ply {k}: {board.fen()}"
            board.push(move)


def test_legal_actions_cover_promotions_and_castling():
    board = chess.Board("r3k2r/1P6/8/8/8/8/8/R3K2R w KQkq - 0 1")
    moves, actions = legal_actions(board)
    assert len(set(actions.tolist())) == len(moves)  # one action per legal move
    for move, action in zip(moves, actions, strict=True):
        assert feat.action_to_move(int(action), board) == move


def test_net_loads_run_dir_and_evaluates(net, run_dir):
    assert net.path.parent == run_dir / "checkpoints"
    logits, wdl = net.evaluate_board(chess.Board(), 1500, 1500)
    assert logits.shape == (feat.N_ACTIONS,) and np.isclose(wdl.sum(), 1.0)


def test_player_modes(net):
    board = chess.Board()
    strength = Player(net, PlayerConfig(nodes=1))  # policy only
    assert strength.ratings() == (2800, 2800) and strength.temperature() == 0
    first = strength.choose(board).move
    assert all(strength.choose(board).move == first for _ in range(3))  # argmax: deterministic
    assert first in board.legal_moves

    target = Player(net, PlayerConfig(limit_strength=True, elo=1200, opponent_elo=1650, seed=1))
    assert target.ratings() == (1200, 1650) and target.temperature() == 1.0
    sampled = {target.choose(board).move for _ in range(30)}
    assert len(sampled) > 1 and sampled <= set(board.legal_moves)


def test_time_budget():
    cfg = TimeConfig()
    b = budget(Limits(wtime=180_000, btime=180_000), chess.WHITE, cfg)
    assert b.time_ms == pytest.approx((180_000 - 300) / 30) and not b.policy_only
    b = budget(Limits(wtime=180_000, btime=90_000, winc=2000, binc=2000), chess.BLACK, cfg)
    assert b.time_ms == pytest.approx((90_000 - 300) / 30 + 1500)
    assert budget(Limits(btime=8_000), chess.BLACK, cfg).max_nodes == cfg.panic_nodes
    assert budget(Limits(wtime=2_000), chess.WHITE, cfg).policy_only
    assert budget(Limits(movetime=1000), chess.WHITE, cfg).time_ms == 700
    assert budget(Limits(infinite=True), chess.WHITE, cfg).time_ms is None
    assert budget(Limits(), chess.WHITE, cfg).time_ms == cfg.untimed_ms
    assert budget(Limits(wtime=1_000_000), chess.WHITE, cfg).time_ms <= 1_000_000 * cfg.max_share


def test_uci_parsing():
    board = uci.parse_position("fen 8/8/8/8/8/8/4k3/K6R w - - 0 1 moves h1h2".split())
    assert board.fen().startswith("8/8/8/8/8/8/4k2R/K7 b")
    assert uci.parse_position(["startpos", "moves", "e2e4"]).piece_at(chess.E4) == chess.Piece.from_symbol(
        "P"
    )
    limits = uci.parse_go("wtime 1000 btime 2000 winc 10 binc 20 movestogo 5".split())
    assert (limits.wtime, limits.btime, limits.winc, limits.binc, limits.movestogo) == (1000, 2000, 10, 20, 5)
    assert uci.parse_go(["infinite"]).infinite
    assert uci.opponent_elo("GM 2650 human Someone") == 2650 and uci.opponent_elo("none") is None
    assert uci.value_to_cp(0.0) == 0 and uci.value_to_cp(0.5) > 0 > uci.value_to_cp(-0.5)


class Lines:
    def __init__(self):
        self.lines: list[str] = []

    def write(self, text: str) -> None:
        self.lines.extend(t for t in text.splitlines() if t)

    def flush(self) -> None:
        pass


def test_uci_in_process(run_dir):
    out = Lines()
    engine = uci.UciEngine(str(run_dir), "cpu", out)
    for line in [
        "uci",
        "setoption name Nope value 1",
        "isready",
        "position startpos moves e2e4",
        "go nodes 1",
    ]:
        engine.handle(line)
    engine.wait()
    assert "uciok" in out.lines and "readyok" in out.lines
    assert any(line.startswith("info string unknown option Nope") for line in out.lines)
    bestmove = out.lines[-1].split()
    assert bestmove[0] == "bestmove"
    assert chess.Move.from_uci(bestmove[1]) in uci.parse_position(["startpos", "moves", "e2e4"]).legal_moves
    engine.handle("position fen not a fen")
    assert out.lines[-1].startswith("info string error")
    assert engine.handle("quit") is False


def test_uci_with_python_chess(run_dir):
    """Full protocol round trip in a subprocess, the way GUIs, fastchess and lichess-bot use it."""
    env = {**os.environ, "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "-m", "chess_time.engine.uci", "--checkpoint", str(run_dir)]
    engine = chess.engine.SimpleEngine.popen_uci(cmd, env=env, timeout=60)
    try:
        assert engine.id["name"] == "chess_time"
        assert {"UCI_LimitStrength", "UCI_Elo", "Nodes"} <= set(engine.options)
        board = chess.Board()
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": 1100, "UCI_ShowWDL": True})
        opponent = chess.engine.Opponent("Tester", None, 1700, False)
        for _ in range(6):
            result = engine.play(board, chess.engine.Limit(white_clock=60, black_clock=60), opponent=opponent)
            assert result.move in board.legal_moves
            board.push(result.move)
        info = engine.analyse(board, chess.engine.Limit(time=0.2))
        assert info["score"].relative is not None and "wdl" in info
        with engine.analysis(board) as analysis:  # go infinite + stop (policy only)
            next(iter(analysis))
            analysis.stop()
            assert analysis.wait().move in board.legal_moves

        engine.configure({"UCI_LimitStrength": False})  # Strength mode searches
        info = engine.analyse(board, chess.engine.Limit(nodes=40))
        assert info["nodes"] >= 40 and info["pv"][0] in board.legal_moves
        with engine.analysis(board) as analysis:
            for info in analysis:
                if info.get("nodes", 0) > 0:
                    break
            analysis.stop()
            assert analysis.wait().move in board.legal_moves
    finally:
        engine.quit()


def scripted(lines):
    it = iter(lines)
    return lambda prompt: next(it)


def test_play_resign_and_undo(net, tmp_path):
    out = []
    result, path = play(
        Player(net, PlayerConfig(nodes=1)),
        chess.WHITE,
        read=scripted(["help", "xyz", "e4", "undo", "d4", "Nf3", "resign"]),
        write=out.append,
        out_dir=tmp_path,
    )
    assert result == "0-1" and path.exists()
    assert any("Not a legal move" in line for line in out)
    game = chess.pgn.read_game(path.open())
    moves = [m.uci() for m in game.mainline_moves()]
    assert moves[0] == "d2d4" and moves[2] == "g1f3" and len(moves) == 4
    assert game.headers["White"] == "You" and game.headers["Result"] == "0-1"


def test_play_flags_on_time(net, tmp_path):
    now = [0.0]
    moves = iter(["e5", "Nc6"])

    def slow_human(prompt):  # each of your moves takes 100 s; the engine's take no time
        now[0] += 100.0
        return next(moves)

    result, path = play(
        Player(net, PlayerConfig(nodes=1)),
        chess.BLACK,
        tc=parse_tc("3+0"),
        read=slow_human,
        write=lambda _: None,
        clock=lambda: now[0],
        out_dir=tmp_path,
    )
    assert result == "1-0" and "time" in chess.pgn.read_game(path.open()).headers["Termination"]


def test_play_quit_and_render(net, tmp_path):
    assert play(
        Player(net), chess.WHITE, read=scripted(["quit"]), write=lambda _: None, out_dir=tmp_path
    ) == (
        "*",
        None,
    )
    assert not list(tmp_path.glob("*.pgn"))
    assert parse_tc("3+2") == (180_000, 2_000) and parse_tc(None) is None
    text = render(chess.Board(), chess.BLACK)
    assert (
        text.splitlines()[0].startswith("1  R N B K Q") and text.splitlines()[-1].strip() == "h g f e d c b a"
    )
