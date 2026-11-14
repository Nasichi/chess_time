import random
from dataclasses import asdict
from pathlib import Path

import chess
import pytest
import torch
from pgn_helpers import blitz_headers, random_game, to_pgn

from chess_time.data import lichess
from chess_time.eval.book import BookConfig, build_book
from chess_time.eval.match import (
    MatchConfig,
    fastchess_command,
    format_result,
    parse_spec,
    rating_mle,
    results_from_pgn,
    run_match,
    summarize,
)
from chess_time.model.chessformer import Chessformer, config_from
from chess_time.train import checkpoint

TOOLS = Path(__file__).parents[1] / "tools"


def test_engine_specs():
    ours = parse_spec("run=runs/no_such_run Nodes=800 name=a0")  # existing paths become absolute
    assert ours.name == "a0" and ours.cmd == "scripts/uci.sh"
    assert ours.args == ["--checkpoint", "runs/no_such_run", "--device", "cpu"]
    assert ours.options == {"Nodes": "800", "Threads": "1"}

    sf = parse_spec("stockfish UCI_Elo=1500 tc=60+1")
    assert sf.name == "sf1500" and sf.cmd == "tools/stockfish" and sf.limits == {"tc": "60+1"}
    assert sf.options["UCI_LimitStrength"] == "true" and sf.options["Threads"] == "1"
    assert parse_spec("cmd=/opt/lc0 Hash=64").name == "lc0"
    for bad in ["stockfish UCI_Elo=900", "Nodes=3", "run=x bogus"]:
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_fastchess_command(tmp_path):
    a, b = parse_spec("run=runs/x"), parse_spec("stockfish UCI_Elo=2000")
    cmd = fastchess_command(a, b, MatchConfig(games=7, nodes=400, tc=None, sprt=(0, 10)), tmp_path)
    text = " ".join(cmd)
    assert "args=--checkpoint runs/x --device cpu" in cmd and "option.UCI_Elo=2000" in cmd
    assert "-rounds 4 -repeat" in text and "nodes=400" in cmd and "tc=" not in text
    assert "-sprt elo0=0 elo1=10" in text and f"file={tmp_path.resolve() / 'games.pgn'}" in cmd
    assert "-openings" in cmd and "-concurrency" in cmd


def test_result_statistics(tmp_path):
    r = summarize(60, 0, 40)
    assert r["score"] == 0.6 and r["elo"] == pytest.approx(70.4, abs=0.1)
    assert r["elo_low"] < r["elo"] < r["elo_high"]
    assert summarize(10, 0, 0)["elo"] is None and "unbounded" in format_result(summarize(0, 0, 4))

    pgn = tmp_path / "g.pgn"
    games = [("A", "B", "1-0"), ("B", "A", "1-0"), ("A", "B", "1/2-1/2"), ("B", "A", "0-1"), ("A", "B", "*")]
    pgn.write_text("".join(f'[White "{w}"]\n[Black "{b}"]\n[Result "{r}"]\n\n{r}\n\n' for w, b, r in games))
    r = results_from_pgn(pgn, "A")
    assert (r["wins"], r["draws"], r["losses"]) == (2, 1, 1)

    true = 1800
    rungs = [(opp, 100 / (1 + 10 ** ((opp - true) / 400)), 100) for opp in (1500, 1800, 2100)]
    fit = rating_mle(rungs)
    assert fit["elo"] == pytest.approx(true, abs=1) and fit["bounded"] and 40 < fit["ci95"] < 120
    assert not rating_mle([(1500, 10, 10)])["bounded"]


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = random.Random(8)
    pgn = root / "sample.pgn"
    pgn.write_text("\n\n".join(to_pgn(random_game(rng, 50), blitz_headers(rng)) for _ in range(60)) + "\n")
    cfg = lichess.FetchConfig(threads=1, min_free_gb=0)
    lichess.fetch_month("2026-10", root / "packed", cfg, source=str(pgn), log=lambda *_: None)
    return root / "packed"


def test_book(packed, tmp_path):
    out = tmp_path / "book.epd"
    n = build_book(packed, ["2026-10"], out, BookConfig(n=20, min_elo=0), log=lambda *_: None)
    lines = out.read_text().splitlines()
    assert n == len(lines) == 20 and len(set(lines)) == 20
    for line in lines:
        board, _ = chess.Board.from_epd(line)
        assert board.is_valid() and not board.is_game_over()
    with pytest.raises(FileNotFoundError):
        build_book(packed, ["2020-01"], out, BookConfig(n=5), log=lambda *_: None)


@pytest.mark.skipif(
    not (TOOLS / "fastchess").exists() or not (TOOLS / "stockfish").exists(),
    reason="run scripts/fetch_tools.sh first",
)
def test_match_end_to_end(packed, tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).parents[1])  # scripts/uci.sh and tools/ are repo-relative
    run = tmp_path / "run"
    torch.manual_seed(0)
    model = Chessformer(config_from("tiny"))
    checkpoint.save(
        run / "checkpoints", 0, {"model": model.state_dict(), "model_config": asdict(model.cfg)}, 1
    )
    book = tmp_path / "book.epd"
    build_book(packed, ["2026-10"], book, BookConfig(n=4, min_elo=0), log=lambda *_: None)
    cfg = MatchConfig(games=2, tc=None, nodes=30, concurrency=2, book=str(book))
    result = run_match(
        parse_spec(f"run={run} name=tiny"), parse_spec("stockfish"), cfg, tmp_path / "m", print
    )
    assert result["games"] == 2 and (tmp_path / "m" / "result.json").exists()
    assert (tmp_path / "m" / "config.json").exists()  # fastchess state stays in the match directory
    assert not (Path.cwd() / "config.json").exists()
