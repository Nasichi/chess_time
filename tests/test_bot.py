import subprocess
from pathlib import Path

import pytest
import yaml

from chess_time.ops import bot
from chess_time.ops.bot import BotConfig, lichess_bot_config, read_token, run_bot, write_config


def test_modes_and_challenge_filter():
    strength = lichess_bot_config(BotConfig())
    target = lichess_bot_config(BotConfig(mode="target", elo=1300, only=["me"]))
    assert strength["challenge"]["modes"] == ["casual", "rated"]
    assert target["challenge"]["modes"] == ["casual"] and target["challenge"]["allow_list"] == ["me"]
    for c in (strength, target):
        ch = c["challenge"]
        assert (ch["min_base"], ch["max_base"], ch["min_increment"], ch["max_increment"]) == (180, 180, 0, 2)
        assert ch["variants"] == ["standard"] and ch["concurrency"] == 1
        assert (
            c["engine"]["ponder"] is False and Path(c["engine"]["engine_options"]["checkpoint"]).is_absolute()
        )
    assert target["engine"]["uci_options"]["UCI_LimitStrength"] is True
    assert target["engine"]["uci_options"]["UCI_Elo"] == 1300
    assert strength["engine"]["uci_options"]["UCI_LimitStrength"] is False
    with pytest.raises(ValueError):
        lichess_bot_config(BotConfig(mode="blitz"))


def test_token_never_written(tmp_path, monkeypatch):
    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_secret")
    assert read_token() == "lip_secret"
    path = write_config(BotConfig(out_dir=tmp_path))
    assert (
        "lip_secret" not in path.read_text()
        and yaml.safe_load(path.read_text())["engine"]["name"] == "uci.sh"
    )

    monkeypatch.delenv("LICHESS_BOT_TOKEN")
    monkeypatch.setattr(bot, "TOKEN_FILE", tmp_path / "token")
    assert read_token() is None
    (tmp_path / "token").write_text("lip_file\n")
    assert read_token() == "lip_file"


def test_run_bot_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "LICHESS_BOT", tmp_path / "missing")
    with pytest.raises(SystemExit, match="fetch_tools"):
        run_bot(BotConfig(out_dir=tmp_path))
    fake = tmp_path / "lb"
    (fake / ".venv" / "bin").mkdir(parents=True)
    (fake / ".venv" / "bin" / "python").touch()
    monkeypatch.setattr(bot, "LICHESS_BOT", fake)
    monkeypatch.delenv("LICHESS_BOT_TOKEN", raising=False)
    monkeypatch.setattr(bot, "TOKEN_FILE", tmp_path / "token")
    with pytest.raises(SystemExit, match="token"):
        run_bot(BotConfig(out_dir=tmp_path))
    monkeypatch.setenv("LICHESS_BOT_TOKEN", "x")
    with pytest.raises(SystemExit, match="no checkpoint yet"):
        run_bot(BotConfig(checkpoint=str(tmp_path / "nope"), out_dir=tmp_path))
    (tmp_path / "run" / "checkpoints").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no checkpoint yet"):  # run started, nothing saved yet
        run_bot(BotConfig(checkpoint=str(tmp_path / "run"), out_dir=tmp_path))
    assert bot.has_checkpoint(str(Path(__file__)))  # a file counts


@pytest.mark.skipif(not (bot.LICHESS_BOT / ".venv").exists(), reason="run scripts/fetch_tools.sh first")
def test_config_passes_lichess_bot_validation(tmp_path):
    for mode in ("strength", "target"):
        path = write_config(BotConfig(mode=mode, out_dir=tmp_path / mode))
        code = f"import sys; sys.path.insert(0, '.'); import lib.config as c; c.load_config({str(path)!r})"
        proc = subprocess.run(
            [str(bot.LICHESS_BOT / ".venv" / "bin" / "python"), "-I", "-c", code],
            cwd=bot.LICHESS_BOT,
            env={"LICHESS_BOT_TOKEN": "dummy", "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
