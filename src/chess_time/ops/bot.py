"""Lichess bot launcher: `chess-time bot` (plan.md §12).

Writes runs/bot/config.yml for lichess-bot (tools/lichess-bot, from scripts/fetch_tools.sh) and runs
it with its own virtualenv. The API token is never written into this repo: it comes from the
LICHESS_BOT_TOKEN environment variable or from ~/.config/chess_time/lichess_token.

One mode per bot session (plan.md D9):
    strength          Strength mode; accepts rated and casual games
    target --elo N    TargetElo mode at N; accepts casual games only, so the bot's rating stays honest

Challenge filter: standard chess, 3-minute blitz with 0-2 s increment (3+0, 3+1, 3+2), one game at a
time. `--only USER` accepts challenges from those accounts only (testing).
"""

import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
LICHESS_BOT = REPO / "tools" / "lichess-bot"
TOKEN_FILE = Path.home() / ".config" / "chess_time" / "lichess_token"


@dataclass
class BotConfig:
    mode: str = "strength"  # strength | target
    elo: int = 1500
    checkpoint: str = "runs/a0_s5m"
    device: str = "cpu"
    threads: int = 4
    nodes: int = 0  # 0 = search by time (Strength) / policy only (TargetElo)
    engine_overhead_ms: int = 200  # our engine's MoveOverhead
    move_overhead_ms: int = 1000  # lichess-bot's reserve, subtracted from the clock it reports
    matchmaking: bool = False  # challenge other bots at 3+0 / 3+2 when idle
    only: list[str] = field(default_factory=list)  # accept challenges from these users only
    out_dir: Path = Path("runs/bot")


def lichess_bot_config(cfg: BotConfig) -> dict:
    if cfg.mode not in ("strength", "target"):
        raise ValueError(f"mode must be strength or target, not {cfg.mode!r}")
    target = cfg.mode == "target"
    style = f"playing like a {cfg.elo}" if target else "full strength"
    checkpoint = Path(cfg.checkpoint)
    checkpoint = checkpoint if checkpoint.is_absolute() else REPO / checkpoint
    uci_options = {
        "UCI_LimitStrength": target,
        "UCI_Elo": cfg.elo,
        "Nodes": cfg.nodes,
        "MoveOverhead": cfg.engine_overhead_ms,
        "UCI_ShowWDL": True,
    }
    return {
        "url": "https://lichess.org/",
        "engine": {
            "dir": str(REPO / "scripts"),
            "name": "uci.sh",
            "working_dir": str(REPO),
            "protocol": "uci",
            "ponder": False,
            "engine_options": {"checkpoint": str(checkpoint), "device": cfg.device, "threads": cfg.threads},
            "uci_options": uci_options,
            "draw_or_resign": {"resign_enabled": False, "offer_draw_enabled": False},
            "silence_stderr": False,
        },
        "abort_time": 30,
        "move_overhead": cfg.move_overhead_ms,
        "max_takebacks_accepted": 0,
        "quit_after_all_games_finish": True,
        "pgn_directory": str((cfg.out_dir / "games").resolve()),
        "challenge": {
            "concurrency": 1,
            "accept_bot": True,
            "only_bot": False,
            "min_base": 180,
            "max_base": 180,
            "min_increment": 0,
            "max_increment": 2,
            "variants": ["standard"],
            "time_controls": ["blitz"],
            "modes": ["casual"] if target else ["casual", "rated"],
            "allow_list": list(cfg.only),
        },
        "greeting": {
            "hello": f"Hi! I'm {{me}}, a neural network trained on human games ({style}). Good luck!",
            "goodbye": "Good game!",
            "hello_spectators": "Hi! I'm {me}.",
            "goodbye_spectators": "Thanks for watching!",
        },
        "matchmaking": {
            "allow_matchmaking": cfg.matchmaking,
            "challenge_variant": "standard",
            "challenge_timeout": 5,
            "challenge_initial_time": [180],
            "challenge_increment": [0, 2],
            "opponent_rating_difference": 300,
            "challenge_mode": "casual" if target else "rated",
        },
    }


def has_checkpoint(path: str) -> bool:
    """A checkpoint file, or a run directory that already has one (each game loads the newest)."""
    p = Path(path) if Path(path).is_absolute() else REPO / path
    if p.is_file():
        return True
    return any((d / "latest").exists() for d in (p / "checkpoints", p))


def read_token() -> str | None:
    token = os.environ.get("LICHESS_BOT_TOKEN")
    if token:
        return token.strip()
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text().strip() or None
    return None


def write_config(cfg: BotConfig) -> Path:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.out_dir / "config.yml"
    # lichess-bot requires the key; the real token is passed through the environment.
    data = {"token": "set-by-environment", **lichess_bot_config(cfg)}
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def run_bot(cfg: BotConfig, upgrade: bool = False, log=print) -> int:
    python = LICHESS_BOT / ".venv" / "bin" / "python"
    if not python.exists():
        raise SystemExit("lichess-bot is not installed: run scripts/fetch_tools.sh")
    token = read_token()
    if token is None:
        raise SystemExit(f"No Lichess token: set LICHESS_BOT_TOKEN or write it to {TOKEN_FILE} (chmod 600).")
    if not upgrade and not has_checkpoint(cfg.checkpoint):
        raise SystemExit(
            f"{cfg.checkpoint}: no checkpoint yet (a training run writes its first one at step 2,000)"
        )
    config = write_config(cfg)
    logfile = cfg.out_dir / f"lichess-bot-{datetime.now():%Y%m%d-%H%M%S}.log"
    cmd = [
        str(python),
        "lichess-bot.py",
        "--config",
        str(config.resolve()),
        "--logfile",
        str(logfile.resolve()),
    ]
    if upgrade:
        cmd.append("-u")  # irreversible: turns the account into a BOT account
    mode = f"TargetElo {cfg.elo}, casual only" if cfg.mode == "target" else "Strength, rated and casual"
    log(f"bot: {mode}; checkpoint {cfg.checkpoint} on {cfg.device}; log {logfile}")
    log("Ctrl-C stops the bot after the current game.")
    env = {**os.environ, "LICHESS_BOT_TOKEN": token}
    return subprocess.run(cmd, cwd=LICHESS_BOT, env=env).returncode
