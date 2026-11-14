"""Engine matches through fastchess, and the Stockfish ladder (plan.md §11).

Engines are given as specs of space-separated key=value pairs:

    "run=runs/a0_s5m Nodes=800"      our engine (scripts/uci.sh) on that checkpoint, CPU by default
    "stockfish UCI_Elo=1500"         Stockfish from tools/, strength-limited when UCI_Elo is given
    "cmd=/path/to/engine Hash=64"    any other UCI engine

Reserved keys: name, run, device (our engine), cmd, stockfish, and the per-engine limits tc, nodes,
st. Every other key=value is passed to the engine as a UCI option. Our engines get Threads=1 unless
set, so concurrent games don't fight over the CPU.

Every opening is played twice with colours swapped. Results are computed from the PGN that
fastchess writes: score, and the Elo difference with a 95 % interval.
"""

import json
import math
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chess.pgn

FASTCHESS = "tools/fastchess"
STOCKFISH = "tools/stockfish"
SF_ELO_RANGE = (1320, 3190)  # Stockfish 19 UCI_Elo


@dataclass
class EngineSpec:
    name: str
    cmd: str
    args: list[str] = field(default_factory=list)
    options: dict[str, str] = field(default_factory=dict)
    limits: dict[str, str] = field(default_factory=dict)  # tc / nodes / st for this engine only


def _abs(path: str) -> str:
    """Absolute path for files given relative to the current directory (fastchess runs in out_dir)."""
    return str(Path(path).resolve()) if Path(path).exists() else path


def parse_spec(text: str, stockfish: str = STOCKFISH) -> EngineSpec:
    kv, flags = {}, []
    for token in shlex.split(text):
        key, eq, value = token.partition("=")
        if eq:
            kv[key] = value
        else:
            flags.append(token)
    limits = {k: kv.pop(k) for k in ("tc", "nodes", "st") if k in kv}
    name = kv.pop("name", None)
    if "stockfish" in flags or "stockfish" in kv:
        cmd = kv.pop("stockfish", None) or stockfish
        kv.setdefault("Threads", "1")
        kv.setdefault("Hash", "16")
        if "UCI_Elo" in kv:
            lo, hi = SF_ELO_RANGE
            if not lo <= int(kv["UCI_Elo"]) <= hi:
                raise ValueError(f"Stockfish UCI_Elo must be within {lo}..{hi}")
            kv.setdefault("UCI_LimitStrength", "true")
        spec = EngineSpec(name or f"sf{kv.get('UCI_Elo', '')}", cmd)
    elif "run" in kv:
        run = kv.pop("run")
        args = ["--checkpoint", _abs(run), "--device", kv.pop("device", "cpu")]
        kv.setdefault("Threads", "1")
        spec = EngineSpec(name or Path(run).name, "scripts/uci.sh", args)
    elif "cmd" in kv:
        cmd = kv.pop("cmd")
        spec = EngineSpec(name or Path(cmd).name, cmd)
    else:
        raise ValueError(f"engine spec needs run=, stockfish or cmd=: {text!r}")
    unknown = [f for f in flags if f != "stockfish"]
    if unknown:
        raise ValueError(f"engine spec: unexpected {unknown} in {text!r}")
    spec.options, spec.limits = kv, limits
    return spec


@dataclass
class MatchConfig:
    games: int = 100
    tc: str | None = "10+0.1"  # fastchess/cute-chess format: [moves/]minutes:seconds+increment or seconds+inc
    nodes: int | None = None  # fixed nodes for both instead of a clock (research comparisons)
    concurrency: int = 4
    book: str | None = "data/books/val.epd"
    seed: int = 0
    sprt: tuple[float, float] | None = None  # (elo0, elo1), normalized Elo; stops early when decided
    adjudicate: bool = True
    fastchess: str = FASTCHESS


def fastchess_command(a: EngineSpec, b: EngineSpec, cfg: MatchConfig, out_dir: Path) -> list[str]:
    """fastchess arguments; run them with cwd=out_dir (fastchess writes config.json there)."""
    out_dir = out_dir.resolve()
    cmd = [_abs(cfg.fastchess)]
    for e in (a, b):
        cmd += ["-engine", f"cmd={_abs(e.cmd)}", f"name={e.name}"]
        if e.args:
            cmd.append("args=" + " ".join(e.args))
        cmd += [f"option.{k}={v}" for k, v in e.options.items()]
        cmd += [f"{k}={v}" for k, v in e.limits.items()]
    each = ["-each", "proto=uci"]
    if cfg.nodes:
        each.append(f"nodes={cfg.nodes}")
    if cfg.tc:
        each.append(f"tc={cfg.tc}")
    cmd += each
    cmd += ["-rounds", str(math.ceil(cfg.games / 2)), "-repeat", "-concurrency", str(cfg.concurrency)]
    if cfg.book:
        cmd += ["-openings", f"file={_abs(cfg.book)}", "format=epd", "order=random", "-srand", str(cfg.seed)]
    cmd += ["-pgnout", f"file={out_dir / 'games.pgn'}", "append=false", "nodes=true"]
    if cfg.adjudicate:
        cmd += ["-draw", "movenumber=40", "movecount=8", "score=10"]
        cmd += ["-resign", "movecount=4", "score=1000", "twosided=true", "-maxmoves", "250"]
    if cfg.sprt:
        elo0, elo1 = cfg.sprt
        cmd += ["-sprt", f"elo0={elo0}", f"elo1={elo1}", "alpha=0.05", "beta=0.05"]
    cmd += ["-recover", "-ratinginterval", "10"]
    return cmd


# ---- results ----


def elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / score - 1)


def summarize(wins: int, draws: int, losses: int) -> dict:
    """Score and Elo difference with a 95 % interval (trinomial normal approximation)."""
    n = wins + draws + losses
    if n == 0:
        return {"games": 0}
    s = (wins + draws / 2) / n
    out = {"games": n, "wins": wins, "draws": draws, "losses": losses, "score": round(s, 4)}
    if s in (0.0, 1.0):  # no finite estimate from a clean sweep
        return {**out, "elo": None, "elo_low": None, "elo_high": None}
    var = (wins * (1 - s) ** 2 + draws * (0.5 - s) ** 2 + losses * s**2) / n
    se = math.sqrt(var / n)
    low, high = elo(max(s - 1.96 * se, 1e-6)), elo(min(s + 1.96 * se, 1 - 1e-6))
    return {**out, "elo": round(elo(s), 1), "elo_low": round(low, 1), "elo_high": round(high, 1)}


def results_from_pgn(path: Path, engine: str) -> dict:
    """W/D/L from `engine`'s point of view over all finished games in a PGN file."""
    wins = draws = losses = 0
    with open(path) as f:
        while (game := chess.pgn.read_game(f)) is not None:
            result = game.headers.get("Result", "*")
            if result == "*":
                continue
            white = game.headers.get("White") == engine
            if result == "1/2-1/2":
                draws += 1
            elif (result == "1-0") == white:
                wins += 1
            else:
                losses += 1
    return summarize(wins, draws, losses)


def rating_mle(results: list[tuple[float, float, int]]) -> dict:
    """Maximum-likelihood rating from (opponent Elo, points, games) under the logistic model."""
    k = math.log(10) / 400

    def expected(r, opp):
        return 1 / (1 + 10 ** ((opp - r) / 400))

    def gradient(r):
        return sum(p - n * expected(r, opp) for opp, p, n in results)

    lo, hi = -1000.0, 5000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gradient(mid) > 0 else (lo, mid)
    r = (lo + hi) / 2
    info = sum(n * expected(r, opp) * (1 - expected(r, opp)) for opp, _, n in results) * k * k
    se = 1 / math.sqrt(info) if info > 0 else float("inf")
    total, points = sum(n for _, _, n in results), sum(p for _, p, _ in results)
    bounded = 0 < points < total
    return {"elo": round(r, 1), "ci95": round(1.96 * se, 1) if bounded else None, "bounded": bounded}


# ---- running ----


def run_match(a: EngineSpec, b: EngineSpec, cfg: MatchConfig, out_dir: Path, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = fastchess_command(a, b, cfg, out_dir)
    (out_dir / "command.txt").write_text(shlex.join(cmd) + "\n")
    log(f"match {a.name} vs {b.name}: {cfg.games} games, " + (f"{cfg.nodes} nodes" if cfg.nodes else cfg.tc))
    with open(out_dir / "fastchess.log", "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=out_dir)
    if proc.returncode != 0:
        raise RuntimeError(f"fastchess failed ({proc.returncode}); see {out_dir / 'fastchess.log'}")
    result = {
        "a": asdict(a),
        "b": asdict(b),
        "config": asdict(cfg),
        **results_from_pgn(out_dir / "games.pgn", a.name),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    log(f"{a.name} vs {b.name}: " + format_result(result))
    return result


def format_result(r: dict) -> str:
    if not r.get("games"):
        return "no finished games"
    text = f"+{r['wins']} ={r['draws']} -{r['losses']} ({100 * r['score']:.1f} %)"
    if r["elo"] is None:
        return text + ", Elo difference unbounded (clean sweep)"
    return text + f", Elo {r['elo']:+.0f} [{r['elo_low']:+.0f}, {r['elo_high']:+.0f}]"


def run_ladder(engine: EngineSpec, elos: list[int], cfg: MatchConfig, out_dir: Path, log=print) -> dict:
    """Matches against Stockfish at each UCI_Elo; the engine's rating on Stockfish's scale."""
    rungs = []
    for target in elos:
        sf = parse_spec(f"stockfish UCI_Elo={target}")
        r = run_match(engine, sf, cfg, out_dir / f"sf{target}", log)
        if r.get("games"):
            rungs.append(
                {"sf_elo": target, **{k: r[k] for k in ("games", "score", "elo", "elo_low", "elo_high")}}
            )
    fit = rating_mle([(x["sf_elo"], x["score"] * x["games"], x["games"]) for x in rungs]) if rungs else {}
    summary = {"engine": asdict(engine), "config": asdict(cfg), "rungs": rungs, "rating": fit}
    (out_dir / "ladder.json").write_text(json.dumps(summary, indent=1))
    lines = [
        f"# Ladder: {engine.name}",
        "",
        "| Stockfish UCI_Elo | games | score | performance |",
        "|---|---|---|---|",
    ]
    for x in rungs:
        perf = "-" if x["elo"] is None else f"{x['sf_elo'] + x['elo']:.0f}"
        lines.append(f"| {x['sf_elo']} | {x['games']} | {100 * x['score']:.1f} % | {perf} |")
    if fit:
        ci = f" ± {fit['ci95']:.0f}" if fit["ci95"] is not None else " (unbounded: all wins or all losses)"
        lines += ["", f"Rating on the Stockfish scale: **{fit['elo']:.0f}{ci}**"]
    (out_dir / "ladder.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return summary
