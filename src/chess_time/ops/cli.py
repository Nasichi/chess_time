"""`chess-time` command line entry point."""

import argparse
import json
from pathlib import Path

DATA_ROOT = Path("data/packed")


def cmd_data_fetch(args: argparse.Namespace) -> None:
    from chess_time.data.lichess import FetchConfig, fetch_month

    cfg = FetchConfig(
        bin_cap=args.bin_cap,
        only_bins=args.only_bins,
        threads=args.threads,
        max_source_games=args.max_games,
    )
    for month in args.month:
        fetch_month(month, args.out, cfg, source=args.source)


def cmd_data_index(args: argparse.Namespace) -> None:
    from chess_time.data.index import IndexConfig, build_index

    cfg = IndexConfig(
        max_per_game=args.max_per_game,
        clock_cutoff=args.clock_cutoff,
        balance=not args.no_balance,
        samples_per_bin=args.samples_per_bin,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    info = build_index([args.root], args.months, args.out, cfg)
    print(f"{args.out}: {info['n_samples']:,} samples from {len(info['shards'])} shards")
    print("per bin:", info["bin_counts"])


def cmd_data_subset(args: argparse.Namespace) -> None:
    from chess_time.data.index import subset_index
    from chess_time.data.sf_label import budget_labels

    info = subset_index(args.index, budget_labels(args.labels, args.positions), args.out, args.seed)
    print(f"{args.out}: {info['n_samples']:,} labelled positions")


def cmd_data_stats(args: argparse.Namespace) -> None:
    from chess_time.data.lichess import stats

    print(json.dumps(stats(args.root), indent=1))


def cmd_train(args: argparse.Namespace) -> None:
    from chess_time.ops.report import write_report
    from chess_time.ops.runner import RUNS_ROOT, StopRequest, parse_deadline
    from chess_time.train.config import load_config
    from chess_time.train.sl import Trainer

    cfg = load_config(args.config)
    run_dir = args.run_dir or RUNS_ROOT / cfg.name
    with StopRequest(RUNS_ROOT / "STOP") as stop:
        trainer = Trainer(cfg, run_dir, device=args.device)
        trainer.train(
            max_steps=args.max_steps, deadline=parse_deadline(args.hours, args.until), should_stop=stop
        )
    print(f"report: {write_report(run_dir)}")


def cmd_run(args: argparse.Namespace) -> None:
    from chess_time.ops.runner import parse_deadline, run_session, start_background

    if args.background:
        start_background(args)
        return
    for result in run_session(args.queue, parse_deadline(args.hours, args.until), device=args.device):
        print(json.dumps(result))


def cmd_status(args: argparse.Namespace) -> None:
    from chess_time.ops.runner import status

    print(status())


def cmd_stop(args: argparse.Namespace) -> None:
    from chess_time.ops.runner import STOP_FILE

    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
    STOP_FILE.touch()
    print(f"created {STOP_FILE}: the running session checkpoints and exits after the current step")


def cmd_report(args: argparse.Namespace) -> None:
    from chess_time.ops.report import write_report

    print(write_report(args.run_dir).read_text())


def cmd_label(args: argparse.Namespace) -> None:
    from chess_time.data.sf_label import LabelConfig, label_index

    cfg = LabelConfig(
        stockfish=args.stockfish, nodes=args.nodes, multipv=args.multipv, workers=args.workers, nice=args.nice
    )
    n = label_index(args.index, args.out, args.positions, cfg)
    print(f"{args.out}: {n:,} positions labelled")


def cmd_bench_sf(args: argparse.Namespace) -> None:
    from chess_time.ops.bench import bench_sf

    print(json.dumps(bench_sf(args.index, args.nodes, args.workers, args.positions), indent=1))


def cmd_bench_gpu(args: argparse.Namespace) -> None:
    from chess_time.ops.bench import bench_gpu

    bench_gpu(args.device, args.quick, args.out)


def cmd_bench_loader(args: argparse.Namespace) -> None:
    from chess_time.ops.bench import bench_loader

    print(json.dumps(bench_loader(args.index, args.batch_size, args.workers, args.batches), indent=1))


def cmd_play(args: argparse.Namespace) -> None:
    import os
    import random

    if args.device == "cpu":
        os.environ["HIP_VISIBLE_DEVICES"] = ""  # before torch is imported (ROCm rejects "-1")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import chess

    from chess_time.engine.net import Net
    from chess_time.engine.play import parse_tc, play
    from chess_time.engine.player import Player, PlayerConfig

    cfg = PlayerConfig(
        limit_strength=args.elo is not None,
        elo=args.elo or 1500,
        opponent_elo=args.my_elo,
        temperature=args.temperature,
        nodes=args.nodes,
    )
    color = args.color if args.color != "random" else random.choice(["white", "black"])
    human = chess.WHITE if color == "white" else chess.BLACK
    try:
        net = Net(args.run, args.device)
    except FileNotFoundError as e:
        raise SystemExit(f"{e}\nTrain a model first, or point --run at one (e.g. runs/tiny_cpu).") from None
    play(Player(net, cfg), human, parse_tc(args.tc))


def cmd_book(args: argparse.Namespace) -> None:
    from chess_time.eval.book import BookConfig, build_book

    cfg = BookConfig(n=args.n, min_elo=args.min_elo, max_cp=args.max_cp, seed=args.seed)
    build_book(args.packed, args.months, args.out, cfg)


def _match_config(args: argparse.Namespace):
    from chess_time.eval.match import MatchConfig

    return MatchConfig(
        games=args.games,
        tc=None if args.nodes and not args.tc else (args.tc or "10+0.1"),
        nodes=args.nodes,
        concurrency=args.concurrency,
        book=None if args.book == "none" else args.book,
        seed=args.seed,
        sprt=tuple(args.sprt) if getattr(args, "sprt", None) else None,
    )


def cmd_match(args: argparse.Namespace) -> None:
    from datetime import datetime

    from chess_time.eval.match import parse_spec, run_match

    a, b = parse_spec(args.a), parse_spec(args.b)
    out = args.out or Path("runs/matches") / f"{datetime.now():%Y%m%d-%H%M%S}-{a.name}-vs-{b.name}"
    run_match(a, b, _match_config(args), out)


def cmd_ladder(args: argparse.Namespace) -> None:
    from datetime import datetime

    from chess_time.eval.match import parse_spec, run_ladder

    engine = parse_spec(args.engine)
    out = args.out or Path("runs/ladder") / f"{datetime.now():%Y%m%d-%H%M%S}-{engine.name}"
    run_ladder(engine, args.elos, _match_config(args), out)


def _add_match_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--games", type=int, default=100, help="games (each opening twice, colours swapped)")
    parser.add_argument(
        "--tc", help="clock per engine, fastchess format, e.g. 10+0.1 or 180+2 (default 10+0.1)"
    )
    parser.add_argument("--nodes", type=int, help="fixed nodes per move instead of a clock")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--book", default="data/books/val.epd", help="EPD opening book, or 'none'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="output directory (default under runs/)")


def cmd_bot(args: argparse.Namespace) -> None:
    from chess_time.ops.bot import BotConfig, run_bot

    if args.upgrade:
        print("This turns the account of your token into a BOT account. It is irreversible: the account")
        print("can never play through the website again, and it must not have played any games.")
        if input("Type 'upgrade' to continue: ").strip() != "upgrade":
            raise SystemExit("Not upgraded.")
    cfg = BotConfig(
        mode=args.mode,
        elo=args.elo,
        checkpoint=args.run,
        device=args.device,
        threads=args.threads,
        nodes=args.nodes,
        matchmaking=args.matchmaking,
        only=args.only or [],
    )
    raise SystemExit(run_bot(cfg, upgrade=args.upgrade))


def _add_deadline_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hours", type=float, help="stop after this many hours")
    group.add_argument("--until", help="stop at this local time, HH:MM")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chess-time", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="download, pack and inspect training data").add_subparsers(
        dest="data_command", required=True
    )
    fetch = data.add_parser("fetch", help="stream Lichess monthly dumps into packed shards (CPU + network)")
    fetch.add_argument("--month", nargs="+", required=True, help="one or more YYYY-MM")
    fetch.add_argument("--source", help="local .pgn/.pgn.zst instead of downloading (single month only)")
    fetch.add_argument("--out", type=Path, default=DATA_ROOT)
    fetch.add_argument("--bin-cap", type=int, default=250_000, help="max games per rating bin and month")
    fetch.add_argument("--only-bins", type=int, nargs="+", help="keep only these rating bins (0..21)")
    fetch.add_argument("--threads", type=int, default=0, help="packing threads (0 = all cores)")
    fetch.add_argument("--max-games", type=int, help="stop after this many source games (smoke test)")
    fetch.set_defaults(func=cmd_data_fetch)

    idx = data.add_parser("index", help="build a sample index (train/val/test split by month)")
    idx.add_argument("--months", nargs="+", required=True)
    idx.add_argument("--out", type=Path, required=True, help="e.g. data/index/train")
    idx.add_argument("--root", type=Path, default=DATA_ROOT)
    idx.add_argument("--max-per-game", type=int, default=32)
    idx.add_argument("--clock-cutoff", type=int, default=30, help="skip moves made with less time (s)")
    idx.add_argument("--no-balance", action="store_true", help="keep natural rating distribution")
    idx.add_argument("--samples-per-bin", type=int)
    idx.add_argument("--max-samples", type=int)
    idx.add_argument("--seed", type=int, default=0)
    idx.set_defaults(func=cmd_data_index)

    sub_ = data.add_parser("subset", help="index of only the Stockfish-labelled positions (arm A3)")
    sub_.add_argument("--index", type=Path, required=True, help="the index the labels were made from")
    sub_.add_argument("--labels", type=Path, required=True, help="label directory")
    sub_.add_argument("--positions", type=int, help="label budget (first N labels; default all)")
    sub_.add_argument("--out", type=Path, required=True)
    sub_.add_argument("--seed", type=int, default=0)
    sub_.set_defaults(func=cmd_data_subset)

    st = data.add_parser("stats", help="totals over packed shards")
    st.add_argument("--root", type=Path, default=DATA_ROOT)
    st.set_defaults(func=cmd_data_stats)

    tr = sub.add_parser("train", help="train one config directly (resumes from its run directory)")
    tr.add_argument("config", type=Path)
    tr.add_argument("--device", help="override the config's device, e.g. cpu")
    tr.add_argument("--run-dir", type=Path)
    tr.add_argument("--max-steps", type=int)
    _add_deadline_args(tr)
    tr.set_defaults(func=cmd_train)

    run = sub.add_parser("run", help="GPU session: work through the job queue (until stopped, or a deadline)")
    run.add_argument("--queue", type=Path, default=Path("jobs/queue.yaml"))
    run.add_argument("--device", help="override every job's device")
    run.add_argument("--background", action="store_true", help="detach from the terminal; log to runs/")
    _add_deadline_args(run)
    run.set_defaults(func=cmd_run)

    st = sub.add_parser("status", help="running session, progress, speed, backups of every run")
    st.set_defaults(func=cmd_status)

    stop = sub.add_parser("stop", help="ask a running session to checkpoint and exit")
    stop.set_defaults(func=cmd_stop)

    rep = sub.add_parser("report", help="(re)write and print a run's report.md")
    rep.add_argument("run_dir", type=Path)
    rep.set_defaults(func=cmd_report)

    bench = sub.add_parser("bench", help="throughput benchmarks").add_subparsers(
        dest="bench_command", required=True
    )
    bl = bench.add_parser("loader", help="data loader throughput (CPU)")
    bl.add_argument("--index", type=Path, required=True)
    bl.add_argument("--batch-size", type=int, default=1024)
    bl.add_argument("--workers", type=int, default=4)
    bl.add_argument("--batches", type=int, default=60)
    bl.set_defaults(func=cmd_bench_loader)

    bs = bench.add_parser("sf", help="Stockfish labelling throughput (CPU)")
    bs.add_argument("--index", type=Path, required=True)
    bs.add_argument("--nodes", type=int, default=5000)
    bs.add_argument("--workers", type=int, default=6)
    bs.add_argument("--positions", type=int, default=600)
    bs.set_defaults(func=cmd_bench_sf)

    bg = bench.add_parser("gpu", help="GPU throughput (matmul, training, inference); run in a GPU session")
    bg.add_argument("--device", default="cuda")
    bg.add_argument("--quick", action="store_true", help="tiny sizes (smoke test, works on CPU)")
    bg.add_argument("--out", type=Path, default=Path("runs/bench"))
    bg.set_defaults(func=cmd_bench_gpu)

    pl = sub.add_parser("play", help="play against a checkpoint in the terminal")
    pl.add_argument("--run", default="runs/a0_s5m", help="run directory or checkpoint file")
    pl.add_argument("--color", choices=["white", "black", "random"], default="white")
    pl.add_argument("--elo", type=int, help="TargetElo mode at this rating (default: Strength mode)")
    pl.add_argument("--my-elo", type=int, help="your rating, used as opponent conditioning in TargetElo mode")
    pl.add_argument("--tc", help="time control in minutes+seconds, e.g. 3+2 (default: no clock)")
    pl.add_argument("--nodes", type=int, default=0, help="search nodes per move (0 = policy only)")
    pl.add_argument(
        "--temperature", type=float, help="sampling temperature (default: 0 Strength, 1 TargetElo)"
    )
    pl.add_argument("--device", default="cpu", help="cpu (default; hides the GPU) or cuda")
    pl.set_defaults(func=cmd_play)

    bk = sub.add_parser("book", help="opening book (EPD) from packed human games")
    bk.add_argument("--months", nargs="+", required=True)
    bk.add_argument("--out", type=Path, default=Path("data/books/val.epd"))
    bk.add_argument("--packed", type=Path, default=DATA_ROOT)
    bk.add_argument("--n", type=int, default=1000)
    bk.add_argument("--min-elo", type=int, default=2000, help="minimum average rating of the source game")
    bk.add_argument("--max-cp", type=int, help="keep positions within ±cp by Stockfish (default: no check)")
    bk.add_argument("--seed", type=int, default=0)
    bk.set_defaults(func=cmd_book)

    mt = sub.add_parser("match", help="engine match with fastchess (CPU-heavy; see eval/match.py for specs)")
    mt.add_argument("--a", required=True, help='engine spec, e.g. "run=runs/a0_s5m Nodes=800"')
    mt.add_argument("--b", required=True, help='engine spec, e.g. "stockfish UCI_Elo=1500"')
    mt.add_argument("--sprt", type=float, nargs=2, metavar=("ELO0", "ELO1"), help="stop early by SPRT")
    _add_match_args(mt)
    mt.set_defaults(func=cmd_match)

    ld = sub.add_parser("ladder", help="rating on the Stockfish UCI_Elo scale (CPU-heavy)")
    ld.add_argument("--engine", required=True, help='engine spec, e.g. "run=runs/a0_s5m"')
    ld.add_argument("--elos", type=int, nargs="+", default=[1320, 1600, 1900, 2200, 2500])
    _add_match_args(ld)
    ld.set_defaults(func=cmd_ladder)

    bt = sub.add_parser("bot", help="run the Lichess bot (lichess-bot; token from LICHESS_BOT_TOKEN)")
    bt.add_argument("--mode", choices=["strength", "target"], default="strength")
    bt.add_argument("--elo", type=int, default=1500, help="target rating in --mode target")
    bt.add_argument("--run", default="runs/a0_s5m", help="run directory or checkpoint file")
    bt.add_argument("--device", default="cpu", help="cpu (default) or cuda (only when no training runs)")
    bt.add_argument("--threads", type=int, default=4, help="CPU threads for the network")
    bt.add_argument("--nodes", type=int, default=0, help="fixed search nodes (0 = by time / policy only)")
    bt.add_argument("--matchmaking", action="store_true", help="challenge other bots at 3+0 / 3+2 when idle")
    bt.add_argument("--only", nargs="+", metavar="USER", help="accept challenges only from these accounts")
    bt.add_argument(
        "--upgrade", action="store_true", help="upgrade the token's account to BOT (irreversible)"
    )
    bt.set_defaults(func=cmd_bot)

    lb = sub.add_parser("label", help="Stockfish labels for the first N positions of an index (CPU)")
    lb.add_argument("--index", type=Path, required=True)
    lb.add_argument("--out", type=Path, required=True, help="e.g. data/labels/train_sf5k")
    lb.add_argument("--positions", type=int, required=True)
    lb.add_argument("--nodes", type=int, default=5000)
    lb.add_argument("--multipv", type=int, default=1)
    lb.add_argument("--workers", type=int, default=6)
    lb.add_argument("--nice", type=int, default=10)
    lb.add_argument("--stockfish", default="tools/stockfish")
    lb.set_defaults(func=cmd_label)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
