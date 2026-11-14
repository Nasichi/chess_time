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


def cmd_data_stats(args: argparse.Namespace) -> None:
    from chess_time.data.lichess import stats

    print(json.dumps(stats(args.root), indent=1))


def cmd_bench_loader(args: argparse.Namespace) -> None:
    from chess_time.ops.bench import bench_loader

    print(json.dumps(bench_loader(args.index, args.batch_size, args.workers, args.batches), indent=1))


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

    st = data.add_parser("stats", help="totals over packed shards")
    st.add_argument("--root", type=Path, default=DATA_ROOT)
    st.set_defaults(func=cmd_data_stats)

    bench = sub.add_parser("bench", help="throughput benchmarks").add_subparsers(
        dest="bench_command", required=True
    )
    bl = bench.add_parser("loader", help="data loader throughput (CPU)")
    bl.add_argument("--index", type=Path, required=True)
    bl.add_argument("--batch-size", type=int, default=1024)
    bl.add_argument("--workers", type=int, default=4)
    bl.add_argument("--batches", type=int, default=60)
    bl.set_defaults(func=cmd_bench_loader)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
