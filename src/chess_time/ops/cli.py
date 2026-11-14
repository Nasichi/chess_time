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


def cmd_data_stats(args: argparse.Namespace) -> None:
    from chess_time.data.lichess import stats

    print(json.dumps(stats(args.root), indent=1))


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

    st = data.add_parser("stats", help="totals over packed shards")
    st.add_argument("--root", type=Path, default=DATA_ROOT)
    st.set_defaults(func=cmd_data_stats)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
