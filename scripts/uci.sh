#!/bin/sh
# UCI launcher for chess GUIs, fastchess and lichess-bot. Extra arguments are passed on,
# e.g. `scripts/uci.sh --checkpoint runs/tiny_cpu` or `--device cuda`.
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/chess-time-uci "$@"
