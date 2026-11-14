#!/usr/bin/env bash
# Downloads the external engines into tools/ (git-ignored):
#   tools/stockfish   Stockfish (labeller for the "+SF" arms, evaluation ladder)
#   tools/fastchess   fastchess (engine-vs-engine matches with SPRT)
#   tools/lichess-bot lichess-bot (Lichess bridge) with its own virtualenv in tools/lichess-bot/.venv
# Pin other versions with SF_TAG=... FASTCHESS_TAG=... LICHESS_BOT_REV=... scripts/fetch_tools.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SF_TAG="${SF_TAG:-sf_19}"
FASTCHESS_TAG="${FASTCHESS_TAG:-v1.8.3-alpha}"
LICHESS_BOT_REV="${LICHESS_BOT_REV:-baa2b7e78320b99125a91c2b1805bb7a5c4fb6ea}"  # 2026.11.12.1
GH=https://github.com

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p tools

echo "Stockfish $SF_TAG"
curl -fsSL -o "$tmp/sf.tar.gz" \
    "$GH/official-stockfish/Stockfish/releases/download/$SF_TAG/stockfish-linux-x86-64-universal.tar.gz"
tar -xzf "$tmp/sf.tar.gz" -C "$tmp"
install -m 755 "$tmp/stockfish/stockfish-linux-x86-64-universal" tools/stockfish

echo "fastchess $FASTCHESS_TAG"
curl -fsSL -o "$tmp/fc.tar" "$GH/Disservin/fastchess/releases/download/$FASTCHESS_TAG/fastchess-linux-x86-64.tar"
tar -xf "$tmp/fc.tar" -C "$tmp"
install -m 755 "$tmp/fastchess-linux-x86-64/fastchess" tools/fastchess

echo "lichess-bot $LICHESS_BOT_REV"
if [ ! -d tools/lichess-bot/.git ]; then
    git clone -q https://github.com/lichess-bot-devs/lichess-bot.git tools/lichess-bot
fi
git -C tools/lichess-bot fetch -q --depth 1 origin "$LICHESS_BOT_REV"
git -C tools/lichess-bot checkout -q "$LICHESS_BOT_REV"
uv venv -q --allow-existing --python 3.12 tools/lichess-bot/.venv
uv pip install -q --python tools/lichess-bot/.venv/bin/python -r tools/lichess-bot/requirements.txt

printf 'quit\n' | tools/stockfish | head -1
tools/fastchess -version 2>/dev/null | head -1 || true
