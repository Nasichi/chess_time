#!/usr/bin/env bash
# Downloads the external engines into tools/ (git-ignored):
#   tools/stockfish   Stockfish (labeller for the "+SF" arms, evaluation ladder)
#   tools/fastchess   fastchess (engine-vs-engine matches with SPRT)
# Pin other versions with SF_TAG=... FASTCHESS_TAG=... scripts/fetch_tools.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SF_TAG="${SF_TAG:-sf_19}"
FASTCHESS_TAG="${FASTCHESS_TAG:-v1.8.3-alpha}"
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

printf 'quit\n' | tools/stockfish | head -1
tools/fastchess -version 2>/dev/null | head -1 || true
