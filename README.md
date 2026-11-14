# chess_time

Train a chess model (imitation learning on Lichess games, Stockfish ablations, evolution and self-play research) and run it as a Lichess bot. See [plan.md](plan.md) for the full plan.

## Setup

Requirements: Linux, an AMD GPU supported by ROCm (developed on an RX 6800-class card, gfx1030), [uv](https://docs.astral.sh/uv/) and a Rust toolchain.

```bash
# Rust must be on PATH for uv to build the extension (add this to your shell rc):
export PATH="$HOME/.cargo/bin:$PATH"

uv sync            # installs torch (ROCm 10.0, gfx1030 libraries only) and builds the Rust extension
uv run pytest      # CPU only; the test suite hides the GPU
```
