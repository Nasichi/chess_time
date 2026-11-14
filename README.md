# chess_time

Train a chess model on Lichess games (imitation learning, then Stockfish ablations, evolution and self-play research) and run it as a Lichess bot. The full plan, decisions and research questions are in [plan.md](plan.md).

Status: Milestone 1 (data pipeline, Chessformer model, supervised trainer with exact resume, session runner, benchmarks) is implemented and tested on CPU. Nothing has run on the GPU yet.

## Setup

Requirements: Linux x86-64, an AMD GPU that ROCm supports (developed for an RX 6800-class card, gfx1030), [uv](https://docs.astral.sh/uv/), a Rust toolchain, and `curl`.

```bash
# uv needs cargo on PATH to build the Rust extension (put this in your shell rc):
export PATH="$HOME/.cargo/bin:$PATH"

uv sync                    # torch 2.15 + ROCm 10.0 (gfx1030 libraries only), builds rust/chess_time_core
scripts/fetch_tools.sh     # Stockfish 19 and fastchess into tools/ (git-ignored)
uv run pytest              # CPU only; the tests hide the GPU
```

After editing Rust code, `uv sync` (or any `uv run`) rebuilds the extension. `cargo test` in `rust/chess_time_core` runs the Rust unit tests without Python.

## Layout

```
rust/chess_time_core/   PGN streaming reader (zstd), movetext → packed plies (shakmaty), PyO3 bindings
src/chess_time/
  data/    format (40-byte ply records), lichess (fetch), index (samples), dataset (batches),
           features (model inputs, 4288-action policy encoding), sf_label (Stockfish labels)
  model/   chessformer.py (square tokens, rating conditioning, Geometric Attention Bias, heads)
  train/   config, sl (supervised trainer), checkpoint
  ops/     cli (`chess-time`), runner (sessions), report, bench
configs/   one YAML per run (a0_s5m = first real run, tiny_cpu = CPU smoke test)
jobs/      queue.yaml for GPU sessions
data/ runs/ tools/   git-ignored
```

## Data (CPU and network; start it yourself)

`data fetch` streams a monthly dump from database.lichess.org (~31 GB download per month) through the Rust packer. Nothing raw is written to disk. It keeps rated 3- and 5-minute blitz games without bots, capped at 250k games per rating bin and month (at most ~15 GB packed per month). An interrupted month resumes after its last shard.

```bash
# Training months (up to ~15 GB each), and a smaller sample of a separate month for validation:
uv run chess-time data fetch --month 2026-08 2026-09
uv run chess-time data fetch --month 2026-10 --bin-cap 20000
# Optional: more high-rated games (bins 19-21 = 2400+) from earlier months:
uv run chess-time data fetch --month 2026-05 2026-06 2026-07 --only-bins 19 20 21
uv run chess-time data stats

# Sample indexes (train balanced across rating bins; validation in natural proportions):
uv run chess-time data index --months 2026-05 2026-06 2026-07 2026-08 2026-09 --out data/index/train
uv run chess-time data index --months 2026-10 --out data/index/val --no-balance --max-per-game 4 --max-samples 51200
uv run chess-time bench loader --index data/index/train
```

Stockfish labels for the "+SF" arms (not used by the trainer yet). This is CPU-heavy: about 186 positions/s per worker at 5k nodes.

```bash
uv run chess-time bench sf --index data/index/train --workers 8 --positions 4000
uv run chess-time label --index data/index/train --out data/labels/train_sf5k --positions 50000000 --workers 8
```

## First GPU session

```bash
# 1. Is the GPU visible, and is it gfx1030?
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_properties(0).gcnArchName)"

# 2. Throughput benchmark (a few minutes). It prints a table for plan.md §2 and saves JSON to runs/bench/.
uv run chess-time bench gpu

# 3. Short GPU smoke run of the real config (a few minutes), then delete it:
uv run chess-time train configs/a0_s5m.yaml --run-dir runs/gpu_smoke --max-steps 300
rm -rf runs/gpu_smoke

# 4. Set optim.total_steps in configs/a0_s5m.yaml from the benchmark
#    (positions/s x seconds you want to train / 1024), then start the session:
uv run chess-time run --until 07:00        # or --hours 8
```

If step 1 or 2 fails on gfx1030, see plan.md §2 for fallbacks: the `rocm7.2` index, the `rocm/pytorch` Docker image, or `HSA_OVERRIDE_GFX_VERSION=10.3.0`.

## Sessions

- `chess-time run --hours H` or `--until HH:MM` works through `jobs/queue.yaml`. Jobs continue in later sessions until `total_steps` or their `gpu_hours` budget is reached.
- Stopping: `chess-time stop` from another terminal, Ctrl-C, or the deadline. Each one finishes the current step, validates, writes a checkpoint and exits. A second Ctrl-C at least 2 s later aborts immediately.
- After each session, `runs/<job>/report.md` shows progress, GPU-hours and move-matching per rating bin. TensorBoard logs are in `runs/<job>/tb`, raw metrics in `runs/<job>/metrics.jsonl`.
- `chess-time train CONFIG` runs a single config outside the queue (`--device cpu`, `--max-steps`, `--hours`).
- Resuming checks the config: changing the seed, data, model or loss of an existing run is refused. Start a new run name instead.

CPU smoke test of the whole pipeline (uses about 20k games of 2026-10):

```bash
uv run chess-time data fetch --month 2026-10 --max-games 20000
uv run chess-time data index --months 2026-10 --out data/index/smoke
uv run chess-time data index --months 2026-10 --out data/index/smoke_val --no-balance --max-samples 4096 --seed 1
uv run chess-time train configs/tiny_cpu.yaml
```
