# chess_time

Train a chess model on Lichess games (imitation learning, then Stockfish ablations, evolution and self-play research) and run it as a Lichess bot. The full plan, decisions and research questions are in [plan.md](plan.md).

Status: the data pipeline, Chessformer model, supervised trainer with exact resume, session runner and benchmarks (Milestone 1) and the engine, Rust MCTS, match tools and Lichess bot launcher (Phase 4) are implemented and tested on CPU. Nothing has run on the GPU yet.

## Setup

Requirements: Linux x86-64, an AMD GPU that ROCm supports (developed for an RX 6800-class card, gfx1030), [uv](https://docs.astral.sh/uv/), a Rust toolchain, and `curl`.

```bash
# uv needs cargo on PATH to build the Rust extension (put this in your shell rc):
export PATH="$HOME/.cargo/bin:$PATH"

uv sync                    # torch 2.15 + ROCm 10.0 (gfx1030 libraries only), builds rust/chess_time_core
scripts/fetch_tools.sh     # Stockfish 19, fastchess and lichess-bot into tools/ (git-ignored)
uv run pytest              # CPU only; the tests hide the GPU
```

After editing Rust code, `uv sync` (or any `uv run`) rebuilds the extension. `cargo test` in `rust/chess_time_core` runs the Rust unit tests without Python.

## Layout

```
rust/chess_time_core/   PGN streaming reader (zstd), movetext → packed plies, PUCT MCTS (shakmaty), PyO3 bindings
src/chess_time/
  data/    format (40-byte ply records), lichess (fetch), index (samples), dataset (batches),
           features (model inputs, 4288-action policy encoding), sf_label (Stockfish labels)
  model/   chessformer.py (square tokens, rating conditioning, Geometric Attention Bias, heads)
  train/   config, sl (supervised trainer), checkpoint
  engine/  net (checkpoint → evaluation), player (Strength / TargetElo), uci (chess-time-uci), play (terminal)
  search/  mcts (batched search driver), timeman (time per move for 3+0 / 3+2)
  eval/    book (opening EPDs), match (fastchess, Stockfish ladder)
  ops/     cli (`chess-time`), runner (sessions), report, bench, bot (lichess-bot launcher)
configs/   one YAML per run (a0_s5m = first real run, tiny_cpu = CPU smoke test)
jobs/      queue.yaml for GPU sessions
scripts/   fetch_tools.sh, uci.sh (UCI launcher for GUIs, fastchess and lichess-bot)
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

Stockfish labels for the "+SF" arms A1-A3 (plan.md §8). This is CPU-heavy: about 186 positions/s per worker at 5k nodes, so 50M positions take ~10-12 h with 8 workers. Labelling resumes where it stopped; positions are labelled in a fixed random order, so any prefix is a random subset spread over every batch (and the 5M/20M budgets are prefixes of the 50M one).

```bash
uv run chess-time bench sf --index data/index/train --workers 8 --positions 4000
uv run chess-time label --index data/index/train --out data/labels/train_sf5k --positions 50000000 --workers 8
uv run chess-time label --index data/index/val --out data/labels/val_sf5k --positions 20000 --workers 8   # metrics
uv run chess-time data subset --index data/index/train --labels data/labels/train_sf5k \
    --positions 50000000 --out data/index/train_sf50m                                                    # for A3
```

The arms are configs: `configs/a1_s5m.yaml` (Stockfish expected score on the engine value head), `a2_s5m.yaml` (plus Stockfish's best move as a second policy target under the `engine` source), `a2_s5m_l5m.yaml` / `a2_s5m_l20m.yaml` (label budgets) and `a3_s5m.yaml` (Stockfish targets only, labelled positions only). Labelled positions get a second forward pass with the engine source, so A1/A2 steps cost ~10-20 % more. Add them to `jobs/queue.yaml` when the labels exist. Validation then also reports `sf_agreement` (how often the human-conditioned move is Stockfish's) and, for the arms, the engine-source metrics. In Strength mode the engine uses the engine source and value head of such checkpoints automatically (UCI options `Source`, `ValueSource`).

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

```bash
uv run chess-time run --background     # train through jobs/queue.yaml until you stop it (survives closing the terminal)
uv run chess-time status               # running?, step, speed, time left, latest validation, snapshots
uv run chess-time stop                 # finish the current step, validate, checkpoint, exit (~1 min)
uv run chess-time run --background     # resume exactly where it stopped
```

- Without `--background`, `chess-time run` stays in the terminal (Ctrl-C stops it like `chess-time stop`; a second Ctrl-C at least 2 s later aborts immediately). `--hours H` or `--until HH:MM` add a deadline.
- Jobs run by priority and continue across sessions until their `total_steps` (or an optional `gpu_hours` budget). The queue holds A0, then A0 with a second seed; the Stockfish arms are listed but disabled until their labels exist.
- **Backups:** `runs/<job>/checkpoints/` keeps the last 3 full checkpoints (every 2,000 steps, ~14 min, with optimizer state) for resuming. `runs/<job>/snapshots/step-XXXXXXXX.pt` keeps a model-only snapshot every 10,000 steps (~70 min, 22 MB) that is never deleted. Both kinds work wherever a checkpoint is accepted, e.g. `chess-time play --run runs/a0_s5m/snapshots/step-00040000.pt`.
- **TensorBoard:** `uv run tensorboard --logdir runs --host 127.0.0.1` and open http://127.0.0.1:6006 (losses, learning rate, throughput, validation, move-matching per rating bin). Raw metrics: `runs/<job>/metrics.jsonl`; after each session `runs/<job>/report.md`.
- `chess-time train CONFIG` runs a single config outside the queue (`--device cpu`, `--max-steps`, `--hours`).
- Resuming checks the config: changing the seed, data, model, loss or labels of an existing run is refused. Start a new run name instead.

CPU smoke test of the whole pipeline (uses about 20k games of 2026-10):

```bash
uv run chess-time data fetch --month 2026-10 --max-games 20000
uv run chess-time data index --months 2026-10 --out data/index/smoke
uv run chess-time data index --months 2026-10 --out data/index/smoke_val --no-balance --max-samples 4096 --seed 1
uv run chess-time train configs/tiny_cpu.yaml
```

## Playing against it

Everything runs on the CPU by default (`--device cpu` hides the GPU), so you can play while a training session has the GPU. With a 5M model a policy move takes ~8 ms and the search runs at ~450 nodes/s on the CPU.

```bash
# Terminal: you type moves in SAN or UCI; undo, resign, fen, quit, help.
uv run chess-time play --run runs/a0_s5m                     # Strength mode, ~1 s search per move
uv run chess-time play --run runs/a0_s5m --elo 1400 --tc 3+2 --color black   # plays like a 1400, with clocks
uv run chess-time play --run runs/tiny_cpu                   # the CPU smoke-test model (very weak)
```

Games are saved under `runs/play/`. In a chess GUI (En Croissant, Cute Chess, ...), add `scripts/uci.sh` as a UCI engine; extra arguments such as `--checkpoint runs/tiny_cpu` go in the GUI's engine arguments. The engine options are:

| Option | Meaning |
|---|---|
| `UCI_LimitStrength`, `UCI_Elo` | TargetElo mode at that rating (policy sampling, no search unless `Nodes` > 1) |
| `Nodes` | fixed search nodes per move; 0 = by the clock in Strength mode; 1 = no search |
| `Temperature` | sampling temperature in percent (-1 = 0 in Strength, 100 in TargetElo) |
| `StrengthElo` | rating conditioning in Strength mode (default 2800) |
| `MoveOverhead`, `Threads`, `Checkpoint`, `UCI_ShowWDL` | lag reserve (ms), CPU threads, run directory, WDL in info lines |

## Matches and the Stockfish ladder (CPU-heavy; start them yourself)

```bash
uv run chess-time book --months 2026-10 --out data/books/val.epd        # 1000 openings from 2000+ games
uv run chess-time match --a "run=runs/a0_s5m Nodes=800" --b "run=runs/a0_s5m Nodes=1" --games 200 --nodes 800
uv run chess-time match --a "run=runs/a0_s5m" --b "stockfish UCI_Elo=1600" --games 100 --tc 10+0.1 --sprt 0 10
uv run chess-time ladder --engine "run=runs/a0_s5m" --elos 1320 1600 1900 2200 --games 100 --tc 10+0.1
```

Engine specs: `run=<dir>` is our engine (plus any UCI option as `Name=value`), `stockfish UCI_Elo=N` is Stockfish limited to N (1320-3190), `cmd=<path>` any UCI engine. Results (PGN, `result.json`, `ladder.md` with a maximum-likelihood rating on Stockfish's scale) go to `runs/matches/` and `runs/ladder/`.

## Lichess bot

One-time setup:

1. Create a **new** Lichess account for the bot and don't play any games with it.
2. Logged in as the bot account, create an API token at https://lichess.org/account/oauth/token with the scope "Play games with the bot API" (`bot:play`). Store it outside the repo: `mkdir -p ~/.config/chess_time && install -m 600 /dev/stdin ~/.config/chess_time/lichess_token`, paste, Ctrl-D (or export `LICHESS_BOT_TOKEN`).
3. `uv run chess-time bot --upgrade` turns the account into a BOT account. **This is irreversible** and asks for confirmation.

Each session (you start it; Ctrl-C stops after the current game):

```bash
uv run chess-time bot --run runs/a0_s5m --only YOUR_USERNAME     # private test: only you can challenge it
uv run chess-time bot --run runs/a0_s5m                          # Strength mode, rated and casual
uv run chess-time bot --run runs/a0_s5m --mode target --elo 1500 # TargetElo, casual games only
```

It accepts standard 3+0, 3+1 and 3+2 games, one at a time; `--matchmaking` also challenges other bots when idle. To play it yourself, open the bot's profile from your own account and use "Challenge to a game". Logs and PGNs go to `runs/bot/`. During a training session keep `--device cpu` (the default).
