# chess_time: plan

## 0. Decisions so far (2026-11-14)
| # | Question | Decision |
|---|---|---|
| D1 | Strength or human-likeness? | **Both, adjustable.** A raw-strength mode, plus a mode that plays at a given target Elo. |
| D2 | Stockfish as a training signal? | **Run it both ways** (with and without Stockfish) to measure the effect. This is a controlled ablation (§8). |
| D3 | Role of evolution and self-play | **Research questions.** Do they help, and how? They are compared against each other at the same compute (§9). |
| D4 | Compute schedule | **The GPU is only available in sessions you start by hand**, typically overnight. Runs are split across sessions and resumed exactly where they stopped (§3). |
| D5 | Language | Python for models and training. **Rust is fine** for hot paths: PGN parsing, move generation, MCTS, the self-play game farm. |
| D6 | Disk | About **100 GB** of the 152 GB free disk is available for data. |
| D7 | Status | **Milestone 1 implemented (2026-11-14)**: Phases 0–3 as CPU-tested code (data pipeline, model, trainer, session runner, benchmarks). **Phase 4 code done (2026-11-14)**: UCI engine, terminal play, Rust MCTS, time management, match tools and Stockfish ladder, lichess-bot launcher. **Nothing has run on the GPU yet**; the first GPU session is yours to start (README, "First GPU session"). |
| D8 | Scheduling | **No automatic scheduling.** You start every GPU job, CPU-heavy job and bot session yourself (§3). |
| D9 | Lichess accounts | **One bot account.** Rated games are played in Strength mode; TargetElo mode plays casual games only (§12). |
| D10 | Time control | **3-minute blitz: 3+0, and 3+2 with increment.** This drives the data focus, search budget and time management. |
| D11 | Playing it yourself | **Locally**, in the terminal or any chess GUI (via UCI), on the CPU when the GPU is busy; and **on Lichess**, by challenging the bot account from your personal account (§12). |
| D12 | Material-reward RL | **Optional research track for later** (S2, RQ6): reinforcement learning where capturing a piece earns its value and losing one costs it, using the usual piece values (P 1, N 3, B 3, R 5, Q 9; losing the queen = −9). Compared against a win/loss-only reward (§9). |

---

## 1. Goal
Train a chess neural network in this repo and run it as a bot on Lichess. Strength is adjustable, and the project includes a research programme on which training signals and improvement methods actually help on a single consumer GPU.

- **Base technique:** imitation learning on human Lichess games (supervised).
- **Research add-ons:** Stockfish supervision, evolutionary algorithms, and self-play reinforcement learning, each measured against a baseline at the same compute.
- **Deliverable:** a UCI engine (`uv run chess-time-uci`) with two modes, `Strength` and `Human`/`TargetElo`, connected to Lichess through `lichess-bot`, and playable locally in the terminal (`chess-time play`) or in any chess GUI (§12).

### Research questions
- **RQ1 (Stockfish signal):** How much does Stockfish supervision improve strength, and what does it cost in human-likeness and Elo calibration? How does that depend on how many positions carry Stockfish labels?
- **RQ2 (Evolution):** Starting from the imitation model, does evolution-strategies (ES) fine-tuning gain more Elo per GPU-hour than (a) simply training longer on human games, or (b) self-play reinforcement learning?
- **RQ3 (Self-play):** Does low-budget self-play RL (Gumbel-AlphaZero-style expert iteration) improve the imitation model within a few GPU sessions? Does the answer change if the starting model was trained with Stockfish signal?
- **RQ4 (Human-likeness):** Do these methods preserve human-likeness and Elo calibration? Does anchoring to the human policy (a KL penalty) keep it while still gaining strength?
- **RQ5 (optional):** Can evolutionary tuning calibrate the target-Elo mode, i.e. make the measured strength match the requested Elo?
- **RQ6 (optional, later; material reward):** Does a dense reward for winning material (P 1, N 3, B 3, R 5, Q 9) make self-play RL learn faster than a win/loss-only reward at equal GPU-hours? How does it change the playing style (greed, blunders, human-likeness)? Does potential-based reward shaping avoid the "materialist" failure mode?

### Success criteria (first pass; to be calibrated once real numbers exist)
| Milestone | Metric | Target |
|---|---|---|
| Imitation baseline A0 | Top-1 human move-matching on held-out blitz games | ≥ 50 % (Maia-1: 51.6 %, Maia-3-5M: 55.4 %) |
| Engine, policy only | Score vs Stockfish `UCI_Elo=1500` | > 50 % |
| Engine with MCTS | Gain over policy-only at equal time | +200 Elo or more, confirmed with SPRT |
| Strength mode | Best configuration on the Stockfish ladder | As high as possible; tracked per research arm |
| TargetElo mode | Calibration error for targets 1000–2000 (§11) | ≤ 100 Elo |
| Each research arm | Elo-vs-GPU-hours curve with confidence intervals, plus human-likeness metrics | Reported, whether the result is positive or negative |
| Deployment | Bot online on Lichess at 3+0 / 3+2, handling challenges unattended | Stable for a whole session, with no time losses caused by lag |

---

## 2. Hardware (measured 2026-11-14) and what it implies
| | |
|---|---|
| GPU | AMD Radeon RX 6800 / 6800 XT / 6900 XT (Navi 21, **gfx1030**, RDNA2), **16 GB VRAM**. **Available only in sessions you start** (typically overnight). |
| CPU | Ryzen 5 5600X, 6 cores / 12 threads |
| RAM | 31 GB |
| Disk | ~152 GB free, of which **~100 GB is approved for data** |
| OS / kernel | Linux 7.2. `/dev/kfd` exists and the user is in the `render` and `video` groups. |
| Tooling | uv 0.12.19. System Python 3.13 (miniconda). No system ROCm install, and none is needed. |

### GPU software stack
- **Drivers.** PyTorch's ROCm wheels bundle the ROCm runtime, so only the in-kernel `amdgpu` driver is needed, and it's already there. The current ROCm release (10.1) lists gfx1030 via the Radeon PRO W6800/V620. The consumer RX 6800 XT uses the same chip but isn't officially listed, so treat it as "works but unsupported."
- **Precision.** RDNA2 has no matrix cores and no fast bf16, so use **fp16 autocast with a GradScaler**. Peak throughput for a 6800 XT is about 20.7 TFLOPS fp32 and 41.5 TFLOPS fp16; expect to achieve 25–40 % of that.
- **Installed (2026-11-14):** torch 2.15.0 from the `rocm10.0` index (`rocm10.1` had no torch wheels yet). torch pins `rocm[device-all]`; `pyproject.toml` overrides that to `rocm[libraries,device-gfx1030]`, which avoids ~8 GB of libraries for other GPUs.
- **Fallbacks if the wheels lack gfx1030 kernels:** try older indexes (`rocm7.2`, `rocm6.4`), use the `rocm/pytorch` Docker image, or set `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- **Hiding the GPU:** ROCm 10 rejects `HIP_VISIBLE_DEVICES=-1` (the process aborts); set it to an empty string instead. The test suite does this.

### Budget per 8-hour session (estimates; Phase 0 replaces them with measurements)
Assumptions: an 8-hour session, and about 6 × params × 64 tokens FLOPs per training position at roughly 10 TFLOPS effective.

| Workload | Throughput | Per 8-h session |
|---|---|---|
| Supervised training, 5M model | ~5k positions/s | **~130M positions** |
| Supervised training, 23M model | ~1k positions/s | ~33M positions (1B positions would take about 30 sessions) |
| ES fine-tuning, 5M model, policy-only games | ~4k games per generation, ~1 min per generation | ~400–500 generations |
| Self-play, 5M model, 32 simulations per move | ~5–10k network evaluations/s | ~40–80k games |
| Stockfish labelling (CPU only, 5k nodes per position) | **Measured:** 186 positions/s per engine (Stockfish 19, ~1M nodes/s); ~1–1.3k/s expected with 6–10 workers | ~30–37M positions |

**Consequence:** research comparisons run at **"ablation scale"**: 3–5M models and 1–3 sessions per arm. Only the winning recipe gets scaled up.

---

## 3. Operating model: manually started sessions, resumable runs
- **You start everything.** There are no timers or cron jobs. GPU training, CPU-heavy jobs (packing, Stockfish labelling) and the Lichess bot run only when you start them.
- **Job queue.** `jobs/queue.yaml` lists experiments in order. Each job has a config, a GPU-hour budget and a priority.
- **Session runner.** `uv run chess-time run --hours 8` (or `--until 07:00`) works through the queue, then writes a checkpoint and exits when the time is up. A run that needs 3 sessions simply continues in the next one.
- **Stopping early.** `uv run chess-time stop`, Ctrl-C or `SIGTERM` writes a checkpoint within about a minute and exits. Nothing is lost.
- **Exact resume.** Each checkpoint stores:
  - model, optimiser, GradScaler and learning-rate scheduler state
  - every RNG state (Python, NumPy, torch)
  - the data cursor (the shuffled sample order is derived from a seed, plus the current position in it)
  - for ES and self-play: population and league state, and the replay buffer

  Checkpoints are written atomically: write to a temporary file, then rename, keeping the last N.
- **Accounting.** Every run logs its GPU-hours, so research arms are compared **at matched compute** rather than matched wall-clock time.
- **Session report.** At the end of each session, write a short `runs/<id>/report.md` with metrics, Elo deltas and a link to the TensorBoard event file.
- **Evaluation competes for the same budget.** Strength matches also need the GPU. Reserve about 1 hour per session for evaluation.
- **CPU-only jobs** (PGN packing, Stockfish labelling) can share a session with GPU training, with threads split between them (e.g. 8 for labelling, 4 for the training loader), or run on their own with `--cpu-only`.
- **Bot and training don't share the GPU.** During a training session the bot uses its CPU-only fallback mode.

---

## 4. State of the art (what we take from it)
| Work | Method | Key result | What we take |
|---|---|---|---|
| **Maia-3 / Chessformer** (CSSLab, ICLR 2026; open-sourced May 2026) | Encoder transformer with one token per square, *Geometric Attention Bias*, source→destination attention policy head, WDL value head, conditioning on both players' ratings. Trained on Lichess blitz games, Jan 2023–Jul 2025, with rating bins balanced. | Human move-matching: 5M 55.4 %, 79M 57.1 % (Maia-2: 52.0 %). Added more than 100 Elo inside Leela. | **Base architecture, data recipe, and the target-Elo mechanism.** |
| **Grandmaster-Level Chess Without Search** (DeepMind 2024) | Transformer trained supervised on Stockfish action values. Values binned into 128 bins with HL-Gauss smoothing. | 270M model: 2895 Lichess blitz Elo vs humans. **9M model: ~2050 vs bots.** Behavioural cloning was the weakest target, and nets under 8 layers did badly. | The "Stockfish-only" arm of RQ1, and value binning. |
| **Allie** (CMU, ICLR 2025) | Decoder-only transformer on human games. Also models think time and resignations. Time-adaptive MCTS. | Averages within 49 Elo of human opponents rated 1000–2600 (measured in real online games). GM strength from human data only. | TargetElo mode: a small amount of adaptive search, validated against real humans. |
| **piKL, KL-regularized search** (Jacob et al., ICML 2022) | Search or RL that penalises divergence (KL) from a human imitation "anchor" policy. | In chess and Go, both more human-like *and* stronger than imitation alone. | **The KL anchor in RQ4.** A strength-vs-humanness knob (λ). |
| **Tracking vs. Deciding** (2026) | 120M searchless transformer on human move sequences, with an Elo-weighted loss. | 2570 Lichess bullet. Removing low-rated games hurts. | Weight the loss by rating instead of discarding weak games. |
| **Transcendence** (2024) | Imitation models sampled at low temperature. | Beat the strongest players in their own training data. | Use low temperature in Strength mode. |
| **Gumbel AlphaZero/MuZero** (Danihelka et al., ICLR 2022) | Policy improvement that is guaranteed even with **very few simulations** (e.g. 16–32). | Matches AlphaZero with far fewer simulations. Pgx shows single-GPU Gumbel-AlphaZero runs on small chess-like games. | **Self-play search for RQ3.** |
| **KataGo** (Wu 2019) | Playout-cap randomisation, policy-target pruning, auxiliary targets. | About 50× cheaper self-play than AlphaZero-style training (Go). | Efficiency tricks for self-play on a small GPU budget. |
| **Search-contempt** (2025) | A mix of PUCT and Thompson sampling that produces more informative self-play games. | Claims hundreds of thousands of games, rather than tens of millions, could suffice. | Optional self-play variant. |
| **Lc0 / BT4** | Transformer trained by reinforcement-learning self-play, with MCTS. | Raw BT4 policy is 270 Elo stronger than their best CNN. | MCTS/PUCT design for play. |
| **Stockfish 18 / 19** (2026) | NNUE nets trained on over 100B Lc0-rescored positions. Stockfish 19 adds quantization-aware training. | Strongest engine. | **Labeller** (RQ1) and **evaluation ladder** (`UCI_Elo`). |
| **EGGROLL**, **ES at Scale** (ICML 2026) | Evolution strategies with low-rank perturbations. Full-parameter ES fine-tuning of billion-parameter models. | Competitive with PPO/GRPO for fine-tuning. Close to pure batched-inference throughput. | **RQ2.** |
| **SPSA** (Stockfish fishtest), CMA-ES, **GA chess** (David et al. 2014) | Gradient-free tuning with match results as fitness. | The standard way engines tune search parameters. | E1 tuning, RQ5 calibration, optional GA side project. |

---

## 5. Pipeline overview
```
                 Lichess games ──► filter / pack (Rust) ──► ply shards (memmap)
                                                              │
     Stockfish 19 (CPU) ──► labels for a subset of positions ─┤   (only in the "+SF" arms)
     Lichess eval DB (417.9M positions) ──────────────────────┘
                                                              ▼
                 Supervised training, arms A0 to A3 (§8)  ──►  checkpoints θ_A0 … θ_A3
                                                              │
               ┌──────────────────────┬───────────────────────┼────────────────────────┐
               ▼                      ▼                       ▼                        ▼
       continue supervised     ES fine-tuning (E2)      self-play RL             SPSA/CMA-ES (E1)
       (control)               league, batched GPU      S1 Gumbel expert iter.   search and calibration
                               games                    S2 PPO, material reward  parameters
               └──────────────────────┴───────────┬───────────┴────────────────────────┘
                                                  ▼
          UCI engine (net + Rust MCTS), modes Strength | TargetElo  ──►  fastchess / SPRT  ──►  lichess-bot
```

**Purity rule for RQ1.** In a *Stockfish-free* pipeline, Stockfish never touches training: no labels, no opponents, no fitness signal. It is used **only to measure** results afterwards (the Elo ladder). *Stockfish-assisted* pipelines may use it anywhere. Every run records which kind it is.

---

## 6. Data (budget: ~100 GB)

### Human games
- **Source:** the official monthly dumps from **database.lichess.org** (`.pgn.zst`, ~31 GB for 2026-10, CC0). They are **streamed** through curl into a Rust reader that filters on the headers and packs the kept games, so **no raw file touches the disk**. The dumps include `[%clk]` for every move and `[%eval]` for analysed games.
  - Not used: the Hugging Face Parquet mirror ends at 2025-09 and is about twice the size per month.
  - Measured on 2026-10: 44 % of games pass the filter (3- and 5-minute blitz, no bots, ≥10 plies). Clocks are known for 97 % of plies, 8.8 % of plies are under 30 s, and 11 % carry a Stockfish eval. Packed size is ~2.8 KB per game.
- **Filtering (adapted from Maia-3, focused on our 3-minute target):**
  - Rated standard games. Core set: **3+0 and 3+2**, Lichess's most-played blitz time controls. Add nearby blitz (3+1, 5+0, 5+3) for volume; rapid only as an optional extra.
  - Drop games that were abandoned or very short.
  - Time scrambles: Maia-3 drops moves made with less than 30 s on the clock, but at 3+0 that removes much of every endgame. Compare a lower cutoff (e.g. 10 s) against keeping these moves and giving the model the clock as an input (§7). This is a cheap ablation.
- **Rating bins:** 22 bins (<600, 600–2600 in steps of 100, >2600), balanced. Games rated 2400+ come from many months.
- **Sampling and weighting:** sample up to 32 positions per game. Optionally weight the loss linearly by rating.
- **Splits:** hold out separate months for validation and test.

### Storage
- Every ply of each kept game is stored as a packed board: 4 bits per square = 32 B, plus about 8 B of metadata.
- A training sample is a `(game, ply)` index, and the model's 7-ply history is read from the plies before it.
- About 3 KB per game, so 10M games ≈ 30 GB. Process one month at a time and delete the raw download afterwards.
- **Featurize on the GPU:** ship packed `uint8` boards to the GPU and build the one-hot inputs there, because 6 CPU cores would otherwise bottleneck training.

### Stockfish labels (only for the "+SF" arms)
| Source | What it provides | Strengths | Weaknesses |
|---|---|---|---|
| **Lichess eval DB** (417.9M positions as of 2026-11-11, 44 GB Parquet, CC0) | cp/mate evaluation, search depth, principal variation (its first move gives the best move) | Free, often deep searches | Contains positions *users chose to analyse*, which skews the distribution. Its overlap with our game positions is limited. |
| **`[%eval]` in Lichess PGNs** | Evaluation at each ply for games that were computer-analysed | Positions are from our own data distribution | Only a minority of games carry it (verify the fraction). No best move. |
| **Our own labelling with Stockfish 19** (CPU, fixed node count) | Best move, WDL via Stockfish's WDL model (`UCI_ShowWDL`), optionally the top 4 moves with evaluations for a soft policy target | Exactly matches our positions; the budget is under our control | CPU time: about 30–60M positions per 8-h session at ~5k nodes per position |

**Plan:** label a **fixed 50M-position subset** of the training positions ourselves; this is the main RQ1 signal. Use the eval DB as an optional extra dataset in a later arm. Labels are stored as a separate array keyed by `(game, ply)`, so the human data stays untouched.

### Other data
- **Lichess puzzle database:** tactics benchmark, and an optional dense fitness signal.
- **Opening suites:** positions sampled from human games around plies 8–16, used for ES, self-play and evaluation matches.

---

## 7. Model (based on Chessformer / Maia-3)
- **Tokens and features:** 64 tokens, one per square, with the board flipped to the side to move. Features: 12 piece planes × (current position + 7 history positions), plus castling rights, rule-50 counter and repetition flags.
- **Conditioning:** two rating embeddings (own rating, opponent rating), each linearly interpolated between learned "weak" (0) and "strong" (5000) vectors. One **source embedding** marks a label as `human` or `engine`.
  - With this, Strength mode is simply "engine source" (or "human source at maximum rating"), and TargetElo mode is "human source at Elo X". **One network, adjustable strength.**
- **Optional clock inputs:** own and opponent remaining time, and the increment. In TargetElo mode these let the bot imitate how humans at that rating play under time pressure at 3+0. Needs `[%clk]` data (§6).
- **Encoder:** 8 layers, head dimension 32, MLP expansion ×2.
  - ablation scale: width 256 (~5M params), or width 192 (~3M params)
  - scale-up: width 512 (~23M params)
- **Geometric Attention Bias:** position-dependent per-head 64×64 bias added to the attention logits. Fallback: a static relative-position bias.
- **Heads:**
  - **Policy:** from-square/to-square dot product (64×64) plus promotion biases. Illegal moves are masked only at inference.
  - **Human value:** WDL for the game outcome. Always trained.
  - **Engine value:** Stockfish WDL with HL-Gauss binning. Only trained in the "+SF" arms; in Stockfish-free runs, MCTS uses the human value head.
  - **Later:** a think-time head (Allie-style), for adaptive search in TargetElo mode.

---

## 8. Supervised training and the Stockfish ablation (RQ1)
- **Common settings:** AdamW, cosine schedule with warm-up, peak learning rate swept between 5e-5 and 3e-4, batch 512–1024, fp16 autocast, policy loss + 0.1 × value loss. Try `torch.compile` and keep it only if it helps.

### Arms
All arms use the same architecture, the same positions, the same number of steps and the same seed. Only the targets change.

| Arm | Policy target | Value targets | Stockfish? |
|---|---|---|---|
| **A0** human only | human move | game result | none |
| **A1** + engine value | human move | game result + Stockfish WDL (extra head) | labels on the 50M subset |
| **A2** + engine policy | human move (`human` source) + Stockfish best move or top-4 (`engine` source) | as A1 | labels on the 50M subset |
| **A3** engine only | Stockfish best move or top-4 | Stockfish WDL | labels only, i.e. DeepMind-style; trains on the 50M subset only |

**Implementation (code done, 2026-11-14):** the `labels` section of a run config (`configs/a1_s5m.yaml` … `a3_s5m.yaml`). Labelled positions in a batch get a second forward pass with the `engine` source at a fixed rating conditioning, trained on Stockfish's expected score (HL-Gauss bins on the engine value head) and, in A2/A3, its best move or a soft top-k target. Engine terms are summed over labelled rows and divided by the batch size. Positions are labelled in a seeded random order (not the index order, which would cluster labels in a few batches), so budgets are nested prefixes. A3 trains on `chess-time data subset`, an index of only the labelled positions, with the human loss weights at 0.

### Additional axes
- **Label-budget sweep** (dose-response): run A2 with Stockfish labels on 0 / 5 / 20 / 50M positions.
- **Eval-DB arm:** A2 plus the Lichess eval DB as extra positions.
- **Seeds:** 2 per arm for the main comparison A0 vs A2. More if the differences turn out small.

### Budget and metrics
- **Size:** about 130M positions per arm (≈1 session at 5M params). The core four arms with 2 seeds for A0 and A2 come to about 6 sessions.
- **Metrics for every arm**, evaluated as policy-only and with MCTS at a fixed node count:
  - Elo on the Stockfish ladder
  - human move-matching per rating bin
  - TargetElo calibration error
  - puzzle accuracy
  - value calibration
- **Reporting:** report Stockfish labelling CPU-hours separately from GPU-hours.

---

## 9. Beyond imitation: evolution and self-play (RQ2–RQ5)

### Fair-comparison protocol
- **Starting points:** every method starts from the **same checkpoint**: first θ_A0, then the best "+SF" arm.
- **Equal compute:** every method gets the **same GPU-hour budget**, e.g. 3 sessions ≈ 24 GPU-hours.
- **Learning curves:** checkpoints are saved after every session and evaluated, giving Elo-vs-GPU-hours curves.
- **Control:** the baseline is to **keep training supervised** on the same budget. Without it, any gain could just be "more training."
- **What to report:** Elo with confidence intervals (SPRT or match-based), move-matching, calibration, and the KL divergence from θ_A0.

### E1. SPSA / CMA-ES for search and calibration parameters (a tool, plus RQ5)
- **What gets tuned:** 5–15 parameters: the PUCT constant, first-play-urgency, policy temperature, the human/engine value mix, and time management. Tuned per mode.
- **Fitness:** match score against the current best version (fastchess, fixed node count, paired openings). SPSA as in Stockfish, or CMA-ES via `nevergrad`.
- **RQ5:** in TargetElo mode, change the objective to "minimise |measured Elo − target|" and tune (temperature, nodes, conditioning offset) per target.

### E2. ES fine-tuning of the network (RQ2)
- **Population:** N = 64–256 members in antithetic (mirrored) pairs. Each member is a **low-rank perturbation** of the linear layers, W + σ·A·Bᵀ with rank 1–4, as in EGGROLL.
- **Batching:** every member's games run in one batched GPU forward pass, computed as x·W + σ·(x·A)·Bᵀ.
- **Games:** each member plays K = 16–64 games, **policy only**, against a league of opponents.
  - Always: frozen θ_start and earlier ES checkpoints. Maia-3-5M can also be included as a separate process (it is AGPL-licensed, so don't copy its code).
  - Stockfish-assisted variant only: Stockfish at limited strength.
- **Openings:** the same openings for all members within a generation (common random numbers), each played with both colours.
- **Fitness:** game score with centred-rank shaping. Optional extra terms:
  - final value-head evaluation
  - puzzle accuracy
  - −λ·KL(π_θ ‖ π_SL) (RQ4)
- **Update:** θ ← θ + Adam( (1/(N·σ)) · Σᵢ Fᵢ·εᵢ )
- **Sub-questions:**
  - Perturb all layers, or only the last few layers / a LoRA-style adapter?
  - How does gain per GPU-hour depend on population size?

### S1. Self-play RL, Gumbel expert iteration (RQ3)
- **Self-play games:** the network plays itself with **Gumbel-AlphaZero search** at 16–64 simulations per move, using KataGo's playout-cap randomisation: most moves get a cheap search and aren't recorded as training targets, while about 25 % get the full search and are recorded.
- **Training targets:** the policy learns from the improved policy that the search produces. The value learns from game results, optionally mixed with search values.
- **Replay and stability:**
  - a replay buffer of the last N games
  - mix in about 20–50 % human positions so the model doesn't forget human play
- **KL anchor (RQ4):** blend the policy target with π_SL at the target Elo, piKL-style, with weight λ. Sweep λ ∈ {0, small, large}.
- **Optional variant:** search-contempt instead of PUCT for generating games.
- **Infrastructure:** a Rust game farm runs hundreds of games in parallel and exposes batched positions to Python, which runs the PyTorch forward pass and hands back policy and value. ES, E1 and S2 reuse the same farm.

### S2. (Optional, later) Policy-gradient RL with a material reward (RQ6)
The idea is to reward the network for winning material, using the piece values taught to beginners. Material is the oldest evaluation heuristic in computer chess (Shannon 1950 used exactly these values). It gives feedback on many moves instead of one result per game, and it needs no Stockfish, so S2 counts as Stockfish-free (§5).

- **Piece values:** configurable, default P = 1, N = 3, B = 3, R = 5, Q = 9. The king has no value; checkmate is handled by the game result. Variant: the values implied by AlphaZero's play (P 1, N 3.05, B 3.33, R 5.63, Q 9.5; Tomašev et al. 2020).
- **Reward:** capturing a piece earns its value, losing one costs its value (losing the queen = −9), and a promotion counts as gaining a queen for a pawn (+8). In other words, the reward is the change in material balance (our material − their material).
- **One RL step** is our move plus the opponent's reply, so a capture that is immediately recaptured nets out to zero (e.g. N takes B, pawn takes N: +3 − 3 = 0).
- **Variants** (in pawn units, from the learner's side):

| Variant | Reward per step | At game end | Expected behaviour |
|---|---|---|---|
| **R0** result only (control) | 0 | win +1, draw 0, loss −1 | Sparse. Same algorithm and budget as R1–R2, so it isolates the effect of the material reward. |
| **R1** material | change in material balance, both sides counted | win +W, loss −W | The return is the material gained over the whole game + W × result. **W = 0 is the pure material version**: it gets nothing for checkmate, so it will likely grab material and not convert. With W ≥ 40 a win is worth more than any material swing (39 per side). Sweep W ∈ {0, 40}. |
| **R2** shaped result | R0 + β·(γ·Φ(s′) − Φ(s)), Φ = material balance, Φ = 0 at game end | as R0 | The same material reward, written as potential-based shaping (Ng et al. 1999): provably the same best policy as R0, so material only gives earlier feedback and can't make winning less attractive. β converts pawns to result units (e.g. 0.1). Variant: anneal β to 0. |

- **Algorithm:** PPO with a clipped objective, **policy only, without search**, on the batched game farm, so games are cheap (the same order as E2: thousands of games per minute).
  - Start from θ_A0 (later the best "+SF" checkpoint). Add a scalar value head that predicts the return under the chosen reward (the WDL head predicts only the result). Warm it up for a few hundred updates with the policy frozen.
  - Advantages via GAE (γ ≈ 0.99, λ ≈ 0.95). Each side's moves form its own trajectory; the opponent is part of the environment.
  - Opponents: mostly self-play, plus a share of frozen earlier checkpoints and θ_start (the E2 league) to avoid strategy cycles.
  - Stability: a KL penalty towards π_SL (the RQ4 anchor, same λ sweep), an entropy bonus, and optionally the supervised loss on human positions mixed in.
  - Games start from the opening suite and are capped at ~300 plies; a truncated game bootstraps from the value head. Repetition, the 50-move rule and insufficient material are draws.
  - Material is counted straight from the packed boards (piece nibbles × values), so rewards need no extra engine calls.
- **Metrics:** the fair-comparison protocol above, plus style measurements. Stockfish may be used here because it only measures:
  - hanging pieces: how often a move leaves material en prise. This is the hoped-for gain, especially at low conditioning ratings.
  - greed: how often it takes material that Stockfish says loses ("poisoned" captures), and how often it declines sound sacrifices
  - conversion: how often it wins positions that Stockfish rates as won
  - puzzle accuracy, game length, draw rate, human move-matching, KL from θ_A0
- **Hypotheses:** R1 and R2 improve faster than R0 early on (fewer blunders). R1 with W = 0 plateaus as a materialist; W = 40 helps. R2 keeps improving because its best policy is R0's.

### E3. (Optional) GA-evolved hand-crafted evaluation
- A tiny alpha-beta engine whose evaluation weights are evolved using imitation as fitness (David et al. 2014). Educational, and an extra sparring partner.

### Experiment order (so the GPU sessions go to the most informative runs first)
1. From θ_A0: continued supervised vs ES vs self-play, equal budget, KL weight λ = 0.
2. Repeat the winner(s) from the best "+SF" checkpoint, to see how the improvement method interacts with Stockfish signal.
3. Sweep the KL anchor λ to trace the trade-off between strength and human-likeness.
4. ES variants (layer subsets, population size) only if step 1 shows signs of life.
5. (Optional, later) S2: R0 vs R1 (W = 0 and 40) vs R2 from θ_A0, at equal budget.

---

## 10. Engine and search
- **Architecture:** a UCI engine. The front end is Python (model loading, PyTorch inference); the search core is **Rust** (PyO3 + maturin, built through uv).
- **Move generation:** `shakmaty` (GPL-3.0) or `cozy-chess` (MIT).
- **Inference:** Rust asks Python for batched evaluations, so all ROCm code stays inside PyTorch. A possible later option for deployment: ONNX Runtime (MIGraphX), which removes the Python dependency.
- **Search (implemented, `rust/chess_time_core/src/mcts.rs`):** PUCT MCTS with virtual loss, FPU reduction and batched leaf evaluation, tree reuse between moves, twofold repetition / 50-move / insufficient material / mate handling, and draw tracking for WDL output. Rating conditioning follows the side to move inside the tree. Gumbel root selection comes with the self-play code.
- **UCI options (implemented):**
  - the standard `UCI_LimitStrength` + `UCI_Elo` switch to TargetElo mode, so chess GUIs show them as a strength slider
  - `UCI_Opponent` (sent by GUIs and lichess-bot) sets the opponent's rating conditioning
  - `Nodes`, `Temperature`, `StrengthElo`, `MoveOverhead`, `Threads`, `Checkpoint`, `UCI_ShowWDL`
  - later: `ValueSource` = `human` | `engine` | `mix`, `KLLambda` (for anchored search)
- **Strength mode:** engine source (or human source at maximum rating), argmax or low temperature, full MCTS, the engine value head when available.
- **TargetElo mode:** human source at a *calibrated* conditioning rating, sampling temperature around 1, and small or adaptive search (more search at higher targets, Allie-style). A calibration table maps the requested Elo to (conditioning Elo, temperature, nodes); it is fitted from measurements and optionally tuned by E1/RQ5.
- **Time management (3+0 and 3+2):**
  - A 3+0 game allows about 4 s per move on average. Budget roughly remaining/30 + 0.75 × increment per move.
  - Keep a lag reserve for Lichess (lichess-bot's `move_overhead`; start at ~200–300 ms and measure).
  - Below ~10 s left, switch to a small search. Below ~3 s, play the policy move directly.
  - Node-rate targets: GPU ≥ 3k nodes/s (≈10k nodes per move); CPU-only fallback ≥ 300 nodes/s. **Measured on the CPU (5M model, batch 16): ~450 nodes/s, ~8 ms per policy-only move.**
  - Tune the coefficients with E1, separately for 3+0 and 3+2.

## 11. Evaluation harness
- **Offline:** move-matching per rating bin, value log-loss and calibration, puzzle accuracy per rating band.
- **Matches:** fastchess with SPRT, a fixed balanced opening book, a fixed node count for research comparisons, and real clocks at **3+0 and 3+2** for deployment checks. Clock games last up to ~6 min, which is too slow for research SPRTs, so use them only to confirm finished versions.
- **Strength scale:**
  - Stockfish `UCI_Elo` ladder (1320 upward; calibrated against the CCRL rating list)
  - a frozen θ_A0 anchor
  - previous versions
- **Measuring TargetElo calibration.** The problem: the Stockfish ladder is on the CCRL scale, while the target means *Lichess human* Elo. Three proxies, from cheapest to best:
  1. Move-matching is highest in the rating bin X when the engine is set to X.
  2. The engine scores about 50 % against Maia-3 conditioned at X.
  3. Ground truth: rated games against humans on Lichess, as in Allie.
- **Reporting standard:** every result states its GPU-hours, its Stockfish purity (§5), the number of games, and the Elo confidence interval.

## 12. Lichess deployment
1. **Account.** Create a **new, dedicated** Lichess account for the bot. Upgrading to BOT through the API (token scope `bot:play`) requires an account with zero games played, and the upgrade is **irreversible**: the account can never play through the website again. Your personal account can't be used.
2. **Bridge.** [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), pinned by commit and installed with its own virtualenv by `scripts/fetch_tools.sh`. `chess-time bot` writes its config (`runs/bot/config.yml`) and passes the token through the environment only (`LICHESS_BOT_TOKEN` or `~/.config/chess_time/lichess_token`).
3. **Challenge filter (`config.yml`).** Standard chess only. Accept 3-minute games with an increment of 0–2 s (3+0, 3+1, 3+2). Use `matchmaking` to challenge other bots at 3+0 and 3+2. Check the exact key names against `config.yml.default` during setup.
4. **One account, two modes.** A bot account has a single blitz rating, so:
   - **Rated games:** always Strength mode, so the rating tracks real progress.
   - **TargetElo sessions:** accept **casual games only**, so they don't affect the rating.
   - The mode is fixed per bot session (set in `config.yml`), so switching modes means restarting the bot.
5. **Rules:** no UltraBullet, no lobby or pools, no regular tournaments (bot-only events exist). Rated games against humans move ratings by half the usual amount.
6. **Hosting.** On this PC, started by you (`uv run chess-time bot`, `--device cpu` by default). Use `--device cuda` only when no training session is running. `--only USER` limits a session to your own challenges for testing. At 3+0, measure lag and tune `move_overhead` before playing rated games.

### Playing against it yourself
Everything goes through the UCI engine (§10), so the same checkpoints and modes are available everywhere. Local play needs no Lichess account and no GPU: policy-only play with a 5M model is fast enough on the CPU, so you can play during the day while the GPU is busy.

| Where | How | Notes |
|---|---|---|
| Terminal | `uv run chess-time play --run runs/a0_s5m --elo 1500 --color white --tc 3+2` | Text board, moves typed in SAN or UCI. The first thing built in Phase 4. Works with any checkpoint, policy-only at first. |
| Chess GUI (e.g. En Croissant, Cute Chess) | Register `scripts/uci.sh` as a UCI engine, then play it like any engine. `Mode`, `TargetElo` and `Nodes` appear as engine options. | Real board, clocks, takebacks and analysis. The GUI needs a single executable; `uci.sh` changes into the repo and starts `.venv/bin/chess-time-uci`, which keeps stdout clean for UCI. |
| Lichess | Start the bot (`uv run chess-time bot`). From your personal account, open the bot's profile and use "Challenge to a game": pick time control, colour, and casual. | Only while the bot runs on this PC. The challenge filter (step 3) must allow what you pick, so widen it for that session if needed. Casual keeps both ratings untouched. The games are saved on Lichess with its analysis board. |

## 13. Repository layout
```
chess_time/
  pyproject.toml, uv.lock                # uv workspace; torch from the ROCm index
  rust/chess_time_core/                  # PyO3 + maturin: PGN→shards, movegen, MCTS, Gumbel search, game farm
  src/chess_time/
    data/      download, filter, pack, Stockfish labelling, loader, GPU featurization
    model/     chessformer.py (encoder, GAB, heads), conditioning embeddings
    train/     supervised loop, arm configs, checkpoint/resume
    search/    Python wrapper around the Rust MCTS, time manager
    evo/       es.py (low-rank ES, league), tune.py (SPSA / CMA-ES), optional ga_eval.py
    selfplay/  Gumbel expert iteration, PPO with material rewards (S2), replay buffer, KL anchor
    engine/    net.py (checkpoint → evaluation), player.py (Strength / TargetElo), uci.py, play.py (terminal play)
    eval/      book.py (opening EPDs), match.py (fastchess + SPRT, Stockfish ladder); later puzzles.py, calibration.py
    ops/       session runner (--hours / --until, graceful stop), session report, bench, bot.py (lichess-bot launcher)
  configs/     one YAML per experiment / arm
  jobs/        queue.yaml
  scripts/     fetch_tools.sh, uci.sh (UCI launcher for chess GUIs)
  tests/       move encoding round-trips, board flip, legality masking, MCTS sanity checks, exact-resume test
  data/ runs/  git-ignored
```

### uv setup
See `pyproject.toml`: torch from the PyTorch `rocm10.0` index (gfx1030 libraries only), the Rust crate `rust/chess_time_core` as a uv workspace member built by maturin, and the `chess-time` CLI entry point. Setup and commands are in `README.md`.

## 14. Roadmap (N = 8-hour GPU sessions; CPU-only work and coding aren't counted)
| Phase | Work | N | Exit criterion |
|---|---|---|---|
| **0. Environment** | uv project, ROCm torch (**code done**). `chess-time bench gpu` and `bench sf` run in the **first GPU session you start** | 1 | Measured throughputs replace the §2 estimates |
| **1. Data** | Rust PGN packer, ply shards, loader (**code done**; loader ~1.9M positions/s on CPU). Remaining: fetch the months, Stockfish labelling of the 50M subset | 0 (CPU) | ≥100M positions packed; loader faster than training; labels done |
| **2. Ops** | Job queue, session runner with stop and exact resume, session report (**done**; resume is bit-identical on CPU in tests) | 0 | A run killed and resumed matches an uninterrupted run (up to floating-point non-determinism) |
| **3. Baseline A0** | 5M Chessformer, human only | 1–2 | ≥50 % move-matching |
| **4. Engine and bot** | UCI engine and `chess-time play`, Rust MCTS, time management, fastchess harness, Stockfish ladder, lichess-bot launcher (**code done**, tested on CPU). Remaining: ladder runs for A0, lag measurement, bot online at 3+0 / 3+2 | 1 (evaluation) | Ladder Elo known for A0 policy-only and with MCTS |
| **5. RQ1 ablation** | Arms A1–A3, seeds, label-budget sweep | ~6–10 | RQ1 write-up |
| **6. RQ2/RQ3** | Rust game farm; continued-supervised vs ES vs self-play, from A0 and then from the best SF arm | ~12–18 | RQ2/RQ3 write-up |
| **6b. RQ6 (optional)** | S2: PPO with material rewards R0–R2 on the Phase 6 game farm | ~4–8 | RQ6 write-up |
| **7. RQ4/RQ5 + TargetElo** | KL-anchor sweep, calibration table, E1 tuning | ~4–6 | Calibration error ≤100 Elo (proxies 1–2) |
| **8. Scale-up** | Winning recipe at 23M parameters | ~10–30 | Strength-mode Elo above every ablation-scale model |

## 15. Open questions
All earlier questions are answered (§0). One action item for you:
1. **Create a dedicated Lichess account for the bot** before Phase 4 (see §12.1).

## 16. Risks
- **ROCm on consumer RDNA2 is unofficial.** Mitigation: the Phase 0 gate, older wheel indexes, the Docker image.
- **Limited, manually started compute makes iteration slow.** Mitigation: run research at ablation scale, use exact resume, put the most informative experiments first, and send only winners to scale-up.
- **Confounds in the comparisons:** unequal compute, too few seeds, evaluation noise. Mitigation: GPU-hour accounting, a supervised-training control arm, fixed node counts and openings, SPRT, and repeating close calls with more seeds.
- **Self-play or ES can wipe out human-likeness** (catastrophic forgetting). Mitigation: mix in human data, the KL anchor, and tracking move-matching as a metric throughout.
- **ES fitness is noisy and sample-inefficient**, so it may lose clearly. That is still a valid RQ2 answer; report it.
- **A material reward teaches greed** (reward hacking: grabbing poisoned pawns, avoiding sacrifices, not converting won positions). Mitigation: a result reward on top (W), potential-based shaping (R2), the KL anchor, and measuring greed explicitly. A greedy bot is still a valid RQ6 result.
- **Evaluation eats the training budget.** Mitigation: a fixed evaluation slot in each session, and fixed-node matches (rather than clock matches) for research.
- **Lag and time losses at 3+0.** Mitigation: `move_overhead`, panic thresholds in time management, and measuring the engine's own response time before playing rated games.
- **Data limited by CPU and disk.** Mitigation: Rust packer, header-only filtering, packed ply storage, GPU featurization.
- **Licences:**
  - Lichess data: CC0
  - Lc0 data: ODbL
  - Stockfish: GPL-3.0, used as an external binary
  - Maia-3: AGPL-3.0, so reimplement from the paper
  - python-chess and shakmaty: GPL-3.0
  - cozy-chess: MIT

## 17. References
- Chessformer / Maia-3: [arXiv 2605.19091](https://arxiv.org/abs/2605.19091), [code](https://github.com/CSSLab/maia3), [announcement](https://lichess.org/@/ashtonanderson/blog/introducing-maia-3-free-and-open-source/vCPPRtX3)
- Grandmaster-Level Chess Without Search: [arXiv 2402.04494](https://arxiv.org/abs/2402.04494), [code + ChessBench](https://github.com/google-deepmind/searchless_chess)
- Allie, Human-aligned Chess with a Bit of Search: [arXiv 2410.03893](https://arxiv.org/abs/2410.03893), [code](https://github.com/ippolito-cmu/allie)
- Modeling Strong and Human-Like Gameplay with KL-Regularized Search (piKL): [arXiv 2112.07544](https://arxiv.org/abs/2112.07544)
- Tracking vs. Deciding (searchless chess transformers): [arXiv 2603.29761](https://arxiv.org/abs/2603.29761)
- Transcendence: [arXiv 2406.11741](https://arxiv.org/abs/2406.11741)
- Danihelka et al., Policy Improvement by Planning with Gumbel (ICLR 2022); Pgx (single-GPU Gumbel AlphaZero): [arXiv 2303.17503](https://arxiv.org/abs/2303.17503)
- KataGo, Accelerating Self-Play Learning in Go: [arXiv 1902.10565](https://arxiv.org/abs/1902.10565)
- Search-contempt: [arXiv 2504.07757](https://arxiv.org/abs/2504.07757)
- Mastering Chess with a Transformer Model (Lc0): [arXiv 2409.12272](https://arxiv.org/abs/2409.12272)
- Stockfish [18](https://stockfishchess.org/blog/2026/stockfish-18/) and [19](https://stockfishchess.org/blog/2026/stockfish-19/) release notes
- EGGROLL, Evolution Strategies at the Hyperscale: [arXiv 2511.16652](https://arxiv.org/abs/2511.16652)
- Evolution Strategies at Scale, LLM fine-tuning: [arXiv 2509.24372](https://arxiv.org/abs/2509.24372)
- Salimans et al., Evolution Strategies as a Scalable Alternative to RL: [arXiv 1703.03864](https://arxiv.org/abs/1703.03864)
- David, van den Herik, Koppel, Netanyahu, *Genetic Algorithms for Evolving Computer Chess Programs*, IEEE TEC 2014
- Shannon, *Programming a Computer for Playing Chess*, Philosophical Magazine 1950 (piece values 1/3/3/5/9)
- Tomašev, Paquet, Hassabis, Kramnik, Assessing Game Balance with AlphaZero (piece values from AlphaZero games): [arXiv 2009.04374](https://arxiv.org/abs/2009.04374)
- Ng, Harada, Russell, *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping*, ICML 1999
- PPO: [arXiv 1707.06347](https://arxiv.org/abs/1707.06347); GAE: [arXiv 1506.02438](https://arxiv.org/abs/1506.02438)
- Chess GUIs for local play: [En Croissant](https://github.com/franciscoBSalgueiro/en-croissant), [Cute Chess](https://github.com/cutechess/cutechess)
- Stockfish SPSA tuner: [zamar/spsa](https://github.com/zamar/spsa); fastchess: [Disservin/fastchess](https://github.com/Disservin/fastchess)
- Data: [Lichess games (HF mirror, ends 2025-09)](https://huggingface.co/datasets/Lichess/standard-chess-games), [Lichess evaluations (HF)](https://huggingface.co/datasets/Lichess/chess-position-evaluations), [database.lichess.org](https://database.lichess.org)
- Lichess bots: [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), [Welcome Lichess Bots](https://lichess.org/blog/WvDNticAAMu_mHKP/welcome-lichess-bots)
- ROCm: [compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html), [PyTorch on ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html)
