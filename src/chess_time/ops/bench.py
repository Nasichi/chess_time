"""Benchmarks: data loader (CPU), Stockfish labelling (CPU) and GPU throughput (run by the user)."""

import json
import tempfile
import time
from pathlib import Path

import torch

from chess_time.data import dataset, features


def bench_loader(index_dir: Path, batch_size: int, workers: int, batches: int) -> dict:
    """Positions/s delivered by the loader, with CPU featurization on top (worst case)."""
    stream = dataset.BatchStream(index_dir, batch_size, seed=0, stop_batch=batches)
    loader = dataset.make_loader(stream, workers)
    it = iter(loader)
    next(it)  # exclude worker start-up
    start, n = time.perf_counter(), 0
    for raw in it:
        n += len(raw["plies"])
    load_rate = n / (time.perf_counter() - start)
    raw = stream.batch(0)
    start = time.perf_counter()
    for _ in range(5):
        features.make_batch(raw)
    feat_rate = 5 * batch_size / (time.perf_counter() - start)
    return {"loader_positions_per_s": round(load_rate), "cpu_featurize_positions_per_s": round(feat_rate)}


def bench_sf(index_dir: Path, nodes: int, workers: int, positions: int) -> dict:
    """Stockfish labelling throughput (CPU); includes worker start-up, so slightly pessimistic."""
    from chess_time.data.sf_label import LabelConfig, label_index

    cfg = LabelConfig(nodes=nodes, workers=workers, chunk=positions)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        n = label_index(index_dir, Path(tmp), positions, cfg, log=lambda *_: None)
        elapsed = time.perf_counter() - start
    rate = n / elapsed
    return {
        "nodes": nodes,
        "workers": workers,
        "positions_per_s": round(rate, 1),
        "positions_per_8h_session": int(rate * 8 * 3600),
    }


# ---- GPU (the user runs these in a GPU session) ----


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time_per_iter(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - start) / iters


def synthetic_raw(batch: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Loader-shaped batch with valid piece codes, for throughput measurements."""
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 13, (batch, 8, 64), generator=g, dtype=torch.uint8)
    plies = torch.zeros(batch, 8, 40, dtype=torch.uint8)
    plies[..., :32] = codes[..., 0::2] | (codes[..., 1::2] << 4)
    plies[..., 32:34] = torch.randint(0, 256, (batch, 8, 2), generator=g, dtype=torch.uint8)
    plies[..., 33] &= 0x0F  # no promotion bits
    plies[..., 38] = torch.randint(0, 32, (batch, 8), generator=g, dtype=torch.uint8)  # stm + castling
    elo = torch.randint(600, 2600, (batch,), generator=g)
    return {
        "plies": plies.to(device),
        "hist_len": torch.full((batch,), 8, device=device),
        "white_elo": elo.to(device),
        "black_elo": elo.flip(0).to(device),
        "result": torch.randint(-1, 2, (batch,), generator=g).to(device),
        "bin": torch.randint(0, 22, (batch,), generator=g).to(device),
    }


def matmul_tflops(device: torch.device, dtype: torch.dtype, n: int, iters: int) -> float:
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    return 2 * n**3 / _time_per_iter(lambda: a @ b, device, 3, iters) / 1e12


def train_throughput(
    preset: str, device: torch.device, batch: int, amp: bool, gab: bool, compile_: bool, steps: int
) -> dict:
    from chess_time.model.chessformer import Chessformer, config_from
    from chess_time.train.config import LossConfig
    from chess_time.train.sl import losses

    model = Chessformer(config_from(preset, gab=gab)).to(device)
    forward = torch.compile(model) if compile_ else model
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    raw = synthetic_raw(batch, device)
    loss_cfg = LossConfig()

    def step():
        b = features.make_batch(raw, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = forward(b.features, b.self_elo, b.opp_elo)
        loss = losses(out, b, loss_cfg)["loss"]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seconds = _time_per_iter(step, device, warmup=8 if compile_ else 3, iters=steps)
    result = {"positions_per_s": round(batch / seconds), "params_m": round(model.n_params() / 1e6, 2)}
    if device.type == "cuda":
        result["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return result


@torch.no_grad()
def inference_throughput(preset: str, device: torch.device, batch: int, amp: bool, iters: int) -> float:
    from chess_time.model.chessformer import Chessformer, config_from

    model = Chessformer(config_from(preset)).to(device).eval()
    b = features.make_batch(synthetic_raw(batch, device), device)

    def run():
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            model(b.features, b.self_elo, b.opp_elo)

    return batch / _time_per_iter(run, device, 3, iters)


def bench_gpu(device_name: str, quick: bool, out_dir: Path, log=print) -> dict:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU visible to torch (check ROCm install, HIP_VISIBLE_DEVICES, groups)")
    info = {"device": device_name, "torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info |= {
            "name": props.name,
            "arch": getattr(props, "gcnArchName", "?"),
            "memory_gb": round(props.total_memory / 1e9, 1),
        }
    log(json.dumps(info))

    def attempt(fn, *args):
        try:
            return fn(*args)
        except Exception as e:  # report and keep benchmarking the other configurations
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}

    n, iters = (256, 3) if quick else (4096, 20)
    results: dict = {"info": info, "matmul_tflops": {}, "train": [], "inference": []}
    for name, dtype in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        r = attempt(matmul_tflops, device, dtype, n, iters)
        results["matmul_tflops"][name] = round(r, 2) if isinstance(r, float) else r
        log(f"matmul {name}: {results['matmul_tflops'][name]}")

    if quick:
        train_grid = [("tiny", 64, False, True, False)]
        infer_grid = [("tiny", 64)]
        steps = 3
    else:
        train_grid = [
            (preset, 1024, amp, True, False) for preset in ("s3m", "s5m", "m23m") for amp in (False, True)
        ]
        train_grid += [("s5m", 1024, True, False, False), ("s5m", 1024, True, True, True)]
        infer_grid = [(preset, b) for preset in ("s3m", "s5m") for b in (256, 1024, 2048)]
        steps = 20
    for preset, batch, amp, gab, compile_ in train_grid:
        r = attempt(train_throughput, preset, device, batch, amp, gab, compile_, steps)
        entry = {"preset": preset, "batch": batch, "amp": amp, "gab": gab, "compile": compile_, **r}
        results["train"].append(entry)
        log(json.dumps(entry))
    for preset, batch in infer_grid:
        r = attempt(inference_throughput, preset, device, batch, True, iters)
        entry = {"preset": preset, "batch": batch, "evals_per_s": round(r) if isinstance(r, float) else r}
        results["inference"].append(entry)
        log(json.dumps(entry))

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"gpu-{time.strftime('%Y%m%d-%H%M')}{'-quick' if quick else ''}.json"
    path.write_text(json.dumps(results, indent=1))
    log(f"saved {path}")
    log(markdown_summary(results))
    return results


def markdown_summary(results: dict) -> str:
    """Rows for the plan.md §2 budget table (positions per 8-hour session)."""
    lines = ["| Workload | Throughput | Per 8-h session |", "|---|---|---|"]
    for t in results["train"]:
        if "positions_per_s" in t:
            label = (
                f"Supervised {t['preset']} ({'fp16' if t['amp'] else 'fp32'}"
                f"{', no GAB' if not t['gab'] else ''}{', compiled' if t['compile'] else ''})"
            )
            per_session = t["positions_per_s"] * 8 * 3600 / 1e6
            lines.append(
                f"| {label} | {t['positions_per_s']:,} positions/s | ~{per_session:,.0f}M positions |"
            )
    for i in results["inference"]:
        if isinstance(i["evals_per_s"], int):
            lines.append(
                f"| Inference {i['preset']} batch {i['batch']} (fp16) | {i['evals_per_s']:,} evals/s | |"
            )
    return "\n".join(lines)
