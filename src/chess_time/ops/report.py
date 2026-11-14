"""Per-run Markdown report (runs/<name>/report.md), rewritten after every session."""

import json
import time
from pathlib import Path

BIN_LABELS = ["<600"] + [f"{600 + 100 * i}" for i in range(20)] + ["2600+"]


def _metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_report(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}
    metrics = _metrics(run_dir)
    train = [m for m in metrics if m["kind"] == "train"]
    val = [m for m in metrics if m["kind"] == "val"]

    lines = [f"# Run report: {state.get('name', run_dir.name)}", ""]
    lines.append(f"Updated {time.strftime('%Y-%m-%d %H:%M')}.")
    lines.append("")
    if state:
        pct = 100 * state["step"] / max(state["total_steps"], 1)
        lines += [
            "| | |",
            "|---|---|",
            f"| Step | {state['step']:,} / {state['total_steps']:,} ({pct:.1f} %) |",
            f"| Positions | {state['positions']:,} |",
            f"| GPU-hours | {state['gpu_hours']:.2f} |",
            f"| Sessions | {state['sessions']} |",
            f"| Last stop | {state.get('last_stop_reason', '-')} |",
            f"| Done | {'yes' if state['done'] else 'no'} |",
            "",
        ]
    if train:
        t = train[-1]
        lines += [
            "## Latest training window",
            "",
            f"loss {t['loss']:.4f}, policy {t['policy_loss']:.4f}, value {t['value_loss']:.4f}, "
            f"train top-1 {t['accuracy']:.4f}, lr {t['lr']:.2e}, {t['positions_per_s']:,.0f} positions/s",
            "",
        ]
    if val:
        lines += ["## Validation", "", "| Step | Move-matching | Policy loss | Value loss | Value acc |"]
        lines.append("|---:|---:|---:|---:|---:|")
        for v in val[-12:]:
            lines.append(
                f"| {v['step']:,} | {v['move_matching']:.4f} | {v['policy_loss']:.4f} | "
                f"{v['value_loss']:.4f} | {v['value_accuracy']:.4f} |"
            )
        first, last = val[0], val[-1]
        lines += ["", "### Move-matching per rating bin (first vs latest validation)", ""]
        lines += ["| Bin | First | Latest |", "|---|---:|---:|"]
        for label, a, b in zip(
            BIN_LABELS, first["move_matching_per_bin"], last["move_matching_per_bin"], strict=True
        ):
            if b is not None:
                lines.append(f"| {label} | {'-' if a is None else f'{a:.4f}'} | {b:.4f} |")
        lines.append("")
    path = run_dir / "report.md"
    path.write_text("\n".join(lines))
    return path
