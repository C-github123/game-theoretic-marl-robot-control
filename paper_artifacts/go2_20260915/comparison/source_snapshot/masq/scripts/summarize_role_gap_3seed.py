#!/usr/bin/env python3
"""Summarize role-gap stabilization across 3 seeds using TensorBoard data.

Computes for each seed:
  - First 100-iter low-variance window (both methods)
  - Strict stable iteration (no later threshold crossing)
  - Iterations-earlier for zero-sum vs baseline

Writes:
  experiments/mappo_main3seed_combined/role_gap_summary_3seed.csv
  experiments/mappo_main3seed_combined/role_gap_summary_3seed.md
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError as exc:
    raise SystemExit("TensorBoard is required: pip install tensorboard") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_ROOT = PROJECT_ROOT / "logs"

SEED_RUNS = {
    "s1": {
        "baseline_exp": "rough_go2_mappo_main3seed",
        "baseline_run": "May22_14-24-57_baseline_s1_3000",
        "zero_sum_exp": "rough_go2_mappo_main3seed",
        "zero_sum_run": "May22_16-04-19_zero_sum_q0015_s1_3000",
    },
    "s2": {
        "baseline_exp": "rough_go2_mappo_main3seed_fixed",
        "baseline_run": "May23_18-28-50_baseline_s2_3000",
        "zero_sum_exp": "rough_go2_mappo_main3seed_fixed",
        "zero_sum_run": "May23_19-52-14_zero_sum_q0015_s2_3000",
    },
    "s3": {
        "baseline_exp": "rough_go2_mappo_main3seed_fixed",
        "baseline_run": "May23_21-04-32_baseline_s3_3000",
        "zero_sum_exp": "rough_go2_mappo_main3seed_fixed",
        "zero_sum_run": "May23_22-05-04_zero_sum_q0015_s3_3000",
    },
}

TAG_CANDIDATES = [
    "Episode/rew_role_gap",
    "MAPPO/Global/rew_role_gap",
]


def load_series(run_dir: Path):
    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    selected = None
    for cand in TAG_CANDIDATES:
        for tag in tags:
            if cand in tag:
                selected = tag
                break
        if selected:
            break
    if selected is None:
        return None, None, None
    events = acc.Scalars(selected)
    steps = np.array([e.step for e in events], dtype=float)
    values = np.array([e.value for e in events], dtype=float)
    order = np.argsort(steps)
    return steps[order], values[order], selected


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    result = np.full_like(values, np.nan, dtype=float)
    for i in range(len(values)):
        left = max(0, i - window + 1)
        seg = values[left : i + 1]
        if len(seg) >= max(5, window // 5):
            result[i] = np.std(seg)
    return result


def find_first_window(steps, roll_std, threshold, patience):
    """Find first iteration where rolling std stays below threshold for `patience` steps."""
    for i in range(len(roll_std)):
        if not math.isfinite(roll_std[i]):
            continue
        end = min(len(roll_std), i + patience)
        seg = roll_std[i:end]
        if len(seg) < patience:
            break
        if np.all(np.isfinite(seg)) and np.all(seg < threshold):
            return float(steps[i])
    return None


def find_strict_stable(steps, roll_std, threshold):
    """Find earliest iteration where rolling std stays below threshold for the entire rest of training."""
    for i in range(len(roll_std)):
        if not math.isfinite(roll_std[i]):
            continue
        seg = roll_std[i:]
        if np.all(np.isfinite(seg)) and np.all(seg < threshold):
            return float(steps[i])
    return None


def analyze_seed(seed: str, config: dict, window: int = 100, patience: int = 100):
    b_dir = LOGS_ROOT / config["baseline_exp"] / config["baseline_run"]
    z_dir = LOGS_ROOT / config["zero_sum_exp"] / config["zero_sum_run"]

    b_steps, b_vals, b_tag = load_series(b_dir)
    z_steps, z_vals, z_tag = load_series(z_dir)

    if b_steps is None or z_steps is None:
        print(f"[{seed}] WARNING: Could not load series")
        return None

    b_std = rolling_std(b_vals, window)
    z_std = rolling_std(z_vals, window)

    # Threshold: mean of baseline rolling std over the last 20% of training, scaled by 1.2
    tail_start = int(len(b_std) * 0.8)
    threshold = float(np.nanmean(b_std[tail_start:])) * 1.2

    b_first = find_first_window(b_steps, b_std, threshold, patience)
    z_first = find_first_window(z_steps, z_std, threshold, patience)
    b_strict = find_strict_stable(b_steps, b_std, threshold)
    z_strict = find_strict_stable(z_steps, z_std, threshold)

    return {
        "seed": seed,
        "threshold": f"{threshold:.6g}",
        "baseline_first_window": f"{b_first:.0f}" if b_first is not None else "",
        "zero_sum_first_window": f"{z_first:.0f}" if z_first is not None else "",
        "first_window_delta": (
            f"{b_first - z_first:.0f}"
            if b_first is not None and z_first is not None
            else ""
        ),
        "baseline_strict_stable": f"{b_strict:.0f}" if b_strict is not None else "",
        "zero_sum_strict_stable": f"{z_strict:.0f}" if z_strict is not None else "",
        "strict_stable_delta": (
            f"{b_strict - z_strict:.0f}"
            if b_strict is not None and z_strict is not None
            else ""
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "experiments" / "mappo_main3seed_combined"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed, config in sorted(SEED_RUNS.items()):
        print(f"Analyzing seed {seed}...")
        row = analyze_seed(seed, config, window=args.window, patience=args.patience)
        if row:
            rows.append(row)
            print(
                f"  baseline strict_stable={row['baseline_strict_stable']}  "
                f"zero_sum strict_stable={row['zero_sum_strict_stable']}  "
                f"delta={row['strict_stable_delta']}"
            )

    if not rows:
        print("No data found.")
        return

    # Write CSV
    csv_path = out_dir / "role_gap_summary_3seed.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Compute means over seeds
    def mean_col(col):
        vals = []
        for r in rows:
            v = r.get(col, "")
            try:
                vals.append(float(v))
            except (ValueError, TypeError):
                pass
        if not vals:
            return float("nan"), float("nan")
        m = sum(vals) / len(vals)
        std = math.sqrt(sum((v - m) ** 2 for v in vals) / max(len(vals) - 1, 1)) if len(vals) > 1 else 0.0
        return m, std

    fw_delta_m, fw_delta_s = mean_col("first_window_delta")
    strict_delta_m, strict_delta_s = mean_col("strict_stable_delta")

    # Write markdown
    md_path = out_dir / "role_gap_summary_3seed.md"
    cols = fieldnames
    lines = [
        "# Role-gap stabilization: 3-seed summary",
        "",
        f"Window size: {args.window}, Patience: {args.patience}",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r.get(c, "") for c in cols) + " |")
    lines += [
        "",
        "## Cross-seed mean ± std",
        "",
        f"| Metric | Mean | Std |",
        "| --- | --- | --- |",
        f"| First-window delta (baseline − zero-sum) | {fw_delta_m:.1f} | {fw_delta_s:.1f} |",
        f"| Strict-stable delta (baseline − zero-sum) | {strict_delta_m:.1f} | {strict_delta_s:.1f} |",
        "",
        "Positive delta means zero-sum achieves stability **earlier** than baseline.",
    ]
    md_path.write_text("\n".join(lines) + "\n")

    print(f"\nFirst-window delta (baseline - zero-sum): {fw_delta_m:.1f} ± {fw_delta_s:.1f} iterations")
    print(f"Strict-stable delta (baseline - zero-sum): {strict_delta_m:.1f} ± {strict_delta_s:.1f} iterations")
    print(f"Written: {csv_path}")
    print(f"Written: {md_path}")


if __name__ == "__main__":
    main()
