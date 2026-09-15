#!/usr/bin/env python3
"""Combine robustness evaluation data into a proper 3-seed comparison.

Seed 1 data is taken from:
  experiments/mappo_main3seed_robustness/robustness_eval.csv
  (original seed-1 checkpoints; eval row labels: baseline_s1, zero_sum_q0015_s1)

Seeds 2 and 3 data is taken from:
  experiments/mappo_main3seed_fixed/robustness_fixed/robustness_eval_fixed.csv
  (fixed-seed checkpoints; eval row labels: baseline_s2, zero_sum_q0015_s2, etc.)

Outputs:
  experiments/mappo_main3seed_combined/robustness_combined.csv
  experiments/mappo_main3seed_combined/robustness_mean_diffs.csv
  experiments/mappo_main3seed_combined/robustness_paired_diffs.csv  (paired diff per seed)
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORIG_ROB = PROJECT_ROOT / "experiments" / "mappo_main3seed_robustness" / "robustness_eval.csv"
FIXED_ROB = (
    PROJECT_ROOT
    / "experiments"
    / "mappo_main3seed_fixed"
    / "robustness_fixed"
    / "robustness_eval_fixed.csv"
)
OUT_DIR = PROJECT_ROOT / "experiments" / "mappo_main3seed_combined"

NUMERIC_METRICS = [
    "tracking_error",
    "foot_slip",
    "done_rate",
    "fall_rate",
    "pitch_rms",
    "episode_length",
    "role_gap_std",
    "recovery_time",
    "post_switch_tracking_error",
    "post_switch_peak_error",
    "settling_time",
    "yaw_tracking_error",
    "switch_window_foot_slip",
]

METRIC_DIRECTION = {
    "tracking_error": "lower",
    "foot_slip": "lower",
    "done_rate": "lower",
    "fall_rate": "lower",
    "pitch_rms": "lower",
    "episode_length": "higher",
    "role_gap_std": "lower",
    "recovery_time": "lower",
    "post_switch_tracking_error": "lower",
    "post_switch_peak_error": "lower",
    "settling_time": "lower",
    "yaw_tracking_error": "lower",
    "switch_window_foot_slip": "lower",
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict], fieldnames: Optional[List[str]] = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def flt(v, default=float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def fmt(v) -> str:
    if v is None or v == "":
        return ""
    try:
        fv = float(v)
        return "" if not math.isfinite(fv) else f"{fv:.6g}"
    except (TypeError, ValueError):
        return str(v)


def build_combined(
    orig_rows: List[Dict], fixed_rows: List[Dict]
) -> List[Dict]:
    """Merge s1 from orig, s2/s3 from fixed, tagging each row with seed."""
    combined = []
    # seed 1 from orig
    for r in orig_rows:
        run = r.get("run", "")
        if run.endswith("_s1"):
            combined.append({**r, "seed": "1"})
    # seeds 2 and 3 from fixed
    for r in fixed_rows:
        run = r.get("run", "")
        if run.endswith("_s2") or run.endswith("_s3"):
            seed = run[-1]
            combined.append({**r, "seed": seed})
    return combined


def compute_paired_diffs(combined: List[Dict]) -> List[Dict]:
    """For each (scenario, seed), compute zero_sum - baseline for each metric."""
    rows = []
    scenarios = sorted({r["scenario"] for r in combined})
    seeds = sorted({r["seed"] for r in combined})
    for scenario in scenarios:
        for seed in seeds:
            b_rows = [
                r
                for r in combined
                if r["scenario"] == scenario
                and r["seed"] == seed
                and "baseline" in r.get("run", "")
                and "zero_sum" not in r.get("run", "")
            ]
            z_rows = [
                r
                for r in combined
                if r["scenario"] == scenario
                and r["seed"] == seed
                and "zero_sum" in r.get("run", "")
            ]
            if not b_rows or not z_rows:
                continue
            b = b_rows[0]
            z = z_rows[0]
            row: Dict = {"scenario": scenario, "seed": seed}
            for m in NUMERIC_METRICS:
                bv = flt(b.get(m))
                zv = flt(z.get(m))
                diff = zv - bv if math.isfinite(bv) and math.isfinite(zv) else float("nan")
                rel = (diff / abs(bv) * 100.0) if math.isfinite(diff) and abs(bv) > 1e-10 else float("nan")
                row[f"{m}_baseline"] = fmt(bv)
                row[f"{m}_zero_sum"] = fmt(zv)
                row[f"{m}_diff"] = fmt(diff)
                row[f"{m}_rel_pct"] = fmt(rel)
            rows.append(row)
    return rows


def compute_mean_diffs(paired: List[Dict]) -> List[Dict]:
    """Average paired diffs over seeds to get per-(scenario, metric) mean."""
    scenarios = sorted({r["scenario"] for r in paired})
    rows = []
    for scenario in scenarios:
        s_rows = [r for r in paired if r["scenario"] == scenario]
        for m in NUMERIC_METRICS:
            diffs = [flt(r.get(f"{m}_diff")) for r in s_rows]
            rels = [flt(r.get(f"{m}_rel_pct")) for r in s_rows]
            diffs = [v for v in diffs if math.isfinite(v)]
            rels = [v for v in rels if math.isfinite(v)]
            if not diffs:
                continue
            mean_diff = sum(diffs) / len(diffs)
            mean_rel = sum(rels) / len(rels) if rels else float("nan")
            std_rel = (
                math.sqrt(sum((v - mean_rel) ** 2 for v in rels) / max(len(rels) - 1, 1))
                if len(rels) > 1
                else 0.0
            )
            direction = METRIC_DIRECTION.get(m, "lower")
            improvement = (
                -mean_rel if direction == "lower" else mean_rel
            )
            rows.append(
                {
                    "scenario": scenario,
                    "metric": m,
                    "direction": direction,
                    "n_seeds": len(diffs),
                    "diff_mean": fmt(mean_diff),
                    "rel_pct_mean": fmt(mean_rel),
                    "rel_pct_std": fmt(std_rel),
                    "improvement_pct": fmt(improvement),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orig-robustness", default=str(ORIG_ROB))
    parser.add_argument("--fixed-robustness", default=str(FIXED_ROB))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    orig_rows = read_csv(Path(args.orig_robustness))
    fixed_rows = read_csv(Path(args.fixed_robustness))
    out_dir = Path(args.out_dir)

    if not orig_rows and not fixed_rows:
        print("No robustness CSV files found.")
        return

    combined = build_combined(orig_rows, fixed_rows)
    write_csv(out_dir / "robustness_combined.csv", combined)

    if not combined:
        print("No matching rows found after filtering.")
        return

    paired = compute_paired_diffs(combined)
    if paired:
        write_csv(out_dir / "robustness_paired_diffs.csv", paired)

    mean_diffs = compute_mean_diffs(paired)
    if mean_diffs:
        write_csv(out_dir / "robustness_mean_diffs.csv", mean_diffs)

    # Print summary table
    print(f"\n{'='*72}")
    print(f"Robustness mean improvement: zero-sum q0015 vs baseline  ({len(combined)} rows)")
    print(f"{'='*72}")
    print(f"{'Scenario':<16} {'Metric':<30} {'Improve%':>10} {'±std':>8} {'n':>3}")
    print("-" * 72)
    for r in mean_diffs:
        scenario = r["scenario"]
        metric = r["metric"]
        imp = fmt(r["improvement_pct"])
        std = fmt(r["rel_pct_std"])
        n = r.get("n_seeds", "?")
        print(f"{scenario:<16} {metric:<30} {imp:>10} {std:>8} {n:>3}")

    print(f"\nOutput written to: {out_dir}")
    for name in ("robustness_combined.csv", "robustness_paired_diffs.csv", "robustness_mean_diffs.csv"):
        fpath = out_dir / name
        if fpath.exists():
            print(f"  {fpath}")


if __name__ == "__main__":
    main()
