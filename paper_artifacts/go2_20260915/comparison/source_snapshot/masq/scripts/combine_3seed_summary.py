#!/usr/bin/env python3
"""Combine the 3-seed MAPPO vs zero-sum comparison into a single summary.

Seeds 2 and 3 come from experiments/mappo_main3seed_fixed/ (correct distinct seeds).
Seed 1 is taken from experiments/mappo_main3seed/ (the original run, which used seed=1
correctly for s1 even though s2/s3 were duplicates — confirmed via "Setting seed: 1"
in the training log).

If seed 1 has been re-run in mappo_main3seed_fixed/ (via run_seed1.sh), it will be
used in preference to the original.

Outputs:
  experiments/mappo_main3seed_combined/summary_combined.csv
  experiments/mappo_main3seed_combined/summary_combined.md
  experiments/mappo_main3seed_combined/mean_summary.csv
  experiments/mappo_main3seed_combined/mean_summary.md
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORIG_SUMMARY = PROJECT_ROOT / "experiments" / "mappo_main3seed" / "zero_sum_compare" / "summary.csv"
FIXED_SUMMARY = PROJECT_ROOT / "experiments" / "mappo_main3seed_fixed" / "zero_sum_compare" / "summary.csv"
OUT_DIR = PROJECT_ROOT / "experiments" / "mappo_main3seed_combined"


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


def fmt(v) -> str:
    if v is None or v == "":
        return ""
    try:
        fv = float(v)
        return "" if not math.isfinite(fv) else f"{fv:.8g}"
    except (TypeError, ValueError):
        return str(v)


def flt(v, default=float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


DISPLAY_COLS = [
    "seed",
    "method",
    "adv_q_scale",
    "kappa",
    "final_mean_joint_reward",
    "final_done_rate",
    "T90_vs_baseline",
    "final_reward_ratio_vs_baseline",
    "shared_mean",
    "swing_role_mean",
    "stance_role_mean",
    "s_prog_bar_mean",
    "final_tracking_lin_vel",
    "final_swing_clearance",
    "q_abs_mean",
    "q_clip_frac_mean",
    "swing_agent_mean",
    "stance_agent_mean",
    "pitch_mean",
    "orientation_mean",
]


def write_md(path: Path, rows: List[Dict], title: str = "3-seed combined") -> None:
    cols = [c for c in DISPLAY_COLS if any(c in r for r in rows)]
    lines = [f"# {title}", "", "| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def mean_row(rows: List[Dict], method: str, reference_field="final_mean_joint_reward") -> Dict:
    numeric_fields = [k for k in rows[0].keys() if k not in ("run", "log_dir", "seed", "method")]
    out: Dict = {"method": method, "n_seeds": str(len(rows))}
    for field in numeric_fields:
        vals = [flt(r.get(field)) for r in rows]
        vals = [v for v in vals if math.isfinite(v)]
        if vals:
            out[f"{field}_mean"] = f"{sum(vals) / len(vals):.8g}"
            if len(vals) > 1:
                var = sum((v - flt(out[f"{field}_mean"])) ** 2 for v in vals) / (len(vals) - 1)
                out[f"{field}_std"] = f"{math.sqrt(var):.8g}"
    return out


def build_combined(orig_rows: List[Dict], fixed_rows: List[Dict]) -> List[Dict]:
    """Select the canonical rows for each seed from the two sources."""
    combined = []

    # Seed 1: prefer fixed if available, fall back to original
    fixed_s1 = [r for r in fixed_rows if r.get("run", "").endswith("_s1_3000")]
    orig_s1 = [r for r in orig_rows if r.get("run", "").endswith("_s1_3000")]
    seed1_source = fixed_s1 if fixed_s1 else orig_s1
    for r in seed1_source:
        combined.append({**r, "seed": "1", "method": _method(r)})

    # Seeds 2 and 3: always from fixed
    for seed in ("2", "3"):
        suffix = f"_s{seed}_3000"
        for r in fixed_rows:
            if r.get("run", "").endswith(suffix):
                combined.append({**r, "seed": seed, "method": _method(r)})

    return combined


def _method(row: Dict) -> str:
    run = row.get("run", "")
    if "zero_sum" in run:
        return "zero_sum_q0015"
    return "baseline"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orig-summary", default=str(ORIG_SUMMARY))
    parser.add_argument("--fixed-summary", default=str(FIXED_SUMMARY))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    orig_rows = read_csv(Path(args.orig_summary))
    fixed_rows = read_csv(Path(args.fixed_summary))

    if not orig_rows and not fixed_rows:
        print("No summary CSV files found. Run training first.")
        return

    out_dir = Path(args.out_dir)
    combined = build_combined(orig_rows, fixed_rows)

    write_csv(out_dir / "summary_combined.csv", combined)
    write_md(out_dir / "summary_combined.md", combined, "3-seed combined: baseline vs zero-sum q0015")

    # Per-method mean/std
    baseline_rows = [r for r in combined if r["method"] == "baseline"]
    zero_sum_rows = [r for r in combined if r["method"] == "zero_sum_q0015"]

    mean_rows = []
    if baseline_rows:
        mean_rows.append(mean_row(baseline_rows, "baseline"))
    if zero_sum_rows:
        mean_rows.append(mean_row(zero_sum_rows, "zero_sum_q0015"))

    if mean_rows:
        write_csv(out_dir / "mean_summary.csv", mean_rows)

    # Print key metrics to stdout
    print(f"\n{'='*70}")
    print(f"3-seed combined summary  ({len(combined)} rows)")
    print(f"{'='*70}")
    print(f"{'Run':<40} {'joint_rew':>10} {'T90':>6} {'ratio':>6} {'q_abs':>8}")
    print("-" * 70)
    for r in combined:
        run = r.get("run", "")
        jrew = fmt(r.get("final_mean_joint_reward"))
        t90 = fmt(r.get("T90_vs_baseline"))
        ratio = fmt(r.get("final_reward_ratio_vs_baseline"))
        qabs = fmt(r.get("q_abs_mean"))
        print(f"{run:<40} {jrew:>10} {t90:>6} {ratio:>6} {qabs:>8}")

    print(f"\n{'Method':<20} {'joint_rew (mean±std)':>24} {'ratio (mean±std)':>20}")
    print("-" * 70)
    for mr in mean_rows:
        method = mr.get("method", "")
        jrew_m = fmt(mr.get("final_mean_joint_reward_mean"))
        jrew_s = fmt(mr.get("final_mean_joint_reward_std", ""))
        ratio_m = fmt(mr.get("final_reward_ratio_vs_baseline_mean"))
        ratio_s = fmt(mr.get("final_reward_ratio_vs_baseline_std", ""))
        jrew_str = f"{jrew_m} ± {jrew_s}" if jrew_s else jrew_m
        ratio_str = f"{ratio_m} ± {ratio_s}" if ratio_s else ratio_m
        print(f"{method:<20} {jrew_str:>24} {ratio_str:>20}")

    print(f"\nOutput written to: {out_dir}")
    for name in ("summary_combined.csv", "summary_combined.md", "mean_summary.csv"):
        fpath = out_dir / name
        if fpath.exists():
            print(f"  {fpath}")


if __name__ == "__main__":
    main()
