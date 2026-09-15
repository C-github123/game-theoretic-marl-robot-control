#!/usr/bin/env python3
"""Plot role-gap level and rolling stability from a roleproof curves CSV."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

try:
    import numpy.typing as npt

    if not hasattr(npt, "NDArray"):
        class _NDArrayCompat:
            def __class_getitem__(cls, item):
                return object

        npt.NDArray = _NDArrayCompat
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "baseline": "#4C78A8",
    "zero_sum": "#F58518",
}


def fnum(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def label_for_run(run):
    low = run.lower()
    if "baseline" in low:
        return "MAPPO baseline"
    if "zero_sum" in low or "q0015" in low or "q002" in low:
        return "zero-sum"
    return run


def color_for_run(run):
    low = run.lower()
    if "baseline" in low:
        return COLORS["baseline"]
    if "zero_sum" in low or "q0015" in low or "q002" in low:
        return COLORS["zero_sum"]
    return "#777777"


def load_role_gap(path: Path):
    grouped = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            iteration = fnum(row.get("iteration"))
            role_gap = fnum(row.get("role_gap"))
            if not math.isfinite(iteration) or not math.isfinite(role_gap):
                continue
            grouped.setdefault(row.get("run", "run"), []).append((int(iteration), role_gap))
    for rows in grouped.values():
        rows.sort(key=lambda item: item[0])
    return grouped


def rolling_std(rows, window):
    out = []
    values = []
    total = 0.0
    total_sq = 0.0
    for iteration, value in rows:
        values.append(value)
        total += value
        total_sq += value * value
        if len(values) > window:
            old = values.pop(0)
            total -= old
            total_sq -= old * old
        if len(values) < 2:
            continue
        mean = total / len(values)
        variance = max(total_sq / len(values) - mean * mean, 0.0)
        out.append((iteration, math.sqrt(variance)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("curves_csv", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--window", type=int, default=100)
    args = parser.parse_args()

    grouped = load_role_gap(args.curves_csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    for run, rows in grouped.items():
        iterations = [item[0] for item in rows]
        values = [item[1] for item in rows]
        label = label_for_run(run)
        color = color_for_run(run)
        axes[0].plot(iterations, values, label=label, color=color, linewidth=1.4)

        std_rows = rolling_std(rows, args.window)
        axes[1].plot(
            [item[0] for item in std_rows],
            [item[1] for item in std_rows],
            label=label,
            color=color,
            linewidth=1.4,
        )

    axes[0].set_ylabel("role gap")
    axes[0].set_title("Role gap level")
    axes[0].grid(True, alpha=0.22)
    axes[0].legend(frameon=False)

    axes[1].set_ylabel(f"rolling std ({args.window} iters)")
    axes[1].set_xlabel("iteration")
    axes[1].set_title("Role gap stability")
    axes[1].grid(True, alpha=0.22)

    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
