#!/usr/bin/env python3
"""Plot stitched role-proof figures from training curves and robustness evals."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import numpy.typing as npt

    if not hasattr(npt, "NDArray"):
        class _NDArrayCompat:
            def __class_getitem__(cls, item):
                return Any

        npt.NDArray = _NDArrayCompat
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt


RUN_MAP = {
    "baseline_pitch2_h032_1000": "MAPPO baseline",
    "baseline_pitch2_h032_3000_resume1000": "MAPPO baseline",
    "zero_sum_delay_q0015_pitch2_h032_1000_scaled": "zero-sum q0015",
    "zero_sum_delay_q0015_pitch2_h032_3000_resume1000": "zero-sum q0015",
}

COLORS = {
    "MAPPO baseline": "#4C78A8",
    "zero-sum q0015": "#F58518",
}

GOOD = "#2F9E44"
BAD = "#C44E52"
NEUTRAL = "#777777"

METRIC_LABELS = {
    "tracking_error": "tracking error",
    "post_switch_tracking_error": "post-switch tracking error",
    "post_switch_peak_error": "post-switch peak error",
    "settling_time": "settling time",
    "yaw_tracking_error": "yaw tracking error",
    "switch_window_foot_slip": "switch-window foot slip",
    "foot_slip": "foot slip",
    "done_rate": "done rate",
    "fall_rate": "fall rate",
    "pitch_rms": "pitch RMS",
    "episode_length": "episode length",
    "role_gap_std": "role gap std",
    "recovery_time": "recovery time",
}

SCENARIOS = ["low_friction", "push", "command_change"]
METRIC_SPECS = {
    "tracking_error": False,
    "post_switch_tracking_error": False,
    "settling_time": False,
    "pitch_rms": False,
    "foot_slip": False,
    "role_gap_std": False,
    "episode_length": True,
    "recovery_time": False,
    "fall_rate": False,
    "done_rate": False,
}
METRIC_ORDER = list(METRIC_SPECS)
SCENARIO_METRICS = {
    "low_friction": {"tracking_error", "pitch_rms", "foot_slip", "done_rate"},
    "push": {"tracking_error", "foot_slip", "role_gap_std", "episode_length", "recovery_time", "fall_rate"},
    "command_change": {
        "tracking_error",
        "post_switch_tracking_error",
        "settling_time",
        "pitch_rms",
        "role_gap_std",
        "episode_length",
    },
}


def set_paper_style():
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def fnum(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load_stitched_curves(paths: list[Path]) -> dict[str, list[dict[str, float]]]:
    by_run_iter: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for path in paths:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                label = RUN_MAP.get(row.get("run", ""), row.get("run", "unknown"))
                iteration = int(fnum(row["iteration"]))
                item = {key: fnum(value) for key, value in row.items() if key not in {"run"}}
                item["iteration"] = iteration
                by_run_iter[label][iteration] = item

    stitched = {}
    for label, items in by_run_iter.items():
        stitched[label] = [items[i] for i in sorted(items)]
    return stitched


def rolling_mean(values: list[float], window: int) -> list[float]:
    out = []
    total = 0.0
    buf = []
    for value in values:
        buf.append(value)
        total += value
        if len(buf) > window:
            total -= buf.pop(0)
        out.append(total / len(buf))
    return out


def split_on_log_reset(rows: list[dict[str, float]], comparable_only: bool = False) -> list[list[dict[str, float]]]:
    segments = []
    current = []
    prev = None
    after_reset = False
    reset_iteration = None
    for row in rows:
        if prev is not None and prev.get("episode_length", 0.0) > 800.0 and row.get("episode_length", 0.0) < 80.0:
            if current:
                segments.append(current)
            current = []
            after_reset = True
            reset_iteration = row.get("iteration", 0.0)
        if comparable_only and after_reset and (
            row.get("episode_length", 0.0) < 980.0
            or (reset_iteration is not None and row.get("iteration", 0.0) < reset_iteration + 60.0)
        ):
            prev = row
            continue
        current.append(row)
        prev = row
    if current:
        segments.append(current)
    return segments


def plot_metric(curves, metric: str, out_path: Path, title: str, ylabel: str, window: int = 50):
    set_paper_style()
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for label in ["MAPPO baseline", "zero-sum q0015"]:
        rows = curves.get(label, [])
        color = COLORS[label]
        first = True
        for segment in split_on_log_reset(rows):
            xs = [r["iteration"] for r in segment]
            ys = [r[metric] for r in segment]
            ax.plot(xs, ys, color=color, alpha=0.22, linewidth=0.8)
            ax.plot(xs, rolling_mean(ys, window), color=color, linewidth=2.2, label=label if first else None)
            first = False
    ax.axvline(1000, color="#777777", linewidth=1.0, linestyle="--", alpha=0.65)
    ax.text(1012, ax.get_ylim()[1], "resume log reset", va="top", ha="left", fontsize=8, color="#555555")
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_role_rewards(curves, out_path: Path, window: int = 50):
    set_paper_style()
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    specs = [("swing_agent", "Swing agent reward"), ("stance_agent", "Stance agent reward")]
    for ax, (metric, title) in zip(axes, specs):
        for label in ["MAPPO baseline", "zero-sum q0015"]:
            rows = curves.get(label, [])
            color = COLORS[label]
            first = True
            for segment in split_on_log_reset(rows, comparable_only=True):
                xs = [r["iteration"] for r in segment]
                ys = [r[metric] for r in segment]
                ax.plot(xs, ys, color=color, alpha=0.22, linewidth=0.8)
                ax.plot(xs, rolling_mean(ys, window), color=color, linewidth=2.2, label=label if first else None)
                first = False
        ax.axvline(1000, color="#777777", linewidth=1.0, linestyle="--", alpha=0.65)
        ax.set_title(title)
        ax.set_ylabel("Reward")
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Iteration")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def load_eval(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def merge_eval_rows(rows: list[dict[str, str]], extra_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    merged = {(row["scenario"], row["run"]): dict(row) for row in rows}
    for row in extra_rows:
        key = (row["scenario"], row["run"])
        if key in merged:
            merged[key].update(row)
        else:
            merged[key] = dict(row)
    return list(merged.values())


def percent_change(base: float, zero: float, higher_is_better: bool) -> float:
    if base == 0:
        return 0.0
    raw = (zero - base) / abs(base) * 100.0
    return raw if higher_is_better else -raw


def format_percent(change: float) -> str:
    if abs(change) < 0.05:
        return ""
    return f"{change:+.1f}%"


def eval_changes_by_scenario(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    by_scenario = defaultdict(dict)
    for row in rows:
        by_scenario[row["scenario"]][row["run"]] = row

    changes = {}
    for scenario in SCENARIOS:
        baseline = by_scenario[scenario]["baseline"]
        zero_sum = by_scenario[scenario]["zero_sum_q0015"]
        scenario_changes = {}
        for metric, higher_is_better in METRIC_SPECS.items():
            if metric not in SCENARIO_METRICS[scenario]:
                scenario_changes[metric] = None
                continue
            scenario_changes[metric] = percent_change(
                fnum(baseline[metric]),
                fnum(zero_sum[metric]),
                higher_is_better,
            )
        changes[scenario] = scenario_changes
    return changes


def metric_label(metric: str) -> str:
    direction = "↑" if METRIC_SPECS[metric] else "↓"
    return f"{METRIC_LABELS.get(metric, metric)} {direction}"


def plot_eval_improvement(rows: list[dict[str, str]], out_path: Path):
    """Plot robustness improvement as three independent horizontal bar charts.

    This version is formatted for the paper-style summary figure:
    - each scenario only shows its included metrics;
    - each panel uses its own x-axis range;
    - metric names include the natural direction arrow;
    - positive values always mean zero-sum is better than the MAPPO baseline.
    """
    set_paper_style()
    changes_by_scenario = eval_changes_by_scenario(rows)

    scenario_metric_order = {
        # Omit the two exactly-tied metrics from the paper figure:
        # low_friction/done_rate and command_change/episode_length.
        "low_friction": ["tracking_error", "pitch_rms", "foot_slip"],
        "push": ["tracking_error", "foot_slip", "fall_rate", "episode_length", "role_gap_std", "recovery_time"],
        "command_change": ["tracking_error", "post_switch_tracking_error", "settling_time"],
    }
    scenario_titles = {
        "low_friction": "low friction",
        "push": "push",
        "command_change": "command change",
    }
    x_limits = {
        "low_friction": (-14.5, 19.0),
        "push": (-6.0, 64.0),
        "command_change": (-1.5, 29.0),
    }
    x_ticks = {
        "low_friction": [-10, -5, 0, 5, 10, 15],
        "push": [0, 10, 20, 30, 40, 50, 60],
        "command_change": [0, 5, 10, 15, 20, 25],
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4), sharey=False)
    fig.patch.set_facecolor("#FAFAFA")

    for ax, scenario in zip(axes, SCENARIOS):
        metrics = scenario_metric_order[scenario]
        changes = [0.0 if changes_by_scenario[scenario][metric] is None else changes_by_scenario[scenario][metric] for metric in metrics]
        labels = [metric_label(metric) for metric in metrics]
        y = list(range(len(metrics)))

        ax.set_facecolor("#FAFAFA")
        ax.axvline(0, color="#222222", linewidth=1.05, zorder=3)
        ax.set_title(scenario_titles[scenario], pad=8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(*x_limits[scenario])
        ax.set_xticks(x_ticks[scenario])
        ax.grid(True, axis="x", color="#B8B8B8", alpha=0.55, linestyle="--", linewidth=0.6)
        ax.grid(False, axis="y")
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)

        for yi, change in zip(y, changes):
            color = GOOD if change > 0.25 else BAD if change < -0.25 else NEUTRAL
            label = format_percent(change)

            ax.barh(yi, change, height=0.68, color=color, alpha=0.94, edgecolor="none", zorder=2)
            if change > 0:
                ax.text(change + 0.7, yi, label, va="center", ha="left", fontsize=8, color="#111111")
            else:
                if abs(change) >= 4.0:
                    ax.text(change + 0.7, yi, label, va="center", ha="left", fontsize=8, color="white")
                else:
                    ax.text(change - 0.7, yi, label, va="center", ha="right", fontsize=8, color="#111111")

        ax.set_xlabel("Improvement of zero-sum over MAPPO (%)\nhigher is better")


    axes[0].set_ylabel("Metric (natural direction)")
    fig.suptitle("Robustness eval: zero-sum q0015 vs MAPPO baseline", y=0.98, fontsize=12)
    fig.text(
        0.5,
        0.025,
        "Green = zero-sum better; red = zero-sum worse; gray = near tie. Axes are scaled independently by scenario.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94], w_pad=3.1)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def plot_eval_heatmap(rows: list[dict[str, str]], out_path: Path):
    set_paper_style()
    changes_by_scenario = eval_changes_by_scenario(rows)
    heatmap_metrics = [
        "tracking_error",
        "post_switch_tracking_error",
        "settling_time",
        "pitch_rms",
        "foot_slip",
        "role_gap_std",
        "episode_length",
        "recovery_time",
        "fall_rate",
        "done_rate",
    ]
    data = []
    for metric in heatmap_metrics:
        row = []
        for scenario in SCENARIOS:
            value = changes_by_scenario[scenario][metric]
            row.append(0.0 if value is None else value)
        data.append(row)

    cmap = LinearSegmentedColormap.from_list("improvement", [BAD, "#FFFFFF", GOOD])
    norm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=50)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels([scenario.replace("_", " ") for scenario in SCENARIOS])
    ax.set_yticks(range(len(heatmap_metrics)))
    ax.set_yticklabels([metric_label(metric) for metric in heatmap_metrics])
    ax.set_title("Robustness improvement: zero-sum q0015 over MAPPO")

    ax.set_xticks([i - 0.5 for i in range(1, len(SCENARIOS))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(heatmap_metrics))], minor=True)
    ax.grid(which="minor", color="#DDDDDD", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row_idx, metric in enumerate(heatmap_metrics):
        for col_idx, scenario in enumerate(SCENARIOS):
            value = changes_by_scenario[scenario][metric]
            if value is None:
                rect = Rectangle(
                    (col_idx - 0.5, row_idx - 0.5),
                    1.0,
                    1.0,
                    facecolor="#F3F3F3",
                    edgecolor="#BBBBBB",
                    hatch="///",
                    linewidth=0.0,
                    zorder=3,
                )
                ax.add_patch(rect)
                ax.text(col_idx, row_idx, "n/a", ha="center", va="center", fontsize=8, color="#666666", zorder=4)
                continue

            if abs(value) < 0.05:
                label = ""
            else:
                label = f"{value:+.1f}"
            text_color = "white" if abs(value) >= 20 else "#222222"
            ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=8, color=text_color)

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.08, pad=0.16)
    cbar.set_label("Improvement (%) — higher is better")
    cbar.set_ticks([-15, 0, 15, 30, 50])
    fig.text(
        0.5,
        0.02,
        "Cell color encodes improvement direction and magnitude. Hatched cells are not included for that scenario.",
        ha="center",
        va="bottom",
        fontsize=7,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_eval_absolute(rows: list[dict[str, str]], out_path: Path):
    set_paper_style()
    higher_is_better = {
        "episode_length": True,
    }
    specs = [
        ("low_friction", ["tracking_error", "foot_slip", "pitch_rms", "done_rate"]),
        ("push", ["tracking_error", "foot_slip", "fall_rate", "recovery_time"]),
        ("command_change", ["tracking_error", "role_gap_std", "pitch_rms", "episode_length"]),
    ]
    by_scenario = defaultdict(dict)
    for row in rows:
        by_scenario[row["scenario"]][row["run"]] = row

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for row_idx, (scenario, metrics) in enumerate(specs):
        baseline = by_scenario[scenario]["baseline"]
        zero_sum = by_scenario[scenario]["zero_sum_q0015"]
        for col_idx, metric in enumerate(metrics):
            ax = axes[row_idx][col_idx]
            values = [fnum(baseline[metric]), fnum(zero_sum[metric])]
            direction_high = higher_is_better.get(metric, False)
            ax.bar(
                ["MAPPO", "zero-sum"],
                values,
                color=[COLORS["MAPPO baseline"], COLORS["zero-sum q0015"]],
                edgecolor="#222222",
                linewidth=0.35,
            )
            direction = "higher better" if direction_high else "lower better"
            ax.set_title(f"{scenario.replace('_', ' ')}\n{metric}\n{direction}", fontsize=9)
            ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def load_roleproof(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {row["run"]: row for row in csv.DictReader(f)}


def plot_key_evidence(roleproof: dict[str, dict[str, str]], eval_rows: list[dict[str, str]], out_path: Path):
    set_paper_style()
    baseline_key = "baseline_pitch2_h032_3000_resume1000"
    zero_key = "zero_sum_delay_q0015_pitch2_h032_3000_resume1000"
    base_train = roleproof[baseline_key]
    zero_train = roleproof[zero_key]

    by_scenario = defaultdict(dict)
    for row in eval_rows:
        by_scenario[row["scenario"]][row["run"]] = row

    evidence = [
        ("joint T90", fnum(base_train["joint_T90"]), fnum(zero_train["joint_T90"]), False),
        ("role_gap std", fnum(base_train["role_gap_std"]), fnum(zero_train["role_gap_std"]), False),
        ("push tracking", fnum(by_scenario["push"]["baseline"]["tracking_error"]), fnum(by_scenario["push"]["zero_sum_q0015"]["tracking_error"]), False),
        ("push slip", fnum(by_scenario["push"]["baseline"]["foot_slip"]), fnum(by_scenario["push"]["zero_sum_q0015"]["foot_slip"]), False),
        ("push fall rate", fnum(by_scenario["push"]["baseline"]["fall_rate"]), fnum(by_scenario["push"]["zero_sum_q0015"]["fall_rate"]), False),
        ("push recovery", fnum(by_scenario["push"]["baseline"]["recovery_time"]), fnum(by_scenario["push"]["zero_sum_q0015"]["recovery_time"]), False),
        ("push ep length", fnum(by_scenario["push"]["baseline"]["episode_length"]), fnum(by_scenario["push"]["zero_sum_q0015"]["episode_length"]), True),
        ("cmd tracking", fnum(by_scenario["command_change"]["baseline"]["tracking_error"]), fnum(by_scenario["command_change"]["zero_sum_q0015"]["tracking_error"]), False),
        ("low-fric tracking", fnum(by_scenario["low_friction"]["baseline"]["tracking_error"]), fnum(by_scenario["low_friction"]["zero_sum_q0015"]["tracking_error"]), False),
    ]

    labels = [item[0] for item in evidence]
    changes = [percent_change(base, zero, higher) for _, base, zero, higher in evidence]
    colors = [GOOD if change > 0.25 else BAD if change < -0.25 else NEUTRAL for change in changes]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.barh(labels, changes, color=colors, alpha=0.92)
    ax.axvline(0, color="#333333", linewidth=1.0)
    ax.set_title("Key evidence: zero-sum q0015 vs MAPPO baseline")
    ax.set_xlabel("zero-sum improvement (%)")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def save_png_pdf(fig, path: Path):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def plot_paper_training(curves, out_path: Path, window: int = 80):
    set_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    specs = [
        ("mean_joint_reward", "Joint reward", "Mean joint reward"),
        ("role_gap", "Role gap", "r_stance - r_swing"),
    ]
    for ax, (metric, title, ylabel) in zip(axes, specs):
        for label in ["MAPPO baseline", "zero-sum q0015"]:
            rows = curves.get(label, [])
            color = COLORS[label]
            first = True
            for segment in split_on_log_reset(rows, comparable_only=True):
                xs = [r["iteration"] for r in segment]
                ys = [r[metric] for r in segment]
                ax.plot(xs, ys, color=color, alpha=0.18, linewidth=0.45)
                ax.plot(xs, rolling_mean(ys, window), color=color, linewidth=1.6, label=label if first else None)
                first = False
        ax.axvline(1000, color="#666666", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.18, linewidth=0.6)
    axes[0].legend(frameon=False, loc="lower right")
    axes[1].text(1015, axes[1].get_ylim()[1], "resume", va="top", ha="left", fontsize=7, color="#555555")
    fig.tight_layout(w_pad=2.0)
    save_png_pdf(fig, out_path)
    plt.close(fig)


def plot_paper_robustness(rows: list[dict[str, str]], out_path: Path):
    set_paper_style()
    metrics = {
        "low_friction": [
            ("tracking_error", False),
            ("foot_slip", False),
            ("pitch_rms", False),
            ("done_rate", False),
        ],
        "push": [
            ("tracking_error", False),
            ("foot_slip", False),
            ("fall_rate", False),
            ("episode_length", True),
            ("role_gap_std", False),
            ("recovery_time", False),
        ],
        "command_change": [
            ("tracking_error", False),
            ("role_gap_std", False),
            ("pitch_rms", False),
            ("episode_length", True),
        ],
    }
    by_scenario = defaultdict(dict)
    for row in rows:
        by_scenario[row["scenario"]][row["run"]] = row

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), sharex=False)
    for ax, scenario in zip(axes, ["low_friction", "push", "command_change"]):
        baseline = by_scenario[scenario]["baseline"]
        zero_sum = by_scenario[scenario]["zero_sum_q0015"]
        labels = []
        changes = []
        colors = []
        for metric, higher_is_better in metrics[scenario]:
            change = percent_change(fnum(baseline[metric]), fnum(zero_sum[metric]), higher_is_better)
            labels.append(metric)
            changes.append(change)
            colors.append(GOOD if change > 0.25 else BAD if change < -0.25 else NEUTRAL)
        y = list(range(len(labels)))
        ax.barh(y, changes, color=colors, edgecolor="#222222", linewidth=0.25)
        ax.axvline(0, color="#222222", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_title(scenario.replace("_", " "))
        ax.grid(True, axis="x", alpha=0.18, linewidth=0.6)
        ax.invert_yaxis()
    axes[1].set_xlabel("Zero-sum improvement over MAPPO (%)")
    fig.text(
        0.01,
        0.01,
        "Positive values favor zero-sum. Metrics use their natural direction: errors/rates/RMS/std/time lower is better; episode length higher is better.",
        fontsize=7,
        color="#444444",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=1.1)
    save_png_pdf(fig, out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pre-curves", required=True, type=Path)
    parser.add_argument("--resume-curves", required=True, type=Path)
    parser.add_argument("--eval-csv", required=True, type=Path)
    parser.add_argument("--command-change-csv", type=Path)
    parser.add_argument("--roleproof-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves = load_stitched_curves([args.pre_curves, args.resume_curves])
    eval_rows = load_eval(args.eval_csv)
    if args.command_change_csv is not None:
        eval_rows = merge_eval_rows(eval_rows, load_eval(args.command_change_csv))
    roleproof = load_roleproof(args.roleproof_csv)

    plot_metric(curves, "mean_joint_reward", args.out_dir / "fig1_joint_reward_0_3000.png", "Joint reward convergence", "Mean joint reward")
    plot_role_rewards(curves, args.out_dir / "fig2_swing_stance_rewards_0_3000.png")
    plot_metric(curves, "role_gap", args.out_dir / "fig3_role_gap_0_3000.png", "Role gap convergence", "r_stance - r_swing")
    plot_eval_improvement(eval_rows, args.out_dir / "fig4_robustness_improvement.png")
    plot_eval_heatmap(eval_rows, args.out_dir / "fig4_robustness_heatmap.png")
    plot_eval_absolute(eval_rows, args.out_dir / "fig5_robustness_absolute_metrics.png")
    plot_key_evidence(roleproof, eval_rows, args.out_dir / "fig6_key_evidence_summary.png")

    paper_dir = args.out_dir / "paper_figures"
    paper_dir.mkdir(parents=True, exist_ok=True)
    plot_paper_training(curves, paper_dir / "paper_fig1_training_curves.png")
    plot_paper_robustness(eval_rows, paper_dir / "paper_fig2_robustness_summary.png")

    print(f"wrote figures to {args.out_dir}")


if __name__ == "__main__":
    main()
