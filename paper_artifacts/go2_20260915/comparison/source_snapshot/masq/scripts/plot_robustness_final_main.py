#!/usr/bin/env python3
"""Plot the final three-seed robustness figure used in the paper draft."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

CACHE_ROOT = Path(tempfile.gettempdir()) / "plot_robustness_final_main_cache"
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT / "xdg"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXP_DIR = PROJECT_ROOT / "experiments" / "mappo_main3seed_robustness"
DEFAULT_SUMMARY_CSV = DEFAULT_EXP_DIR / "robustness_final_main_summary.csv"
DEFAULT_ABSOLUTE_SUMMARY_CSV = DEFAULT_EXP_DIR / "robustness_per_metric_panel_summary.csv"
DEFAULT_RAW_CSV = DEFAULT_EXP_DIR / "robustness_raw_18rows_compact.csv"
DEFAULT_OUT_DIR = DEFAULT_EXP_DIR / "figures" / "final_main"

SCENARIOS = ["low_friction", "push", "command_change"]
SCENARIO_TITLES = {
    "low_friction": "Low friction",
    "push": "Push disturbance",
    "command_change": "Command change",
}
X_LIMITS = {
    "low_friction": (-100.0, 130.0),
    "push": (-30.0, 70.0),
    "command_change": (-10.0, 45.0),
}
X_TICKS = {
    "low_friction": [-50, 0, 50, 100],
    "push": [-20, 0, 20, 40, 60],
    "command_change": [-10, 0, 10, 20, 30, 40],
}
METRIC_LABELS = {
    "tracking_error": "Tracking error",
    "post_switch_tracking_error": "Post-switch tracking",
    "settling_time": "Settling time",
    "pitch_rms": "Pitch RMS",
    "episode_length": "Episode length",
    "recovery_time": "Recovery time",
    "fall_rate": "Fall rate",
}
METRIC_DIRECTIONS = {
    "tracking_error": "lower",
    "post_switch_tracking_error": "lower",
    "settling_time": "lower",
    "pitch_rms": "lower",
    "episode_length": "higher",
    "recovery_time": "lower",
    "fall_rate": "lower",
}
ABSOLUTE_PANEL_SPECS = [
    ("low_friction", "tracking_error"),
    ("low_friction", "episode_length"),
    ("low_friction", "pitch_rms"),
    ("push", "tracking_error"),
    ("push", "recovery_time"),
    ("push", "fall_rate"),
    ("push", "episode_length"),
    ("command_change", "post_switch_tracking_error"),
    ("command_change", "settling_time"),
    ("command_change", "tracking_error"),
    ("command_change", "pitch_rms"),
]

GOOD = "#3F9B54"
BAD = "#D04343"
NEUTRAL = "#777777"
BASELINE_COLOR = "#627BEE"
ZERO_SUM_COLOR = "#F6A01A"
TEXT_BBOX = {
    "facecolor": "white",
    "edgecolor": "none",
    "pad": 0.8,
    "alpha": 0.9,
}
RELATIVE_LABEL_PAD = 2.0


def set_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "TeX Gyre Termes",
                "Nimbus Roman",
                "Times",
            ],
            "mathtext.fontset": "stix",
            "font.size": 8.3,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fnum(value: str) -> float:
    return float(value)


def format_absolute_value(metric: str, value: float) -> str:
    if metric == "episode_length":
        return f"{value:.1f}" if abs(value - round(value)) >= 0.05 else f"{value:.0f}"
    if metric == "fall_rate":
        return f"{value:.4f}"
    if abs(value) >= 1.0:
        return f"{value:.2f}"
    if abs(value) >= 0.1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def label_for(row: dict[str, str]) -> str:
    label = f"{fnum(row['improvement_mean']):+.1f}%"
    if row.get("note") == "ceiling-limited":
        label += " (ceiling)"
    return label


def color_for(change: float) -> str:
    if change > 0.25:
        return GOOD
    if change < -0.25:
        return BAD
    return NEUTRAL


def label_position(change: float, err: float, xlim: tuple[float, float]) -> tuple[float, str]:
    span = xlim[1] - xlim[0]
    right_margin = span * 0.055

    if change >= 0:
        x = min(change + err + RELATIVE_LABEL_PAD, xlim[1] - right_margin)
        return x, "left"

    # On compact paper figures, putting negative labels to the far left can
    # collide with the metric names. Place them toward zero instead.
    x = min(change + err + RELATIVE_LABEL_PAD, -RELATIVE_LABEL_PAD)
    return x, "left"


def plot_selected_metrics(rows: list[dict[str, str]], out_path: Path) -> None:
    set_paper_style()
    by_scenario = {scenario: [] for scenario in SCENARIOS}
    for row in rows:
        by_scenario[row["scenario"]].append(row)

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.5), sharey=False)

    for ax, scenario in zip(axes, SCENARIOS):
        scenario_rows = by_scenario[scenario]
        y = list(range(len(scenario_rows)))
        changes = [fnum(row["improvement_mean"]) for row in scenario_rows]
        stds = [fnum(row["improvement_std"]) for row in scenario_rows]
        labels = [row["label"] for row in scenario_rows]
        xlim = X_LIMITS[scenario]

        ax.axvline(0, color="#222222", linewidth=1.0, zorder=3)
        ax.barh(
            y,
            changes,
            height=0.55,
            color=[color_for(change) for change in changes],
            edgecolor="none",
            alpha=0.97,
            zorder=2,
        )
        ax.errorbar(
            changes,
            y,
            xerr=stds,
            fmt="none",
            ecolor="black",
            elinewidth=1.25,
            capsize=3.0,
            capthick=1.25,
            zorder=4,
        )

        for yi, row, change, err in zip(y, scenario_rows, changes, stds):
            x, ha = label_position(change, err, xlim)
            ax.text(
                x,
                yi,
                label_for(row),
                va="center",
                ha=ha,
                fontsize=7.6,
                fontweight="bold",
                color="#111111",
                bbox=TEXT_BBOX,
                zorder=5,
            )

        ax.set_title(SCENARIO_TITLES[scenario], pad=5)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_xticks(X_TICKS[scenario])
        ax.grid(True, axis="x", color="#D5D5D5", alpha=0.6, linewidth=0.55)
        ax.grid(False, axis="y")
        ax.set_xlabel("Improvement over MAPPO (%)")
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)

    fig.tight_layout(w_pad=1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def method_summary_by_key(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    out = {}
    for row in rows:
        out[(row["scenario"], row["metric"], row["method"])] = row
    return out


def raw_values_by_key(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    out = {}
    for row in rows:
        out[(row["scenario"], row["seed"], row["method"])] = row
    return out


def absolute_title(scenario: str, metric: str) -> str:
    direction = METRIC_DIRECTIONS[metric]
    arrow = "\u2191" if direction == "higher" else "\u2193"
    return f"{SCENARIO_TITLES[scenario]}\n{METRIC_LABELS[metric]} {arrow} ({arrow} better)"


def panel_xlim(means: list[float], stds: list[float], seed_values: list[float]) -> tuple[float, float]:
    max_value = max([0.0] + means + [mean + std for mean, std in zip(means, stds)] + seed_values)
    return 0.0, max_value * 1.42 if max_value > 0 else 1.0


def add_absolute_label(ax, metric: str, value: float, err: float, y: float, xlim: tuple[float, float]) -> None:
    span = xlim[1] - xlim[0]
    x = value + err + span * 0.018
    ha = "left"
    if x > xlim[1] - span * 0.02:
        x = xlim[1] - span * 0.02
        ha = "right"
    ax.text(
        x,
        y,
        format_absolute_value(metric, value),
        va="center",
        ha=ha,
        fontsize=7.5,
        fontweight="bold",
        color="#111111",
        bbox=TEXT_BBOX,
        zorder=7,
    )


def plot_absolute_panels(summary_rows: list[dict[str, str]], raw_rows: list[dict[str, str]], out_path: Path) -> None:
    set_paper_style()
    summary = method_summary_by_key(summary_rows)
    raw = raw_values_by_key(raw_rows)
    seeds = sorted({row["seed"] for row in raw_rows})

    fig, axes = plt.subplots(3, 4, figsize=(7.05, 5.25))
    flat_axes = list(axes.ravel())

    for ax, (scenario, metric) in zip(flat_axes, ABSOLUTE_PANEL_SPECS):
        base = summary[(scenario, metric, "baseline")]
        zero = summary[(scenario, metric, "zero_sum_q0015")]
        means = [fnum(base["mean"]), fnum(zero["mean"])]
        stds = [fnum(base["std"]), fnum(zero["std"])]
        y_positions = [1.0, 0.0]

        seed_values = []
        for seed in seeds:
            base_row = raw.get((scenario, seed, "baseline"))
            zero_row = raw.get((scenario, seed, "zero_sum_q0015"))
            if base_row is None or zero_row is None:
                continue
            base_value = fnum(base_row[metric])
            zero_value = fnum(zero_row[metric])
            seed_values.extend([base_value, zero_value])
            ax.plot(
                [base_value, zero_value],
                y_positions,
                color="#8A8A8A",
                alpha=0.38,
                linewidth=0.9,
                zorder=3,
            )
            ax.scatter(
                [base_value, zero_value],
                y_positions,
                s=9,
                color="#6E6E6E",
                alpha=0.45,
                zorder=4,
            )

        xlim = panel_xlim(means, stds, seed_values)
        ax.barh(
            y_positions,
            means,
            height=0.5,
            color=[BASELINE_COLOR, ZERO_SUM_COLOR],
            edgecolor="none",
            zorder=2,
        )
        ax.errorbar(
            means,
            y_positions,
            xerr=stds,
            fmt="none",
            ecolor="black",
            elinewidth=1.25,
            capsize=3.0,
            capthick=1.25,
            zorder=5,
        )
        for value, err, y in zip(means, stds, y_positions):
            add_absolute_label(ax, metric, value, err, y, xlim)

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.32, 1.32)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(["base", "zero"])
        ax.set_title(absolute_title(scenario, metric), pad=4)
        ax.grid(True, axis="x", color="#D4D4D4", alpha=0.55, linewidth=0.55)
        ax.grid(False, axis="y")
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)

    for ax in flat_axes[len(ABSOLUTE_PANEL_SPECS) :]:
        ax.axis("off")

    fig.tight_layout(w_pad=0.9, h_pad=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    parser.add_argument("--absolute-summary-csv", type=Path, default=DEFAULT_ABSOLUTE_SUMMARY_CSV)
    parser.add_argument("--raw-csv", type=Path, default=DEFAULT_RAW_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--filename", default="robustness_final_main_selected_metrics.png")
    parser.add_argument("--absolute-filename", default="robustness_final_selected_absolute_panels.png")
    args = parser.parse_args()

    rows = read_summary(args.summary_csv)
    plot_selected_metrics(rows, args.out_dir / args.filename)
    absolute_rows = read_summary(args.absolute_summary_csv)
    raw_rows = read_summary(args.raw_csv)
    plot_absolute_panels(absolute_rows, raw_rows, args.out_dir / args.absolute_filename)
    print(f"wrote {args.out_dir / args.filename}")
    print(f"wrote {(args.out_dir / args.filename).with_suffix('.pdf')}")
    print(f"wrote {args.out_dir / args.absolute_filename}")
    print(f"wrote {(args.out_dir / args.absolute_filename).with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
