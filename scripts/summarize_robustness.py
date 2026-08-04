#!/usr/bin/env python3
"""Regenerate paper robustness summaries from the canonical 18-row CSV."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = PROJECT_ROOT / "paper_results" / "robustness" / "robustness_eval.csv"
DEFAULT_OUT = PROJECT_ROOT / "paper_results" / "robustness"

METRICS = [
    "tracking_error",
    "foot_slip",
    "done_rate",
    "fall_rate",
    "pitch_rms",
    "episode_length",
    "role_gap_std",
    "recovery_time",
    "recovery_count",
    "post_switch_tracking_error",
    "post_switch_peak_error",
    "settling_time",
    "yaw_tracking_error",
    "switch_window_foot_slip",
    "command_switch_count",
]

FINAL_SPECS = [
    ("low_friction", "tracking_error", "Tracking error ↓", "lower", ""),
    ("low_friction", "episode_length", "Episode length ↑", "higher", "ceiling-limited"),
    ("low_friction", "pitch_rms", "Pitch RMS ↓", "lower", ""),
    ("push", "tracking_error", "Tracking error ↓", "lower", ""),
    ("push", "recovery_time", "Recovery time ↓", "lower", ""),
    ("push", "fall_rate", "Fall rate ↓", "lower", ""),
    ("push", "episode_length", "Episode length ↑", "higher", ""),
    ("command_change", "post_switch_tracking_error", "Post-switch tracking ↓", "lower", ""),
    ("command_change", "settling_time", "Settling time ↓", "lower", ""),
    ("command_change", "tracking_error", "Tracking error ↓", "lower", ""),
    ("command_change", "pitch_rms", "Pitch RMS ↓", "lower", ""),
]

PANEL_SPECS = [
    ("low_friction", "tracking_error", "Tracking error"),
    ("low_friction", "pitch_rms", "Pitch RMS"),
    ("low_friction", "foot_slip", "Foot slip"),
    ("low_friction", "fall_rate", "Fall rate"),
    ("low_friction", "episode_length", "Episode length"),
    ("low_friction", "role_gap_std", "Role-gap std"),
    ("push", "tracking_error", "Tracking error"),
    ("push", "foot_slip", "Foot slip"),
    ("push", "fall_rate", "Fall rate"),
    ("push", "episode_length", "Episode length"),
    ("push", "recovery_time", "Recovery time"),
    ("push", "pitch_rms", "Pitch RMS"),
    ("push", "role_gap_std", "Role-gap std"),
    ("command_change", "tracking_error", "Tracking error"),
    ("command_change", "foot_slip", "Foot slip"),
    ("command_change", "fall_rate", "Fall rate"),
    ("command_change", "post_switch_tracking_error", "Post-switch tracking"),
    ("command_change", "settling_time", "Settling time"),
    ("command_change", "yaw_tracking_error", "Yaw tracking"),
    ("command_change", "pitch_rms", "Pitch RMS"),
]


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def normalize_row(row: dict[str, str]) -> dict[str, str]:
    if "method" in row and "seed" in row:
        return row
    run = row["run"]
    method = "zero_sum_q0015" if run.startswith("zero_sum") else "baseline"
    seed = run.rsplit("_s", 1)[-1]
    return {**row, "method": method, "seed": f"s{seed}"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        rows = [normalize_row(row) for row in csv.DictReader(stream)]
    expected = {(scenario, method) for scenario in ("low_friction", "push", "command_change")
                for method in ("baseline", "zero_sum_q0015")}
    observed = {(row["scenario"], row["method"]) for row in rows}
    if len(rows) != 18 or observed != expected:
        raise ValueError(f"expected 18 rows and six scenario/method groups, got {len(rows)} rows")
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def grouped_values(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], list[float]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        for metric in METRICS:
            if metric in row and row[metric] != "":
                grouped[(row["scenario"], row["method"], metric)].append(float(row[metric]))
    return grouped


def paired_improvements(
    rows: list[dict[str, str]], scenario: str, metric: str, direction: str
) -> list[float]:
    indexed = {(row["scenario"], row["seed"], row["method"]): row for row in rows}
    values = []
    for seed in ("s1", "s2", "s3"):
        baseline = float(indexed[(scenario, seed, "baseline")][metric])
        ours = float(indexed[(scenario, seed, "zero_sum_q0015")][metric])
        if baseline == 0.0:
            continue
        numerator = baseline - ours if direction == "lower" else ours - baseline
        values.append(100.0 * numerator / baseline)
    return values


def build_final_summary(
    rows: list[dict[str, str]], grouped: dict[tuple[str, str, str], list[float]]
) -> list[dict[str, object]]:
    output = []
    for scenario, metric, label, direction, note in FINAL_SPECS:
        baseline = grouped[(scenario, "baseline", metric)]
        ours = grouped[(scenario, "zero_sum_q0015", metric)]
        improvements = paired_improvements(rows, scenario, metric, direction)
        output.append(
            {
                "scenario": scenario,
                "metric": metric,
                "label": label,
                "direction": direction,
                "note": note,
                "baseline_mean": mean(baseline),
                "baseline_std": sample_std(baseline),
                "zero_sum_mean": mean(ours),
                "zero_sum_std": sample_std(ours),
                "improvement_mean": mean(improvements),
                "improvement_std": sample_std(improvements),
                "count": len(baseline),
            }
        )
    return output


def build_panel_summary(
    grouped: dict[tuple[str, str, str], list[float]]
) -> list[dict[str, object]]:
    output = []
    for scenario, metric, label in PANEL_SPECS:
        for method in ("baseline", "zero_sum_q0015"):
            values = grouped[(scenario, method, metric)]
            output.append(
                {
                    "scenario": scenario,
                    "metric": metric,
                    "label": label,
                    "method": method,
                    "mean": mean(values),
                    "std": sample_std(values),
                    "count": len(values),
                }
            )
    return output


def build_compact_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    fields = ["scenario", "seed", "method", *METRICS]
    ordered = sorted(rows, key=lambda row: (row["scenario"], row["seed"], row["method"]))
    return [{field: row.get(field, "") for field in fields} for row in ordered]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = read_rows(args.raw)
    grouped = grouped_values(rows)
    final_rows = build_final_summary(rows, grouped)
    panel_rows = build_panel_summary(grouped)
    compact_rows = build_compact_rows(rows)

    write_csv(
        args.out_dir / "robustness_final_main_summary.csv",
        [
            "scenario", "metric", "label", "direction", "note",
            "baseline_mean", "baseline_std", "zero_sum_mean", "zero_sum_std",
            "improvement_mean", "improvement_std", "count",
        ],
        final_rows,
    )
    write_csv(
        args.out_dir / "robustness_per_metric_panel_summary.csv",
        ["scenario", "metric", "label", "method", "mean", "std", "count"],
        panel_rows,
    )
    write_csv(
        args.out_dir / "robustness_raw_18rows_compact.csv",
        ["scenario", "seed", "method", *METRICS],
        compact_rows,
    )
    print(f"wrote summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
