#!/usr/bin/env python3
"""Summarize SIM2REAL_SAFE_FINETUNE scalar trends without reward-only ranking."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


TAGS = {
    "nominal_reward": "Train/mean_reward",
    "velocity_tracking_reward": "Episode/rew_tracking_lin_vel",
    "raw_target_violation_rate": "Episode/sim2real_raw_target_violation_rate",
    "limiter_activation_rate": "Episode/sim2real_limiter_activation_rate",
    "limiter_joint_fraction": "Episode/sim2real_limiter_joint_fraction",
    "max_raw_target_exceed": "Episode/sim2real_max_raw_target_exceed",
    "actual_joint_limit_violation_count": "Episode/sim2real_actual_joint_limit_violation_count",
    "joint_limit_proximity_rate": "Episode/sim2real_joint_limit_proximity_rate",
    "role_switch_target_jump": "Episode/sim2real_role_switch_target_jump",
    "inactive_actor_action_rms": "Episode/sim2real_inactive_actor_action_rms",
    "fall_rate": "Episode/sim2real_fall_rate",
    "mean_vx": "Episode/sim2real_mean_vx",
    "vx_tracking_error": "Episode/sim2real_vx_tracking_error",
}


def read_history(path: Path):
    series = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            series.setdefault(row["tag"], []).append(
                (int(row["iteration"]), float(row["value"]))
            )
    return series


def window(values, size, first=False):
    finite = [value for _, value in values]
    if not finite:
        return None
    selected = finite[:size] if first else finite[-size:]
    return mean(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    rows = []
    for provenance_path in sorted(
        args.log_root.glob("*/SIM2REAL_SAFE_FINETUNE_provenance.json")
    ):
        run_dir = provenance_path.parent
        history_path = run_dir / "scalar_history.csv"
        if not history_path.exists():
            continue
        provenance = json.loads(provenance_path.read_text())
        series = read_history(history_path)
        row = {
            "label": "SIM2REAL_SAFE_FINETUNE",
            "run_dir": str(run_dir.resolve()),
            "ablation": provenance["ablation"],
            "margin_rad": provenance["margin_rad"],
            "learning_rate": provenance["learning_rate"],
            "raw_target_penalty_scale": provenance["raw_target_penalty_scale"],
            "joint_limit_proximity_scale": provenance["joint_limit_proximity_scale"],
            "inactive_role_regularization_coef": provenance[
                "inactive_role_regularization_coef"
            ],
            "fine_tune_iterations": provenance["fine_tune_iterations"],
        }
        for name, tag in TAGS.items():
            values = series.get(tag, [])
            row[f"{name}_first_window"] = window(values, args.window, first=True)
            row[f"{name}_last_window"] = window(values, args.window, first=False)
            if row[f"{name}_first_window"] is not None:
                row[f"{name}_delta"] = (
                    row[f"{name}_last_window"] - row[f"{name}_first_window"]
                )
            else:
                row[f"{name}_delta"] = None
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "SIM2REAL_SAFE_FINETUNE_training_summary.json"
    csv_path = args.output_dir / "SIM2REAL_SAFE_FINETUNE_training_summary.csv"
    payload = {
        "label": "SIM2REAL_SAFE_FINETUNE",
        "selection_priority": [
            "Unitree MuJoCo full-scale safety",
            "actual joint violation",
            "limiter activation rate",
            "locomotion stability",
            "velocity tracking",
            "nominal reward",
        ],
        "window": args.window,
        "runs": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if rows:
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
