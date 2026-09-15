#!/usr/bin/env python3
"""Create an equal-condition Original/B500/B2 safety and locomotion comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = (
    "mean_vx",
    "vx_tracking_error",
    "falls",
    "physical_target_violation_rate",
    "raw_target_violation_rate",
    "smooth_limiter_intervention_rate",
    "actual_joint_limit_violation_count",
    "critical_safety_event_count",
    "role_switch_target_jump",
    "mean_velocity_tracking_reward",
    "mean_orientation_reward",
    "mean_joint_limit_penalty",
    "mean_joint_limit_proximity_penalty",
    "mean_raw_target_penalty",
    "mean_total_reward",
    "mean_routed_calf_action",
    "mean_abs_routed_calf_action",
    "raw_calf_q_target_min",
    "raw_calf_q_target_max",
    "calf_q_target_min",
    "calf_q_target_max",
    "actual_calf_q_min",
    "actual_calf_q_max",
    "mean_base_height",
    "min_base_height",
    "max_abs_roll",
    "max_abs_pitch",
)


def load(path: Path, policy: str):
    value = json.loads(path.read_text())
    return {
        "label": "SIM2REAL_SAFE_B2",
        "policy": policy,
        "artifact": str(path.resolve()),
        "checkpoint": value["checkpoint"],
        "checkpoint_sha256": value["checkpoint_sha256"],
        **{name: value[name] for name in FIELDS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--b500", type=Path, required=True)
    parser.add_argument("--b2", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        load(args.original, "Original"),
        load(args.b500, "B500"),
        load(args.b2, "B2"),
    ]
    payload = {
        "label": "SIM2REAL_SAFE_B2",
        "equal_condition_required": True,
        "rows": rows,
        "real_lowcmd": "DISABLED",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "SIM2REAL_SAFE_B2_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    with (args.output_dir / "SIM2REAL_SAFE_B2_comparison.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
