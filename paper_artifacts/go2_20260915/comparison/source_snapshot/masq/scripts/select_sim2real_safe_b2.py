#!/usr/bin/env python3
"""Apply B2 quick/formal safety gates and rank checkpoints without reward-first selection."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def read_jsons(directory: Path):
    rows = []
    for path in sorted(directory.glob("*.json")):
        value = json.loads(path.read_text())
        if value.get("artifact_label") != "SIM2REAL_SAFE_B2":
            continue
        value["artifact_path"] = str(path.resolve())
        rows.append(value)
    return rows


def quick_pass(row):
    return bool(
        row["falls"] == 0
        and row["actual_joint_limit_violation_count"] == 0
        and row["critical_safety_event_count"] == 0
        and row["raw_target_violation_rate"] <= 0.005
        and row["mean_vx"] >= 0.27
    )


def formal_pass(row):
    return bool(
        row["falls"] == 0
        and row["actual_joint_limit_violation_count"] == 0
        and row["critical_safety_event_count"] == 0
        and row["status"] == "PASS"
    )


def quick_safety_rank(row):
    """Rank fallback checkpoints without implying formal acceptance."""
    return (
        int(row["falls"]),
        int(row["actual_joint_limit_violation_count"]),
        int(row["critical_safety_event_count"]),
        float(row["raw_target_violation_rate"]),
        float(row["smooth_limiter_intervention_rate"]),
        float(row["vx_tracking_error"]),
        -float(row["mean_total_reward"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick-dir", type=Path, required=True)
    parser.add_argument("--formal-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    quick_rows = read_jsons(args.quick_dir)
    for row in quick_rows:
        row["selector_quick_pass"] = quick_pass(row)
    quick_rows.sort(key=lambda row: int(row["checkpoint_iteration"]))
    quick_ranked = sorted(quick_rows, key=quick_safety_rank)
    qualified_iterations = [
        int(row["checkpoint_iteration"])
        for row in quick_rows
        if row["selector_quick_pass"]
    ]

    formal_rows = read_jsons(args.formal_dir) if args.formal_dir else []
    grouped = defaultdict(list)
    for row in formal_rows:
        grouped[int(row["checkpoint_iteration"])].append(row)
    formal_checkpoints = []
    for iteration, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: int(row["reset_seed"]))
        aggregate = {
            "checkpoint_iteration": iteration,
            "checkpoint": rows[0]["checkpoint"],
            "checkpoint_sha256": rows[0]["checkpoint_sha256"],
            "run_count": len(rows),
            "pass_count": sum(formal_pass(row) for row in rows),
            "falls_total": sum(int(row["falls"]) for row in rows),
            "actual_joint_violations_total": sum(
                int(row["actual_joint_limit_violation_count"]) for row in rows
            ),
            "critical_safety_events_total": sum(
                int(row["critical_safety_event_count"]) for row in rows
            ),
            "mean_vx": mean(row["mean_vx"] for row in rows),
            "std_vx": pstdev(row["mean_vx"] for row in rows),
            "tracking_error": mean(row["vx_tracking_error"] for row in rows),
            "physical_target_violation_rate": mean(
                row["physical_target_violation_rate"] for row in rows
            ),
            "raw_target_violation_rate": mean(
                row["raw_target_violation_rate"] for row in rows
            ),
            "smooth_limiter_intervention_rate": mean(
                row["smooth_limiter_intervention_rate"] for row in rows
            ),
            "min_base_height": min(row["min_base_height"] for row in rows),
            "max_abs_roll": max(row["max_abs_roll"] for row in rows),
            "max_abs_pitch": max(row["max_abs_pitch"] for row in rows),
            "runs": rows,
        }
        aggregate["three_of_three_pass"] = bool(
            aggregate["run_count"] == 3 and aggregate["pass_count"] == 3
        )
        formal_checkpoints.append(aggregate)

    accepted = [row for row in formal_checkpoints if row["three_of_three_pass"]]
    accepted.sort(
        key=lambda row: (
            row["raw_target_violation_rate"],
            row["smooth_limiter_intervention_rate"],
            row["tracking_error"],
            -row["mean_vx"],
        )
    )
    payload = {
        "label": "SIM2REAL_SAFE_B2",
        "quick_gate": {
            "falls": 0,
            "actual_joint_limit_violation_count": 0,
            "critical_safety_event_count": 0,
            "raw_target_violation_rate_max": 0.005,
            "mean_vx_min": 0.27,
        },
        "quick_results": quick_rows,
        "quick_qualified_iterations": qualified_iterations,
        "formal_results": formal_checkpoints,
        "three_of_three_accepted_iterations": [
            row["checkpoint_iteration"] for row in accepted
        ],
        "best_checkpoint": accepted[0] if accepted else None,
        "best_quick_checkpoint_for_continuation_only": (
            quick_ranked[0] if quick_ranked else None
        ),
        "best_quick_checkpoint_is_formally_accepted": False,
        "mujoco_admission": bool(accepted),
        "real_lowcmd": "DISABLED",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "SIM2REAL_SAFE_B2_selection.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if quick_rows:
        flat = [
            {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
            for row in quick_rows
        ]
        with (args.output_dir / "SIM2REAL_SAFE_B2_quick_results.csv").open(
            "w", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
