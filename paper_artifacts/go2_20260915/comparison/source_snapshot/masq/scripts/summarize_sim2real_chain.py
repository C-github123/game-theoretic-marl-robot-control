#!/usr/bin/env python3
"""Merge checkpointed SIM2REAL_SAFE_FINETUNE segments into 0..N-1 trends."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


TAGS = {
    "nominal_reward": "Train/mean_reward",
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


def segment_scalars(run_dir: Path, start: int, end: int):
    events = sorted(run_dir.glob("events.out.tfevents.*"))
    if len(events) != 1:
        raise RuntimeError(f"expected one event file in {run_dir}, found {len(events)}")
    accumulator = EventAccumulator(str(events[0])).Reload()
    available = set(accumulator.Tags()["scalars"])
    result = {}
    for name, tag in TAGS.items():
        if tag not in available:
            raise RuntimeError(f"missing scalar {tag} in {run_dir}")
        result[name] = {
            event.step: float(event.value)
            for event in accumulator.Scalars(tag)
            if start <= event.step < end
        }
    return result


def average(series, start: int, end: int):
    values = [series[step] for step in range(start, end)]
    return mean(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=100)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    total_iterations = int(manifest["total_iterations"])
    if args.window <= 0 or args.window * 2 > total_iterations:
        raise ValueError("window must be positive and at most half the trajectory")

    rows = []
    for ablation, chain in sorted(manifest["chains"].items()):
        merged = {name: {} for name in TAGS}
        expected_start = 0
        for segment in chain["segments"]:
            start, end = int(segment["start"]), int(segment["end"])
            if start != expected_start or end <= start:
                raise RuntimeError(f"non-contiguous {ablation} segment {start}:{end}")
            run_dir = Path(segment["run_dir"]).resolve(strict=True)
            values = segment_scalars(run_dir, start, end)
            for name in TAGS:
                merged[name].update(values[name])
            expected_start = end
        if expected_start != total_iterations:
            raise RuntimeError(f"{ablation} ends at {expected_start}, expected {total_iterations}")

        missing = {
            name: sorted(set(range(total_iterations)) - set(values))
            for name, values in merged.items()
            if len(values) != total_iterations
        }
        if missing:
            raise RuntimeError(
                f"{ablation} does not contain one scalar per iteration: "
                + ", ".join(f"{k} missing {len(v)}" for k, v in missing.items())
            )

        row = {
            "label": "SIM2REAL_SAFE_FINETUNE",
            "ablation": ablation,
            "total_iterations": total_iterations,
            "final_checkpoint": str(Path(chain["final_checkpoint"]).resolve(strict=True)),
        }
        for name, values in merged.items():
            first = average(values, 0, args.window)
            last = average(values, total_iterations - args.window, total_iterations)
            row[f"{name}_first_{args.window}"] = first
            row[f"{name}_last_{args.window}"] = last
            row[f"{name}_delta"] = last - first
        rows.append(row)

    payload = {
        "label": "SIM2REAL_SAFE_FINETUNE",
        "manifest": str(args.manifest.resolve()),
        "total_iterations": total_iterations,
        "window": args.window,
        "discarded_unsaved_updates_excluded": True,
        "runs": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "SIM2REAL_SAFE_FINETUNE_chain_summary.json"
    csv_path = args.output_dir / "SIM2REAL_SAFE_FINETUNE_chain_summary.csv"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
