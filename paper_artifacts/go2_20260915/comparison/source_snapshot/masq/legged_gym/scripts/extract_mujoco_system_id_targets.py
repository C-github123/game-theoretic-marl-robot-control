#!/usr/bin/env python3
"""Extract MuJoCo failure windows and dynamics-identification targets.

The formal 50 Hz log supplies every observed violation cluster.  The paired
instrumented replay supplies physics-rate (200 Hz) acceleration/contact data.
The primary identification target is the contiguous one-second lead-in through
the last reproduced violation; the formal clusters remain a separate audit so
that later Isaac comparisons do not silently discard the RL-calf failures.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


LEGS = ("FL", "FR", "RL", "RR")
CALF_LOWER = -2.7227
CALF_UPPER = -0.83776
CLUSTER_GAP_S = 0.05
PRELUDE_S = 1.0
LATER_CLUSTER_PRELUDE_S = 0.1
STAT_NAMES = ("mean", "std", "p50", "p90", "p95", "max")

DEFAULT_ROOT = Path("/tmp/rough_go2_mappo_sim2real_safe_cont750")
DEFAULT_FORMAL = (
    DEFAULT_ROOT
    / "startup_transition/mujoco/run20_formal/"
    "mujoco_policy_scale_100_model750_C_20s_formal.csv"
)
DEFAULT_PHYSICS = (
    DEFAULT_ROOT
    / "actual_violation_dynamics/baseline_repro/physics_200hz.csv"
)
DEFAULT_CONTROLLER = (
    DEFAULT_ROOT
    / "actual_violation_dynamics/baseline_repro/"
    "mujoco_policy_scale_100_dynamics_baseline.csv"
)
DEFAULT_OUT = Path("/tmp/rough_go2_mappo_sim2real_system_id")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], key: str, default: float = math.nan) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def stats(values: list[float]) -> dict[str, float | int]:
    array = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if array.size == 0:
        return {"count": 0, **{name: math.nan for name in STAT_NAMES}}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def violation_events(rows: list[dict[str, str]], time_key: str) -> list[dict]:
    events = []
    for row_index, row in enumerate(rows):
        for leg in LEGS:
            joint = f"{leg}_calf_joint"
            q = number(row, f"q_{joint}")
            penetration = max(CALF_LOWER - q, q - CALF_UPPER, 0.0)
            if penetration > 0.0:
                events.append(
                    {
                        "row_index": row_index,
                        "time": number(row, time_key),
                        "joint": joint,
                        "penetration": penetration,
                    }
                )
    return events


def cluster_events(events: list[dict]) -> list[dict]:
    clusters: list[dict] = []
    for event in sorted(events, key=lambda item: (item["joint"], item["time"])):
        if (
            not clusters
            or clusters[-1]["joint"] != event["joint"]
            or event["time"] - clusters[-1]["last_time"] > CLUSTER_GAP_S
        ):
            clusters.append(
                {
                    "joint": event["joint"],
                    "first_time": event["time"],
                    "last_time": event["time"],
                    "events": [event],
                }
            )
        else:
            clusters[-1]["last_time"] = event["time"]
            clusters[-1]["events"].append(event)
    return sorted(clusters, key=lambda item: item["first_time"])


def nearest_controller(
    physics_row: dict[str, str],
    controller_rows: list[dict[str, str]],
    controller_times: np.ndarray,
) -> dict[str, str]:
    timestamp = number(physics_row, "timestamp")
    index = int(np.searchsorted(controller_times, timestamp))
    candidates = [max(0, index - 1), min(len(controller_rows) - 1, index)]
    best = min(candidates, key=lambda item: abs(controller_times[item] - timestamp))
    return controller_rows[best]


def role_from_controller(row: dict[str, str], leg: str) -> tuple[str, float]:
    weight = number(row, f"{leg}_stance_weight")
    return ("stance" if weight >= 0.5 else "swing"), weight


def common_record(
    *, source: str, window: str, cluster_id: int, time_s: float, joint: str,
    q: float, dq: float, qacc: float, q_target: float, torque: float,
    contact_force: float, base_vx: float, phase: float, role: str,
    stance_weight: float,
) -> dict:
    distance_lower = q - CALF_LOWER
    distance_upper = CALF_UPPER - q
    distance_nearest = min(distance_lower, distance_upper)
    return {
        "source": source,
        "window": window,
        "cluster_id": cluster_id,
        "time_s": time_s,
        "joint": joint,
        "leg": joint.split("_", 1)[0],
        "q_rad": q,
        "dq_rad_s": dq,
        "dq_toward_upper_rad_s": max(dq, 0.0),
        "qacc_rad_s2": qacc,
        "qacc_abs_rad_s2": abs(qacc),
        "q_target_rad": q_target,
        "applied_torque_nm": torque,
        "applied_torque_abs_nm": abs(torque),
        "contact_force_n": max(contact_force, 0.0),
        "base_vx_m_s": base_vx,
        "phase": phase,
        "role": role,
        "stance_weight": stance_weight,
        "distance_to_lower_rad": distance_lower,
        "distance_to_upper_rad": distance_upper,
        "distance_to_limit_rad": distance_nearest,
        "penetration_rad": max(-distance_nearest, 0.0),
        "upper_limit_proximity_0p6_rad": max(0.6 - distance_upper, 0.0),
    }


def extract_formal(rows: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    events = violation_events(rows, "elapsed")
    clusters = cluster_events(events)
    if not clusters:
        raise RuntimeError("Formal MuJoCo log contains no calf violation")
    first_start = min(event["time"] for event in events) - PRELUDE_S
    first_end = min(clusters, key=lambda item: item["first_time"])["last_time"]
    records = []
    for cluster_id, cluster in enumerate(clusters, start=1):
        leg = cluster["joint"].split("_", 1)[0]
        selected_indices = {event["row_index"] for event in cluster["events"]}
        if cluster_id == 1:
            selected_indices.update(
                index
                for index, row in enumerate(rows)
                if first_start <= number(row, "elapsed") <= first_end
            )
        for index in sorted(selected_indices):
            row = rows[index]
            joint = cluster["joint"]
            role, weight = role_from_controller(row, leg)
            records.append(
                common_record(
                    source="mujoco_formal_50hz",
                    window="first_violation_pre1s" if cluster_id == 1 else "violation_cluster",
                    cluster_id=cluster_id,
                    time_s=number(row, "elapsed"),
                    joint=joint,
                    q=number(row, f"q_{joint}"),
                    dq=number(row, f"dq_{joint}"),
                    qacc=math.nan,
                    q_target=number(row, f"commanded_q_target_{joint}"),
                    torque=number(row, f"tau_{joint}"),
                    contact_force=math.nan,
                    base_vx=number(row, "base_vel_x"),
                    phase=number(row, "phase"),
                    role=role,
                    stance_weight=weight,
                )
            )
    cluster_summary = []
    for cluster_id, cluster in enumerate(clusters, start=1):
        cluster_summary.append(
            {
                "cluster_id": cluster_id,
                "joint": cluster["joint"],
                "first_time_s": cluster["first_time"],
                "last_time_s": cluster["last_time"],
                "violation_samples": len(cluster["events"]),
                "max_penetration_rad": max(
                    event["penetration"] for event in cluster["events"]
                ),
            }
        )
    return records, cluster_summary


def extract_physics(
    physics_rows: list[dict[str, str]], controller_rows: list[dict[str, str]]
) -> tuple[list[dict], list[dict]]:
    controlled = [row for row in physics_rows if number(row, "controlled", 0.0) > 0.5]
    events = violation_events(controlled, "sim_time")
    clusters = cluster_events(events)
    if not clusters:
        raise RuntimeError("Instrumented MuJoCo replay contains no calf violation")
    first_time = min(event["time"] for event in events)
    first_cluster = min(clusters, key=lambda item: item["first_time"])
    controller_times = np.asarray(
        [number(row, "timestamp") for row in controller_rows], dtype=float
    )
    event_joint = min(events, key=lambda item: item["time"])["joint"]
    leg = event_joint.split("_", 1)[0]
    records = []
    for row in controlled:
        time_s = number(row, "sim_time")
        in_first_window = (
            first_time - PRELUDE_S <= time_s <= first_cluster["last_time"]
        )
        in_later_cluster = any(
            cluster["first_time"] - LATER_CLUSTER_PRELUDE_S
            <= time_s
            <= cluster["last_time"]
            for cluster in clusters
            if cluster is not first_cluster
        )
        if not (in_first_window or in_later_cluster):
            continue
        control = nearest_controller(row, controller_rows, controller_times)
        role, weight = role_from_controller(control, leg)
        records.append(
            common_record(
                source="mujoco_replay_200hz",
                window=(
                    "first_violation_pre1s"
                    if in_first_window
                    else "later_violation_cluster_pre0p1s"
                ),
                cluster_id=0,
                time_s=time_s,
                joint=event_joint,
                q=number(row, f"q_{event_joint}"),
                dq=number(row, f"dq_{event_joint}"),
                qacc=number(row, f"qacc_{event_joint}"),
                q_target=number(row, f"q_cmd_{event_joint}"),
                torque=number(row, f"actuator_force_{event_joint}"),
                contact_force=number(row, f"{leg}_normal_force"),
                base_vx=number(row, "base_vel_x_world"),
                phase=number(control, "phase"),
                role=role,
                stance_weight=weight,
            )
        )
    cluster_summary = []
    for cluster_id, cluster in enumerate(clusters, start=1):
        cluster_summary.append(
            {
                "cluster_id": cluster_id,
                "joint": cluster["joint"],
                "first_time_s": cluster["first_time"],
                "last_time_s": cluster["last_time"],
                "violation_samples": len(cluster["events"]),
                "max_penetration_rad": max(
                    event["penetration"] for event in cluster["events"]
                ),
            }
        )
    return records, cluster_summary


def target_statistics(records: list[dict]) -> dict:
    metrics = {
        "calf_q_rad": "q_rad",
        "calf_dq_rad_s": "dq_rad_s",
        "calf_dq_toward_upper_rad_s": "dq_toward_upper_rad_s",
        "calf_qacc_rad_s2": "qacc_rad_s2",
        "calf_qacc_abs_rad_s2": "qacc_abs_rad_s2",
        "q_target_rad": "q_target_rad",
        "applied_torque_nm": "applied_torque_nm",
        "applied_torque_abs_nm": "applied_torque_abs_nm",
        "contact_force_n": "contact_force_n",
        "distance_to_limit_rad": "distance_to_limit_rad",
        "distance_to_upper_rad": "distance_to_upper_rad",
        "upper_limit_proximity_0p6_rad": "upper_limit_proximity_0p6_rad",
        "base_vx_m_s": "base_vx_m_s",
    }
    output = {
        name: stats([float(row[field]) for row in records])
        for name, field in metrics.items()
    }
    stance_impact = [
        row for row in records if row["role"] == "stance" and row["contact_force_n"] > 1.0
    ]
    output["stance_impact"] = {
        "count": len(stance_impact),
        "contact_force_n": stats([row["contact_force_n"] for row in stance_impact]),
        "calf_qacc_abs_rad_s2": stats(
            [row["qacc_abs_rad_s2"] for row in stance_impact]
        ),
        "calf_dq_toward_upper_rad_s": stats(
            [row["dq_toward_upper_rad_s"] for row in stance_impact]
        ),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal", type=Path, default=DEFAULT_FORMAL)
    parser.add_argument("--physics", type=Path, default=DEFAULT_PHYSICS)
    parser.add_argument("--controller", type=Path, default=DEFAULT_CONTROLLER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    formal_rows = read_csv(args.formal.resolve(strict=True))
    physics_rows = read_csv(args.physics.resolve(strict=True))
    controller_rows = read_csv(args.controller.resolve(strict=True))
    formal_records, formal_clusters = extract_formal(formal_rows)
    physics_records, replay_clusters = extract_physics(physics_rows, controller_rows)
    args.out.mkdir(parents=True, exist_ok=True)

    records = formal_records + physics_records
    csv_path = args.out / "mujoco_unified_failure_windows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    target = {
        "definition": {
            "physics_rate_hz": 200,
            "first_violation_prelude_s": PRELUDE_S,
            "later_cluster_prelude_s": LATER_CLUSTER_PRELUDE_S,
            "primary_window": (
                "union of first actual calf violation minus 1 s through its "
                "cluster end, plus every later cluster with a 0.1 s lead-in"
            ),
            "calf_physical_limits_rad": {"lower": CALF_LOWER, "upper": CALF_UPPER},
            "role": "stance when controller stance_weight >= 0.5, else swing",
            "contact": "normal foot-ground force for the calf's leg",
            "qacc": "MuJoCo qacc at the 200 Hz physics rate",
        },
        "data_correction": (
            "Formal actual violations are RL/RR calf (RL=43, RR=9); FL has zero. "
            "The request's RL/FL wording is therefore not used to fabricate FL events."
        ),
        "source_files": {
            "formal_50hz": str(args.formal.resolve()),
            "physics_200hz": str(args.physics.resolve()),
            "controller_50hz": str(args.controller.resolve()),
        },
        "formal_clusters": formal_clusters,
        "replay_clusters": replay_clusters,
        "formal_window_rows": len(formal_records),
        "primary_target_rows": len(physics_records),
        "primary_target": target_statistics(physics_records),
        "formal_supplement": target_statistics(formal_records),
    }
    target_path = args.out / "mujoco_identification_targets.json"
    target_path.write_text(json.dumps(target, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "target": str(target_path), **target}, indent=2))


if __name__ == "__main__":
    main()
