#!/usr/bin/env python3
"""Build the final targeted system-identification report from saved evidence."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path("/tmp/rough_go2_mappo_sim2real_system_id")
TARGET_PATH = ROOT / "mujoco_identification_targets.json"
SINGLE_PATH = ROOT / "single_scan.json"
COMBO_PATH = ROOT / "combination_scan.json"
VALIDATION_PATH = ROOT / "identified_validation_10x20.json"


def fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def stat_row(name: str, values: dict) -> str:
    return "| " + " | ".join(
        [name]
        + [fmt(values[key]) for key in ("mean", "std", "p50", "p90", "p95", "max")]
    ) + " |"


def main() -> None:
    target_document = json.loads(TARGET_PATH.read_text(encoding="utf-8"))
    single = json.loads(SINGLE_PATH.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_PATH.read_text(encoding="utf-8"))
    validation = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))
    target = target_document["primary_target"]

    nominal = next(row for row in single["results"] if row["name"] == "nominal")
    scan_pool = single["results"] + combo["results"]
    distance_optimum = min(scan_pool, key=lambda row: row["total_score"])
    reproduced = next(
        item
        for item in validation["validation"]
        if item["reproduces_mujoco_like_calf_behavior"]
    )
    identified_name = reproduced["candidate"]["name"]
    identified_metrics = reproduced["metrics"]
    identified_rows = reproduced["episode_rows"]
    identified_score = identified_metrics["total_score"]["mean"]
    distance_improvement = 100.0 * (
        nominal["total_score"] - identified_score
    ) / nominal["total_score"]
    optimum_improvement = 100.0 * (
        nominal["total_score"] - distance_optimum["total_score"]
    ) / nominal["total_score"]
    qacc_p95 = max(
        row["statistics"]["qacc_abs_rad_s2"]["p95"] for row in identified_rows
    )

    comparison_rows = []
    for family, document in (("single", single), ("combination", combo)):
        for row in document["results"]:
            comparison_rows.append(
                {
                    "family": family,
                    "parameter_setting": row["name"],
                    "dq_error": row["dq_error"],
                    "qacc_error": row["qacc_error"],
                    "contact_error": row["contact_error"],
                    "limit_distance_error": row["limit_distance_error"],
                    "total_score": row["total_score"],
                    "falls": row["falls"],
                    "actual_violations_200hz": row["actual_violations"],
                    "mean_vx_m_s": row["mean_vx_m_s"],
                    "max_calf_dq_abs_rad_s": row["max_calf_dq_abs_rad_s"],
                    "min_distance_to_limit_rad": row["min_distance_to_limit_rad"],
                    "max_contact_force_n": row["max_contact_force_n"],
                }
            )
    comparison_rows.sort(key=lambda row: row["total_score"])
    with (ROOT / "dynamics_distance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    curriculum = {
        "stage1": {
            "plant": "nominal Isaac",
            "sampling": "100% nominal",
            "purpose": "retain B750 gait and calibrate new two-sided speed gate",
        },
        "stage2": {
            "plant": "interpolation toward identified edge",
            "motor_strength_scale": [1.00, 1.10],
            "kd_scale": [0.75, 1.00],
            "sampling": "correlated interpolation, not independent wide uniform DR",
        },
        "stage3": {
            "plant": "MuJoCo-like overshoot region",
            "motor_strength_scale": [1.20, 1.30],
            "kd_scale": [0.25, 0.50],
            "anchor": {"motor_strength_scale": 1.30, "kd_scale": 0.25},
            "sampling": "mixture of nominal/intermediate/identified anchors",
        },
        "stage4": {
            "plant": "narrow neighborhood around identified anchor",
            "motor_strength_scale": [1.24, 1.32],
            "kd_scale": [0.22, 0.35],
            "joint_damping": [0.00, 0.05],
            "joint_friction": [0.00, 0.05],
            "sampling": "small correlated jitter plus nominal replay; keep weakly identified ground friction/restitution fixed",
        },
        "gates_every_stage": {
            "mean_vx_m_s": [0.27, 0.36],
            "falls": 0,
            "actual_joint_limit_violations_200hz": 0,
            "identified_environment_required": True,
        },
    }
    (ROOT / "parameter_audit.json").write_text(
        json.dumps(single["plant_audit"], indent=2) + "\n", encoding="utf-8"
    )
    (ROOT / "recommended_curriculum.json").write_text(
        json.dumps(curriculum, indent=2) + "\n", encoding="utf-8"
    )

    tracking_at_073 = math.exp(-((0.73 - 0.30) ** 2) / 0.25)
    target_rows = [
        stat_row("calf dq toward upper (rad/s)", target["calf_dq_toward_upper_rad_s"]),
        stat_row("absolute calf qacc (rad/s²)", target["calf_qacc_abs_rad_s2"]),
        stat_row("contact force (N)", target["contact_force_n"]),
        stat_row("absolute applied torque (Nm)", target["applied_torque_abs_nm"]),
        stat_row("distance to nearest limit (rad)", target["distance_to_limit_rad"]),
        stat_row("base vx world (m/s)", target["base_vx_m_s"]),
    ]
    report = f"""# MuJoCo → Isaac targeted system identification

STATUS: **PARTIAL**

System identification itself succeeded: Isaac now has a small parameter region
that reproduces the high-dq, contact-loaded calf near-limit/overshoot behavior.
The unchanged B750 policy is not accepted because the identified environment
still has a physical-limit crossing and mean-vx overshoot. No policy training
was run in this phase.

Source B750 SHA256:
`{single['metadata']['checkpoint_sha256']}`.

## Unified MuJoCo target

The 200 Hz target is the union of the first actual RR-calf violation's 1 s
lead-in and every later replay cluster with a 0.1 s lead-in ({target_document['primary_target_rows']}
samples). The formal 50 Hz audit retains all {len(target_document['formal_clusters'])}
clusters. The formal log contains RL=43 and RR=9 violating samples; FL=0, so
the request's RL/FL wording was corrected to the observed RL/RR data.

| target | mean | std | p50 | p90 | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(target_rows)}

MuJoCo maximum penetration: **{fmt(target['upper_limit_proximity_0p6_rad']['max'] - 0.6, 6)} rad**.
Stance-loaded impact target: contact p95 **{fmt(target['stance_impact']['contact_force_n']['p95'], 2)} N**,
|qacc| p95 **{fmt(target['stance_impact']['calf_qacc_abs_rad_s2']['p95'], 2)} rad/s²**.

## Parameter audit and sensitivity

Nominal Isaac is 200 Hz physics / 50 Hz policy, Kp=20, Kd=0.5,
calf torque limit=35.55 Nm, passive joint damping/friction=0, robot-shape
friction=1.0 and restitution=0. Motor/Kp/Kd/passive damping/friction act on
joint torque/qacc directly; restitution acts on normal impact; ground friction,
mass and COM act through contact/load coupling; latency delays targets by exact
20 ms policy steps. Detailed effects are in `parameter_audit.json`.

Most sensitive parameters by single-scan score span:

1. motor strength: **{fmt(single['sensitivity_ranked'][0]['score_span'], 5)}**
2. Kd scale: **{fmt(single['sensitivity_ranked'][1]['score_span'], 5)}**
3. joint friction: **{fmt(single['sensitivity_ranked'][2]['score_span'], 5)}**

Torque-limit scale was effectively inactive in the sampled response
(score span {fmt(next(x for x in single['sensitivity_ranked'] if x['parameter'] == 'torque_limit_scale')['score_span'], 8)}),
and ground friction/restitution were much less influential than motor/Kd.

## Identified configuration

Best behavior-identifying Isaac configuration:

- motor strength scale: **1.30**
- Kd scale: **0.25** (controller Kd contribution uses the existing 0.5 base)
- all other scanned plant parameters: nominal

Normalized dynamics distance: nominal **{fmt(nominal['total_score'], 5)}** →
identified **{fmt(identified_score, 5)}** ({fmt(distance_improvement, 1)}% lower).
The pure distance optimum was `{distance_optimum['name']}` at
**{fmt(distance_optimum['total_score'], 5)}** ({fmt(optimum_improvement, 1)}% lower),
but it did not reproduce near-limit/overshoot behavior and is therefore not the
behavior-identifying result.

Does identified Isaac reproduce MuJoCo-like calf behavior: **YES**.

## B750 in identified Isaac: 10 × 20 s

- completed: **10/10**
- falls: **{int(identified_metrics['falls']['sum'])}**
- actual physical-limit violating samples at 200 Hz: **{int(identified_metrics['actual_violations']['sum'])}**
- strict safe+speed passes with vx in [0.27, 0.36]: **0/10**
- mean vx: **{fmt(identified_metrics['mean_vx_m_s']['mean'], 4)} m/s**
- max calf |dq|: **{fmt(identified_metrics['max_calf_dq_abs_rad_s']['max'], 4)} rad/s**
- min distance to physical limit: **{fmt(identified_metrics['min_distance_to_limit_rad']['min'], 6)} rad**
- max contact force: **{fmt(identified_metrics['max_contact_force_n']['max'], 2)} N**
- comparison-window dq-toward-upper p95: **{fmt(reproduced['max_window_dq_p95_rad_s'], 3)} rad/s**
- comparison-window |qacc| p95: **{fmt(qacc_p95, 2)} rad/s²**
- comparison-window contact p95: **{fmt(reproduced['max_window_contact_p95_n'], 2)} N**

The single joint-friction=0.2 edge produced many violations but only 0.060 m/s
mean vx and low outward dq; it is a degenerate stuck/collapse mechanism, not the
identified MuJoCo-like overshoot mechanism.

## D2/D3 velocity overshoot diagnosis

Command scaling is not duplicated: observations use scaled commands, while the
tracking reward compares the unscaled physical command directly with base
velocity. Training commands were [0.3, 0.6] m/s and evaluation fixed 0.3 m/s.

The supported root cause is an aggressive robust-policy compromise:

- D2/D3 randomized only nonnegative passive damping/friction and included weak
  motors/latency. Nominal evaluation is therefore a low-drag, responsive edge;
  a policy compensating for randomized plants runs too fast there.
- `forward_progress` is command-independent and monotone up to 1 m/s. At a
  0.3 m/s command it continues rewarding additional speed.
- The bell-shaped tracker uses sigma=0.25; at 0.73 m/s it still returns
  **{fmt(tracking_at_073, 3)}**, so it discourages but does not hard-bound overspeed.
- D2/D3 nominal raw-target/limiter rates rose to 0.513/0.809 and 0.490/0.900,
  confirming much more aggressive actions.
- The former gate required only mean vx >=0.30, so 0.725/0.743 m/s was
  incorrectly labelled nominal PASS.

This is not evidence for a command-unit bug. Do not change reward blindly now;
future training must add a two-sided vx acceptance gate around 0.3 m/s and log
overspeed across each identified plant stratum.

## Recommended curriculum

Stage 1: nominal Isaac, preserve B750 gait, enforce vx [0.27, 0.36].

Stage 2: correlated interpolation motor [1.00,1.10], Kd scale [0.75,1.00].

Stage 3: mixture covering the MuJoCo-like region, motor [1.20,1.30], Kd scale
[0.25,0.50], anchored at (1.30,0.25); retain nominal/intermediate replay.

Stage 4: narrow jitter around the anchor, motor [1.24,1.32], Kd scale
[0.22,0.35], damping/friction only [0,0.05]. Keep weakly identified parameters
fixed until separate evidence supports changing them.

Every stage must pass 200 Hz limit checks, zero falls, and the two-sided speed
gate before advancing. This phase does not authorize a long training run.

Requires policy retraining after identification: **YES**

Requires algorithm change: **NO** (not justified before testing the targeted
curriculum with the current MAPPO architecture)

REAL LowCmd: **DISABLED**

Remaining REAL blockers:

1. `REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED`
2. `REAL_IMU TODO_VERIFY_ON_ROBOT`
3. `REAL joint sign/zero TODO_VERIFY_ON_ROBOT`
4. `REAL LowCmd state machine/watchdog TODO`

## Evidence

- `mujoco_unified_failure_windows.csv`
- `mujoco_identification_targets.json`
- `single_scan.csv` / `single_scan.json`
- `combination_scan.csv` / `combination_scan.json`
- `dynamics_distance.csv`
- `identified_validation_10x20.json`
- `recommended_curriculum.json`
"""
    (ROOT / "SIM2REAL_SYSTEM_ID_report.md").write_text(report, encoding="utf-8")

    decision = {
        "status": "PARTIAL",
        "system_identification": "SUCCEEDED",
        "source_checkpoint_sha256": single["metadata"]["checkpoint_sha256"],
        "best_identified_configuration": {
            "motor_strength_scale": 1.30,
            "kd_scale": 0.25,
            "other_parameters": "nominal",
        },
        "dynamics_distance": {
            "before_nominal": nominal["total_score"],
            "after_identified": identified_score,
            "pure_distance_optimum": distance_optimum["total_score"],
            "pure_distance_optimum_setting": distance_optimum["name"],
        },
        "reproduces_mujoco_like_calf_behavior": True,
        "b750_identified_10x20": {
            "falls": int(identified_metrics["falls"]["sum"]),
            "actual_violations_200hz": int(
                identified_metrics["actual_violations"]["sum"]
            ),
            "mean_vx_m_s": identified_metrics["mean_vx_m_s"]["mean"],
            "max_calf_dq_abs_rad_s": identified_metrics[
                "max_calf_dq_abs_rad_s"
            ]["max"],
            "min_distance_to_limit_rad": identified_metrics[
                "min_distance_to_limit_rad"
            ]["min"],
            "max_contact_force_n": identified_metrics["max_contact_force_n"][
                "max"
            ],
            "safe_speed_passes": "0/10",
        },
        "requires_policy_retraining": "YES",
        "requires_algorithm_change": "NO",
        "training_run_this_phase": "NONE",
        "real_lowcmd": "DISABLED",
        "remaining_real_blockers": [
            "REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED",
            "REAL_IMU TODO_VERIFY_ON_ROBOT",
            "REAL joint sign/zero TODO_VERIFY_ON_ROBOT",
            "REAL LowCmd state machine/watchdog TODO",
        ],
    }
    (ROOT / "final_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
