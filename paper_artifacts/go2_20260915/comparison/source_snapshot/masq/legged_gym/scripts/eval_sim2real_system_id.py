#!/usr/bin/env python3
"""No-training B750 MuJoCo-to-Isaac targeted system identification."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import isaacgym  # noqa: F401  # Must precede torch.
import numpy as np
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.envs.go2.go2_env_sim2real_system_id import DEFAULT_SETTING
from legged_gym.utils import get_args, task_registry
from rsl_rl_marl.modules import MultiAgentActorCritic


TASK = "go2_mappo_sim2real_system_id"
DEFAULT_TARGET = Path(
    "/tmp/rough_go2_mappo_sim2real_system_id/mujoco_identification_targets.json"
)
DEFAULT_CHECKPOINT = Path(
    "/tmp/rough_go2_mappo_sim2real_safe_cont750/"
    "Sep02_10-31-42_SIM2REAL_SAFE_FINETUNE_B_safe_raw_m020_lr1e-4_s3_CONT400_750/"
    "model_750.pt"
)
FIELDS = (
    "q",
    "dq",
    "qacc",
    "q_target",
    "torque",
    "contact_force",
    "base_vx_world",
    "phase",
    "stance_weight",
    "distance_lower",
    "distance_upper",
)
FIELD = {name: index for index, name in enumerate(FIELDS)}
STAT_KEYS = ("mean", "std", "p50", "p90", "p95", "max")
PHYSICS_HZ = 200
POST_STARTUP_WARMUP_S = 2.0
COMPARISON_PRELUDE_S = 1.0
LATER_CLUSTER_PRELUDE_S = 0.1
PHYSICAL_LIMIT_TOLERANCE_RAD = 1.0e-5
SCORE_MAP = {
    "dq_error": ("dq_toward_upper_rad_s", "calf_dq_toward_upper_rad_s", 1.0),
    "qacc_error": ("qacc_abs_rad_s2", "calf_qacc_abs_rad_s2", 50.0),
    "contact_error": ("contact_force_n", "contact_force_n", 20.0),
    "limit_distance_error": (
        "upper_limit_proximity_0p6_rad",
        "upper_limit_proximity_0p6_rad",
        0.05,
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def descriptive(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"count": 0, **{name: math.nan for name in STAT_KEYS}}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def single_parameter_settings() -> list[dict]:
    # Ranges are centered on this repository's exact nominal plant:
    # Kp=20, Kd=0.5, URDF DOF damping/friction=0, friction=1, latency=0.
    ranges = {
        "motor_strength_scale": [0.80, 0.90, 1.10, 1.20],
        "torque_limit_scale": [0.85, 1.15],
        "kp_scale": [0.80, 0.90, 1.10, 1.20],
        "kd_scale": [0.60, 0.80, 1.20, 1.40],
        "joint_damping": [0.02, 0.05, 0.10, 0.20],
        "joint_friction": [0.02, 0.05, 0.10, 0.20],
        "ground_friction": [0.50, 0.70, 1.30],
        "restitution": [0.05, 0.10, 0.20],
        "base_mass_scale": [0.90, 1.10],
        "base_com_x_m": [-0.010, 0.010],
        "link_mass_scale": [0.90, 1.10],
        "control_latency_steps": [1, 2],
    }
    settings = [{**DEFAULT_SETTING, "name": "nominal"}]
    for parameter, values in ranges.items():
        for value in values:
            settings.append(
                {
                    **DEFAULT_SETTING,
                    "name": f"{parameter}={value:g}",
                    parameter: value,
                    "scan_parameter": parameter,
                    "scan_value": value,
                }
            )
    return settings


def unique_settings(settings: list[dict]) -> list[dict]:
    seen = set()
    output = []
    for setting in settings:
        key = tuple((name, setting[name]) for name in DEFAULT_SETTING if name != "name")
        if key in seen:
            continue
        seen.add(key)
        output.append(setting)
    return output


def combination_settings(single: dict) -> list[dict]:
    ranked = single["sensitivity_ranked"][:3]
    if len(ranked) < 2:
        raise RuntimeError("At least two sensitive parameters are required")
    best = {item["parameter"]: item["best_value"] for item in ranked}
    second = {item["parameter"]: item["second_best_value"] for item in ranked}
    candidates = []
    for first, second_item in itertools.combinations(ranked, 2):
        a, b = first["parameter"], second_item["parameter"]
        candidates.append(
            {
                **DEFAULT_SETTING,
                "name": f"combo:{a}={best[a]:g},{b}={best[b]:g}",
                a: best[a],
                b: best[b],
                "scan_parameter": f"{a} x {b}",
            }
        )
    top = [item["parameter"] for item in ranked]
    candidates.append(
        {
            **DEFAULT_SETTING,
            "name": "combo:" + ",".join(f"{name}={best[name]:g}" for name in top),
            **best,
            "scan_parameter": " x ".join(top),
        }
    )
    a, b = top[:2]
    candidates.extend(
        [
            {
                **DEFAULT_SETTING,
                "name": f"combo:{a}={second[a]:g},{b}={best[b]:g}",
                a: second[a],
                b: best[b],
                "scan_parameter": f"{a} x {b}",
            },
            {
                **DEFAULT_SETTING,
                "name": f"combo:{a}={best[a]:g},{b}={second[b]:g}",
                a: best[a],
                b: second[b],
                "scan_parameter": f"{a} x {b}",
            },
        ]
    )
    # Preserve the eventful edge of the scan. A pure distance ranking can
    # otherwise discard the only setting that actually enters the MuJoCo-like
    # near-limit regime (at the cost of degraded locomotion).
    eventful = sorted(
        (row for row in single["results"] if row["actual_violations"] > 0),
        key=lambda row: row["total_score"],
    )
    if eventful:
        event_setting = eventful[0]["setting"]
        event_parameter = event_setting["scan_parameter"]
        event_value = event_setting["scan_value"]
        primary = top[0]
        candidates.append(
            {
                **DEFAULT_SETTING,
                "name": f"combo:{primary}={best[primary]:g},{event_parameter}={event_value:g}",
                primary: best[primary],
                event_parameter: event_value,
                "scan_parameter": f"{primary} x {event_parameter}:event_edge",
            }
        )
        if "kd_scale" in best and primary != "kd_scale":
            kd_values = [
                row["setting"]["scan_value"]
                for row in single["results"]
                if row["setting"].get("scan_parameter") == "kd_scale"
            ]
            low_kd = min(kd_values)
            candidates.extend(
                [
                    {
                        **DEFAULT_SETTING,
                        "name": f"combo:kd_scale={low_kd:g},{event_parameter}={event_value:g}",
                        "kd_scale": low_kd,
                        event_parameter: event_value,
                        "scan_parameter": f"kd_scale x {event_parameter}:event_edge",
                    },
                    {
                        **DEFAULT_SETTING,
                        "name": f"combo:{primary}={best[primary]:g},kd_scale={low_kd:g}",
                        primary: best[primary],
                        "kd_scale": low_kd,
                        "scan_parameter": f"{primary} x kd_scale:overshoot_edge",
                    },
                ]
            )
    # Local refinement of the only non-degenerate overshoot edge found in
    # the first combination pass: motor=1.2, Kd=0.6 retained locomotion while
    # reducing the physical-limit distance to 0.0588 rad. This 3x3 grid is
    # intentionally local and remains far smaller than a brute-force sweep.
    for motor_scale in (1.20, 1.25, 1.30):
        for kd_scale in (0.40, 0.50, 0.60):
            candidates.append(
                {
                    **DEFAULT_SETTING,
                    "name": (
                        f"refine:motor_strength_scale={motor_scale:g},"
                        f"kd_scale={kd_scale:g}"
                    ),
                    "motor_strength_scale": motor_scale,
                    "kd_scale": kd_scale,
                    "scan_parameter": "motor_strength_scale x kd_scale:local_refine",
                }
            )
    for motor_scale, kd_scale in ((1.25, 0.30), (1.30, 0.30), (1.30, 0.25)):
        candidates.append(
            {
                **DEFAULT_SETTING,
                "name": (
                    f"edge:motor_strength_scale={motor_scale:g},"
                    f"kd_scale={kd_scale:g}"
                ),
                "motor_strength_scale": motor_scale,
                "kd_scale": kd_scale,
                "scan_parameter": "motor_strength_scale x kd_scale:boundary_followup",
            }
        )
    return unique_settings(candidates)


def load_policy(checkpoint_path: Path, device) -> tuple[dict, MultiAgentActorCritic]:
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    actor_critic = MultiAgentActorCritic(
        num_actor_obs=54,
        num_critic_obs=54,
        num_actions=12,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
    ).to(device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
    actor_critic.eval()
    return checkpoint, actor_critic


def configure(args, settings: list[dict], steps: int, deterministic_reset: bool):
    args.task = TASK
    args.seed = 3 if args.eval_reset_seed is None else args.eval_reset_seed
    env_cfg, _ = task_registry.get_cfgs(name=TASK)
    env_cfg.seed = args.seed
    env_cfg.env.num_envs = len(settings)
    env_cfg.env.test = False
    env_cfg.env.episode_length_s = steps * 0.02 + 1.0
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    env_cfg.commands.curriculum = False
    env_cfg.commands.heading_command = False
    env_cfg.commands.ranges.lin_vel_x = [0.3, 0.3]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.system_id.settings = settings
    env_cfg.system_id.deterministic_reset = deterministic_reset
    return env_cfg


def choose_comparison_window(samples: np.ndarray, env_id: int) -> tuple[int, np.ndarray]:
    # samples: [physics_step, env, calf, field]
    env_samples = samples[:, env_id]
    distance_upper = env_samples[:, :, FIELD["distance_upper"]]
    distance_lower = env_samples[:, :, FIELD["distance_lower"]]
    nearest = np.minimum(distance_upper, distance_lower)
    warmup = int(POST_STARTUP_WARMUP_S * PHYSICS_HZ)
    penetration_by_calf = np.maximum(-nearest[warmup:], 0.0).max(axis=0)
    if float(penetration_by_calf.max()) > 0.0:
        calf_id = int(np.argmax(penetration_by_calf))
        violations = np.flatnonzero(nearest[warmup:, calf_id] < 0.0) + warmup
        split_points = np.flatnonzero(np.diff(violations) > int(0.05 * PHYSICS_HZ)) + 1
        clusters = np.split(violations, split_points)
        segments = []
        for cluster_id, cluster in enumerate(clusters):
            prelude = COMPARISON_PRELUDE_S if cluster_id == 0 else LATER_CLUSTER_PRELUDE_S
            start = max(warmup, int(cluster[0]) - int(prelude * PHYSICS_HZ))
            end = int(cluster[-1]) + 1
            segments.append(env_samples[start:end, calf_id])
        window = np.concatenate(segments, axis=0)
    else:
        first_eligible = warmup + int(COMPARISON_PRELUDE_S * PHYSICS_HZ)
        eligible = distance_upper[first_eligible:]
        calf_id = int(np.unravel_index(np.argmin(eligible), eligible.shape)[1])
        closest_step = int(np.argmin(distance_upper[first_eligible:, calf_id])) + first_eligible
        start = closest_step - int(COMPARISON_PRELUDE_S * PHYSICS_HZ) + 1
        end = closest_step + 1
        window = env_samples[start:end, calf_id]
    return calf_id, window


def window_statistics(window: np.ndarray) -> dict:
    dq = window[:, FIELD["dq"]]
    qacc = window[:, FIELD["qacc"]]
    torque = window[:, FIELD["torque"]]
    contact = np.maximum(window[:, FIELD["contact_force"]], 0.0)
    distance_lower = window[:, FIELD["distance_lower"]]
    distance_upper = window[:, FIELD["distance_upper"]]
    distance_nearest = np.minimum(distance_lower, distance_upper)
    stance = window[:, FIELD["stance_weight"]] >= 0.5
    loaded_stance = stance & (contact > 1.0)
    output = {
        "calf_q_rad": descriptive(window[:, FIELD["q"]]),
        "calf_dq_rad_s": descriptive(dq),
        "dq_toward_upper_rad_s": descriptive(np.maximum(dq, 0.0)),
        "calf_qacc_rad_s2": descriptive(qacc),
        "qacc_abs_rad_s2": descriptive(np.abs(qacc)),
        "q_target_rad": descriptive(window[:, FIELD["q_target"]]),
        "applied_torque_nm": descriptive(torque),
        "applied_torque_abs_nm": descriptive(np.abs(torque)),
        "contact_force_n": descriptive(contact),
        "distance_to_limit_rad": descriptive(distance_nearest),
        "distance_to_upper_rad": descriptive(distance_upper),
        "upper_limit_proximity_0p6_rad": descriptive(
            np.maximum(0.6 - distance_upper, 0.0)
        ),
        "base_vx_m_s": descriptive(window[:, FIELD["base_vx_world"]]),
        "stance_impact": {
            "count": int(loaded_stance.sum()),
            "contact_force_n": descriptive(contact[loaded_stance]),
            "calf_qacc_abs_rad_s2": descriptive(np.abs(qacc[loaded_stance])),
            "calf_dq_toward_upper_rad_s": descriptive(
                np.maximum(dq[loaded_stance], 0.0)
            ),
        },
    }
    return output


def normalized_error(observed: dict, target: dict, floor: float) -> float:
    target_values = np.asarray([target[key] for key in STAT_KEYS], dtype=float)
    observed_values = np.asarray([observed[key] for key in STAT_KEYS], dtype=float)
    scale = max(float(np.nanmax(np.abs(target_values))), float(target["std"]), floor)
    return float(np.nanmean(np.abs(observed_values - target_values) / scale))


def score_statistics(statistics: dict, target: dict) -> dict[str, float]:
    scores = {}
    for output_name, (observed_name, target_name, floor) in SCORE_MAP.items():
        scores[output_name] = normalized_error(
            statistics[observed_name], target[target_name], floor
        )
    scores["total_score"] = float(np.mean(list(scores.values())))
    return scores


def plant_audit(env) -> dict:
    nominal = 0
    return {
        "simulation_dt_s": float(env.cfg.sim.dt),
        "policy_dt_s": float(env.dt),
        "control_decimation": int(env.cfg.control.decimation),
        "controller_kp": float(env.p_gains[0]),
        "controller_kd": float(env.d_gains[0]),
        "calf_torque_limit_nm": float(
            env.torque_limits[[i for i, name in enumerate(env.dof_names) if "calf" in name][0]]
        ),
        "physical_calf_limits_rad": {
            "lower": float(env.physical_dof_pos_limits[2, 0]),
            "upper": float(env.physical_dof_pos_limits[2, 1]),
        },
        "nominal_joint_damping": float(env.system_id_joint_damping[nominal, 0]),
        "nominal_joint_friction": float(env.system_id_joint_friction[nominal, 0]),
        "nominal_ground_friction": float(env.system_id_ground_friction[nominal]),
        "nominal_restitution": float(env.system_id_restitution[nominal]),
        "nominal_base_mass_kg": float(env.system_id_base_mass_kg[nominal]),
        "nominal_base_com_m": env.system_id_base_com_m[nominal].tolist(),
        "nominal_total_nonbase_mass_kg": float(
            env.system_id_total_link_mass_kg[nominal]
        ),
        "parameter_effects": {
            "motor_strength": "directly scales PD torque before actuator clipping; affects qacc and dq",
            "torque_scale": "directly changes actuator clipping; active only when requested torque saturates",
            "Kp": "direct position-error-to-torque gain; affects qacc, dq, and target response",
            "Kd": "direct velocity damping in commanded torque; affects calf dq and overshoot",
            "joint_damping": "PhysX passive viscous damping; directly opposes dq and changes qacc",
            "joint_friction": "PhysX passive joint friction; directly changes low-speed torque/qacc response",
            "ground_friction": "changes tangential contact impulse and stance loading; indirectly changes calf qacc/dq",
            "restitution": "changes normal impact impulse; directly changes contact peak and impact qacc",
            "base_mass": "changes system inertia and stance load; couples into contact force and joint qacc",
            "COM": "changes leg load distribution and contact moment; couples into stance impact",
            "link_mass": "changes limb inertia; directly changes torque-to-qacc response",
            "control_latency": "delays policy target by whole 20 ms steps; changes target/torque phase and overshoot",
            "action_delay": "implemented by control_latency_steps; 0/1/2 policy-step history is exact",
        },
    }


def run_rollout(args, settings: list[dict], steps: int, deterministic_reset: bool):
    env_cfg = configure(args, settings, steps, deterministic_reset)
    env, _ = task_registry.make_env(name=TASK, args=args, env_cfg=env_cfg)
    env.reset()
    checkpoint_path = Path(args.source_checkpoint or DEFAULT_CHECKPOINT).resolve(strict=True)
    checkpoint, actor_critic = load_policy(checkpoint_path, env.device)
    command = torch.tensor([0.3, 0.0, 0.0], device=env.device).repeat(len(settings), 1)
    policy_counts = {
        name: torch.zeros(len(settings), dtype=torch.float64, device=env.device)
        for name in ("falls", "actual_violations", "vx_sum")
    }
    env.start_system_id_capture()
    with torch.no_grad():
        for _ in range(steps):
            env.commands[:, :3] = command
            env.compute_observations()
            actions = actor_critic.act_inference(env.get_multi_agent_observations())
            env.step(actions)
            snapshot = env.sim2real_pre_reset_snapshot
            policy_counts["falls"] += snapshot["fall"].double()
            policy_counts["actual_violations"] += snapshot[
                "actual_joint_exceed"
            ].gt(float(env.cfg.sim2real_safety.actual_joint_limit_tolerance_rad)).sum(1).double()
            policy_counts["vx_sum"] += snapshot["base_lin_vel"][:, 0].double()
    env.stop_system_id_capture()
    samples = torch.stack(env._system_id_samples).numpy()
    counts = {name: values.cpu().numpy() for name, values in policy_counts.items()}
    audit = plant_audit(env)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_iteration": int(checkpoint.get("iter", -1)),
        "seed": int(args.seed),
        "policy_steps": steps,
        "physics_steps": int(samples.shape[0]),
        "duration_s": steps * float(env.dt),
        "command_vx_m_s": 0.3,
        "deterministic_reset": deterministic_reset,
    }
    env.gym.destroy_sim(env.sim)
    return samples, counts, audit, metadata


def result_rows(
    samples: np.ndarray,
    counts: dict,
    settings: list[dict],
    target: dict,
    steps: int,
) -> list[dict]:
    calf_names = ("FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint")
    rows = []
    for env_id, setting in enumerate(settings):
        calf_id, window = choose_comparison_window(samples, env_id)
        statistics = window_statistics(window)
        score = score_statistics(statistics, target)
        all_calf = samples[:, env_id]
        nearest = np.minimum(
            all_calf[:, :, FIELD["distance_lower"]],
            all_calf[:, :, FIELD["distance_upper"]],
        )
        row = {
            "name": setting["name"],
            "setting": setting,
            "selected_calf": calf_names[calf_id],
            "comparison_window_samples": int(window.shape[0]),
            **score,
            "falls": int(counts["falls"][env_id]),
            # The primary count is physics-rate. A policy-rate snapshot can
            # miss a 5 ms crossing that recovers before the 20 ms control
            # boundary, which is exactly the overshoot being identified.
            "actual_violations": int(
                (nearest < -PHYSICAL_LIMIT_TOLERANCE_RAD).sum()
            ),
            "actual_violation_physics_steps": int(
                np.any(nearest < -PHYSICAL_LIMIT_TOLERANCE_RAD, axis=1).sum()
            ),
            "policy_observation_violation_samples": int(
                counts["actual_violations"][env_id]
            ),
            "mean_vx_m_s": float(counts["vx_sum"][env_id] / steps),
            "max_calf_dq_abs_rad_s": float(
                np.abs(all_calf[:, :, FIELD["dq"]]).max()
            ),
            "max_calf_dq_toward_upper_rad_s": float(
                np.maximum(all_calf[:, :, FIELD["dq"]], 0.0).max()
            ),
            "min_distance_to_limit_rad": float(nearest.min()),
            "max_contact_force_n": float(
                all_calf[:, :, FIELD["contact_force"]].max()
            ),
            "statistics": statistics,
        }
        rows.append(row)
    return rows


def sensitivity_summary(rows: list[dict]) -> list[dict]:
    nominal_score = next(row["total_score"] for row in rows if row["name"] == "nominal")
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        parameter = row["setting"].get("scan_parameter")
        if parameter:
            grouped.setdefault(parameter, []).append(row)
    summary = []
    for parameter, parameter_rows in grouped.items():
        ordered = sorted(parameter_rows, key=lambda row: row["total_score"])
        all_scores = [nominal_score] + [row["total_score"] for row in parameter_rows]
        summary.append(
            {
                "parameter": parameter,
                "score_span": float(max(all_scores) - min(all_scores)),
                "best_value": ordered[0]["setting"]["scan_value"],
                "best_score": ordered[0]["total_score"],
                "best_improvement_from_nominal": nominal_score - ordered[0]["total_score"],
                "second_best_value": ordered[min(1, len(ordered) - 1)]["setting"][
                    "scan_value"
                ],
                "values": [
                    {
                        "value": row["setting"]["scan_value"],
                        "total_score": row["total_score"],
                    }
                    for row in sorted(
                        parameter_rows, key=lambda row: row["setting"]["scan_value"]
                    )
                ],
            }
        )
    return sorted(summary, key=lambda item: item["score_span"], reverse=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    flat_rows = []
    for row in rows:
        flat = {key: value for key, value in row.items() if key not in ("setting", "statistics")}
        flat.update(
            {
                f"setting_{key}": value
                for key, value in row["setting"].items()
                if key not in ("name", "scan_parameter", "scan_value")
            }
        )
        flat_rows.append(flat)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)


def validation_summary(rows: list[dict], candidates: list[dict], target: dict) -> list[dict]:
    summaries = []
    for candidate_id, candidate in enumerate(candidates):
        group = rows[candidate_id * 10 : (candidate_id + 1) * 10]
        aggregate = {}
        for metric in (
            "falls",
            "actual_violations",
            "mean_vx_m_s",
            "max_calf_dq_abs_rad_s",
            "max_calf_dq_toward_upper_rad_s",
            "min_distance_to_limit_rad",
            "max_contact_force_n",
            "total_score",
        ):
            values = [row[metric] for row in group]
            aggregate[metric] = {
                "sum": float(sum(values)),
                "mean": float(np.mean(values)),
                "min": float(min(values)),
                "max": float(max(values)),
            }
        q95 = max(row["statistics"]["dq_toward_upper_rad_s"]["p95"] for row in group)
        contact95 = max(row["statistics"]["contact_force_n"]["p95"] for row in group)
        reproduced = (
            aggregate["actual_violations"]["sum"] > 0
            and q95 >= 0.5 * target["calf_dq_toward_upper_rad_s"]["p95"]
            and contact95 >= 0.5 * target["contact_force_n"]["p95"]
        )
        summaries.append(
            {
                "candidate": candidate,
                "episodes": 10,
                "duration_s_each": 20.0,
                "metrics": aggregate,
                "max_window_dq_p95_rad_s": q95,
                "max_window_contact_p95_n": contact95,
                "reproduces_mujoco_like_calf_behavior": reproduced,
                "episode_rows": group,
            }
        )
    return summaries


def main() -> None:
    args = get_args()
    phase = (args.eval_scenario or "single").lower()
    if phase not in ("single", "combo", "validate"):
        raise ValueError("--eval-scenario must be single, combo, or validate")
    output_dir = Path(args.eval_out or "/tmp/rough_go2_mappo_sim2real_system_id")
    output_dir.mkdir(parents=True, exist_ok=True)
    target_document = json.loads(DEFAULT_TARGET.read_text(encoding="utf-8"))
    target = target_document["primary_target"]

    if phase == "single":
        settings = single_parameter_settings()
        steps = args.eval_steps or 1000
        deterministic_reset = True
    elif phase == "combo":
        single = json.loads((output_dir / "single_scan.json").read_text(encoding="utf-8"))
        settings = combination_settings(single)
        steps = args.eval_steps or 1000
        deterministic_reset = True
    else:
        single = json.loads((output_dir / "single_scan.json").read_text(encoding="utf-8"))
        combo = json.loads((output_dir / "combination_scan.json").read_text(encoding="utf-8"))
        pool = sorted(
            single["results"] + combo["results"], key=lambda row: row["total_score"]
        )
        best_total = pool[0]["setting"]
        healthy = [
            row
            for row in pool
            if row["falls"] == 0
            and row["actual_violations"] == 0
            and 0.20 <= row["mean_vx_m_s"] <= 0.50
        ]
        closest_healthy = min(
            healthy, key=lambda row: row["min_distance_to_limit_rad"]
        )["setting"]
        eventful = [row for row in pool if row["actual_violations"] > 0]
        selected = [best_total, closest_healthy]
        selected += [eventful[0]["setting"]] if eventful else []
        candidates = unique_settings(selected)
        if len(candidates) < 3:
            candidates = unique_settings(
                candidates + [row["setting"] for row in pool]
            )[:3]
        settings = []
        for candidate in candidates:
            for trial in range(10):
                settings.append({**candidate, "name": f"{candidate['name']}:trial{trial + 1}"})
        steps = args.eval_steps or 1000
        deterministic_reset = False

    samples, counts, audit, metadata = run_rollout(
        args, settings, steps, deterministic_reset
    )
    rows = result_rows(samples, counts, settings, target, steps)
    document = {
        "phase": phase,
        "metadata": metadata,
        "mujoco_target_file": str(DEFAULT_TARGET),
        "mujoco_target": target,
        "plant_audit": audit,
        "results": rows,
        "real_lowcmd": "DISABLED",
    }
    if phase == "single":
        document["sensitivity_ranked"] = sensitivity_summary(rows)
        output_json = output_dir / "single_scan.json"
        output_csv = output_dir / "single_scan.csv"
    elif phase == "combo":
        output_json = output_dir / "combination_scan.json"
        output_csv = output_dir / "combination_scan.csv"
    else:
        summaries = validation_summary(rows, candidates, target)
        document["candidates"] = candidates
        document["validation"] = summaries
        document["identified_reproduces_mujoco"] = any(
            item["reproduces_mujoco_like_calf_behavior"] for item in summaries
        )
        output_json = output_dir / "identified_validation_10x20.json"
        output_csv = output_dir / "identified_validation_episode_rows.csv"
    output_json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    write_csv(output_csv, rows)
    print(
        "SIM2REAL_SYSTEM_ID "
        + json.dumps(
            {
                "phase": phase,
                "output": str(output_json),
                "settings": len(settings),
                "best_score": min(row["total_score"] for row in rows),
                "best_setting": min(rows, key=lambda row: row["total_score"])["name"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
