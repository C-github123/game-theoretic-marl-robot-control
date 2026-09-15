#!/usr/bin/env python3
"""Evaluate original/adapted MAPPO policies for 30/60 s in safe-target Isaac Gym."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import deque
from pathlib import Path

import isaacgym  # noqa: F401  # Must precede torch.
import numpy as np
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
from rsl_rl_marl.modules import MultiAgentActorCritic


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_statistics(values, episode_sums):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_per_step": float(np.mean(array)),
        "std_per_step": float(np.std(array)),
        "p50_per_step": float(np.percentile(array, 50)),
        "p95_per_step": float(np.percentile(array, 95)),
        "min_per_step": float(np.min(array)),
        "max_per_step": float(np.max(array)),
        "evaluation_cumulative_contribution": float(np.sum(array)),
        "episode_cumulative_contributions": [float(value) for value in episode_sums],
    }


def snapshot_frame(snapshot, step, dt):
    result = {"step": int(step), "timestamp_s": float((step + 1) * dt)}
    for name, tensor in snapshot.items():
        value = tensor[0].detach().cpu()
        if value.ndim == 0:
            result[name] = value.item()
        else:
            result[name] = value.tolist()
    return result


def main() -> None:
    args = get_args()
    checkpoint_path = Path(args.source_checkpoint).resolve(strict=True)
    output_path = Path(args.eval_out).resolve()
    label = args.eval_run_label or checkpoint_path.stem
    artifact_label = args.sim2real_label or "SIM2REAL_SAFE_FINETUNE"
    steps = args.eval_steps or 3000
    if steps < 1500:
        raise ValueError("Isaac safety evaluation requires at least 1500 policy steps (30 s)")
    margin = 0.05 if args.safe_target_margin is None else args.safe_target_margin
    if margin not in (0.02, 0.05, 0.08):
        raise ValueError("safe target margin must be 0.02, 0.05, or 0.08 rad")

    args.task = (
        "go2_mappo_sim2real_safe_b2"
        if artifact_label == "SIM2REAL_SAFE_B2"
        else "go2_mappo_sim2real_safe"
    )
    env_cfg, _ = task_registry.get_cfgs(name=args.task)
    reset_seed = 3 if args.eval_reset_seed is None else args.eval_reset_seed
    env_cfg.seed = reset_seed
    args.seed = reset_seed
    env_cfg.env.num_envs = 1
    env_cfg.env.test = False
    # Acceptance is one continuous 60 s episode, not three 20 s episodes
    # hidden behind the training time-limit reset.
    env_cfg.env.episode_length_s = steps * 0.02 + 1.0
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.commands.curriculum = False
    env_cfg.commands.ranges.lin_vel_x = [0.3, 0.3]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.sim2real_safety.margin_rad = margin
    raw_penalty_scale = (
        -0.25
        if artifact_label == "SIM2REAL_SAFE_B2"
        else 0.0
    )
    if args.raw_target_penalty_scale is not None:
        raw_penalty_scale = args.raw_target_penalty_scale
    env_cfg.rewards.scales.raw_target_violation = raw_penalty_scale
    configured_reward_scales = class_to_dict(env_cfg.rewards.scales)

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    effective_reward_scales = {
        name: float(value) for name, value in env.reward_scales.items()
    }
    # A newly constructed Isaac Gym actor is not an episode reset state.  In
    # this environment the raw construction pose can start at ground level,
    # while reset_idx() places the base at the configured 0.42 m pose and
    # initializes the joints/episode buffers.  Safety evaluation must always
    # enter through the public reset path before the first policy observation.
    # This initializes the episode; it does not discard any evaluated step.
    env.reset()
    initial_reset_applied = True
    checkpoint = torch.load(str(checkpoint_path), map_location=env.device)
    actor_critic = MultiAgentActorCritic(
        num_actor_obs=54,
        num_critic_obs=54,
        num_actions=12,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
    ).to(env.device)
    actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
    actor_critic.eval()

    totals = {
        "raw_violation_steps": 0,
        "physical_target_violation_steps": 0,
        "limiter_activation_steps": 0,
        "limiter_active_joints": 0,
        "actual_joint_limit_violation_count": 0,
        "joint_limit_proximity_steps": 0,
        "role_switch_jump_sum": 0.0,
        "role_switch_joint_count": 0,
        "inactive_square_sum": 0.0,
        "inactive_count": 0.0,
        "falls": 0,
        "critical_safety_event_count": 0,
    }
    max_raw_exceed = 0.0
    max_physical_raw_exceed = 0.0
    max_actual_exceed = 0.0
    vx = []
    tracking = []
    heights = []
    rolls = []
    pitches = []
    reward_sums = {
        name: 0.0
        for name in (
            "velocity_tracking_reward",
            "orientation_reward",
            "joint_limit_penalty",
            "joint_limit_proximity_penalty",
            "raw_target_penalty",
            "total_reward",
        )
    }
    calf_indices = [i for i, name in enumerate(env.dof_names) if "calf" in name]
    routed_calf_sum = 0.0
    routed_calf_abs_sum = 0.0
    calf_samples = 0
    raw_calf_min, raw_calf_max = float("inf"), float("-inf")
    safe_calf_min, safe_calf_max = float("inf"), float("-inf")
    actual_calf_min, actual_calf_max = float("inf"), float("-inf")
    previous_fall_state = False
    previous_critical_state = False
    command = torch.tensor([0.3, 0.0, 0.0], dtype=torch.float, device=env.device)
    reward_term_samples = {}
    current_episode_reward_sums = {}
    episode_reward_sums = []
    fall_trace_buffer = deque(maxlen=50)
    fall_events = []
    startup_frames = []
    initial_condition = {
        "phase_start": float(env.phase[0].item()),
        "initial_q": env.dof_pos[0].detach().cpu().tolist(),
        "default_q": env.default_dof_pos[0].detach().cpu().tolist(),
        "initial_last_action": env.last_actions[0].detach().cpu().tolist(),
        "initial_swing_action": env.actions_swing[0].detach().cpu().tolist(),
        "initial_stance_action": env.actions_stance[0].detach().cpu().tolist(),
        "dof_names": list(env.dof_names),
    }
    joint_groups = {
        group: [i for i, name in enumerate(env.dof_names) if group in name]
        for group in ("hip", "thigh", "calf")
    }
    group_diagnostics = {
        group: {
            "routed_action_square_sum": 0.0,
            "samples": 0,
            "raw_q_target_min": float("inf"),
            "raw_q_target_max": float("-inf"),
            "safe_q_target_min": float("inf"),
            "safe_q_target_max": float("-inf"),
            "actual_q_min": float("inf"),
            "actual_q_max": float("-inf"),
        }
        for group in joint_groups
    }
    gait_wraps = 0
    previous_phase = None
    previous_done = False

    with torch.no_grad():
        for step in range(steps):
            env.commands[0, :3] = command
            env.compute_observations()
            observations = env.get_multi_agent_observations()
            actions = actor_critic.act_inference(observations)
            _, _, _, dones, _ = env.step(actions)
            metrics = env.get_sim2real_step_metrics()
            snapshot = env.sim2real_pre_reset_snapshot
            frame = snapshot_frame(snapshot, step, float(env.dt))
            fall_trace_buffer.append(frame)
            if step < 100:
                startup_frames.append(frame)

            for name, tensor in env.mappo_step_reward_terms.items():
                value = float(tensor[0].item())
                reward_term_samples.setdefault(name, []).append(value)
                current_episode_reward_sums[name] = (
                    current_episode_reward_sums.get(name, 0.0) + value
                )
            done_state = bool(dones[0])
            if done_state:
                episode_reward_sums.append(dict(current_episode_reward_sums))
                current_episode_reward_sums = {}

            phase = float(snapshot["phase"][0].item())
            if (
                previous_phase is not None
                and not previous_done
                and previous_phase > 0.8
                and phase < 0.2
            ):
                gait_wraps += 1
            previous_phase = phase
            previous_done = done_state

            for group, indices in joint_groups.items():
                routed = snapshot["routed_action"][0, indices]
                raw_target = snapshot["raw_q_target"][0, indices]
                safe_target = snapshot["safe_q_target"][0, indices]
                actual = snapshot["actual_q"][0, indices]
                group_row = group_diagnostics[group]
                group_row["routed_action_square_sum"] += float(
                    torch.square(routed).sum().item()
                )
                group_row["samples"] += len(indices)
                for prefix, value in (
                    ("raw_q_target", raw_target),
                    ("safe_q_target", safe_target),
                    ("actual_q", actual),
                ):
                    group_row[f"{prefix}_min"] = min(
                        group_row[f"{prefix}_min"], float(value.min().item())
                    )
                    group_row[f"{prefix}_max"] = max(
                        group_row[f"{prefix}_max"], float(value.max().item())
                    )
            totals["raw_violation_steps"] += int(metrics["raw_target_violation"][0])
            totals["physical_target_violation_steps"] += int(
                metrics["physical_target_violation"][0]
            )
            totals["limiter_activation_steps"] += int(metrics["limiter_activation"][0])
            totals["limiter_active_joints"] += int(env.limiter_active[0].sum().item())
            totals["actual_joint_limit_violation_count"] += int(
                metrics["actual_joint_limit_violation_count"][0]
            )
            totals["joint_limit_proximity_steps"] += int(
                metrics["joint_limit_proximity"][0]
            )
            totals["role_switch_jump_sum"] += float(
                env.role_switch_target_jump_by_joint[0].sum().item()
            )
            totals["role_switch_joint_count"] += int(
                metrics["role_switch_joint_count"][0]
            )
            totals["inactive_square_sum"] += float(
                metrics["inactive_actor_action_square_sum"][0].item()
            )
            totals["inactive_count"] += float(
                metrics["inactive_actor_action_count"][0].item()
            )
            fall_state = bool(metrics["fall"][0])
            if fall_state and not previous_fall_state:
                totals["falls"] += 1
                fall_events.append(
                    {
                        "event_index": totals["falls"],
                        "step": step,
                        "timestamp_s": float((step + 1) * env.dt),
                        "phase": phase,
                        "base_height": frame["base_height"],
                        "roll": frame["rpy"][0],
                        "pitch": frame["rpy"][1],
                        "base_velocity": frame["base_lin_vel"],
                        "termination_contact_force_max": frame[
                            "termination_contact_force_max"
                        ],
                        "pre_fall_1s_trace": list(fall_trace_buffer),
                    }
                )
            previous_fall_state = fall_state
            critical_state = fall_state or bool(
                metrics["actual_joint_limit_violation_count"][0] > 0
            )
            if critical_state and not previous_critical_state:
                totals["critical_safety_event_count"] += 1
            previous_critical_state = critical_state
            max_raw_exceed = max(
                max_raw_exceed, float(metrics["max_raw_target_exceed"][0].item())
            )
            max_actual_exceed = max(
                max_actual_exceed,
                float(metrics["max_actual_joint_limit_exceed"][0].item()),
            )
            max_physical_raw_exceed = max(
                max_physical_raw_exceed,
                float(metrics["max_physical_target_exceed"][0].item()),
            )
            for name in reward_sums:
                reward_sums[name] += float(
                    env.sim2real_step_reward_terms[name][0].item()
                )
            routed_calf = snapshot["routed_action"][0, calf_indices]
            raw_calf = snapshot["raw_q_target"][0, calf_indices]
            safe_calf = snapshot["safe_q_target"][0, calf_indices]
            actual_calf = snapshot["actual_q"][0, calf_indices]
            routed_calf_sum += float(routed_calf.sum().item())
            routed_calf_abs_sum += float(torch.abs(routed_calf).sum().item())
            calf_samples += len(calf_indices)
            raw_calf_min = min(raw_calf_min, float(raw_calf.min().item()))
            raw_calf_max = max(raw_calf_max, float(raw_calf.max().item()))
            safe_calf_min = min(safe_calf_min, float(safe_calf.min().item()))
            safe_calf_max = max(safe_calf_max, float(safe_calf.max().item()))
            actual_calf_min = min(actual_calf_min, float(actual_calf.min().item()))
            actual_calf_max = max(actual_calf_max, float(actual_calf.max().item()))
            current_vx = float(snapshot["base_lin_vel"][0, 0].item())
            vx.append(current_vx)
            tracking.append(abs(0.3 - current_vx))
            heights.append(float(snapshot["base_height"][0].item()))
            rolls.append(float(snapshot["rpy"][0, 0].item()))
            pitches.append(float(snapshot["rpy"][0, 1].item()))

    if current_episode_reward_sums:
        episode_reward_sums.append(dict(current_episode_reward_sums))
    reward_term_statistics = {}
    for name, values in sorted(reward_term_samples.items()):
        per_episode = [episode.get(name, 0.0) for episode in episode_reward_sums]
        row = audit_statistics(values, per_episode)
        row["configured_coefficient_before_dt"] = configured_reward_scales.get(name)
        row["effective_coefficient_after_dt"] = effective_reward_scales.get(name)
        reward_term_statistics[name] = row
    for group_row in group_diagnostics.values():
        group_row["routed_action_rms"] = float(
            np.sqrt(
                group_row.pop("routed_action_square_sum")
                / max(group_row["samples"], 1)
            )
        )
    startup_audit = {
        "initial_condition": initial_condition,
        "first_2s_frames": startup_frames,
        "first_2s_limiter_activation_rate": float(
            np.mean([any(frame["limiter_active"]) for frame in startup_frames])
        ),
        "first_2s_raw_target_violation_rate": float(
            np.mean(
                [
                    any(value > 0.0 for value in frame["raw_target_exceed"])
                    for frame in startup_frames
                ]
            )
        ),
        "first_2s_role_switch_steps": int(
            sum(any(frame["role_switch_joint_mask"]) for frame in startup_frames)
        ),
        "first_2s_max_abs_routed_action": float(
            max(
                abs(value)
                for frame in startup_frames
                for value in frame["routed_action"]
            )
        ),
        "first_2s_routed_action_rms": float(
            np.sqrt(
                np.mean(
                    [
                        value * value
                        for frame in startup_frames
                        for value in frame["routed_action"]
                    ]
                )
            )
        ),
    }
    actual_tolerance = float(
        env.cfg.sim2real_safety.actual_joint_limit_tolerance_rad
    )
    for event in fall_events:
        trace = event["pre_fall_1s_trace"]
        event["diagnostic_flags"] = {
            "startup_first_2s": event["timestamp_s"] <= 2.0,
            "actual_joint_limit_in_pre_fall_window": any(
                max(frame["actual_joint_exceed"]) > actual_tolerance
                for frame in trace
            ),
            "limiter_active_fraction_pre_fall": float(
                np.mean([any(frame["limiter_active"]) for frame in trace])
            ),
            "role_switch_steps_pre_fall": int(
                sum(any(frame["role_switch_joint_mask"]) for frame in trace)
            ),
            "max_abs_vx_error_pre_fall": float(
                max(abs(0.3 - frame["base_lin_vel"][0]) for frame in trace)
            ),
        }

    hard_safety_pass = (
        totals["falls"] == 0
        and totals["actual_joint_limit_violation_count"] == 0
        and totals["critical_safety_event_count"] == 0
    )
    raw_violation_rate = totals["raw_violation_steps"] / steps
    mean_vx = float(np.mean(vx))
    quick_gate_pass = bool(
        hard_safety_pass and raw_violation_rate <= 0.005 and mean_vx >= 0.27
    )
    acceptance_pass = quick_gate_pass if steps < 3000 else hard_safety_pass
    duration_label = f"{steps * float(env.dt):.0f}S"
    summary = {
        "status": "PASS" if acceptance_pass else "FAIL",
        "label": label,
        "artifact_label": artifact_label,
        "evaluation": f"{artifact_label}_ISAAC_{duration_label}",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_iteration": int(checkpoint.get("iter", -1)),
        "command_vx": 0.3,
        "reset_seed": reset_seed,
        "initial_reset_applied": initial_reset_applied,
        "steps": steps,
        "duration_s": steps * float(env.dt),
        "margin_rad": margin,
        "limiter_mode": "smooth_limit",
        "raw_target_violation_rate": raw_violation_rate,
        "physical_target_violation_rate": totals[
            "physical_target_violation_steps"
        ] / steps,
        "limiter_activation_rate": totals["limiter_activation_steps"] / steps,
        "smooth_limiter_intervention_rate": totals[
            "limiter_activation_steps"
        ] / steps,
        "limiter_joint_fraction": totals["limiter_active_joints"] / (steps * 12.0),
        "max_raw_target_exceed": max_raw_exceed,
        "max_physical_target_exceed": max_physical_raw_exceed,
        "actual_joint_limit_violation_count": totals[
            "actual_joint_limit_violation_count"
        ],
        "max_actual_joint_limit_exceed": max_actual_exceed,
        "joint_limit_proximity_rate": totals["joint_limit_proximity_steps"] / steps,
        "role_switch_target_jump": totals["role_switch_jump_sum"]
        / max(totals["role_switch_joint_count"], 1),
        "inactive_actor_action_rms": np.sqrt(
            totals["inactive_square_sum"] / max(totals["inactive_count"], 1.0)
        ),
        "falls": totals["falls"],
        "critical_safety_event_count": totals["critical_safety_event_count"],
        "quick_gate_pass": quick_gate_pass,
        "mean_vx": mean_vx,
        "vx_tracking_error": float(np.mean(tracking)),
        "mean_base_height": float(np.mean(heights)),
        "min_base_height": float(np.min(heights)),
        "mean_abs_roll": float(np.mean(np.abs(rolls))),
        "max_abs_roll": float(np.max(np.abs(rolls))),
        "mean_abs_pitch": float(np.mean(np.abs(pitches))),
        "max_abs_pitch": float(np.max(np.abs(pitches))),
        "mean_routed_calf_action": routed_calf_sum / max(calf_samples, 1),
        "mean_abs_routed_calf_action": routed_calf_abs_sum / max(calf_samples, 1),
        "raw_calf_q_target_min": raw_calf_min,
        "raw_calf_q_target_max": raw_calf_max,
        "calf_q_target_min": safe_calf_min,
        "calf_q_target_max": safe_calf_max,
        "actual_calf_q_min": actual_calf_min,
        "actual_calf_q_max": actual_calf_max,
        "raw_target_penalty_scale": raw_penalty_scale,
        "reward_term_statistics": reward_term_statistics,
        "reward_coefficients_before_dt": configured_reward_scales,
        "reward_coefficients_after_dt": effective_reward_scales,
        "raw_penalty_implementation": {
            "formula": "mean_j(relu(raw_q_target-safe_upper)+relu(safe_lower-raw_q_target))",
            "target": "raw_q_target",
            "position_in_pipeline": "before smooth limiter",
            "nonzero_only_outside_margin_envelope": True,
            "joint_reduction": "mean over 12 actions",
            "divides_by_num_actions": True,
            "extra_dt_multiplier": float(env.dt),
            "coefficient_before_dt": raw_penalty_scale,
            "effective_coefficient_after_dt": effective_reward_scales.get(
                "raw_target_violation"
            ),
            "reward_clipping": bool(env.cfg.rewards.only_positive_rewards),
        },
        "fall_events": fall_events,
        "startup_audit": startup_audit,
        "joint_group_diagnostics": group_diagnostics,
        "gait_cycle_count": gait_wraps,
        "step_frequency_hz": gait_wraps / max(steps * float(env.dt), 1.0e-9),
        **{f"mean_{name}": value / steps for name, value in reward_sums.items()},
        "real_lowcmd": "DISABLED",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    with output_path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    compact_summary = {
        key: value
        for key, value in summary.items()
        if key not in ("reward_term_statistics", "fall_events", "startup_audit")
    }
    print(
        artifact_label + "_ISAAC_SUMMARY " + json.dumps(compact_summary, sort_keys=True)
    )
    env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
