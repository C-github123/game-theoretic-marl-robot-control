#!/usr/bin/env python3
"""Vectorized Isaac evaluation for B750 and dynamics-robust D1/D2/D3."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import isaacgym  # noqa: F401  # Must precede torch.
import numpy as np
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
from rsl_rl_marl.modules import MultiAgentActorCritic


TASK_BY_LABEL = {
    "B750": "go2_mappo_sim2real_dynamics_robust_d1",
    "D1": "go2_mappo_sim2real_dynamics_robust_d1",
    "D2": "go2_mappo_sim2real_dynamics_robust_d2",
    "D3": "go2_mappo_sim2real_dynamics_robust_d3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_range(value):
    tensor = torch.as_tensor(value).detach().cpu().float()
    return {"min": float(tensor.min()), "max": float(tensor.max())}


def configure(args):
    label = (args.eval_run_label or "").upper()
    if label not in TASK_BY_LABEL:
        raise ValueError("--eval-run-label must be B750, D1, D2, or D3")
    scenario = (args.eval_scenario or "nominal").lower()
    if scenario not in ("nominal", "randomized", "metric_only"):
        raise ValueError(
            "--eval-scenario must be nominal, randomized, or metric_only"
        )
    num_envs = args.eval_num_envs or (20 if scenario == "randomized" else 10)
    steps = args.eval_steps or 1500
    if num_envs <= 0 or steps <= 0:
        raise ValueError("evaluation environment and step counts must be positive")
    args.task = TASK_BY_LABEL[label]
    reset_seed = 3 if args.eval_reset_seed is None else args.eval_reset_seed
    args.seed = reset_seed
    env_cfg, _ = task_registry.get_cfgs(name=args.task)
    env_cfg.seed = reset_seed
    env_cfg.env.num_envs = num_envs
    env_cfg.env.test = False
    env_cfg.env.episode_length_s = steps * 0.02 + 1.0
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    env_cfg.commands.curriculum = False
    env_cfg.commands.ranges.lin_vel_x = [0.3, 0.3]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.commands.heading_command = False
    env_cfg.sim2real_safety.margin_rad = 0.02

    if label == "B750" or scenario == "metric_only":
        # Metric-only validation must not change policy behavior or reward.
        env_cfg.rewards.scales.dynamic_joint_safety = 0.0
        env_cfg.sim2real_safety.dynamic_joint_safety_penalty_scale = 0.0

    if scenario in ("nominal", "metric_only"):
        env_cfg.noise.add_noise = False
        env_cfg.domain_rand.randomize_friction = False
        env_cfg.domain_rand.randomize_base_mass = False
        env_cfg.domain_rand.push_robots = False
        env_cfg.domain_rand.dynamics_robust_randomization = False
    else:
        # Keep each candidate's exact training-time settings. D1/B750 retain
        # Candidate-B friction/noise/push; D2/D3 additionally enable the new
        # plant/control randomizations declared in their task configuration.
        env_cfg.noise.add_noise = True

    return label, scenario, num_envs, steps, reset_seed, env_cfg


def main() -> None:
    args = get_args()
    if not args.source_checkpoint or not args.eval_out:
        raise ValueError("--source-checkpoint and --eval-out are required")
    checkpoint_path = Path(args.source_checkpoint).resolve(strict=True)
    output_path = Path(args.eval_out).resolve()
    label, scenario, num_envs, steps, reset_seed, env_cfg = configure(args)
    configured_domain_rand = class_to_dict(env_cfg.domain_rand)
    configured_noise = class_to_dict(env_cfg.noise)
    configured_reward_scales = class_to_dict(env_cfg.rewards.scales)

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    observations, _ = env.reset()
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

    friction_samples = (
        tensor_range(env.friction_coeffs)
        if hasattr(env, "friction_coeffs")
        else None
    )
    randomization_samples = {
        "friction": friction_samples,
        "base_mass_offset_kg": (
            tensor_range(env.base_mass_offset_samples)
            if hasattr(env, "base_mass_offset_samples")
            else None
        ),
        "base_com_offset_m": (
            {
                axis: tensor_range(env.base_com_offset_samples[:, index])
                for index, axis in enumerate(("x", "y", "z"))
            }
            if hasattr(env, "base_com_offset_samples")
            else None
        ),
        "motor_strength_scale": tensor_range(env.motor_strength_scale),
        "kp_scale": tensor_range(env.kp_scale),
        "kd_scale": tensor_range(env.kd_scale),
        "control_latency_steps": tensor_range(env.control_latency),
    }

    counts = {
        name: torch.zeros(num_envs, dtype=torch.float64, device=env.device)
        for name in (
            "falls",
            "actual_violations",
            "raw_violation_steps",
            "physical_target_violation_steps",
            "limiter_steps",
            "dynamic_unsafe_steps",
            "dynamic_penalty_steps",
            "vx_sum",
            "dynamic_reward_sum",
        )
    }
    minimum_dynamic_margin = torch.full(
        (num_envs,), float("inf"), dtype=torch.float64, device=env.device
    )
    max_actual_exceed = torch.zeros(
        num_envs, dtype=torch.float64, device=env.device
    )
    max_raw_exceed = torch.zeros(
        num_envs, dtype=torch.float64, device=env.device
    )
    command = torch.tensor(
        [0.3, 0.0, 0.0], dtype=torch.float, device=env.device
    ).repeat(num_envs, 1)

    with torch.no_grad():
        for _ in range(steps):
            env.commands[:, :3] = command
            env.compute_observations()
            observations = env.get_multi_agent_observations()
            actions = actor_critic.act_inference(observations)
            env.step(actions)
            snapshot = env.sim2real_pre_reset_snapshot

            counts["falls"] += snapshot["fall"].double()
            counts["actual_violations"] += snapshot["actual_joint_exceed"].gt(
                float(env.cfg.sim2real_safety.actual_joint_limit_tolerance_rad)
            ).sum(dim=1).double()
            counts["raw_violation_steps"] += snapshot["raw_target_exceed"].gt(
                0.0
            ).any(dim=1).double()
            counts["physical_target_violation_steps"] += snapshot[
                "physical_target_exceed"
            ].gt(0.0).any(dim=1).double()
            counts["limiter_steps"] += snapshot["limiter_active"].any(
                dim=1
            ).double()
            counts["dynamic_unsafe_steps"] += snapshot[
                "dynamic_unsafe_joint"
            ].any(
                dim=1
            ).double()
            counts["dynamic_penalty_steps"] += snapshot[
                "dynamic_penalty_active"
            ].any(dim=1).double()
            counts["vx_sum"] += snapshot["base_lin_vel"][:, 0].double()
            dynamic_reward = env.mappo_step_reward_terms.get(
                "dynamic_joint_safety"
            )
            if dynamic_reward is not None:
                counts["dynamic_reward_sum"] += dynamic_reward.double()
            minimum_dynamic_margin = torch.minimum(
                minimum_dynamic_margin,
                snapshot["dynamic_safety_margin"].min(dim=1).values.double(),
            )
            max_actual_exceed = torch.maximum(
                max_actual_exceed,
                snapshot["actual_joint_exceed"].max(dim=1).values.double(),
            )
            max_raw_exceed = torch.maximum(
                max_raw_exceed,
                snapshot["raw_target_exceed"].max(dim=1).values.double(),
            )

    counts = {name: value.cpu() for name, value in counts.items()}
    minimum_dynamic_margin = minimum_dynamic_margin.cpu()
    max_actual_exceed = max_actual_exceed.cpu()
    max_raw_exceed = max_raw_exceed.cpu()

    episode_rows = []
    successes = 0
    for env_id in range(num_envs):
        mean_vx = float(counts["vx_sum"][env_id] / steps)
        falls = int(counts["falls"][env_id])
        actual = int(counts["actual_violations"][env_id])
        success = falls == 0 and actual == 0 and mean_vx >= 0.30
        successes += int(success)
        episode_rows.append(
            {
                "episode": env_id,
                "success": success,
                "falls": falls,
                "actual_joint_limit_violation_count": actual,
                "mean_vx": mean_vx,
                "raw_target_violation_rate": float(
                    counts["raw_violation_steps"][env_id] / steps
                ),
                "physical_target_violation_rate": float(
                    counts["physical_target_violation_steps"][env_id] / steps
                ),
                "limiter_activation_rate": float(
                    counts["limiter_steps"][env_id] / steps
                ),
                "dynamic_unsafe_event_rate": float(
                    counts["dynamic_unsafe_steps"][env_id] / steps
                ),
                "dynamic_penalty_proximity_rate": float(
                    counts["dynamic_penalty_steps"][env_id] / steps
                ),
                "minimum_dynamic_safety_margin": float(
                    minimum_dynamic_margin[env_id]
                ),
                "mean_dynamic_reward_contribution": float(
                    counts["dynamic_reward_sum"][env_id] / steps
                ),
                "max_actual_joint_limit_exceed": float(
                    max_actual_exceed[env_id]
                ),
                "max_raw_target_exceed": float(max_raw_exceed[env_id]),
            }
        )

    mean_vx = float(counts["vx_sum"].sum() / (steps * num_envs))
    pass_gate = successes == num_envs
    summary = {
        "status": "PASS" if pass_gate else "FAIL",
        "label": label,
        "scenario": scenario,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_iteration": int(checkpoint.get("iter", -1)),
        "task": args.task,
        "seed": reset_seed,
        "num_episodes": num_envs,
        "steps_per_episode": steps,
        "duration_s_per_episode": steps * float(env.dt),
        "command_vx": 0.3,
        "success_definition": "falls==0 and actual_violations==0 and mean_vx>=0.30",
        "success_count": successes,
        "success_rate": successes / num_envs,
        "falls": int(counts["falls"].sum()),
        "actual_joint_limit_violation_count": int(
            counts["actual_violations"].sum()
        ),
        "mean_vx": mean_vx,
        "raw_target_violation_rate": float(
            counts["raw_violation_steps"].sum() / (steps * num_envs)
        ),
        "physical_target_violation_rate": float(
            counts["physical_target_violation_steps"].sum()
            / (steps * num_envs)
        ),
        "limiter_activation_rate": float(
            counts["limiter_steps"].sum() / (steps * num_envs)
        ),
        "dynamic_unsafe_event_rate": float(
            counts["dynamic_unsafe_steps"].sum() / (steps * num_envs)
        ),
        "dynamic_penalty_proximity_rate": float(
            counts["dynamic_penalty_steps"].sum() / (steps * num_envs)
        ),
        "minimum_dynamic_safety_margin": float(minimum_dynamic_margin.min()),
        "mean_dynamic_reward_contribution": float(
            counts["dynamic_reward_sum"].sum() / (steps * num_envs)
        ),
        "max_actual_joint_limit_exceed": float(max_actual_exceed.max()),
        "max_raw_target_exceed": float(max_raw_exceed.max()),
        "configured_domain_randomization": configured_domain_rand,
        "configured_observation_noise": configured_noise,
        "configured_reward_scales_before_dt": configured_reward_scales,
        "randomization_samples": randomization_samples,
        "episodes": episode_rows,
        "real_lowcmd": "DISABLED",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with output_path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episode_rows[0].keys()))
        writer.writeheader()
        writer.writerows(episode_rows)
    compact = {
        key: summary[key]
        for key in (
            "status",
            "label",
            "scenario",
            "checkpoint_sha256",
            "success_count",
            "num_episodes",
            "falls",
            "actual_joint_limit_violation_count",
            "mean_vx",
            "raw_target_violation_rate",
            "limiter_activation_rate",
            "dynamic_unsafe_event_rate",
            "minimum_dynamic_safety_margin",
        )
    }
    print("SIM2REAL_DYNAMICS_ROBUST_ISAAC " + json.dumps(compact, sort_keys=True))
    env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
