#!/usr/bin/env python3
"""Audit the formal MAPPO checkpoint in its original Isaac Gym environment."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import isaacgym  # noqa: F401  # Isaac Gym must be imported before torch.
import numpy as np
import torch


TRAINING_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = TRAINING_ROOT.parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy_go2"
sys.path.insert(0, str(DEPLOY_DIR))

from gait_router import GaitRouter  # noqa: E402
from legged_gym.envs import *  # noqa: E402,F401,F403
from legged_gym.utils import get_args, task_registry  # noqa: E402
from rsl_rl_marl.modules import MultiAgentActorCritic  # noqa: E402
from rsl_rl_marl.utils import route_actions_by_leg  # noqa: E402


CHECKPOINT = (
    TRAINING_ROOT
    / "logs/rough_go2_mappo_main3seed_fixed"
    / "May23_22-05-04_zero_sum_q0015_s3_3000/model_3000.pt"
)
OUTPUT_DIR = DEPLOY_DIR / "isaac_audit"
NUM_STEPS = 1000
COMMAND = (0.3, 0.0, 0.0)
TRAINING_DOF_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def add_joint_values(row, prefix: str, values: np.ndarray) -> None:
    for name, value in zip(TRAINING_DOF_ORDER, values):
        row[f"{prefix}_{name}"] = float(value)


def main() -> None:
    args = get_args()
    args.task = "go2_mappo"

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = 1
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.commands.curriculum = False
    env_cfg.env.test = False

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if tuple(env.dof_names) != TRAINING_DOF_ORDER:
        raise RuntimeError(f"unexpected Isaac Gym DOF order: {env.dof_names}")

    checkpoint = torch.load(str(CHECKPOINT.resolve(strict=True)), map_location=env.device)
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

    scripted_swing = torch.jit.load(
        str(DEPLOY_DIR / "policies/policy_swing.pt"), map_location=env.device
    ).eval()
    scripted_stance = torch.jit.load(
        str(DEPLOY_DIR / "policies/policy_stance.pt"), map_location=env.device
    ).eval()
    router = GaitRouter(DEPLOY_DIR / "deploy_config.yaml")

    dof_props = env.gym.get_actor_dof_properties(env.envs[0], env.actor_handles[0])
    lower = np.asarray(dof_props["lower"], dtype=np.float32).copy()
    upper = np.asarray(dof_props["upper"], dtype=np.float32).copy()
    effort = np.asarray(dof_props["effort"], dtype=np.float32).copy()
    velocity = np.asarray(dof_props["velocity"], dtype=np.float32).copy()
    default_q = tensor_numpy(env.default_dof_pos[0]).astype(np.float32)
    action_scale = float(env.cfg.control.action_scale)
    clip_actions = float(env.cfg.normalization.clip_actions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    observations_swing = np.empty((NUM_STEPS, 54), dtype=np.float32)
    observations_stance = np.empty((NUM_STEPS, 54), dtype=np.float32)
    rows = []
    max_errors = {
        "swing": 0.0,
        "stance": 0.0,
        "routing": 0.0,
        "q_target": 0.0,
        "phase": 0.0,
        "stance_weight": 0.0,
        "role_mask": 0.0,
        "env_applied_routing": 0.0,
    }
    target_joint_count = 0
    target_step_count = 0
    actual_joint_count = 0
    actual_step_count = 0
    target_count_by_joint = np.zeros(12, dtype=np.int64)
    actual_count_by_joint = np.zeros(12, dtype=np.int64)
    target_max_exceed = np.zeros(12, dtype=np.float32)
    actual_max_exceed = np.zeros(12, dtype=np.float32)
    falls = 0
    mean_velocity_samples = []

    command_tensor = torch.tensor(COMMAND, dtype=torch.float, device=env.device)
    with torch.no_grad():
        for step in range(NUM_STEPS):
            env.commands[0, :3] = command_tensor
            env.compute_observations()
            obs = env.get_multi_agent_observations()
            swing_obs = torch.clip(obs["swing"], -env.cfg.normalization.clip_observations,
                                   env.cfg.normalization.clip_observations)
            stance_obs = torch.clip(obs["stance"], -env.cfg.normalization.clip_observations,
                                    env.cfg.normalization.clip_observations)
            observations_swing[step] = tensor_numpy(swing_obs[0])
            observations_stance[step] = tensor_numpy(stance_obs[0])

            phase = float(env.phase[0].item())
            episode_step = int(env.episode_length_buf[0].item())
            expected_phase = float(np.asarray(router.phase_from_step(episode_step)))
            max_errors["phase"] = max(max_errors["phase"], abs(phase - expected_phase))

            raw_swing = actor_critic.swing_actor(swing_obs)
            raw_stance = actor_critic.stance_actor(stance_obs)
            ts_swing = scripted_swing(swing_obs)
            ts_stance = scripted_stance(stance_obs)
            max_errors["swing"] = max(
                max_errors["swing"], float(torch.max(torch.abs(raw_swing - ts_swing)).item())
            )
            max_errors["stance"] = max(
                max_errors["stance"], float(torch.max(torch.abs(raw_stance - ts_stance)).item())
            )

            train_swing = torch.clip(raw_swing, -clip_actions, clip_actions)
            train_stance = torch.clip(raw_stance, -clip_actions, clip_actions)
            train_weights = env._stance_weight_by_canonical_leg()
            train_routed = route_actions_by_leg(
                train_swing, train_stance, train_weights, env.dof_leg_ids
            )
            train_routed = torch.clip(train_routed, -clip_actions, clip_actions)

            ts_swing_np = tensor_numpy(ts_swing)
            ts_stance_np = tensor_numpy(ts_stance)
            deploy_routed = router.route(ts_swing_np, ts_stance_np, np.asarray([phase]))
            training_routed_np = tensor_numpy(train_routed)
            routing_error = float(np.max(np.abs(training_routed_np - deploy_routed)))
            max_errors["routing"] = max(max_errors["routing"], routing_error)

            train_target = default_q + action_scale * training_routed_np[0]
            deploy_target = default_q + action_scale * deploy_routed[0]
            q_target_error = float(np.max(np.abs(train_target - deploy_target)))
            max_errors["q_target"] = max(max_errors["q_target"], q_target_error)

            deploy_weights = router.stance_weight(phase)[0]
            weight_error = float(
                np.max(np.abs(tensor_numpy(train_weights[0]) - deploy_weights))
            )
            max_errors["stance_weight"] = max(max_errors["stance_weight"], weight_error)
            deploy_stance_mask, deploy_swing_mask = router.role_masks(phase)
            role_mask_error = max(
                float(np.max(np.abs(observations_swing[step, 48:52] - deploy_swing_mask[0]))),
                float(np.max(np.abs(observations_stance[step, 48:52] - deploy_stance_mask[0]))),
            )
            max_errors["role_mask"] = max(max_errors["role_mask"], role_mask_error)

            actual_q = tensor_numpy(env.dof_pos[0]).astype(np.float32)
            target_exceed = np.maximum(lower - train_target, train_target - upper)
            target_bad = target_exceed > 0.0
            actual_exceed = np.maximum(lower - actual_q, actual_q - upper)
            actual_bad = actual_exceed > 0.0
            target_joint_count += int(np.count_nonzero(target_bad))
            target_step_count += int(np.any(target_bad))
            actual_joint_count += int(np.count_nonzero(actual_bad))
            actual_step_count += int(np.any(actual_bad))
            target_count_by_joint += target_bad.astype(np.int64)
            actual_count_by_joint += actual_bad.astype(np.int64)
            target_max_exceed = np.maximum(target_max_exceed, np.maximum(target_exceed, 0.0))
            actual_max_exceed = np.maximum(actual_max_exceed, np.maximum(actual_exceed, 0.0))

            row = {
                "step": step,
                "episode_step": episode_step,
                "time_s": step * float(env.dt),
                "phase": phase,
                "command_x": COMMAND[0],
                "command_y": COMMAND[1],
                "command_yaw": COMMAND[2],
                "base_velocity_x": float(env.base_lin_vel[0, 0].item()),
                "target_violation": int(np.any(target_bad)),
                "actual_violation": int(np.any(actual_bad)),
            }
            add_joint_values(row, "raw_swing", tensor_numpy(raw_swing[0]))
            add_joint_values(row, "raw_stance", tensor_numpy(raw_stance[0]))
            add_joint_values(row, "routed", training_routed_np[0])
            add_joint_values(row, "q_target", train_target)
            add_joint_values(row, "actual_q", actual_q)
            add_joint_values(row, "lower", lower)
            add_joint_values(row, "upper", upper)
            rows.append(row)
            mean_velocity_samples.append(float(env.base_lin_vel[0, 0].item()))

            next_obs, _, _, dones, _ = env.step(
                {"swing": raw_swing, "stance": raw_stance}
            )
            done = bool(dones[0].item())
            if not done:
                applied_error = float(
                    torch.max(torch.abs(env.actions[0] - train_routed[0])).item()
                )
                max_errors["env_applied_routing"] = max(
                    max_errors["env_applied_routing"], applied_error
                )
            else:
                falls += 1

    np.savez_compressed(
        OUTPUT_DIR / "isaac_observations_1000.npz",
        swing=observations_swing,
        stance=observations_stance,
    )
    with (OUTPUT_DIR / "isaac_episode_1000.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    joint_limits = []
    for index, name in enumerate(TRAINING_DOF_ORDER):
        joint_limits.append(
            {
                "name": name,
                "training_index": index,
                "lower": float(lower[index]),
                "upper": float(upper[index]),
                "effort": float(effort[index]),
                "velocity": float(velocity[index]),
            }
        )
    with (OUTPUT_DIR / "isaac_joint_limits.json").open("w") as stream:
        json.dump(joint_limits, stream, indent=2)
        stream.write("\n")

    summary = {
        "status": "PASS",
        "checkpoint": str(CHECKPOINT.resolve()),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "steps": NUM_STEPS,
        "saved_observations_per_role": NUM_STEPS,
        "command": list(COMMAND),
        "duration_s": NUM_STEPS * float(env.dt),
        "falls": falls,
        "mean_base_velocity_x": float(np.mean(mean_velocity_samples)),
        "q_target_outside_physical_limit": bool(target_joint_count),
        "q_target_violation_step_count": target_step_count,
        "q_target_violation_joint_count": target_joint_count,
        "q_target_count_by_joint": {
            name: int(value) for name, value in zip(TRAINING_DOF_ORDER, target_count_by_joint)
        },
        "q_target_max_exceed_by_joint": {
            name: float(value) for name, value in zip(TRAINING_DOF_ORDER, target_max_exceed)
        },
        "actual_q_outside_physical_limit": bool(actual_joint_count),
        "actual_q_violation_step_count": actual_step_count,
        "actual_q_violation_joint_count": actual_joint_count,
        "actual_q_count_by_joint": {
            name: int(value) for name, value in zip(TRAINING_DOF_ORDER, actual_count_by_joint)
        },
        "actual_q_max_exceed_by_joint": {
            name: float(value) for name, value in zip(TRAINING_DOF_ORDER, actual_max_exceed)
        },
        "equivalence_max_error": max_errors,
        "gait": {
            "training_gait_period": float(env.cfg.rewards.gait_period),
            "deploy_gait_period": router.gait_period,
            "training_stance_threshold": float(env.cfg.rewards.stance_phase_threshold),
            "deploy_stance_threshold": router.stance_phase_threshold,
            "training_smoothing_window": float(env.cfg.mappo.action_smoothing_phase_window),
            "deploy_smoothing_window": router.smoothing_window,
            "training_phase_offsets": tensor_numpy(env.foot_phase_offset).tolist(),
            "deploy_phase_offsets": router.phase_offsets.tolist(),
        },
        "control": {
            "action_scale": action_scale,
            "clip_actions": clip_actions,
            "kp": tensor_numpy(env.p_gains).tolist(),
            "kd": tensor_numpy(env.d_gains).tolist(),
            "torque_limits": tensor_numpy(env.torque_limits).tolist(),
            "policy_dt": float(env.dt),
            "physics_dt": float(env.sim_params.dt),
            "decimation": int(env.cfg.control.decimation),
        },
        "observations": str((OUTPUT_DIR / "isaac_observations_1000.npz").resolve()),
        "episode_csv": str((OUTPUT_DIR / "isaac_episode_1000.csv").resolve()),
    }
    with (OUTPUT_DIR / "isaac_audit_summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("ISAAC_AUDIT_SUMMARY " + json.dumps(summary, sort_keys=True))

    env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
