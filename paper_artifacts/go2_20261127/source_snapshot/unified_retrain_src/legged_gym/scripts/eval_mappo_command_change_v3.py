#!/usr/bin/env python3
"""Full-scale, isolated command-change-v3 evaluator.

This entry point accepts only the 512-environment, 1500-policy-step formal
protocol and never writes into evaluation-v1 or evaluation-v2.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import MethodType
from typing import Dict, Mapping

import isaacgym  # noqa: F401
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.scripts.command_schedule_v3 import (
    EXPECTED_ENV_SWITCH_EVENT_COUNT,
    EXPECTED_GLOBAL_SWITCH_COUNT,
    FORMAL_DURATION_SECONDS,
    FORMAL_EPISODE_CAP_STEPS,
    FORMAL_EVAL_STEPS,
    FORMAL_NUM_ENVS,
    PROTOCOL_VERSION,
    SETTLING_ERROR_THRESHOLD,
    SETTLING_STABLE_STEPS,
    SWITCH_INTERVAL_STEPS,
    Command,
    EpisodeEventTrackerV3,
    SwitchEventTracker,
    atomic_write_csv,
    atomic_write_json,
    load_command_sequence,
    normalize_ranges,
    sha256_file,
    validate_switch_summary,
)
from legged_gym.scripts.eval_metrics_v2 import (
    GROUP_COEFFICIENTS,
    Q_METRIC_NAMES,
    MeanMetricAccumulator,
    ensure_finite_mapping,
)
from legged_gym.utils import get_args, task_registry


def configure_formal_command_change_env(env_cfg) -> None:
    env_cfg.env.num_envs = FORMAL_NUM_ENVS
    env_cfg.env.test = True
    policy_dt = float(env_cfg.control.decimation) * float(env_cfg.sim.dt)
    duration = FORMAL_EVAL_STEPS * policy_dt
    if not math.isclose(duration, FORMAL_DURATION_SECONDS, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"formal horizon must be 30 seconds, got {FORMAL_EVAL_STEPS} * {policy_dt}"
        )
    env_cfg.env.episode_length_s = max(float(env_cfg.env.episode_length_s), 30.02)
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False
    # The instance-level resampler below owns the formal schedule.  This value
    # only prevents the base environment clock from becoming another scheduler.
    env_cfg.commands.resampling_time = 10_000.0


def install_q_capture(env) -> None:
    original = env._set_reward_allocation_step_metrics

    def capture(
        self,
        raw_q,
        clipped_q,
        q_clip_fraction,
        stance_q_contribution,
        swing_q_contribution,
        allocated_q_sum,
    ):
        original(
            raw_q,
            clipped_q,
            q_clip_fraction,
            stance_q_contribution,
            swing_q_contribution,
            allocated_q_sum,
        )
        tensors = {
            "raw_q": raw_q,
            "clipped_q": clipped_q,
            "q_clip_fraction": q_clip_fraction,
            "stance_q_contribution": stance_q_contribution,
            "swing_q_contribution": swing_q_contribution,
            "allocated_q_sum": allocated_q_sum,
            "stance_reward": self.rew_stance_buf,
            "swing_reward": self.rew_swing_buf,
            "joint_reward": self.rew_buf,
        }
        for name, tensor in tensors.items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"command-change-v3 detected NaN/Inf in {name}")
        self.command_change_v3_q_metrics = {
            "raw_q_mean": float(raw_q.mean().item()),
            "raw_q_abs_mean": float(raw_q.abs().mean().item()),
            "clipped_q_mean": float(clipped_q.mean().item()),
            "clipped_q_abs_mean": float(clipped_q.abs().mean().item()),
            "q_clip_fraction": float(q_clip_fraction.mean().item()),
            "stance_q_contribution_mean": float(stance_q_contribution.mean().item()),
            "swing_q_contribution_mean": float(swing_q_contribution.mean().item()),
            "allocated_q_sum_mean": float(allocated_q_sum.mean().item()),
            "allocated_q_sum_abs_mean": float(allocated_q_sum.abs().mean().item()),
            "allocated_q_l1_mean": float(
                (stance_q_contribution.abs() + swing_q_contribution.abs()).mean().item()
            ),
            "stance_reward": float(self.rew_stance_buf.mean().item()),
            "swing_reward": float(self.rew_swing_buf.mean().item()),
            "joint_reward": float(self.rew_buf.mean().item()),
        }
        ensure_finite_mapping(self.command_change_v3_q_metrics, "command_change_v3_q_metrics")

    env._set_reward_allocation_step_metrics = MethodType(capture, env)


def _output_directory(args) -> Path:
    if not args.eval_out:
        raise ValueError("command-change-v3 requires --eval-out")
    output = Path(args.eval_out).expanduser().resolve()
    if "evaluation_command_v3" not in output.parts:
        raise ValueError("command-change-v3 refuses to write outside evaluation_command_v3")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _checkpoint_path(args) -> Path:
    if not args.load_run or int(args.checkpoint) != 3000:
        raise ValueError("command-change-v3 requires --load_run and --checkpoint=3000")
    checkpoint = Path(args.load_run).expanduser().resolve() / "model_3000.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def _sequence_paths() -> tuple[Path, Path]:
    csv_value = os.environ.get("COMMAND_CHANGE_V3_SEQUENCE_CSV", "")
    manifest_value = os.environ.get("COMMAND_CHANGE_V3_SEQUENCE_MANIFEST", "")
    if not csv_value or not manifest_value:
        raise ValueError("command-change-v3 sequence environment variables are required")
    return Path(csv_value).expanduser().resolve(), Path(manifest_value).expanduser().resolve()


def _metadata(args, checkpoint: Path, checkpoint_hash: str) -> Dict[str, object]:
    return {
        "group": str(args.eval_group),
        "training_seed": int(args.eval_training_seed),
        "evaluation_seed": int(args.seed),
        "scenario": "command_change",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "command_sequence_sha256": os.environ.get("COMMAND_CHANGE_V3_SEQUENCE_SHA256", ""),
    }


def _ranges_match(
    actual: Mapping[str, object], expected: Mapping[str, object]
) -> bool:
    normalized_actual = normalize_ranges(actual)  # type: ignore[arg-type]
    normalized_expected = normalize_ranges(expected)  # type: ignore[arg-type]
    return all(
        math.isclose(normalized_actual[name][index], normalized_expected[name][index], abs_tol=1e-12)
        for name in normalized_actual
        for index in (0, 1)
    )


def evaluate(args) -> None:
    if args.task == "go2":
        args.task = "go2_mappo"
    if str(args.eval_scenario) != "command_change":
        raise ValueError("command-change-v3 evaluates only command_change")
    if int(args.eval_num_envs or FORMAL_NUM_ENVS) != FORMAL_NUM_ENVS:
        raise ValueError("command-change-v3 has no small-environment mode")
    if int(args.eval_steps or FORMAL_EVAL_STEPS) != FORMAL_EVAL_STEPS:
        raise ValueError("command-change-v3 has no short-horizon mode")
    if int(args.seed) != 1:
        raise ValueError("command-change-v3 pins evaluation seed 1")

    output_dir = _output_directory(args)
    checkpoint = _checkpoint_path(args)
    checkpoint_hash = sha256_file(checkpoint)
    sequence_csv, sequence_manifest_path = _sequence_paths()
    transitions, sequence_manifest = load_command_sequence(
        sequence_csv, sequence_manifest_path
    )
    sequence_hash = str(sequence_manifest["sequence_sha256"])
    if os.environ.get("COMMAND_CHANGE_V3_SEQUENCE_SHA256") != sequence_hash:
        raise ValueError("launcher/evaluator command sequence SHA256 mismatch")
    if int(sequence_manifest["evaluation_seed"]) != int(args.seed):
        raise ValueError("command sequence evaluation seed mismatch")

    group = str(args.eval_group)
    expected_coefficients = GROUP_COEFFICIENTS.get(group)
    if expected_coefficients is None:
        raise ValueError(f"unknown reward-allocation group {group!r}")

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    configured_ranges = {
        "lin_vel_x": list(env_cfg.commands.ranges.lin_vel_x),
        "lin_vel_y": list(env_cfg.commands.ranges.lin_vel_y),
        "ang_vel_yaw": list(env_cfg.commands.ranges.ang_vel_yaw),
    }
    if not _ranges_match(configured_ranges, sequence_manifest["training_command_ranges"]):
        raise ValueError("runtime command ranges differ from the 30-run training range")
    configure_formal_command_change_env(env_cfg)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if int(env.num_envs) != FORMAL_NUM_ENVS:
        raise ValueError("constructed environment count is not 512")
    if int(env.max_episode_length) != FORMAL_EPISODE_CAP_STEPS:
        raise ValueError(f"episode cap is {env.max_episode_length}, expected 1502")
    if not math.isclose(float(env.dt), 0.02, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"policy dt is {env.dt}, expected float32-compatible 0.02")

    metadata = _metadata(args, checkpoint, checkpoint_hash)
    metadata["command_sequence_sha256"] = sequence_hash
    episode_tracker = EpisodeEventTrackerV3(env.num_envs, metadata)

    initial = transitions[0].old_command
    current_command = [initial.x, initial.y, initial.yaw]

    def assign_command(instance, env_ids) -> None:
        if int(env_ids.numel()) == 0:
            return
        values = torch.tensor(
            current_command,
            dtype=instance.commands.dtype,
            device=instance.device,
        )
        instance.commands[env_ids.long(), :3] = values

    def scheduled_resample(instance, env_ids):
        assign_command(instance, env_ids)

    env._resample_commands = MethodType(scheduled_resample, env)
    episode_tracker.suppress_initial_resets(env.reset_buf.detach().cpu().tolist())
    env.reset()
    all_envs = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    assign_command(env, all_envs)

    train_cfg.runner.resume = True
    runner, _ = task_registry.make_mappo_alg_runner(
        env=env, name=args.task, args=args, train_cfg=train_cfg
    )
    policy = runner.get_inference_policy(device=env.device)
    install_q_capture(env)
    obs = env.get_multi_agent_observations()

    switch_tracker = SwitchEventTracker(env.num_envs, float(env.dt), metadata)
    transition_by_step = {item.switch_step: item for item in transitions}
    q_accumulator = MeanMetricAccumulator(Q_METRIC_NAMES)
    continuous = MeanMetricAccumulator(
        ("velocity_tracking_error", "foot_slip", "pitch_square", "yaw_tracking_error")
    )

    for zero_based_step in range(FORMAL_EVAL_STEPS):
        policy_step = zero_based_step + 1
        transition = transition_by_step.get(zero_based_step)
        if transition is not None:
            before_error = torch.norm(
                env.commands[:, :2] - env.base_lin_vel[:, :2], dim=1
            )
            switch_tracker.start_switch(
                transition, before_error.detach().cpu().tolist()
            )
            current_command[:] = [
                transition.new_command_x,
                transition.new_command_y,
                transition.new_command_yaw,
            ]
            assign_command(env, all_envs)
            obs = env.get_multi_agent_observations()

        with torch.no_grad():
            actions = policy(obs)
            obs, _, _, dones, _ = env.step(actions)

        done_bool = dones.bool()
        timeout_bool = env.time_out_buf.bool()
        episode_tracker.record_policy_step(
            policy_step,
            done_bool.detach().cpu().tolist(),
            timeout_bool.detach().cpu().tolist(),
        )
        tracking_error = torch.norm(
            env.commands[:, :2] - env.base_lin_vel[:, :2], dim=1
        )
        yaw_error = torch.abs(env.commands[:, 2] - env.base_ang_vel[:, 2])
        is_stance, _, _ = env._phase_masks()
        slip = torch.norm(env.feet_vel[:, :, :2], dim=2) * is_stance.float()
        stance_count = is_stance.float().sum(dim=1).clamp(min=1.0)
        slip_per_env = slip.sum(dim=1) / stance_count
        continuous.update(
            {
                "velocity_tracking_error": tracking_error.mean().item(),
                "foot_slip": slip_per_env.mean().item(),
                "pitch_square": torch.square(env.projected_gravity[:, 0]).mean().item(),
                "yaw_tracking_error": yaw_error.mean().item(),
            }
        )
        switch_tracker.observe(
            policy_step,
            tracking_error.detach().cpu().tolist(),
            done_bool.detach().cpu().tolist(),
            timeout_bool.detach().cpu().tolist(),
        )
        q_metrics = getattr(env, "command_change_v3_q_metrics", None)
        if not isinstance(q_metrics, dict):
            raise RuntimeError("command-change-v3 q capture was not invoked")
        q_accumulator.update(q_metrics)

    episode_summary = episode_tracker.finalize(FORMAL_EVAL_STEPS)
    switch_summary = switch_tracker.finalize(FORMAL_EVAL_STEPS)
    continuous_means = continuous.means()
    q_means = q_accumulator.means()

    q_cfg = env.cfg.rewards_mappo
    q_stance_coef = float(getattr(q_cfg, "q_stance_coef"))
    q_swing_coef = float(getattr(q_cfg, "q_swing_coef"))
    if not (
        math.isclose(q_stance_coef, expected_coefficients[0], abs_tol=1e-12)
        and math.isclose(q_swing_coef, expected_coefficients[1], abs_tol=1e-12)
    ):
        raise ValueError("runtime allocation coefficients differ from the group definition")

    result: Dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        **metadata,
        "checkpoint_iteration": 3000,
        "num_envs": FORMAL_NUM_ENVS,
        "eval_steps": FORMAL_EVAL_STEPS,
        "policy_dt_seconds": float(env.dt),
        "duration_seconds": FORMAL_EVAL_STEPS * float(env.dt),
        "episode_cap_steps": int(env.max_episode_length),
        "episode_cap_seconds": float(env.max_episode_length_s),
        "switch_interval_steps": SWITCH_INTERVAL_STEPS,
        "post_switch_window_steps": switch_tracker.post_window_steps,
        "settling_error_threshold": SETTLING_ERROR_THRESHOLD,
        "settling_stable_steps": SETTLING_STABLE_STEPS,
        "q_stance_coef": q_stance_coef,
        "q_swing_coef": q_swing_coef,
        "allocation_sum": q_stance_coef + q_swing_coef,
        "allocation_gap": q_stance_coef - q_swing_coef,
        "abs_allocation_strength": abs(q_stance_coef) + abs(q_swing_coef),
        "velocity_tracking_error": continuous_means["velocity_tracking_error"],
        "foot_slip": continuous_means["foot_slip"],
        "pitch_rms": math.sqrt(float(continuous_means["pitch_square"])),
        "yaw_tracking_error": continuous_means["yaw_tracking_error"],
        **q_means,
        **episode_summary,
        "first_fall_time_seconds": float(episode_summary["first_fall_time_steps"])
        * float(env.dt),
        **switch_summary,
        "initialization_transition_excluded": 1,
        "physical_gpu_index": int(os.environ.get("GTMARL_PHYSICAL_GPU_INDEX", "-1")),
        "physical_gpu_uuid": os.environ.get("GTMARL_PHYSICAL_GPU_UUID", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "process_local_cuda_index": 0,
        "process_pid": os.getpid(),
    }
    ensure_finite_mapping(result, "command_change_v3_result")
    validate_switch_summary(result)
    if int(result["initial_reset_suppressed_count"]) != FORMAL_NUM_ENVS:
        raise AssertionError("initial reset suppression count is not 512")
    if int(result["scheduled_global_switch_count"]) != EXPECTED_GLOBAL_SWITCH_COUNT:
        raise AssertionError("scheduler did not create 29 global switches")
    if int(result["scheduled_env_switch_event_count"]) != EXPECTED_ENV_SWITCH_EVENT_COUNT:
        raise AssertionError("scheduler did not create 14848 environment events")
    if int(result["post_switch_valid_event_count"]) <= 0:
        raise AssertionError("post-switch results are empty")
    if result["post_switch_tracking_error"] is None:
        raise AssertionError("post-switch tracking is undefined")
    partition = (
        int(result["settling_success_count"])
        + int(result["settling_censored_count"])
        + int(result["settling_excluded_count"])
    )
    if partition != EXPECTED_ENV_SWITCH_EVENT_COUNT:
        raise AssertionError("settling outcomes do not partition scheduled events")
    if abs(q_stance_coef + q_swing_coef) < 1e-12:
        if abs(float(result["allocated_q_sum_abs_mean"])) > 1e-9:
            raise AssertionError("strict zero-sum group has nonzero allocated sum")

    atomic_write_json(output_dir / "scenario_result.json", result)
    atomic_write_json(
        output_dir / "resolved_protocol.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "formal_result": result,
            "training_command_ranges": configured_ranges,
            "command_sequence_path": str(sequence_csv),
            "command_sequence_manifest_path": str(sequence_manifest_path),
            "command_sequence_sha256": sequence_hash,
        },
    )
    atomic_write_csv(
        output_dir / "per_episode_results.csv",
        EpisodeEventTrackerV3.FIELDS,
        episode_tracker.rows,
    )
    atomic_write_csv(
        output_dir / "per_switch_events.csv",
        SwitchEventTracker.FIELDS,
        switch_tracker.rows,
    )
    print(f"command-change-v3 wrote {output_dir}")
    print(result)


if __name__ == "__main__":
    evaluate(get_args())
