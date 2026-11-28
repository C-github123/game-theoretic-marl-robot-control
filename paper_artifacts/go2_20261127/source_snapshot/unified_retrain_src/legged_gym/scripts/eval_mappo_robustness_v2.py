#!/usr/bin/env python3
"""Formal, full-scale reward-allocation evaluation-v2.

This entry is isolated from evaluation-v1 and is intentionally strict: it
accepts only the published 512-environment, 1500-policy-step protocol.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import MethodType
from typing import Dict, Optional

import isaacgym  # noqa: F401
import torch
from isaacgym import gymtorch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.scripts.eval_metrics_v2 import (
    FORMAL_DURATION_SECONDS,
    FORMAL_EPISODE_CAP_SECONDS,
    FORMAL_EPISODE_CAP_STEPS,
    FORMAL_EVAL_STEPS,
    FORMAL_NUM_ENVS,
    GROUP_COEFFICIENTS,
    PROTOCOL_VERSION,
    Q_METRIC_NAMES,
    SCENARIOS,
    EpisodeEventTracker,
    MeanMetricAccumulator,
    RecoveryEventTracker,
    atomic_write_csv,
    atomic_write_json,
    ensure_finite_mapping,
    sha256_file,
)
from legged_gym.utils import get_args, task_registry


def configure_formal_eval_env(env_cfg, scenario: str) -> None:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown evaluation-v2 scenario {scenario!r}")
    env_cfg.env.num_envs = FORMAL_NUM_ENVS
    env_cfg.env.test = True
    policy_dt = float(env_cfg.control.decimation) * float(env_cfg.sim.dt)
    duration = FORMAL_EVAL_STEPS * policy_dt
    if not math.isclose(duration, FORMAL_DURATION_SECONDS, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"formal horizon must be 30 seconds, got {FORMAL_EVAL_STEPS} * {policy_dt} = {duration}"
        )
    env_cfg.env.episode_length_s = max(
        float(env_cfg.env.episode_length_s), FORMAL_EPISODE_CAP_SECONDS
    )
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False

    if scenario == "low_friction":
        env_cfg.terrain.static_friction = 0.35
        env_cfg.terrain.dynamic_friction = 0.30
    elif scenario == "command_change":
        env_cfg.commands.resampling_time = 1.0
        env_cfg.commands.ranges.lin_vel_x = [0.20, 0.75]
        env_cfg.commands.ranges.lin_vel_y = [-0.15, 0.15]
        env_cfg.commands.ranges.ang_vel_yaw = [-0.4, 0.4]


def inject_formal_push(env, zero_based_step: int) -> bool:
    interval = max(int(round(2.0 / float(env.dt))), 1)
    if zero_based_step == 0 or zero_based_step % interval != 0:
        return False
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    direction = -1.0 if (zero_based_step // interval) % 2 else 1.0
    env.root_states[:, 7] = 1.2 * direction
    env.root_states[:, 8] = 0.6 * (-direction)
    env.gym.set_actor_root_state_tensor_indexed(
        env.sim,
        gymtorch.unwrap_tensor(env.root_states),
        gymtorch.unwrap_tensor(env_ids),
        len(env_ids),
    )
    return True


class DeterministicCommandProtocol:
    """Global command schedule independent of policy-dependent reset timing.

    The environment normally consumes random commands when individual robots
    reset. Different policies can therefore see different later RNG streams.
    V2 replaces only this evaluator instance's resampler with a fixed arithmetic
    schedule indexed by environment id and global evaluation phase.
    """

    def __init__(self, env, scenario: str):
        self.env = env
        self.scenario = scenario
        self.phase = 0
        self.interval_steps = 50 if scenario == "command_change" else 500

        def deterministic_resample(instance, env_ids):
            self._assign(env_ids)

        env._resample_commands = MethodType(deterministic_resample, env)

    @staticmethod
    def _unit_value(env_id: int, phase: int, axis: int) -> float:
        modulus = 2147483647
        value = (
            (env_id + 1) * 1103515245
            + (phase + 1) * 12345
            + (axis + 1) * 2654435761
            + 1
        ) % modulus
        return value / modulus

    def _assign(self, env_ids) -> None:
        ids = [int(value) for value in env_ids.detach().cpu().tolist()]
        if not ids:
            return
        ranges = self.env.command_ranges
        values = []
        for env_id in ids:
            command = []
            for axis, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
                low, high = ranges[name]
                unit = self._unit_value(env_id, self.phase, axis)
                command.append(float(low) + (float(high) - float(low)) * unit)
            values.append(command)
        tensor = torch.tensor(values, dtype=self.env.commands.dtype, device=self.env.device)
        index = torch.tensor(ids, dtype=torch.long, device=self.env.device)
        self.env.commands[index, :3] = tensor

    def apply_for_step(self, zero_based_step: int) -> bool:
        phase = int(zero_based_step) // self.interval_steps
        changed = phase != self.phase
        self.phase = phase
        if changed:
            all_envs = torch.arange(
                self.env.num_envs, dtype=torch.long, device=self.env.device
            )
            self._assign(all_envs)
        return changed


def install_v2_q_capture(env) -> None:
    """Wrap the existing diagnostic callback only inside this evaluator."""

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
                raise FloatingPointError(f"evaluation-v2 detected NaN/Inf in {name}")
        self.evaluation_v2_q_metrics = {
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
        ensure_finite_mapping(self.evaluation_v2_q_metrics, "evaluation_v2_q_metrics")

    env._set_reward_allocation_step_metrics = MethodType(capture, env)


def _output_directory(args) -> Path:
    if not args.eval_out:
        raise ValueError("evaluation-v2 requires --eval-out pointing to its scenario directory")
    output = Path(args.eval_out).expanduser().resolve()
    if "evaluation_v2" not in output.parts:
        raise ValueError("evaluation-v2 refuses to write outside an evaluation_v2 directory")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _checkpoint_path(args) -> Path:
    if not args.load_run:
        raise ValueError("evaluation-v2 requires --load_run")
    checkpoint = int(args.checkpoint)
    if checkpoint != 3000:
        raise ValueError(f"evaluation-v2 requires checkpoint 3000, got {checkpoint}")
    path = Path(args.load_run).expanduser().resolve() / f"model_{checkpoint}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _metadata(args, scenario: str, checkpoint_path: Path, checkpoint_sha256: str) -> Dict[str, object]:
    return {
        "group": str(args.eval_group),
        "training_seed": int(args.eval_training_seed),
        "evaluation_seed": int(args.seed),
        "scenario": scenario,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
    }


def evaluate(args) -> None:
    if args.task == "go2":
        args.task = "go2_mappo"
    if int(args.eval_num_envs or FORMAL_NUM_ENVS) != FORMAL_NUM_ENVS:
        raise ValueError("evaluation-v2 has no small-environment mode; num_envs must be 512")
    if int(args.eval_steps or FORMAL_EVAL_STEPS) != FORMAL_EVAL_STEPS:
        raise ValueError("evaluation-v2 has no short-horizon mode; eval_steps must be 1500")
    if int(args.seed) not in (1,):
        raise ValueError("evaluation-v2 protocol pins evaluation seed 1")

    scenario = str(args.eval_scenario)
    output_dir = _output_directory(args)
    checkpoint_path = _checkpoint_path(args)
    checkpoint_sha256 = sha256_file(checkpoint_path)

    expected_coefficients = GROUP_COEFFICIENTS.get(str(args.eval_group))
    if expected_coefficients is None:
        raise ValueError(f"unknown reward allocation group {args.eval_group!r}")

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    configure_formal_eval_env(env_cfg, scenario)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if int(env.num_envs) != FORMAL_NUM_ENVS:
        raise ValueError(f"constructed {env.num_envs} environments, expected 512")
    if int(env.max_episode_length) != FORMAL_EPISODE_CAP_STEPS:
        raise ValueError(
            f"formal episode cap must be 1502 steps, got {env.max_episode_length}"
        )
    if not math.isclose(float(env.dt), 0.02, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"policy dt must be 0.02 s, got {env.dt}")

    metadata = _metadata(args, scenario, checkpoint_path, checkpoint_sha256)
    episode_tracker = EpisodeEventTracker(env.num_envs, metadata)
    command_protocol = DeterministicCommandProtocol(env, scenario)

    # BaseTask initializes reset_buf to ones. Record and consume that state
    # outside the formal horizon, then explicitly initialize every robot.
    episode_tracker.suppress_initial_resets(
        env.reset_buf.detach().cpu().tolist(),
        env.time_out_buf.detach().cpu().tolist(),
    )
    env.reset()
    command_protocol.apply_for_step(0)

    train_cfg.runner.resume = True
    runner, _ = task_registry.make_mappo_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )
    policy = runner.get_inference_policy(device=env.device)
    install_v2_q_capture(env)
    obs = env.get_multi_agent_observations()

    q_accumulator = MeanMetricAccumulator(Q_METRIC_NAMES)
    continuous = MeanMetricAccumulator(("velocity_tracking_error", "foot_slip", "pitch_square"))

    recovery_window_steps = max(int(round(2.0 / float(env.dt))), 1)
    recovery_tracker = RecoveryEventTracker(
        env.num_envs,
        float(env.dt),
        recovery_window_steps,
        metadata,
    )

    previous_commands = env.commands[:, :3].clone()
    switch_window_steps = max(int(round(0.5 / float(env.dt))), 1)
    settle_timeout_steps = max(int(round(1.0 / float(env.dt))), switch_window_steps)
    switch_window_remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    switch_peak_error = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    settling_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    settling_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    post_switch_tracking_sum = 0.0
    post_switch_foot_slip_sum = 0.0
    post_switch_sample_count = 0
    post_switch_peaks = []
    settling_times = []
    yaw_tracking_errors = []
    command_switch_count = 0

    for zero_based_step in range(FORMAL_EVAL_STEPS):
        policy_step = zero_based_step + 1
        command_phase_changed = command_protocol.apply_for_step(zero_based_step)
        if command_phase_changed:
            # Refresh command-bearing observations before the first action of
            # the globally scheduled phase.
            obs = env.get_multi_agent_observations()
        if scenario == "push_disturbance" and inject_formal_push(env, zero_based_step):
            recovery_tracker.start_push(policy_step)

        with torch.no_grad():
            actions = policy(obs)
            obs, _, _, dones, _ = env.step(actions)

        done_bool = dones.bool()
        timeout_bool = env.time_out_buf.bool()
        fall_bool = done_bool & ~timeout_bool
        episode_tracker.record_policy_step(
            policy_step,
            done_bool.detach().cpu().tolist(),
            timeout_bool.detach().cpu().tolist(),
        )

        tracking_error = torch.norm(
            env.commands[:, :2] - env.base_lin_vel[:, :2], dim=1
        )
        pitch_abs = torch.abs(env.projected_gravity[:, 0])
        is_stance, _, _ = env._phase_masks()
        slip = torch.norm(env.feet_vel[:, :, :2], dim=2) * is_stance.float()
        stance_count = is_stance.float().sum(dim=1).clamp(min=1.0)
        slip_per_env = slip.sum(dim=1) / stance_count
        continuous.update(
            {
                "velocity_tracking_error": tracking_error.mean().item(),
                "foot_slip": slip_per_env.mean().item(),
                "pitch_square": torch.square(env.projected_gravity[:, 0]).mean().item(),
            }
        )

        q_metrics = getattr(env, "evaluation_v2_q_metrics", None)
        if not isinstance(q_metrics, dict):
            raise RuntimeError("evaluation-v2 q capture was not invoked")
        q_accumulator.update(q_metrics)

        if scenario == "push_disturbance":
            recovered = (tracking_error < 0.25) & (pitch_abs < 0.25)
            recovery_tracker.update(
                policy_step,
                recovered.detach().cpu().tolist(),
                fall_bool.detach().cpu().tolist(),
            )

        if scenario == "command_change":
            yaw_tracking_errors.append(
                float(torch.abs(env.commands[:, 2] - env.base_ang_vel[:, 2]).mean().item())
            )
            command_delta = torch.norm(env.commands[:, :3] - previous_commands, dim=1)
            changed = command_delta > 1e-5
            if changed.any():
                command_switch_count += int(changed.sum().item())
                switch_window_remaining[changed] = switch_window_steps
                switch_peak_error[changed] = tracking_error[changed]
                settling_active[changed] = True
                settling_steps[changed] = 0

            switch_active = switch_window_remaining > 0
            if switch_active.any():
                count = int(switch_active.sum().item())
                post_switch_tracking_sum += float(tracking_error[switch_active].sum().item())
                post_switch_foot_slip_sum += float(slip_per_env[switch_active].sum().item())
                post_switch_sample_count += count
                switch_peak_error[switch_active] = torch.maximum(
                    switch_peak_error[switch_active], tracking_error[switch_active]
                )
                switch_window_remaining[switch_active] -= 1
                finished = switch_active & (switch_window_remaining == 0)
                if finished.any():
                    post_switch_peaks.extend(
                        switch_peak_error[finished].detach().cpu().tolist()
                    )

            if settling_active.any():
                settling_steps[settling_active] += 1
                settled = settling_active & (tracking_error < 0.15)
                timed_out = settling_active & (settling_steps >= settle_timeout_steps)
                completed = settled | timed_out | (settling_active & done_bool)
                if completed.any():
                    times = torch.where(
                        timed_out[completed] | done_bool[completed],
                        torch.full_like(settling_steps[completed], settle_timeout_steps),
                        settling_steps[completed],
                    )
                    settling_times.extend(
                        (times.float() * float(env.dt)).detach().cpu().tolist()
                    )
                    settling_active[completed] = False
            previous_commands.copy_(env.commands[:, :3])

    episode_summary = episode_tracker.finalize(FORMAL_EVAL_STEPS)
    recovery_summary = recovery_tracker.finalize(FORMAL_EVAL_STEPS)
    continuous_means = continuous.means()
    q_means = q_accumulator.means()

    if scenario == "command_change":
        unfinished = switch_window_remaining > 0
        if unfinished.any():
            post_switch_peaks.extend(switch_peak_error[unfinished].detach().cpu().tolist())
        if settling_active.any():
            settling_times.extend(
                [settle_timeout_steps * float(env.dt)]
                * int(settling_active.sum().item())
            )

    q_cfg = env.cfg.rewards_mappo
    q_stance_coef = float(getattr(q_cfg, "q_stance_coef"))
    q_swing_coef = float(getattr(q_cfg, "q_swing_coef"))
    if not (
        math.isclose(q_stance_coef, expected_coefficients[0], abs_tol=1e-12)
        and math.isclose(q_swing_coef, expected_coefficients[1], abs_tol=1e-12)
    ):
        raise ValueError(
            f"coefficient mismatch for {args.eval_group}: "
            f"got {(q_stance_coef, q_swing_coef)}, expected {expected_coefficients}"
        )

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
        "q_stance_coef": q_stance_coef,
        "q_swing_coef": q_swing_coef,
        "allocation_sum": q_stance_coef + q_swing_coef,
        "allocation_gap": q_stance_coef - q_swing_coef,
        "abs_allocation_strength": abs(q_stance_coef) + abs(q_swing_coef),
        "velocity_tracking_error": continuous_means["velocity_tracking_error"],
        "foot_slip": continuous_means["foot_slip"],
        "pitch_rms": math.sqrt(float(continuous_means["pitch_square"])),
        **q_means,
        **episode_summary,
        "first_fall_time_seconds": float(episode_summary["first_fall_time_steps"])
        * float(env.dt),
        **recovery_summary,
        "post_switch_tracking_error": (
            post_switch_tracking_sum / post_switch_sample_count
            if post_switch_sample_count
            else None
        ),
        "post_switch_peak_error": (
            sum(post_switch_peaks) / len(post_switch_peaks)
            if post_switch_peaks
            else None
        ),
        "switch_window_foot_slip": (
            post_switch_foot_slip_sum / post_switch_sample_count
            if post_switch_sample_count
            else None
        ),
        "settling_time": (
            sum(settling_times) / len(settling_times) if settling_times else None
        ),
        "yaw_tracking_error": (
            sum(yaw_tracking_errors) / len(yaw_tracking_errors)
            if yaw_tracking_errors
            else None
        ),
        "command_switch_count": command_switch_count,
        "recovery_window_steps": recovery_window_steps,
        "initialization_transition_excluded": 1,
    }
    ensure_finite_mapping(result, "scenario_result")

    zero_sum_group = abs(q_stance_coef + q_swing_coef) < 1e-12
    if zero_sum_group and abs(float(result["allocated_q_sum_abs_mean"])) > 1e-9:
        raise AssertionError("zero-allocation-sum group has nonzero allocated_q_sum_abs_mean")
    if int(result["initial_reset_suppressed_count"]) != FORMAL_NUM_ENVS:
        raise AssertionError(
            "expected BaseTask's 512 initialization reset flags to be suppressed"
        )
    if int(result["recovery_attempt_count"]) != (
        int(result["recovery_success_count"])
        + int(result["recovery_failure_count"])
        + int(result["recovery_censored_count"])
    ):
        raise AssertionError("recovery count identity failed")

    atomic_write_json(output_dir / "scenario_result.json", result)
    atomic_write_csv(
        output_dir / "per_episode_results.csv",
        EpisodeEventTracker.FIELDS,
        episode_tracker.rows,
    )
    atomic_write_csv(
        output_dir / "recovery_events.csv",
        RecoveryEventTracker.FIELDS,
        recovery_tracker.rows,
    )
    print(f"evaluation-v2 wrote {output_dir}")
    print(result)


if __name__ == "__main__":
    evaluate(get_args())
