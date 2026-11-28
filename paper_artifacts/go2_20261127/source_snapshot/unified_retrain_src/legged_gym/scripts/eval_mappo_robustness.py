#!/usr/bin/env python3
import csv
import os
from pathlib import Path

import isaacgym  # noqa: F401
import torch
from isaacgym import gymtorch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry


def _scalar(value, default=0.0):
    if value is None:
        return default
    if torch.is_tensor(value):
        if value.numel() == 0:
            return default
        return float(value.detach().mean().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def configure_eval_env(env_cfg, scenario, num_envs, eval_steps):
    env_cfg.env.num_envs = int(num_envs)
    env_cfg.env.test = True
    policy_dt = float(env_cfg.control.decimation) * float(env_cfg.sim.dt)
    # Keep the formal evaluation horizon inside one time-limit window. The
    # extra step avoids a reset on the final requested policy step.
    env_cfg.env.episode_length_s = max(
        float(env_cfg.env.episode_length_s),
        (int(eval_steps) + 1) * policy_dt,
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
    elif scenario == "push":
        # Pushes are injected manually so recovery time is measurable.
        env_cfg.domain_rand.push_robots = False
    elif scenario == "command_change":
        env_cfg.commands.resampling_time = 1.0
        env_cfg.commands.ranges.lin_vel_x = [0.20, 0.75]
        env_cfg.commands.ranges.lin_vel_y = [-0.15, 0.15]
        env_cfg.commands.ranges.ang_vel_yaw = [-0.4, 0.4]
    elif scenario == "nominal":
        pass
    else:
        raise ValueError(f"unknown eval scenario '{scenario}'")


def inject_push(env, step, active_recovery, recovery_steps):
    interval = max(int(2.0 / env.dt), 1)
    if step == 0 or step % interval != 0:
        return 0

    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    direction = -1.0 if (step // interval) % 2 else 1.0
    env.root_states[:, 7] = 1.2 * direction
    env.root_states[:, 8] = 0.6 * (-direction)
    env.gym.set_actor_root_state_tensor_indexed(
        env.sim,
        gymtorch.unwrap_tensor(env.root_states),
        gymtorch.unwrap_tensor(env_ids),
        len(env_ids),
    )
    active_recovery[:] = True
    recovery_steps[:] = 0
    return int(env.num_envs)


def evaluate(args):
    if args.task == "go2":
        args.task = "go2_mappo"
    scenario = args.eval_scenario or "nominal"
    num_envs = args.eval_num_envs or 512
    eval_steps = args.eval_steps or 1500

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    configure_eval_env(env_cfg, scenario, num_envs, eval_steps)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)

    train_cfg.runner.resume = True
    runner, train_cfg = task_registry.make_mappo_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )
    policy = runner.get_inference_policy(device=env.device)

    obs = env.get_multi_agent_observations()
    tracking_errors = []
    slip_values = []
    pitch_values = []
    role_gap_values = []
    raw_q_values = []
    clipped_q_values = []
    q_clip_fractions = []
    stance_q_contributions = []
    swing_q_contributions = []
    allocated_q_sums = []
    stance_rewards = []
    swing_rewards = []
    joint_rewards = []
    done_rates = []
    fall_rates = []
    episode_length_sum = 0.0
    episode_count = 0.0
    recovery_times = []
    recovery_failure_count = 0
    recovery_attempt_count = 0
    push_count = 0
    fall_count = 0
    timeout_count = 0
    first_fall_step = None
    active_recovery = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    recovery_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    prev_commands = env.commands[:, :3].clone()
    switch_window_steps = max(int(0.5 / env.dt), 1)
    settle_timeout_steps = max(int(1.0 / env.dt), switch_window_steps)
    settle_error_threshold = 0.15
    switch_window_remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    switch_peak_error = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    settling_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    settling_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    post_switch_tracking_sum = 0.0
    post_switch_foot_slip_sum = 0.0
    post_switch_sample_count = 0
    post_switch_peak_samples = []
    settling_times = []
    yaw_tracking_errors = []
    command_switch_count = 0

    for step in range(int(eval_steps)):
        if scenario == "push":
            recovery_failure_count += int(active_recovery.sum().item())
            new_attempts = inject_push(env, step, active_recovery, recovery_steps)
            push_count += new_attempts
            recovery_attempt_count += new_attempts

        with torch.no_grad():
            actions = policy(obs)
            obs, _, _, dones, infos = env.step(actions)

        tracking_error = torch.norm(env.commands[:, :2] - env.base_lin_vel[:, :2], dim=1)
        pitch_abs = torch.abs(env.projected_gravity[:, 0])
        pitch_values.append(torch.square(env.projected_gravity[:, 0]).mean())
        tracking_errors.append(tracking_error.mean())

        is_stance, _, _ = env._phase_masks()
        slip = torch.norm(env.feet_vel[:, :, :2], dim=2) * is_stance.float()
        stance_count = is_stance.float().sum(dim=1).clamp(min=1.0)
        slip_per_env = slip.sum(dim=1) / stance_count
        slip_values.append(slip_per_env.mean())

        role_gap_values.append((env.rew_stance_buf - env.rew_swing_buf).mean())
        allocation_metrics = getattr(env, "reward_allocation_step_metrics", {})
        raw_q_values.append(_scalar(allocation_metrics.get("raw_q_mean")))
        clipped_q_values.append(_scalar(allocation_metrics.get("clipped_q_mean")))
        q_clip_fractions.append(_scalar(allocation_metrics.get("q_clip_fraction")))
        stance_q_contributions.append(
            _scalar(allocation_metrics.get("stance_q_contribution_mean"))
        )
        swing_q_contributions.append(
            _scalar(allocation_metrics.get("swing_q_contribution_mean"))
        )
        allocated_q_sums.append(
            _scalar(allocation_metrics.get("allocated_q_sum_mean"))
        )
        stance_rewards.append(_scalar(allocation_metrics.get("stance_reward_mean")))
        swing_rewards.append(_scalar(allocation_metrics.get("swing_reward_mean")))
        joint_rewards.append(_scalar(allocation_metrics.get("joint_reward_mean")))
        done_bool = dones.bool()
        fall_bool = done_bool & ~env.time_out_buf.bool()
        timeout_bool = done_bool & env.time_out_buf.bool()
        step_falls = int(fall_bool.sum().item())
        fall_count += step_falls
        timeout_count += int(timeout_bool.sum().item())
        if step_falls and first_fall_step is None:
            first_fall_step = step + 1
        done_rates.append(dones.float().mean())
        fall_rates.append(fall_bool.float().mean())

        if scenario == "command_change":
            yaw_tracking_errors.append(torch.abs(env.commands[:, 2] - env.base_ang_vel[:, 2]).mean())
            command_delta = torch.norm(env.commands[:, :3] - prev_commands, dim=1)
            command_changed = command_delta > 1e-5
            if command_changed.any():
                command_switch_count += int(command_changed.sum().item())
                switch_window_remaining[command_changed] = switch_window_steps
                switch_peak_error[command_changed] = tracking_error[command_changed]
                settling_active[command_changed] = True
                settling_steps[command_changed] = 0

            switch_active = switch_window_remaining > 0
            if switch_active.any():
                active_count = int(switch_active.sum().item())
                post_switch_tracking_sum += float(tracking_error[switch_active].sum().item())
                post_switch_foot_slip_sum += float(slip_per_env[switch_active].sum().item())
                post_switch_sample_count += active_count
                switch_peak_error[switch_active] = torch.maximum(
                    switch_peak_error[switch_active],
                    tracking_error[switch_active],
                )
                switch_window_remaining[switch_active] -= 1
                finished_switch = switch_active & (switch_window_remaining == 0)
                if finished_switch.any():
                    post_switch_peak_samples.append(switch_peak_error[finished_switch].detach().cpu())

            if settling_active.any():
                settling_steps[settling_active] += 1
                settled = settling_active & (tracking_error < settle_error_threshold)
                timed_out = settling_active & (settling_steps >= settle_timeout_steps)
                completed = settled | timed_out | (settling_active & done_bool)
                if completed.any():
                    times = torch.where(
                        timed_out[completed] | done_bool[completed],
                        torch.full_like(settling_steps[completed], settle_timeout_steps),
                        settling_steps[completed],
                    )
                    settling_times.extend((times.float() * env.dt).detach().cpu().tolist())
                    settling_active[completed] = False
            prev_commands.copy_(env.commands[:, :3])

        if isinstance(infos, dict) and isinstance(infos.get("episode"), dict):
            ep = infos["episode"]
            num_episodes = _scalar(ep.get("num_episodes"), 0.0)
            if num_episodes > 0:
                mean_episode_length = _scalar(ep.get("mean_episode_length"), 0.0)
                episode_length_sum += num_episodes * mean_episode_length
                episode_count += num_episodes

        if scenario == "push":
            recovery_steps[active_recovery] += 1
            recovered = active_recovery & (tracking_error < 0.25) & (pitch_abs < 0.25)
            if recovered.any():
                recovery_times.extend((recovery_steps[recovered].float() * env.dt).detach().cpu().tolist())
                active_recovery[recovered] = False
            if fall_bool.any():
                recovery_failure_count += int(
                    (active_recovery & fall_bool).sum().item()
                )
                active_recovery[fall_bool] = False

    if scenario == "push":
        recovery_failure_count += int(active_recovery.sum().item())

    def mean_stack(values):
        if not values:
            return 0.0
        return float(torch.stack(values).mean().item())

    def mean_numbers(values):
        return sum(values) / len(values) if values else 0.0

    role_gap_tensor = torch.stack(role_gap_values) if role_gap_values else torch.zeros(1)
    if scenario == "command_change":
        unfinished_switch = switch_window_remaining > 0
        if unfinished_switch.any():
            post_switch_peak_samples.append(switch_peak_error[unfinished_switch].detach().cpu())
        if settling_active.any():
            settling_times.extend(
                (
                    torch.full_like(settling_steps[settling_active], settle_timeout_steps).float()
                    * env.dt
                )
                .detach()
                .cpu()
                .tolist()
            )
    peak_tensor = torch.cat(post_switch_peak_samples) if post_switch_peak_samples else torch.zeros(1)
    q_cfg = env.cfg.rewards_mappo
    q_stance_coef = float(getattr(q_cfg, "q_stance_coef", 1.0))
    q_swing_coef = float(getattr(q_cfg, "q_swing_coef", -1.0))
    episode_trials = fall_count + timeout_count + int(env.num_envs)
    survival_count = timeout_count + int(env.num_envs)
    first_fall_time = (
        float(first_fall_step) * float(env.dt)
        if first_fall_step is not None
        else float(eval_steps) * float(env.dt)
    )
    result = {
        "run": args.eval_run_label or args.load_run or "run",
        "group": args.eval_group
        or getattr(q_cfg, "reward_allocation_group", "proposed_zero_sum"),
        "training_seed": args.eval_training_seed
        if args.eval_training_seed is not None
        else "",
        "scenario": scenario,
        "checkpoint": args.checkpoint,
        "num_envs": int(num_envs),
        "eval_steps": int(eval_steps),
        "episode_cap_steps": int(env.max_episode_length),
        "episode_cap_seconds": float(env.max_episode_length_s),
        "q_stance_coef": q_stance_coef,
        "q_swing_coef": q_swing_coef,
        "allocation_sum": q_stance_coef + q_swing_coef,
        "allocation_gap": q_stance_coef - q_swing_coef,
        "abs_allocation_strength": abs(q_stance_coef) + abs(q_swing_coef),
        "tracking_error": mean_stack(tracking_errors),
        "foot_slip": mean_stack(slip_values),
        "done_rate": mean_stack(done_rates),
        "fall_rate": mean_stack(fall_rates),
        "pitch_rms": float(torch.sqrt(torch.stack(pitch_values).mean()).item()) if pitch_values else 0.0,
        "episode_length": episode_length_sum / episode_count if episode_count > 0 else 0.0,
        "role_gap_std": float(torch.std(role_gap_tensor, unbiased=False).item()),
        "raw_q_mean": mean_numbers(raw_q_values),
        "clipped_q_mean": mean_numbers(clipped_q_values),
        "q_clip_fraction": mean_numbers(q_clip_fractions),
        "stance_q_contribution_mean": mean_numbers(stance_q_contributions),
        "swing_q_contribution_mean": mean_numbers(swing_q_contributions),
        "allocated_q_sum": mean_numbers(allocated_q_sums),
        "stance_reward": mean_numbers(stance_rewards),
        "swing_reward": mean_numbers(swing_rewards),
        "joint_reward": mean_numbers(joint_rewards),
        "recovery_time": sum(recovery_times) / len(recovery_times) if recovery_times else 0.0,
        "push_count": push_count,
        "recovery_count": len(recovery_times),
        "recovery_success_rate": (
            len(recovery_times) / recovery_attempt_count
            if recovery_attempt_count
            else 0.0
        ),
        "recovery_success_count": len(recovery_times),
        "recovery_failure_count": recovery_failure_count,
        "falls_per_100_episodes": (
            100.0 * fall_count / episode_trials if episode_trials else 0.0
        ),
        "survival_rate": survival_count / episode_trials if episode_trials else 1.0,
        "first_fall_time": first_fall_time,
        "first_fall_observed": int(first_fall_step is not None),
        "fall_count": fall_count,
        "timeout_count": timeout_count,
        "post_switch_tracking_error": (
            post_switch_tracking_sum / post_switch_sample_count if post_switch_sample_count else 0.0
        ),
        "post_switch_peak_error": float(peak_tensor.mean().item()) if post_switch_peak_samples else 0.0,
        "settling_time": sum(settling_times) / len(settling_times) if settling_times else 0.0,
        "yaw_tracking_error": mean_stack(yaw_tracking_errors),
        "switch_window_foot_slip": (
            post_switch_foot_slip_sum / post_switch_sample_count if post_switch_sample_count else 0.0
        ),
        "command_switch_count": command_switch_count,
    }

    out_path = Path(args.eval_out or "experiments/robustness_eval/eval_metrics.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exists = out_path.exists()
    if exists:
        with open(out_path, newline="") as f:
            existing_fields = next(csv.reader(f), [])
        if existing_fields and existing_fields != list(result.keys()):
            raise ValueError(
                f"{out_path} has a different CSV schema. Use a new --eval-out path for the updated metrics."
            )
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(result)
    print("wrote", os.path.abspath(out_path))
    print(result)


if __name__ == "__main__":
    evaluate(get_args())
