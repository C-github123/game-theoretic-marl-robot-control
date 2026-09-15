#!/usr/bin/env python3
"""Record a MAPPO Go2 checkpoint using the Isaac Gym viewer frame grabber.

This smooth-camera version is for cases where play/play_mappo visualization is
normal but camera-sensor recording returns an invalid camera handle in Isaac Gym,
or where a per-frame follow camera makes the checkerboard floor look jittery.
"""

import os
import shutil
import tempfile
from pathlib import Path

import isaacgym  # noqa: F401
import numpy as np
import torch
from isaacgym import gymapi, gymtorch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry


def _configure_record_env(env_cfg, args):
    env_cfg.env.num_envs = max(int(getattr(args, "eval_num_envs", None) or 1), 1)
    env_cfg.env.test = True
    if hasattr(env_cfg.env, "record_video"):
        env_cfg.env.record_video = False
    env_cfg.terrain.curriculum = False
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = 1
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False

    scenario = (getattr(args, "eval_scenario", None) or "nominal").lower()
    if scenario == "low_friction":
        env_cfg.terrain.static_friction = 0.35
        env_cfg.terrain.dynamic_friction = 0.30
    elif scenario == "push":
        env_cfg.domain_rand.push_robots = False
    elif scenario == "command_change":
        env_cfg.commands.resampling_time = 1.0
        env_cfg.commands.ranges.lin_vel_x = [0.20, 0.75]
        env_cfg.commands.ranges.lin_vel_y = [-0.15, 0.15]
        env_cfg.commands.ranges.ang_vel_yaw = [-0.4, 0.4]
    elif scenario != "nominal":
        raise ValueError("--eval-scenario must be low_friction, push, command_change, or nominal")

    if scenario != "command_change":
        if hasattr(env_cfg.commands, "resampling_time"):
            env_cfg.commands.resampling_time = 10.0
        env_cfg.commands.ranges.lin_vel_x = [float(args.command_x if args.command_x is not None else 0.45)] * 2
        env_cfg.commands.ranges.lin_vel_y = [float(args.command_y if args.command_y is not None else 0.0)] * 2
        env_cfg.commands.ranges.ang_vel_yaw = [float(args.command_yaw if args.command_yaw is not None else 0.0)] * 2


def _apply_record_command(env, args):
    scenario = (getattr(args, "eval_scenario", None) or "nominal").lower()
    if scenario == "command_change":
        return
    env.commands[:, 0] = float(args.command_x if args.command_x is not None else 0.45)
    env.commands[:, 1] = float(args.command_y if args.command_y is not None else 0.0)
    env.commands[:, 2] = float(args.command_yaw if args.command_yaw is not None else 0.0)


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None:
        return float(default)
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None:
        return int(default)
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an int, got {value!r}") from exc


def _inject_record_push(env, step):
    interval_s = _env_float("RECORD_PUSH_INTERVAL_S", 2.0)
    interval = max(int(interval_s / env.dt), 1)
    repeat_steps = max(_env_int("RECORD_PUSH_REPEAT_STEPS", 1), 1)
    if step == 0:
        return

    push_id = int(step // interval)
    if push_id == 0:
        return
    event_step = push_id * interval
    if step < event_step or step - event_step >= repeat_steps:
        return

    mode = os.environ.get("RECORD_PUSH_MODE", "random").strip().lower()
    push_seed = _env_int("RECORD_PUSH_SEED", 2027)
    push_speed = _env_float("RECORD_PUSH_SPEED", 1.60)

    if mode == "random":
        rng = np.random.default_rng(push_seed + 9973 * push_id)
        angle = rng.uniform(-np.pi, np.pi)
        vx = push_speed * np.cos(angle)
        vy = push_speed * np.sin(angle)
    elif mode in {"fixed", "constant"}:
        vx = _env_float("RECORD_PUSH_VX", push_speed)
        vy = _env_float("RECORD_PUSH_VY", 0.0)
    elif mode in {"alternating", "diagonal", "alternating_diagonal"}:
        base_vx = _env_float("RECORD_PUSH_VX", 1.65)
        base_vy = _env_float("RECORD_PUSH_VY", 0.825)
        first_direction = _env_float("RECORD_PUSH_FIRST_DIRECTION", -1.0)
        direction = first_direction if push_id % 2 else -first_direction
        vx = base_vx * direction
        vy = base_vy * (-direction)
    elif mode == "lateral":
        first_direction = _env_float("RECORD_PUSH_FIRST_DIRECTION", -1.0)
        direction = first_direction if push_id % 2 else -first_direction
        vx = 0.0
        vy = push_speed * direction
    else:
        raise ValueError(
            "RECORD_PUSH_MODE must be random, fixed, alternating, or lateral; "
            f"got {mode!r}"
        )

    if step == event_step:
        print(
            f"[PUSH] mode={mode} step={step} id={push_id} repeat={repeat_steps} "
            f"vx={vx:.3f} vy={vy:.3f}",
            flush=True,
        )

    env.root_states[:, 7] = float(vx)
    env.root_states[:, 8] = float(vy)

    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    env.gym.set_actor_root_state_tensor_indexed(
        env.sim,
        gymtorch.unwrap_tensor(env.root_states),
        gymtorch.unwrap_tensor(env_ids),
        len(env_ids),
    )


def _set_viewer_camera_raw(env, pos, target):
    if hasattr(env, "set_camera"):
        env.set_camera(pos, target)
    else:
        env.gym.viewer_camera_look_at(
            env.viewer,
            None,
            gymapi.Vec3(float(pos[0]), float(pos[1]), float(pos[2])),
            gymapi.Vec3(float(target[0]), float(target[1]), float(target[2])),
        )


def _set_viewer_camera(env, env_id, args):
    """Set viewer camera with low-pass smoothing for follow/chase mode.

    The original viewer recorder updated the camera directly from the robot base
    at every frame. Legged locomotion makes the base oscillate slightly, and a
    direct camera lock turns that oscillation into visible ground jitter. This
    version applies an exponential moving average to camera position and target.

    Tuning without changing code:
      RECORD_CAMERA_SMOOTH_ALPHA=0.92  # default, stable for 50 FPS
      RECORD_CAMERA_SMOOTH_ALPHA=0.95  # steadier, more lag
      RECORD_CAMERA_SMOOTH_ALPHA=0.88  # tighter follow, less smoothing
    """
    base = env.root_states[env_id, :3].detach().cpu().numpy()
    mode = (args.camera_mode or "follow").lower()
    if mode == "chase":
        mode = "follow"

    if mode == "fixed":
        cam_x = float(args.camera_back if args.camera_back is not None else -1.8)
        cam_y = float(args.camera_side if args.camera_side is not None else -4.0)
        cam_z = float(args.camera_height if args.camera_height is not None else 1.55)
        target_x = float(args.camera_target_x if args.camera_target_x is not None else 1.8)
        target_y = float(args.camera_target_y if args.camera_target_y is not None else 0.0)
        target_z = float(args.camera_target_z if args.camera_target_z is not None else 0.25)
        pos = np.array([base[0] + cam_x, base[1] + cam_y, base[2] + cam_z], dtype=np.float32)
        target = np.array([base[0] + target_x, base[1] + target_y, base[2] + target_z], dtype=np.float32)
        _set_viewer_camera_raw(env, pos, target)
        return

    back = float(args.camera_back if args.camera_back is not None else 2.2)
    side = float(args.camera_side if args.camera_side is not None else 1.2)
    height = float(args.camera_height if args.camera_height is not None else 0.75)
    target_x = float(args.camera_target_x if args.camera_target_x is not None else 0.25)
    target_y = float(args.camera_target_y if args.camera_target_y is not None else 0.0)
    target_z = float(args.camera_target_z if args.camera_target_z is not None else 0.28)
    desired_pos = np.array([base[0] - back, base[1] - side, base[2] + height], dtype=np.float32)
    desired_target = np.array([base[0] + target_x, base[1] + target_y, base[2] + target_z], dtype=np.float32)

    alpha = float(os.environ.get("RECORD_CAMERA_SMOOTH_ALPHA", "0.92"))
    alpha = float(np.clip(alpha, 0.0, 0.99))

    state = getattr(env, "_record_camera_smooth_state", None)
    if state is None:
        state = {}
        setattr(env, "_record_camera_smooth_state", state)

    key = int(env_id)
    if key not in state or alpha <= 0.0:
        smooth_pos = desired_pos.copy()
        smooth_target = desired_target.copy()
    else:
        prev_pos, prev_target = state[key]
        smooth_pos = alpha * prev_pos + (1.0 - alpha) * desired_pos
        smooth_target = alpha * prev_target + (1.0 - alpha) * desired_target

    state[key] = (smooth_pos, smooth_target)
    _set_viewer_camera_raw(env, smooth_pos, smooth_target)


def _write_viewer_frame(env, frame_path):
    env.gym.step_graphics(env.sim)
    env.gym.draw_viewer(env.viewer, env.sim, True)
    env.gym.write_viewer_image_to_file(env.viewer, str(frame_path))


def _frames_to_video(frame_dir, out_path, fps, width=None, height=None):
    import cv2

    frame_paths = sorted(Path(frame_dir).glob("frame_*.png"))
    if not frame_paths:
        raise RuntimeError(f"No frames were written under {frame_dir}")

    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Cannot read first frame: {frame_paths[0]}")

    if width and height:
        size = (int(width), int(height))
    else:
        size = (first.shape[1], first.shape[0])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if suffix == ".mp4" else "XVID"))
    writer = cv2.VideoWriter(str(out_path), fourcc, int(fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not open video writer for {out_path}")

    try:
        for p in frame_paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Cannot read frame: {p}")
            if (img.shape[1], img.shape[0]) != size:
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            writer.write(img)
    finally:
        writer.release()


def record(args):
    args.headless = False
    if args.task == "go2":
        args.task = "go2_mappo"

    fps = int(args.video_fps or 50)
    frames = int(args.video_frames or 600)
    warmup_steps = int(args.video_warmup_steps or 80)
    env_id = int(args.camera_env_id or 0)
    out_path = Path(args.video_out or "videos/mappo_policy_viewer.mp4")
    scenario = (args.eval_scenario or "nominal").lower()

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    _configure_record_env(env_cfg, args)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if env.viewer is None:
        raise RuntimeError("Isaac Gym viewer is not available. Run this script in the same display setup where play_mappo.py can visualize normally.")
    if env_id < 0 or env_id >= env.num_envs:
        raise ValueError(f"--camera-env-id must be in [0, {env.num_envs - 1}]")

    train_cfg.runner.resume = True
    runner, _ = task_registry.make_mappo_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
    )
    policy = runner.get_inference_policy(device=env.device)

    _apply_record_command(env, args)
    env.compute_observations()
    obs = env.get_multi_agent_observations()

    keep_frames = bool(getattr(args, "video_keep_frames", False))
    frame_root = out_path.parent / (out_path.stem + "_frames")
    if frame_root.exists():
        shutil.rmtree(frame_root)
    frame_root.mkdir(parents=True, exist_ok=True)

    try:
        for _ in range(max(warmup_steps, 0)):
            with torch.no_grad():
                actions = policy(obs)
                obs, _, _, _, _ = env.step(actions)
                _apply_record_command(env, args)
                env.compute_observations()
                obs = env.get_multi_agent_observations()

        for frame_idx in range(frames):
            if scenario == "push":
                _inject_record_push(env, frame_idx)
            with torch.no_grad():
                actions = policy(obs)
                obs, _, _, _, _ = env.step(actions)
                _apply_record_command(env, args)
                env.compute_observations()
                obs = env.get_multi_agent_observations()
            _set_viewer_camera(env, env_id, args)
            frame_path = frame_root / f"frame_{frame_idx:06d}.png"
            _write_viewer_frame(env, frame_path)
            if (frame_idx + 1) % max(fps, 1) == 0:
                print(f"captured {frame_idx + 1}/{frames} frames")

        _frames_to_video(
            frame_root,
            out_path,
            fps=fps,
            width=int(args.video_width) if args.video_width else None,
            height=int(args.video_height) if args.video_height else None,
        )
    finally:
        if not keep_frames and frame_root.exists():
            shutil.rmtree(frame_root)

    print("saved video:", os.path.abspath(out_path))


if __name__ == "__main__":
    record(get_args())
