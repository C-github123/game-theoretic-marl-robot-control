#!/usr/bin/env python3
"""Run the fixed D1/D2/D3 dynamics-robust fine-tuning protocol."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import isaacgym  # noqa: F401  # Must precede torch.
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SOURCE = Path(
    "/tmp/rough_go2_mappo_sim2real_safe_cont750/"
    "Sep02_10-31-42_SIM2REAL_SAFE_FINETUNE_B_safe_raw_m020_lr1e-4_s3_CONT400_750/"
    "model_750.pt"
)
SOURCE_SHA256 = "acd209f4b13bf64fb7e8739e3d14a99943aa14efa2026de57560eb9ebcd515f8"
TASK_BY_VARIANT = {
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


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def configure(args):
    variant = (args.sim2real_ablation or "").upper()
    if variant not in TASK_BY_VARIANT:
        raise ValueError("--sim2real-ablation must be D1, D2, or D3")
    args.task = TASK_BY_VARIANT[variant]
    args.seed = 3 if args.seed is None else args.seed
    args.max_iterations = 300 if args.max_iterations is None else args.max_iterations
    learning_rate = (
        3.0e-5 if args.mappo_learning_rate is None else args.mappo_learning_rate
    )
    save_interval = (
        100 if args.sim2real_save_interval is None else args.sim2real_save_interval
    )
    required = {
        "seed": (args.seed, 3),
        "max_iterations": (args.max_iterations, 300),
        "learning_rate": (learning_rate, 3.0e-5),
        "save_interval": (save_interval, 100),
    }
    mismatches = {
        key: values for key, values in required.items() if values[0] != values[1]
    }
    if mismatches:
        raise ValueError(f"fixed D1/D2/D3 protocol mismatch: {mismatches}")
    if not args.sim2real_log_root or args.sim2real_log_root == "default":
        raise ValueError("an explicit --sim2real-log-root is required")

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.seed = 3
    train_cfg.seed = 3
    train_cfg.algorithm.learning_rate = learning_rate
    train_cfg.algorithm.schedule = "fixed"
    train_cfg.runner.max_iterations = 300
    train_cfg.runner.save_interval = 100
    train_cfg.runner.plot_interval = 100
    train_cfg.runner.resume = False
    default_run_name = f"SIM2REAL_DYNAMICS_ROBUST_{variant}_seed3_lr3e-5_300"
    args.run_name = args.run_name or default_run_name
    train_cfg.runner.run_name = args.run_name
    train_cfg.runner.zero_sum_compare_dir = str(
        Path(args.sim2real_log_root).resolve() / f"{variant}_compare"
    )
    settings = {
        "label": "SIM2REAL_DYNAMICS_ROBUST",
        "variant": variant,
        "task": args.task,
        "seed": 3,
        "learning_rate": learning_rate,
        "iterations": 300,
        "save_interval": 100,
        "actor_observation_dim": 54,
        "actor_action_dim": 12,
        "actor_hidden_dims": [512, 256, 128],
        "actor_activation": "elu",
        "candidate_b_smooth_limiter_retained": True,
        "candidate_b_raw_target_penalty_retained": True,
        "dynamic_penalty_enabled": variant in ("D1", "D3"),
        "new_dynamics_randomization_enabled": variant in ("D2", "D3"),
        "real_lowcmd": "DISABLED",
    }
    return variant, env_cfg, train_cfg, settings


def record_provenance(run_dir, source, checkpoint, env_cfg, train_cfg, settings):
    copied_source = run_dir / "source_model_750.pt"
    try:
        os.link(source, copied_source)
        storage = "hardlink"
    except OSError:
        shutil.copy2(source, copied_source)
        storage = "copy"
    source_shapes = {
        name: list(value.shape)
        for name, value in checkpoint["model_state_dict"].items()
    }
    source_optimizer_lrs = {
        name: [float(group["lr"]) for group in checkpoint[name]["param_groups"]]
        for name in (
            "swing_optimizer_state_dict",
            "stance_optimizer_state_dict",
            "critic_optimizer_state_dict",
        )
    }
    source_files = [
        PROJECT_ROOT
        / "new/mappo_zero/legged_gym/envs/go2/go2_config_sim2real_dynamics_robust.py",
        PROJECT_ROOT
        / "new/mappo_zero/legged_gym/envs/go2/go2_env_sim2real_dynamics_robust.py",
        PROJECT_ROOT
        / "new/mappo_zero/legged_gym/envs/go2/dynamic_joint_safety.py",
    ]
    config_dir = run_dir / "source_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    source_copies = []
    for source_file in source_files:
        destination = config_dir / source_file.name
        shutil.copy2(source_file, destination)
        source_copies.append(
            {
                "source": str(source_file.resolve()),
                "copy": str(destination.resolve()),
                "sha256": sha256(source_file),
            }
        )
    payload = {
        **settings,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": sha256(source),
        "source_checkpoint_iteration": int(checkpoint.get("iter", -1)),
        "source_checkpoint_copy": str(copied_source),
        "source_checkpoint_copy_sha256": sha256(copied_source),
        "source_checkpoint_copy_storage": storage,
        "source_optimizer_learning_rates": source_optimizer_lrs,
        "optimizer_state_restored": True,
        "optimizer_learning_rate_after_restore": 3.0e-5,
        "actor_critic_state_shapes": source_shapes,
        "environment_config": class_to_dict(env_cfg),
        "training_config": class_to_dict(train_cfg),
        "implementation_copies": source_copies,
    }
    write_json(run_dir / "SIM2REAL_DYNAMICS_ROBUST_provenance.json", payload)


def main() -> None:
    args = get_args()
    variant, env_cfg, train_cfg, settings = configure(args)
    source = Path(args.source_checkpoint or DEFAULT_SOURCE).resolve(strict=True)
    source_hash_before = sha256(source)
    if source_hash_before != SOURCE_SHA256:
        raise RuntimeError(
            f"source checkpoint hash mismatch: {source_hash_before} != {SOURCE_SHA256}"
        )

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    env.reset()
    runner, _ = task_registry.make_mappo_alg_runner(
        env=env,
        name=None,
        args=args,
        train_cfg=train_cfg,
        log_root=str(Path(args.sim2real_log_root).resolve()),
    )
    run_dir = Path(runner.log_dir).resolve()
    checkpoint = torch.load(str(source), map_location=runner.device)
    runner.load(str(source), load_optimizer=True)
    runner.alg.learning_rate = 3.0e-5
    for optimizer in (
        runner.alg.swing_optimizer,
        runner.alg.stance_optimizer,
        runner.alg.critic_optimizer,
    ):
        for group in optimizer.param_groups:
            group["lr"] = 3.0e-5
    runner.current_learning_iteration = 0
    record_provenance(
        run_dir, source, checkpoint, env_cfg, train_cfg, settings
    )
    print(f"SIM2REAL_DYNAMICS_ROBUST_RUN_DIR {run_dir}", flush=True)
    print(
        "SIM2REAL_DYNAMICS_ROBUST_SETTINGS "
        + json.dumps(settings, sort_keys=True),
        flush=True,
    )
    runner.learn(num_learning_iterations=300, init_at_random_ep_len=True)

    source_hash_after = sha256(source)
    if source_hash_after != source_hash_before:
        raise RuntimeError("source model_750.pt changed during fine-tuning")
    checkpoints = {}
    for iteration in (100, 200, 300):
        checkpoint_path = run_dir / f"model_{iteration}.pt"
        if not checkpoint_path.is_file():
            raise RuntimeError(f"required checkpoint missing: {checkpoint_path}")
        saved = torch.load(str(checkpoint_path), map_location="cpu")
        checkpoints[str(iteration)] = {
            "path": str(checkpoint_path),
            "sha256": sha256(checkpoint_path),
            "saved_iteration": int(saved.get("iter", -1)),
            "optimizer_learning_rates": {
                name: [float(group["lr"]) for group in saved[name]["param_groups"]]
                for name in (
                    "swing_optimizer_state_dict",
                    "stance_optimizer_state_dict",
                    "critic_optimizer_state_dict",
                )
            },
        }
    write_json(
        run_dir / "SIM2REAL_DYNAMICS_ROBUST_completion.json",
        {
            "status": "COMPLETE",
            **settings,
            "source_checkpoint_sha256_before": source_hash_before,
            "source_checkpoint_sha256_after": source_hash_after,
            "checkpoints": checkpoints,
        },
    )
    env.gym.destroy_sim(env.sim)
    print(
        f"SIM2REAL_DYNAMICS_ROBUST_COMPLETE {variant} {run_dir}", flush=True
    )


if __name__ == "__main__":
    main()
