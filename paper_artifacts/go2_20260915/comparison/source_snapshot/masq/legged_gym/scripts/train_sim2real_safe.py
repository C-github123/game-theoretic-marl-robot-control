#!/usr/bin/env python3
"""Fine-tune the formal Go2 MAPPO checkpoint under deployment-safe targets."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import isaacgym  # noqa: F401  # Must precede torch.
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


TRAINING_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = TRAINING_ROOT.parents[1]
DEFAULT_SOURCE = (
    TRAINING_ROOT
    / "logs/rough_go2_mappo_main3seed_fixed"
    / "May23_22-05-04_zero_sum_q0015_s3_3000/model_3000.pt"
)
FORMAL_SOURCE_SHA256 = "0c22159ffabca993d689514402b066439d41cab55aea036a5bf184456464766e"
ALLOWED_MARGINS = (0.02, 0.05, 0.08)
ALLOWED_LEARNING_RATES = (1.0e-4, 3.0e-5)
REWARD_SWEEP_LABEL = "SIM2REAL_SAFE_REWARD_SWEEP"
REWARD_SWEEP_RAW_SCALES = (-0.75, -2.5, -7.5, -25.0, -75.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def configure(args):
    label = args.sim2real_label or "SIM2REAL_SAFE_FINETUNE"
    args.task = (
        "go2_mappo_sim2real_safe_b2"
        if label == "SIM2REAL_SAFE_B2"
        else "go2_mappo_sim2real_safe"
    )
    if args.seed is None:
        args.seed = 3
    if args.seed != 3:
        raise ValueError("Phase-4 safety development is restricted to seed 3")

    ablation = (args.sim2real_ablation or "A").upper()
    if ablation not in ("A", "B", "C"):
        raise ValueError("--sim2real-ablation must be A, B, or C")
    margin = 0.05 if args.safe_target_margin is None else args.safe_target_margin
    if margin not in ALLOWED_MARGINS:
        raise ValueError(f"safe target margin must be one of {ALLOWED_MARGINS}")
    learning_rate = (
        1.0e-4 if args.mappo_learning_rate is None else args.mappo_learning_rate
    )
    if learning_rate not in ALLOWED_LEARNING_RATES:
        raise ValueError(f"fine-tune learning rate must be one of {ALLOWED_LEARNING_RATES}")

    default_raw_scale = 0.0 if ablation == "A" else -0.25
    raw_scale = (
        default_raw_scale
        if args.raw_target_penalty_scale is None
        else args.raw_target_penalty_scale
    )
    default_inactive_coef = 1.0e-4 if ablation == "C" else 0.0
    inactive_coef = (
        default_inactive_coef
        if args.inactive_role_regularization_coef is None
        else args.inactive_role_regularization_coef
    )
    proximity_scale = (
        -0.20
        if args.joint_limit_proximity_scale is None
        else args.joint_limit_proximity_scale
    )
    if ablation == "A" and (raw_scale != 0.0 or inactive_coef != 0.0):
        raise ValueError("A requires zero raw-target and inactive-role penalties")
    if ablation == "B" and (raw_scale >= 0.0 or inactive_coef != 0.0):
        raise ValueError("B requires a negative raw-target scale and zero inactive coefficient")
    if ablation == "C" and (raw_scale >= 0.0 or inactive_coef <= 0.0):
        raise ValueError("C requires raw-target and inactive-role regularization")
    if proximity_scale >= 0.0:
        raise ValueError("joint-limit proximity reward scale must be negative")

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.seed = args.seed
    env_cfg.sim2real_safety.margin_rad = margin
    env_cfg.sim2real_safety.raw_target_penalty_scale = raw_scale
    env_cfg.rewards.scales.raw_target_violation = raw_scale
    env_cfg.rewards.scales.joint_limit_proximity = proximity_scale
    train_cfg.seed = args.seed
    train_cfg.algorithm.learning_rate = learning_rate
    train_cfg.algorithm.schedule = "fixed"
    train_cfg.algorithm.inactive_role_regularization_coef = inactive_coef
    train_cfg.runner.resume = False
    if args.sim2real_save_interval is not None:
        if args.sim2real_save_interval <= 0:
            raise ValueError("--sim2real-save-interval must be positive")
        train_cfg.runner.save_interval = args.sim2real_save_interval
    if args.max_iterations is None:
        args.max_iterations = 500
    if label == "SIM2REAL_SAFE_B2":
        required = {
            "ablation": (ablation, "B"),
            "margin_rad": (margin, 0.05),
            "learning_rate": (learning_rate, 3.0e-5),
            "raw_target_penalty_scale": (raw_scale, -0.25),
            "inactive_role_regularization_coef": (inactive_coef, 0.0),
        }
        mismatches = {
            key: value for key, value in required.items() if value[0] != value[1]
        }
        if mismatches:
            raise ValueError(f"SIM2REAL_SAFE_B2 fixed-setting mismatch: {mismatches}")
        train_cfg.runner.experiment_name = "rough_go2_mappo_sim2real_safe_b2"
        train_cfg.runner.save_interval = args.sim2real_save_interval or 250
        train_cfg.runner.plot_interval = 250
        env_cfg.sim2real_safety.label = label
    elif label == REWARD_SWEEP_LABEL:
        expected_target = 750 if args.adaptation_resume_checkpoint else 300
        required = {
            "ablation": (ablation, "B"),
            "margin_rad": (margin, 0.05),
            "learning_rate": (learning_rate, 3.0e-5),
            "inactive_role_regularization_coef": (inactive_coef, 0.0),
            "joint_limit_proximity_scale": (proximity_scale, -0.20),
            "fine_tune_iterations": (args.max_iterations, expected_target),
        }
        mismatches = {
            key: value for key, value in required.items() if value[0] != value[1]
        }
        if mismatches:
            raise ValueError(f"reward-sweep fixed-setting mismatch: {mismatches}")
        if raw_scale not in REWARD_SWEEP_RAW_SCALES:
            raise ValueError(
                f"reward-sweep raw scale {raw_scale} is not in "
                f"{REWARD_SWEEP_RAW_SCALES}"
            )
        train_cfg.runner.experiment_name = "rough_go2_mappo_sim2real_reward_sweep"
        train_cfg.runner.save_interval = 100
        train_cfg.runner.plot_interval = 100
        env_cfg.sim2real_safety.label = label
    if args.run_name is None:
        if label == "SIM2REAL_SAFE_B2":
            args.run_name = "SIM2REAL_SAFE_B2_margin005_lr3e-5_seed3"
        else:
            lr_label = "1e-4" if learning_rate == 1.0e-4 else "3e-5"
            args.run_name = (
                f"SIM2REAL_SAFE_FINETUNE_{ablation}_m{int(margin * 1000):03d}_"
                f"lr{lr_label}_s3"
            )
    if label == "SIM2REAL_SAFE_B2":
        required_tokens = ("SIM2REAL_SAFE_B2", "margin005", "lr3e-5", "seed3")
        missing = [token for token in required_tokens if token not in args.run_name]
        if missing:
            raise ValueError(f"B2 run name is missing required tokens: {missing}")
    settings = {
        "label": label,
        "ablation": ablation,
        "margin_rad": margin,
        "learning_rate": learning_rate,
        "raw_target_penalty_scale": raw_scale,
        "joint_limit_proximity_scale": proximity_scale,
        "inactive_role_regularization_coef": inactive_coef,
        "seed": args.seed,
        "fine_tune_iterations": args.max_iterations,
    }
    if label == REWARD_SWEEP_LABEL:
        settings["raw_target_penalty_multiplier"] = abs(raw_scale / -0.25)
        settings["initial_environment_reset"] = True
    return env_cfg, train_cfg, settings


def record_provenance(run_dir: Path, source: Path, env_cfg, train_cfg, settings, checkpoint):
    copied_source = run_dir / "source_model_3000.pt"
    # Segmented adaptation runs all preserve the same immutable formal source.
    # A same-filesystem hard link keeps a byte-identical provenance artifact
    # without consuming another checkpoint-sized extent for every segment.
    try:
        os.link(source, copied_source)
        source_copy_storage = "hardlink"
    except OSError:
        shutil.copy2(source, copied_source)
        source_copy_storage = "copy"
    source_config_dir = run_dir / "source_config"
    source_config_dir.mkdir(parents=True, exist_ok=True)
    source_files = (
        TRAINING_ROOT / "legged_gym/envs/go2/go2_config.py",
        TRAINING_ROOT / "legged_gym/envs/go2/go2_config_mappo.py",
        TRAINING_ROOT / "experiments/mappo_main3seed/run_train_3seed.sh",
    )
    copied_configs = []
    for source_file in source_files:
        destination = source_config_dir / source_file.name
        shutil.copy2(source_file, destination)
        copied_configs.append(
            {
                "source": str(source_file.resolve()),
                "copy": str(destination.resolve()),
                "sha256": sha256(source_file),
            }
        )

    model_shapes = {
        key: list(value.shape)
        for key, value in checkpoint["model_state_dict"].items()
    }
    source_optimizer_lrs = {
        name: [float(group["lr"]) for group in checkpoint[name]["param_groups"]]
        for name in (
            "swing_optimizer_state_dict",
            "stance_optimizer_state_dict",
            "critic_optimizer_state_dict",
        )
    }
    provenance = {
        **settings,
        "source_checkpoint": str(source.resolve()),
        "source_checkpoint_copy": str(copied_source.resolve()),
        "source_checkpoint_copy_storage": source_copy_storage,
        "source_checkpoint_sha256": sha256(source),
        "source_checkpoint_copy_sha256": sha256(copied_source),
        "source_checkpoint_iteration": int(checkpoint.get("iter", -1)),
        "source_optimizer_lrs": source_optimizer_lrs,
        "optimizer_state_restored": True,
        "optimizer_learning_rate_overridden_after_restore": settings["learning_rate"],
        "source_formal_overrides": {
            "actor_observation_dim": 54,
            "actor_hidden_dims": [512, 256, 128],
            "actor_output_dim": 12,
            "actor_activation": "elu",
            "adv_q_scale": 0.0015,
            "q_kappa": 0.20,
            "q_clip": 0.03,
            "zero_sum_warmup_iter": 80,
            "zero_sum_ramp_end_iter": 140,
            "seed": 3,
        },
        "actor_critic_state_shapes": model_shapes,
        "source_config_copies": copied_configs,
        "adapted_env_config": class_to_dict(env_cfg),
        "adapted_train_config": class_to_dict(train_cfg),
        "real_lowcmd": "DISABLED",
    }
    label = settings["label"]
    write_json(run_dir / f"{label}_provenance.json", provenance)
    write_json(run_dir / "source_actor_architecture.json", model_shapes)
    readme = (
        f"# {label}\n\n"
        "- Original paper policy: `source_model_3000.pt` (immutable initialization copy).\n"
        "- Sim-to-Real adapted policy: `model_<fine-tune-iteration>.pt`.\n"
        "- These are different checkpoints; adapted files do not replace paper results.\n"
        "- REAL Go2 LowCmd: DISABLED.\n"
    )
    with (run_dir / "README.md").open("w") as stream:
        stream.write(readme)


def main() -> None:
    args = get_args()
    env_cfg, train_cfg, settings = configure(args)
    source = Path(args.source_checkpoint or DEFAULT_SOURCE).resolve(strict=True)
    source_hash_before = sha256(source)
    if source_hash_before != FORMAL_SOURCE_SHA256:
        raise RuntimeError(
            f"formal checkpoint hash mismatch: {source_hash_before} != {FORMAL_SOURCE_SHA256}"
        )

    env, _ = task_registry.make_env(
        name=args.task, args=args, env_cfg=env_cfg
    )
    if settings["label"] == REWARD_SWEEP_LABEL:
        # The legacy evaluator exposed that the raw simulator spawn state has
        # hip/thigh near zero and calf at its hard limit. Start every sweep
        # candidate from the normal randomized standing reset instead.
        env.reset()
    log_root = args.sim2real_log_root or "default"
    if settings["label"] in ("SIM2REAL_SAFE_B2", REWARD_SWEEP_LABEL) and log_root == "default":
        raise RuntimeError(f"{settings['label']} requires an explicit --sim2real-log-root")
    if settings["label"] in ("SIM2REAL_SAFE_B2", REWARD_SWEEP_LABEL):
        train_cfg.runner.zero_sum_compare_dir = str(
            Path(log_root).resolve() / f"{settings['label']}_compare"
        )
    runner, train_cfg = task_registry.make_mappo_alg_runner(
        env=env, name=None, args=args, train_cfg=train_cfg, log_root=log_root
    )
    run_dir = Path(runner.log_dir).resolve()

    checkpoint = torch.load(str(source), map_location=runner.device)
    runner.load(str(source), load_optimizer=True)
    start_iteration = 0
    if args.adaptation_resume_checkpoint is not None:
        resume_path = Path(args.adaptation_resume_checkpoint).resolve(strict=True)
        resume_provenance_path = (
            resume_path.parent / f"{settings['label']}_provenance.json"
        ).resolve(strict=True)
        with resume_provenance_path.open() as stream:
            resume_provenance = json.load(stream)
        checks = {
            "label": settings["label"],
            "ablation": settings["ablation"],
            "margin_rad": settings["margin_rad"],
            "learning_rate": settings["learning_rate"],
            "raw_target_penalty_scale": settings["raw_target_penalty_scale"],
            "joint_limit_proximity_scale": settings["joint_limit_proximity_scale"],
            "inactive_role_regularization_coef": settings[
                "inactive_role_regularization_coef"
            ],
            "source_checkpoint_sha256": FORMAL_SOURCE_SHA256,
        }
        mismatches = {
            key: (resume_provenance.get(key), expected)
            for key, expected in checks.items()
            if resume_provenance.get(key) != expected
        }
        if mismatches:
            raise RuntimeError(f"adaptation resume provenance mismatch: {mismatches}")
        resume_checkpoint = torch.load(str(resume_path), map_location=runner.device)
        runner.load(str(resume_path), load_optimizer=True)
        start_iteration = int(resume_checkpoint.get("iter", -1))
        if start_iteration < 0:
            raise RuntimeError("adaptation resume checkpoint has no valid iteration")
        settings["adaptation_resume_checkpoint"] = str(resume_path)
        settings["adaptation_resume_checkpoint_sha256"] = sha256(resume_path)
        settings["adaptation_start_iteration"] = start_iteration
    # Preserve Adam moments from the compatible formal checkpoint, but never
    # preserve its terminal 1e-5 learning rate.
    runner.alg.learning_rate = settings["learning_rate"]
    for optimizer in (
        runner.alg.swing_optimizer,
        runner.alg.stance_optimizer,
        runner.alg.critic_optimizer,
    ):
        for group in optimizer.param_groups:
            group["lr"] = settings["learning_rate"]
    # Adaptation checkpoint numbers are 0..N, not 3000..3000+N.
    runner.current_learning_iteration = start_iteration
    record_provenance(run_dir, source, env_cfg, train_cfg, settings, checkpoint)
    print(settings["label"] + "_RUN_DIR " + str(run_dir), flush=True)
    print(settings["label"] + "_SETTINGS " + json.dumps(settings, sort_keys=True), flush=True)

    target_iteration = int(train_cfg.runner.max_iterations)
    if target_iteration <= start_iteration:
        raise RuntimeError(
            f"target iteration {target_iteration} must exceed resume iteration {start_iteration}"
        )
    runner.learn(
        num_learning_iterations=target_iteration - start_iteration,
        init_at_random_ep_len=True,
    )
    source_hash_after = sha256(source)
    if source_hash_after != source_hash_before:
        raise RuntimeError("source checkpoint changed during fine-tuning")
    write_json(
        run_dir / f"{settings['label']}_completion.json",
        {
            "status": "COMPLETE",
            **settings,
            "source_checkpoint_sha256_before": source_hash_before,
            "source_checkpoint_sha256_after": source_hash_after,
            "adaptation_start_iteration": start_iteration,
            "adaptation_target_iteration": target_iteration,
            "iterations_executed_this_segment": target_iteration - start_iteration,
            "final_checkpoint": str((run_dir / f"model_{target_iteration}.pt").resolve()),
            "real_lowcmd": "DISABLED",
        },
    )
    checkpoint_learning_rates = {}
    for checkpoint_path in sorted(run_dir.glob("model_*.pt")):
        saved = torch.load(str(checkpoint_path), map_location="cpu")
        checkpoint_learning_rates[checkpoint_path.name] = {
            key: [float(group["lr"]) for group in saved[key]["param_groups"]]
            for key in (
                "swing_optimizer_state_dict",
                "stance_optimizer_state_dict",
                "critic_optimizer_state_dict",
            )
        }
    write_json(
        run_dir / f"{settings['label']}_checkpoint_learning_rates.json",
        {
            "label": settings["label"],
            "schedule": "fixed",
            "checkpoints": checkpoint_learning_rates,
        },
    )
    env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
