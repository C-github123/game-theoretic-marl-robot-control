"""Resolved configuration capture for paper training runs."""

from __future__ import annotations

import datetime as _datetime
import importlib
import json
import numbers
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .reward_allocation import allocation_constants


def _now() -> str:
    return _datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _primitive(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, dict):
        return {str(key): _primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_primitive(item) for item in value]
    if isinstance(value, type):
        return {
            key: _primitive(getattr(value, key))
            for key in dir(value)
            if not key.startswith("_")
        }
    if hasattr(value, "item"):
        try:
            return _primitive(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        try:
            return _primitive(value.tolist())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "__dict__"):
        return {
            key: _primitive(getattr(value, key))
            for key in dir(value)
            if not key.startswith("_") and not callable(getattr(value, key))
        }
    return str(value)


def _module_path(name: str) -> str:
    module = importlib.import_module(name)
    return os.path.realpath(getattr(module, "__file__", ""))


def _git_value(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def build_resolved_config(
    env,
    train_cfg: Dict[str, Any],
    log_dir: str,
    *,
    started_at: Optional[str] = None,
    ended_at: Optional[str] = None,
    status: str = "initialized",
    error: Optional[str] = None,
) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    q_cfg = getattr(env.cfg, "rewards_mappo")
    runner_cfg = train_cfg["runner"]
    constants = allocation_constants(
        getattr(q_cfg, "q_stance_coef", 1.0),
        getattr(q_cfg, "q_swing_coef", -1.0),
    )
    command = shlex.join([sys.executable, *sys.argv])
    git_status = _git_value(repo_root, "status", "--porcelain=v1", "-uall")

    resolved = {
        "schema_version": 1,
        "group_name": str(
            getattr(q_cfg, "reward_allocation_group", "proposed_zero_sum")
        ),
        "a": constants["q_stance_coef"],
        "b": constants["q_swing_coef"],
        **constants,
        "q_scale": float(getattr(q_cfg, "adv_q_scale", 0.0)),
        "kappa": float(getattr(q_cfg, "kappa", 0.0)),
        "q_clip": float(getattr(q_cfg, "q_clip", 0.0)),
        "warm_up_start": int(getattr(q_cfg, "zero_sum_warmup_iter", 0)),
        "warm_up_end": int(getattr(q_cfg, "zero_sum_ramp_end_iter", 0)),
        "role_reward_scale": float(getattr(q_cfg, "lambda_c", 1.0)),
        "seed": int(train_cfg.get("seed", getattr(env.cfg, "seed", 0))),
        "num_envs": int(env.num_envs),
        "training_iterations": int(runner_cfg.get("max_iterations", 0)),
        "save_interval": int(runner_cfg.get("save_interval", 0)),
        "python_path": os.path.realpath(sys.executable),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV")
        or Path(sys.prefix).name,
        "conda_prefix": os.environ.get("CONDA_PREFIX", sys.prefix),
        "isaacgym_path": _module_path("isaacgym"),
        "legged_gym_path": _module_path("legged_gym"),
        "rsl_rl_marl_path": _module_path("rsl_rl_marl"),
        "git_commit": _git_value(repo_root, "rev-parse", "HEAD"),
        "git_dirty": bool(git_status),
        "git_status": git_status,
        "launch_command": command,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "start_time": started_at or _now(),
        "end_time": ended_at,
        "status": status,
        "error": error,
        "log_dir": os.path.abspath(log_dir),
        "training_config": _primitive(train_cfg),
        "environment_config": _primitive(env.cfg),
    }
    return resolved


def write_resolved_config(log_dir: str, resolved: Dict[str, Any]) -> None:
    output_dir = Path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "resolved_config.yaml"
    json_path = output_dir / "resolved_config.json"
    serializable = _primitive(resolved)
    yaml_text = yaml.safe_dump(
        serializable, sort_keys=False, allow_unicode=True
    )
    json_text = json.dumps(
        serializable, indent=2, sort_keys=False, ensure_ascii=False
    ) + "\n"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    json_path.write_text(json_text, encoding="utf-8")


__all__ = ["build_resolved_config", "write_resolved_config"]
