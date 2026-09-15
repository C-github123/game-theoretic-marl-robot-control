#!/usr/bin/env python3
"""Reject paper launches that resolve Python modules from another project."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
EXPECTED_PYTHON = Path(
    "/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python"
).resolve()
EXPECTED_ISAAC = Path(
    "/data/xiuze_xia/jingwen/isaacgym/isaacgym/python/isaacgym"
).resolve()
CONDA_EXE = Path("/data/xiuze_xia/jingwen/anaconda3/bin/conda")


def _inside(path: str, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def collect_environment() -> dict:
    # Isaac Gym must be imported before torch in Preview 4 applications.
    import isaacgym
    import legged_gym
    import rsl_rl_marl
    import torch

    try:
        conda_envs = subprocess.run(
            [str(CONDA_EXE), "info", "--envs"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        conda_envs = f"unavailable: {exc}"

    result = {
        "checked_at": datetime.datetime.now()
        .astimezone()
        .isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": str(Path(sys.executable).resolve()),
        "command_v_python": str(Path(sys.executable).parent / "python"),
        "python_version": platform.python_version(),
        "sys_path": list(sys.path),
        "isaacgym": str(Path(isaacgym.__file__).resolve()),
        "legged_gym": str(Path(legged_gym.__file__).resolve()),
        "rsl_rl_marl": str(Path(rsl_rl_marl.__file__).resolve()),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "PYTHONNOUSERSITE": os.environ.get("PYTHONNOUSERSITE", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME", ""),
        "TORCH_EXTENSIONS_DIR": os.environ.get("TORCH_EXTENSIONS_DIR", ""),
        "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", ""),
        "conda_environment": os.environ.get("CONDA_DEFAULT_ENV")
        or Path(sys.prefix).name,
        "conda_prefix": os.environ.get("CONDA_PREFIX", sys.prefix),
        "conda_info_envs": conda_envs,
    }
    return result


def validate_environment(result: dict) -> None:
    failures = []
    if Path(result["python"]) != EXPECTED_PYTHON:
        failures.append(
            f"python resolved to {result['python']}, expected {EXPECTED_PYTHON}"
        )
    if not _inside(result["isaacgym"], EXPECTED_ISAAC):
        failures.append(
            f"isaacgym resolved outside {EXPECTED_ISAAC}: {result['isaacgym']}"
        )
    if not _inside(result["legged_gym"], REPO / "legged_gym"):
        failures.append(
            f"legged_gym resolved outside this repository: {result['legged_gym']}"
        )
    if not _inside(result["rsl_rl_marl"], REPO / "rsl_rl_marl"):
        failures.append(
            f"rsl_rl_marl resolved outside this repository: {result['rsl_rl_marl']}"
        )
    if result["PYTHONNOUSERSITE"] != "1":
        failures.append("PYTHONNOUSERSITE must be 1")
    if failures:
        raise RuntimeError("paper environment validation failed:\n- " + "\n- ".join(failures))


def write_report(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Paper runtime environment",
        "",
        f"Validated: {result['checked_at']}",
        "",
        "The environment validation passed. Formal launchers run this check again before every training and evaluation process.",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for key in (
        "host",
        "python",
        "command_v_python",
        "python_version",
        "conda_environment",
        "conda_prefix",
        "isaacgym",
        "legged_gym",
        "rsl_rl_marl",
        "torch_version",
        "torch_cuda_version",
        "cuda_available",
        "cuda_device_count",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "XDG_CACHE_HOME",
        "TORCH_EXTENSIONS_DIR",
        "MPLCONFIGDIR",
    ):
        value = str(result[key]).replace("|", "\\|")
        lines.append(f"| `{key}` | `{value}` |")
    lines.extend(
        [
            "",
            "## conda info --envs",
            "",
            "```text",
            result["conda_info_envs"],
            "```",
            "",
            "## sys.path",
            "",
            "```text",
            *result["sys_path"],
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = collect_environment()
    validate_environment(result)
    if args.report:
        write_report(args.report, result)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("paper environment validation passed")
        print(f"python={result['python']}")
        print(f"isaacgym={result['isaacgym']}")
        print(f"legged_gym={result['legged_gym']}")
        print(f"rsl_rl_marl={result['rsl_rl_marl']}")


if __name__ == "__main__":
    main()
