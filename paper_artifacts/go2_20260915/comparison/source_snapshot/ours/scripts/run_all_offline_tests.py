#!/usr/bin/env python3
"""Run all repository tests without requiring pytest or launching Isaac Gym."""

from __future__ import annotations

import importlib.util
import inspect
import tempfile
from pathlib import Path

# Preview 4 requires Isaac Gym to be imported before any test imports torch.
import isaacgym  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = (
    "test_mappo_integration_offline.py",
    "test_reward_allocation_offline.py",
    "test_reward_allocation_statistics.py",
    "test_metric_calculations.py",
    "test_release_statistics.py",
    "test_eval_metrics_v2.py",
    "test_command_schedule_v3.py",
    "test_command_metrics_v3.py",
    # This module intentionally installs lightweight Isaac Gym mocks in
    # sys.modules, so it runs last to avoid contaminating import-path tests.
    "test_rmarl_rewards_offline.py",
)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    passed = 0
    for filename in TEST_FILES:
        path = ROOT / "tests" / filename
        module = load_module(path)
        tests = sorted(
            (name, function)
            for name, function in vars(module).items()
            if name.startswith("test_") and callable(function)
        )
        for name, function in tests:
            parameters = inspect.signature(function).parameters
            if not parameters:
                function()
            elif list(parameters) == ["tmp_path"]:
                with tempfile.TemporaryDirectory() as directory:
                    function(Path(directory))
            else:
                raise TypeError(
                    f"offline harness cannot supply parameters for {filename}:{name}"
                )
            print(f"PASS  {filename}:{name}")
            passed += 1
    print(f"All {passed} offline tests passed.")


if __name__ == "__main__":
    main()
