#!/usr/bin/env python3
"""Deterministic validation of the dynamic joint-limit engineering metric."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch


# Load only the pure metric module. Importing legged_gym.envs would initialize
# Isaac Gym, which is intentionally unnecessary for this deterministic test.
METRIC_PATH = Path(__file__).resolve().parents[1] / "envs/go2/dynamic_joint_safety.py"
SPEC = importlib.util.spec_from_file_location("dynamic_joint_safety", METRIC_PATH)
METRIC_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRIC_MODULE)
compute_dynamic_joint_safety = METRIC_MODULE.compute_dynamic_joint_safety
compute_directional_dynamic_penalty = (
    METRIC_MODULE.compute_directional_dynamic_penalty
)


def _case(name, q, dq, lower, upper, expected_side, expected_unsafe):
    values = compute_dynamic_joint_safety(
        torch.tensor([[q]], dtype=torch.float64),
        torch.tensor([[dq]], dtype=torch.float64),
        torch.tensor([lower], dtype=torch.float64),
        torch.tensor([upper], dtype=torch.float64),
        reaction_time_s=0.02,
        braking_accel_rad_s2=150.0,
    )
    result = {key: float(value.item()) for key, value in values.items()}
    side = (
        "lower"
        if result["dynamic_safety_margin_lower"]
        < result["dynamic_safety_margin_upper"]
        else "upper"
    )
    unsafe = result["dynamic_safety_margin"] < 0.0
    if side != expected_side or unsafe != expected_unsafe:
        raise AssertionError(
            f"{name}: side={side}, unsafe={unsafe}, expected "
            f"{expected_side}/{expected_unsafe}"
        )
    return {"name": name, "expected_side": expected_side, **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = [
        _case("center_stationary", 0.0, 0.0, -1.0, 1.0, "upper", False),
        _case("near_upper_moving_away", 0.98, -4.0, -1.0, 1.0, "upper", False),
        _case("near_upper_moving_toward", 0.98, 4.0, -1.0, 1.0, "upper", True),
        _case("near_lower_moving_away", -0.98, 4.0, -1.0, 1.0, "lower", False),
        _case("near_lower_moving_toward", -0.98, -4.0, -1.0, 1.0, "lower", True),
        # Recorded MuJoCo calf pre-crossing state: remaining upper room was
        # 0.0101648 rad and dq toward the upper limit was 3.282 rad/s.
        _case(
            "recorded_mujoco_calf_pre_crossing",
            -1.5101648,
            3.282,
            -2.7227,
            -1.5,
            "upper",
            True,
        ),
    ]

    # A velocity away from the nearest boundary must not create stopping
    # distance for that boundary.
    upper_away = next(case for case in cases if case["name"] == "near_upper_moving_away")
    if upper_away["estimated_braking_distance_upper"] != 0.0:
        raise AssertionError("upper braking distance must be zero while moving away")

    q = torch.tensor([[0.98, 0.0, -0.98, 0.0]], dtype=torch.float64)
    dq = torch.tensor([[-4.0, 20.0, -4.0, 20.0]], dtype=torch.float64)
    directional_metric = compute_dynamic_joint_safety(
        q,
        dq,
        torch.full((4,), -1.0, dtype=torch.float64),
        torch.full((4,), 1.0, dtype=torch.float64),
        reaction_time_s=0.02,
        braking_accel_rad_s2=150.0,
    )
    directional = compute_directional_dynamic_penalty(
        directional_metric, proximity_band_rad=0.30
    )
    # [near upper but moving away, far moving fast, near lower moving toward,
    # far moving fast]. Only the third entry may receive a penalty.
    expected_active = [False, False, True, False]
    expected_penalty_nonzero = [False, False, True, False]
    actual_active = directional["dynamic_penalty_active"][0].tolist()
    actual_penalty_nonzero = (
        directional["dynamic_penalty_by_joint"][0] > 0.0
    ).tolist()
    if actual_active != expected_active:
        raise AssertionError(f"directional active gate mismatch: {actual_active}")
    if actual_penalty_nonzero != expected_penalty_nonzero:
        raise AssertionError(
            f"directional penalty gate mismatch: {actual_penalty_nonzero}"
        )

    payload = {
        "status": "PASS",
        "definition": "margin = remaining_distance - (v_toward*t_reaction + v_toward^2/(2*a_brake))",
        "reaction_time_s": 0.02,
        "braking_accel_rad_s2": 150.0,
        "cases": cases,
        "directional_penalty_gate": {
            "status": "PASS",
            "proximity_band_rad": 0.30,
            "active": actual_active,
            "penalty_nonzero": actual_penalty_nonzero,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
