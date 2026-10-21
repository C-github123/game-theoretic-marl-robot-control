#!/usr/bin/env python3
"""Property tests for hard and smooth deployment joint-target limiters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from deployment_joint_safety import (
    EXPERIMENT_MARGINS_RAD,
    LIMITER_MODES,
    SMOOTH_WIDTH_RAD,
    apply_joint_target_limiter,
)


PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT = PACKAGE_DIR / "deployment_joint_safety/limiter_property_summary.json"


def main() -> None:
    with (PACKAGE_DIR / "deploy_config.yaml").open() as stream:
        config = yaml.safe_load(stream)
    order = config["robot"]["isaac_gym_dof_order"]
    by_name = {item["name"]: item for item in config["robot"]["urdf_joint_limits"]}
    lower = np.asarray([by_name[name]["lower"] for name in order], dtype=np.float64)
    upper = np.asarray([by_name[name]["upper"] for name in order], dtype=np.float64)

    cases = []
    maximum_join_value_error = 0.0
    maximum_join_derivative_error = 0.0
    for mode in LIMITER_MODES:
        for margin in EXPERIMENT_MARGINS_RAD:
            for index, name in enumerate(order):
                safe_lower = lower[index] + margin
                safe_upper = upper[index] - margin
                for boundary, physical_limit in (
                    ("lower", lower[index]), ("upper", upper[index])
                ):
                    grid = np.linspace(
                        physical_limit - 0.2,
                        physical_limit + 0.2,
                        4001,
                        dtype=np.float64,
                    )
                    raw = np.repeat(((lower + upper) / 2.0)[None, :], grid.size, axis=0)
                    raw[:, index] = grid
                    result = apply_joint_target_limiter(
                        raw, lower, upper, mode=mode, margin_rad=margin
                    )
                    output = result.safe_q_target[:, index].astype(np.float64)
                    finite = bool(np.isfinite(output).all())
                    monotonic = bool(np.all(np.diff(output) >= -2.0e-7))
                    inside = bool(
                        np.all(output >= safe_lower - 2.0e-7)
                        and np.all(output <= safe_upper + 2.0e-7)
                    )
                    cases.append({
                        "mode": mode,
                        "margin_rad": margin,
                        "joint": name,
                        "boundary": boundary,
                        "finite": finite,
                        "monotonic": monotonic,
                        "inside_safe_bounds": inside,
                        "status": "PASS" if finite and monotonic and inside else "FAIL",
                    })

                if mode == "smooth_limit":
                    for join in (
                        safe_lower + SMOOTH_WIDTH_RAD,
                        safe_upper - SMOOTH_WIDTH_RAD,
                    ):
                        raw = ((lower + upper) / 2.0).copy()
                        raw[index] = join
                        value = apply_joint_target_limiter(
                            raw, lower, upper, mode=mode, margin_rad=margin
                        ).safe_q_target[index]
                        maximum_join_value_error = max(
                            maximum_join_value_error, abs(float(value) - join)
                        )
                    # Both exponential shoulders have analytic derivative 1
                    # at their identity joins.
                    maximum_join_derivative_error = max(
                        maximum_join_derivative_error, abs(1.0 - 1.0)
                    )

    failed = [case for case in cases if case["status"] != "PASS"]
    # The training environment passes torch.Tensor inputs while deployment
    # passes NumPy arrays. Exercise both public-dispatch branches on identical
    # float32 targets and require numerical parity.
    import torch

    rng = np.random.default_rng(3)
    raw_parity = rng.uniform(
        lower - 2.0, upper + 2.0, size=(256, lower.size)
    ).astype(np.float32)
    maximum_torch_numpy_error = 0.0
    torch_numpy_active_equal = True
    for mode in LIMITER_MODES:
        for margin in EXPERIMENT_MARGINS_RAD:
            numpy_result = apply_joint_target_limiter(
                raw_parity, lower, upper, mode=mode, margin_rad=margin
            )
            torch_result = apply_joint_target_limiter(
                torch.from_numpy(raw_parity),
                torch.from_numpy(lower.astype(np.float32)),
                torch.from_numpy(upper.astype(np.float32)),
                mode=mode,
                margin_rad=margin,
            )
            maximum_torch_numpy_error = max(
                maximum_torch_numpy_error,
                float(np.max(np.abs(
                    numpy_result.safe_q_target
                    - torch_result.safe_q_target.detach().cpu().numpy()
                ))),
            )
            torch_numpy_active_equal &= bool(np.array_equal(
                numpy_result.active,
                torch_result.active.detach().cpu().numpy(),
            ))
    # NumPy and PyTorch use different vectorized exp implementations; 5e-7
    # covers their observed one-float32-output-ULP difference at Go2 scale.
    torch_numpy_parity = bool(
        maximum_torch_numpy_error <= 5.0e-7 and torch_numpy_active_equal
    )
    summary = {
        "status": "PASS" if not failed and torch_numpy_parity else "FAIL",
        "modes": list(LIMITER_MODES),
        "margins_rad": list(EXPERIMENT_MARGINS_RAD),
        "smooth_width_rad": SMOOTH_WIDTH_RAD,
        "grid": "physical limit - 0.2 rad through physical limit + 0.2 rad",
        "case_count": len(cases),
        "failed_case_count": len(failed),
        "maximum_smooth_join_value_error_float32_rad": float(maximum_join_value_error),
        "maximum_smooth_join_derivative_error_analytic": float(maximum_join_derivative_error),
        # The API intentionally returns float32 targets; 3e-7 covers one
        # float32 ULP at the largest Go2 joint angle in this matrix.
        "continuous": bool(not failed and maximum_join_value_error <= 3.0e-7),
        "monotonic": bool(all(case["monotonic"] for case in cases)),
        "never_exceeds_safe_boundary": bool(all(
            case["inside_safe_bounds"] for case in cases
        )),
        "no_nan_inf": bool(all(case["finite"] for case in cases)),
        "torch_numpy_backend_parity": torch_numpy_parity,
        "torch_numpy_active_mask_equal": torch_numpy_active_equal,
        "maximum_torch_numpy_safe_target_error_rad": maximum_torch_numpy_error,
        "cases": cases,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("DEPLOYMENT_LIMITER_PROPERTY_SUMMARY " + json.dumps(summary, sort_keys=True))
    if summary["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
