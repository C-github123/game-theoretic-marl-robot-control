#!/usr/bin/env python3
"""Run repeated simulator-only MuJoCo gates for one exported policy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PACKAGE_DIR = PROJECT_ROOT / "deploy_go2"
HEADLESS = PACKAGE_DIR / "mujoco_headless.py"
CONTROLLER = Path(
    "/tmp/rough_go2_mappo_sim2real_dynamics_robust/"
    "mujoco/scripts/run_mujoco_dynamics_robust.py"
)
ATTESTATION = (
    PACKAGE_DIR / "mujoco_logs/training_equivalent_simulator_attestation.json"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-label", required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def wait_for_attestation(process, timeout_s=15.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"headless exited before attestation: rc={process.returncode}"
            )
        try:
            record = load_json(ATTESTATION)
            if int(record.get("pid", -1)) == int(process.pid):
                return
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            pass
        time.sleep(0.05)
    raise TimeoutError("headless attestation was not published within 15 s")


def stop_headless(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            return process.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                return process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                return process.wait(timeout=3.0)
    return int(process.returncode)


def evaluate(controller, headless, duration):
    mean_velocity = controller.get("mean_body_linear_velocity_mps") or [None]
    mean_vx = mean_velocity[0]
    controlled_count = headless.get("controlled_actual_q_outside_count") or []
    controlled_exceed = headless.get("controlled_actual_q_max_exceed") or []
    reasons = []
    if controller.get("status") != "PASS":
        reasons.append("controller_status")
    if bool(controller.get("fall")) or int(controller.get("fall_count", 0)):
        reasons.append("fall")
    if controller.get("critical_safety_events"):
        reasons.append("critical_safety_event")
    if int(controller.get("actual_q_outside_total", 0)):
        reasons.append("controller_50hz_actual_q_violation")
    if int(controller.get("safe_q_target_outside_total", 0)):
        reasons.append("safe_target_violation")
    if int(controller.get("commanded_q_target_outside_total", 0)):
        reasons.append("commanded_target_violation")
    if controller.get("nan_inf"):
        reasons.append("controller_nan_inf")
    if headless.get("status") != "PASS" or not bool(headless.get("finite")):
        reasons.append("headless_nonfinite_or_fail")
    if sum(int(value) for value in controlled_count):
        reasons.append("physics_200hz_actual_q_violation")
    min_height = headless.get("controlled_base_height_min")
    if min_height is None or float(min_height) < 0.12:
        reasons.append("base_height")
    if int(controller.get("policy_control_steps", 0)) < int(duration * 45.0):
        reasons.append("insufficient_policy_steps")
    if int(headless.get("controlled_steps", 0)) < int(duration * 180.0):
        reasons.append("insufficient_physics_steps")
    if mean_vx is None or float(mean_vx) < 0.27:
        reasons.append("mean_vx")
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "mean_vx_mps": mean_vx,
        "mean_vx_tracking_abs_error_mps": (
            None if mean_vx is None else abs(float(mean_vx) - 0.3)
        ),
        "fall_count": int(controller.get("fall_count", 0)),
        "controller_actual_violation_events": int(
            controller.get("actual_q_outside_total", 0)
        ),
        "physics_actual_violation_events": sum(
            int(value) for value in controlled_count
        ),
        "maximum_actual_joint_penetration_rad": max(
            [float(value) for value in controlled_exceed], default=None
        ),
        "minimum_controlled_base_height_m": min_height,
        "raw_target_violation_rate": controller.get(
            "raw_target_violation_rate"
        ),
        "limiter_activation_percentage": controller.get(
            "limiter_activation_percentage"
        ),
        "limiter_max_abs_delta_q_rad": controller.get(
            "limiter_max_abs_delta_q_rad"
        ),
    }


def run_one(args, index):
    run_dir = (
        args.output_root
        / f"{int(args.duration)}s"
        / args.policy_label
        / f"run_{index:02d}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "acceptance.json"
    if args.skip_existing and result_path.is_file():
        return load_json(result_path)
    tag = f"{args.policy_label}_run{index:02d}_{int(args.duration)}s"
    controller_summary_path = (
        run_dir / f"mujoco_policy_scale_100_{tag}_summary.json"
    )
    headless_summary_path = run_dir / "headless_summary.json"
    headless_log_path = run_dir / "headless.log"
    controller_log_path = run_dir / "controller.log"
    headless_command = [
        sys.executable,
        str(HEADLESS),
        "--duration",
        str(args.duration + 15.0),
        "--wait-for-command",
        "--training-equivalent",
        "--metrics-output",
        str(headless_summary_path),
    ]
    controller_command = [
        sys.executable,
        str(CONTROLLER),
        "--policy-scale",
        "1.0",
        "--duration",
        str(args.duration),
        "--target-limiter",
        "smooth_limit",
        "--joint-limit-margin",
        "0.02",
        "--policy-dir",
        str(args.policy_dir),
        "--startup-hold-s",
        "0.5",
        "--startup-blend-s",
        "0.5",
        "--output-dir",
        str(run_dir),
        "--log-tag",
        tag,
    ]
    print(
        f"MUJOCO_RUN_START label={args.policy_label} run={index} "
        f"duration={args.duration} domain=1 interface=lo scale=1.0",
        flush=True,
    )
    error = None
    controller_rc = None
    with headless_log_path.open("w") as headless_log, controller_log_path.open(
        "w"
    ) as controller_log:
        headless_process = subprocess.Popen(
            headless_command,
            cwd=str(PROJECT_ROOT),
            stdout=headless_log,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
        try:
            wait_for_attestation(headless_process)
            completed = subprocess.run(
                controller_command,
                cwd=str(PROJECT_ROOT),
                stdout=controller_log,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
                timeout=args.duration + 25.0,
                check=False,
            )
            controller_rc = int(completed.returncode)
        except BaseException as exc:
            error = f"{type(exc).__name__}:{exc}"
        finally:
            headless_rc = stop_headless(headless_process)

    result = {
        "policy_label": args.policy_label,
        "run_index": index,
        "duration_s": args.duration,
        "domain_id": 1,
        "interface": "lo",
        "policy_scale": 1.0,
        "target_vx_mps": 0.3,
        "target_limiter": "smooth_limit",
        "joint_limit_margin_rad": 0.02,
        "startup": "WAIT_VALID_STATE -> HOLD 0.5 s -> BLEND 0.5 s -> POLICY",
        "real_lowcmd": "DISABLED",
        "controller_returncode": controller_rc,
        "headless_returncode": headless_rc,
        "orchestration_error": error,
        "controller_summary": str(controller_summary_path),
        "headless_summary": str(headless_summary_path),
    }
    if (
        error is None
        and controller_summary_path.is_file()
        and headless_summary_path.is_file()
    ):
        result["metrics"] = evaluate(
            load_json(controller_summary_path),
            load_json(headless_summary_path),
            args.duration,
        )
    else:
        result["metrics"] = {
            "accepted": False,
            "reasons": ["orchestration_or_missing_summary"],
        }
    write_json(result_path, result)
    print(
        f"MUJOCO_RUN_DONE label={args.policy_label} run={index} "
        f"accepted={result['metrics']['accepted']} "
        f"reasons={result['metrics']['reasons']}",
        flush=True,
    )
    return result


def aggregate(args, results):
    accepted = [bool(result["metrics"]["accepted"]) for result in results]
    reason_counts = {}
    for result in results:
        for reason in result["metrics"].get("reasons", []):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    metric_names = (
        "mean_vx_mps",
        "mean_vx_tracking_abs_error_mps",
        "maximum_actual_joint_penetration_rad",
        "minimum_controlled_base_height_m",
        "raw_target_violation_rate",
        "limiter_activation_percentage",
        "limiter_max_abs_delta_q_rad",
    )
    metrics = {}
    for name in metric_names:
        values = [
            float(result["metrics"][name])
            for result in results
            if result["metrics"].get(name) is not None
        ]
        metrics[name] = {
            "values": values,
            "mean": sum(values) / len(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return {
        "status": "PASS" if results and all(accepted) else "FAIL",
        "policy_label": args.policy_label,
        "policy_dir": str(args.policy_dir),
        "duration_s": args.duration,
        "requested_runs": len(results),
        "accepted_runs": sum(accepted),
        "qualifies_for_next_stage": bool(results) and all(accepted),
        "acceptance_reason_counts": reason_counts,
        "metrics": metrics,
        "runs": results,
        "real_lowcmd": "DISABLED",
    }


def main():
    args = parse_args()
    if args.runs <= 0 or args.duration <= 0.0:
        raise ValueError("--runs and --duration must be positive")
    args.policy_dir = args.policy_dir.resolve(strict=True)
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = [run_one(args, index) for index in range(1, args.runs + 1)]
    summary = aggregate(args, results)
    output = (
        args.output_root
        / f"{int(args.duration)}s_{args.policy_label}_aggregate.json"
    )
    write_json(output, summary)
    print(
        "MUJOCO_MATRIX_SUMMARY "
        + json.dumps(
            {
                "status": summary["status"],
                "policy_label": args.policy_label,
                "accepted_runs": summary["accepted_runs"],
                "requested_runs": summary["requested_runs"],
                "output": str(output),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
