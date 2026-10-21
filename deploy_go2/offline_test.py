#!/usr/bin/env python3
"""Standalone CPU self-test: policies, observation, gait, runtime, and timing."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_DIR))

from gait_router import GaitRouter  # noqa: E402
from deployment_joint_safety import apply_joint_target_limiter  # noqa: E402
from motor_mapping import (  # noqa: E402
    SDK_DOF_ORDER,
    SDK_MOTOR_ORDER_STATUS,
    SDK_TO_TRAINING,
    TRAINING_DOF_ORDER,
    TRAINING_TO_SDK,
    sdk_values_to_training,
    training_values_to_sdk,
)
from obs_builder import ObservationBuilder  # noqa: E402
from policy_runner import DualPolicyRunner  # noqa: E402
from runtime import Go2PolicyRuntime  # noqa: E402
from safety_supervisor import SafetySupervisor, SafetyViolation  # noqa: E402
from simulation_guard import (  # noqa: E402
    SIM_DDS_DOMAIN_ID,
    SIM_DDS_INTERFACE,
    enforce_simulation_only,
)
from transport.base import CommandDisabledError  # noqa: E402
from transport.dryrun import DryRunTransport  # noqa: E402


PASS_COUNT = 0


def check(condition: bool, message: str) -> None:
    global PASS_COUNT
    if not condition:
        raise AssertionError(message)
    PASS_COUNT += 1
    print(f"PASS: {message}")


def check_static_contracts(config, router: GaitRouter) -> None:
    check(config["observation"]["num_obs"] == 54, "config num_obs = 54")
    check(config["control"]["num_actions"] == 12, "config num_actions = 12")
    check(np.isclose(config["control"]["policy_dt"], 0.02), "policy dt = 20 ms")
    check(np.isclose(config["control"]["policy_frequency_hz"], 50.0), "policy frequency = 50 Hz")
    check(
        tuple(config["robot"]["isaac_gym_dof_order"]) == TRAINING_DOF_ORDER,
        "training DOF order matches deploy config",
    )
    check(tuple(config["robot"]["sdk_motor_order"]) == SDK_DOF_ORDER, "SDK order matches config")
    check(SDK_MOTOR_ORDER_STATUS == "CONFIRMED", "SDK motor index order is confirmed")
    check(np.array_equal(TRAINING_TO_SDK, SDK_TO_TRAINING), "mapping permutations are symmetric")

    phase = float(router.phase_from_step(6))
    check(np.isclose(phase, 0.24), "gait phase matches training step clock")
    check(np.isclose(float(router.phase_from_step(24)), 0.96), "phase before wrap = 0.96")
    check(np.isclose(float(router.phase_from_step(25)), 0.0), "phase wraps at step 25")

    stance_mask, swing_mask = router.role_masks(0.25)
    expected_stance = np.asarray([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    expected_swing = 1.0 - expected_stance
    check(np.array_equal(stance_mask, expected_stance), "hard stance mask FL/RR")
    check(np.array_equal(swing_mask, expected_swing), "hard swing mask FR/RL")
    check(
        np.isclose(router.stance_weight(0.55)[0, 0], 0.5, atol=1.0e-6),
        "stance smoothing is 0.5 at threshold center",
    )
    check(
        np.isclose(router.stance_weight(0.96)[0, 0], 0.0, atol=1.0e-6),
        "stance smoothing wrap ramp starts at zero",
    )
    epsilon = 1.0e-5
    down_left = router.stance_weight(0.55 - epsilon)[0, 0]
    down_right = router.stance_weight(0.55 + epsilon)[0, 0]
    wrap_left = router.stance_weight(0.96 - epsilon)[0, 0]
    wrap_right = router.stance_weight(0.96 + epsilon)[0, 0]
    check(abs(float(down_left - down_right)) < 0.0011, "smoothing continuous at stance threshold")
    check(abs(float(wrap_left - wrap_right)) < 0.0011, "smoothing continuous at wrap ramp")
    check(
        abs(
            float(
                router.stance_weight(1.0 - epsilon)[0, 0]
                - router.stance_weight(0.0)[0, 0]
            )
        )
        < 0.0011,
        "smoothing continuous across phase 1-to-0 wrap",
    )

    manual_routed = router.route(
        np.zeros((1, 12), dtype=np.float32),
        np.ones((1, 12), dtype=np.float32),
        np.asarray([0.25], dtype=np.float32),
    )
    expected_by_dof = expected_stance[:, router.dof_leg_ids]
    check(np.array_equal(manual_routed, expected_by_dof), "routing follows per-leg mask")


def check_observation_and_policy(config, router: GaitRouter, runner: DualPolicyRunner) -> None:
    builder = ObservationBuilder(PACKAGE_DIR / "deploy_config.yaml")
    default = np.asarray(config["robot"]["default_joint_angles"], dtype=np.float32)
    common_inputs = {
        "phase": 0.25,
        "base_lin_vel_body": np.asarray([0.30, -0.02, 0.01], dtype=np.float32),
        "base_ang_vel_body": np.asarray([0.01, -0.02, 0.03], dtype=np.float32),
        "commands": np.asarray([0.45, 0.0, 0.0], dtype=np.float32),
        "dof_pos": default + np.linspace(-0.02, 0.02, 12, dtype=np.float32),
        "dof_vel": np.linspace(-0.1, 0.1, 12, dtype=np.float32),
        "last_action": np.linspace(-0.2, 0.2, 12, dtype=np.float32),
        "imu_quaternion_xyzw": np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }
    swing_obs = builder.build(role="swing", **common_inputs)
    stance_obs = builder.build(role="stance", **common_inputs)
    stance_mask, swing_mask = router.role_masks(0.25)
    check(swing_obs.shape == (54,), "swing observation shape = 54")
    check(stance_obs.shape == (54,), "stance observation shape = 54")
    check(np.isfinite(swing_obs).all() and np.isfinite(stance_obs).all(), "observations are finite")
    check(np.array_equal(swing_obs[36:48], common_inputs["last_action"]), "last_action occupies [36:48]")
    check(np.array_equal(swing_obs[48:52], swing_mask[0]), "swing role mask occupies [48:52]")
    check(np.array_equal(stance_obs[48:52], stance_mask[0]), "stance role mask occupies [48:52]")

    zeros = np.zeros((1, 54), dtype=np.float32)
    random = np.random.default_rng(20260901).standard_normal((1, 54)).astype(np.float32)
    for label, observation in (("zeros", zeros), ("random", random)):
        outputs = runner.actor_actions(observation, observation)
        check(outputs["swing"].shape == (1, 12), f"{label} swing output shape = [1, 12]")
        check(outputs["stance"].shape == (1, 12), f"{label} stance output shape = [1, 12]")
        check(np.isfinite(outputs["swing"]).all(), f"{label} swing output is finite")
        check(np.isfinite(outputs["stance"]).all(), f"{label} stance output is finite")

    result = runner.run(swing_obs, stance_obs, np.asarray([0.25], dtype=np.float32))
    check(result["routed_action"].shape == (1, 12), "routed action output = 12")
    check(np.isfinite(result["routed_action"]).all(), "routed action is finite")
    q_target = runner.position_targets(result["routed_action"])
    expected = default + float(config["control"]["action_scale"]) * result["routed_action"]
    check(q_target.shape == (1, 12), "q_target shape = 12")
    check(np.allclose(q_target, expected, atol=1.0e-7), "q_target formula matches training")
    check(np.isfinite(q_target).all(), "q_target is finite")


def check_mapping_and_disabled_commands(default: np.ndarray) -> None:
    training_values = np.arange(12, dtype=np.float32)
    sdk_values = training_values_to_sdk(training_values, SDK_DOF_ORDER)
    round_trip = sdk_values_to_training(sdk_values, SDK_DOF_ORDER)
    check(np.array_equal(round_trip, training_values), "motor mapping exact round trip")
    check(np.array_equal(sdk_values, training_values[SDK_TO_TRAINING]), "motor permutation values")
    transport = DryRunTransport(default)
    check(not transport.commands_enabled, "transport command path is disabled")
    try:
        transport.send_command(np.zeros(12, dtype=np.float32))
    except CommandDisabledError:
        check(True, "send_command raises CommandDisabledError")
    else:
        raise AssertionError("send_command unexpectedly accepted a command")


def check_simulation_safety(config) -> None:
    check(SIM_DDS_DOMAIN_ID == 1, "simulator DDS domain is hard-locked to 1")
    check(SIM_DDS_INTERFACE == "lo", "simulator DDS interface is hard-locked to lo")
    enforce_simulation_only()
    check(True, "simulation isolation guard passes fixed constants")
    command = np.asarray(config["command"]["initial_simulation_test_command"])
    check(np.array_equal(command, [0.3, 0.0, 0.0]), "simulation command is training lower bound")

    default = np.asarray(config["robot"]["default_joint_angles"], dtype=np.float32)
    state = DryRunTransport(default).receive_state()
    state.base_position_world = np.asarray([0.0, 0.0, 0.32], dtype=np.float32)
    supervisor = SafetySupervisor(PACKAGE_DIR / "deploy_config.yaml")
    supervisor.validate(
        state=state,
        q_training=default,
        q_target_training=default,
        roll_pitch_yaw=[0.0, 0.0, 0.0],
        policy_arrays=(np.zeros(12),),
        inference_ms=0.2,
    )
    check(True, "simulation safety accepts finite nominal state")

    invalid_target = default.copy()
    invalid_target[2] = -3.0
    try:
        supervisor.validate(
            state=state,
            q_training=default,
            q_target_training=invalid_target,
            roll_pitch_yaw=[0.0, 0.0, 0.0],
        )
    except SafetyViolation:
        check(True, "simulation safety rejects q_target outside URDF limit")
    else:
        raise AssertionError("simulation safety accepted invalid q_target")

    allowed_bad = supervisor.validate(
        state=state,
        q_training=default,
        q_target_training=invalid_target,
        roll_pitch_yaw=[0.0, 0.0, 0.0],
        allow_training_equivalent_targets=True,
    )
    check(
        np.array_equal(allowed_bad, np.asarray([2])),
        "training-equivalent mode records only the invalid target index",
    )

    invalid_actual = default.copy()
    invalid_actual[2] = -3.0
    try:
        supervisor.validate(
            state=state,
            q_training=invalid_actual,
            q_target_training=invalid_target,
            roll_pitch_yaw=[0.0, 0.0, 0.0],
            allow_training_equivalent_targets=True,
        )
    except SafetyViolation:
        check(True, "training-equivalent mode still rejects invalid actual q")
    else:
        raise AssertionError("training-equivalent mode accepted invalid actual q")

    nominal_tau = state.joint_tau.copy()
    state.joint_tau[2] = 36.0
    try:
        supervisor.validate(
            state=state,
            q_training=default,
            q_target_training=invalid_target,
            roll_pitch_yaw=[0.0, 0.0, 0.0],
            allow_training_equivalent_targets=True,
        )
    except SafetyViolation:
        check(True, "training-equivalent mode still rejects excess torque")
    else:
        raise AssertionError("training-equivalent mode accepted excess torque")
    state.joint_tau = nominal_tau

    stale_state = DryRunTransport(default).receive_state()
    stale_state.timestamp = time.monotonic() - 1.0
    try:
        supervisor.validate(
            state=stale_state,
            q_training=default,
            q_target_training=default,
            roll_pitch_yaw=[0.0, 0.0, 0.0],
        )
    except SafetyViolation:
        check(True, "simulation safety rejects stale LowState")
    else:
        raise AssertionError("simulation safety accepted stale LowState")

    try:
        supervisor.validate(
            state=state,
            q_training=default,
            q_target_training=default,
            roll_pitch_yaw=[0.0, 0.0, 0.0],
            policy_arrays=(np.full(12, np.nan),),
        )
    except SafetyViolation:
        check(True, "simulation safety rejects NaN policy output")
    else:
        raise AssertionError("simulation safety accepted NaN policy output")

    try:
        supervisor.validate(
            state=state,
            q_training=default,
            q_target_training=default,
            roll_pitch_yaw=[1.1, 0.0, 0.0],
        )
    except SafetyViolation:
        check(True, "simulation safety rejects excessive orientation")
    else:
        raise AssertionError("simulation safety accepted excessive orientation")

    timeout_state = DryRunTransport(default).receive_state()
    timeout_state.base_position_world = np.asarray([0.0, 0.0, 0.32], dtype=np.float32)
    timeout_supervisor = SafetySupervisor(PACKAGE_DIR / "deploy_config.yaml")
    timeout_supervisor.validate(
        state=timeout_state,
        q_training=default,
        q_target_training=default,
        roll_pitch_yaw=[0.0, 0.0, 0.0],
        inference_ms=21.0,
    )
    timeout_supervisor.validate(
        state=timeout_state,
        q_training=default,
        q_target_training=default,
        roll_pitch_yaw=[0.0, 0.0, 0.0],
        inference_ms=21.0,
    )
    try:
        timeout_supervisor.validate(
            state=timeout_state,
            q_training=default,
            q_target_training=default,
            roll_pitch_yaw=[0.0, 0.0, 0.0],
            inference_ms=21.0,
        )
    except SafetyViolation:
        check(True, "simulation safety rejects three consecutive inference misses")
    else:
        raise AssertionError("simulation safety accepted sustained inference timeout")


def check_deployment_target_limiters(config) -> None:
    order = config["robot"]["isaac_gym_dof_order"]
    by_name = {item["name"]: item for item in config["robot"]["urdf_joint_limits"]}
    lower = np.asarray([by_name[name]["lower"] for name in order], dtype=np.float64)
    upper = np.asarray([by_name[name]["upper"] for name in order], dtype=np.float64)
    raw = (lower + upper) / 2.0
    raw[2] = upper[2] + 0.2
    raw[5] = lower[5] - 0.2
    for mode in ("hard_limit", "smooth_limit"):
        for margin in (0.0, 0.02, 0.05):
            result = apply_joint_target_limiter(
                raw, lower, upper, mode=mode, margin_rad=margin
            )
            check(
                np.array_equal(result.raw_q_target, raw.astype(np.float32)),
                f"{mode} margin {margin:.2f} preserves TRAINING_RAW_Q_TARGET",
            )
            check(
                np.all(result.safe_q_target >= lower + margin - 2.0e-7)
                and np.all(result.safe_q_target <= upper - margin + 2.0e-7),
                f"{mode} margin {margin:.2f} keeps DEPLOYMENT_SAFE_Q_TARGET bounded",
            )
    grid = np.linspace(upper[2] - 0.2, upper[2] + 0.2, 4001)
    raw_grid = np.repeat(((lower + upper) / 2.0)[None, :], grid.size, axis=0)
    raw_grid[:, 2] = grid
    smooth = apply_joint_target_limiter(
        raw_grid, lower, upper, mode="smooth_limit", margin_rad=0.0
    ).safe_q_target[:, 2]
    check(np.isfinite(smooth).all(), "smooth limiter boundary sweep has no NaN/Inf")
    check(np.all(np.diff(smooth) >= -2.0e-7), "smooth limiter boundary sweep is monotonic")
    check(np.max(smooth) <= upper[2] + 2.0e-7, "smooth limiter never exceeds physical limit")


def check_runtime_rollout(config) -> None:
    default = np.asarray(config["robot"]["default_joint_angles"], dtype=np.float32)
    runtime = Go2PolicyRuntime(PACKAGE_DIR, commands=[0.3, 0.0, 0.0])
    transport = DryRunTransport(default, policy_dt=runtime.policy_dt)
    runtime.enable()
    previous_action = np.zeros(12, dtype=np.float32)
    phases = []
    for step in range(1000):
        output = runtime.step(transport.receive_state())
        phases.append(output.phase)
        if not np.array_equal(output.swing_observation[36:48], previous_action):
            raise AssertionError(f"last_action propagation failed at step {step}")
        expected_target = default + float(config["control"]["action_scale"]) * output.routed_action
        arrays = (
            output.swing_observation,
            output.stance_observation,
            output.swing_action,
            output.stance_action,
            output.routed_action,
            output.q_target,
        )
        if not all(np.isfinite(value).all() for value in arrays):
            raise AssertionError(f"non-finite runtime value at step {step}")
        if not np.allclose(output.q_target, expected_target, atol=1.0e-7):
            raise AssertionError(f"q_target mismatch at step {step}")
        previous_action = output.routed_action.copy()
    check(len(phases) == 1000, "1000-step sequential runtime rollout")
    check(np.isclose(phases[24], 0.96) and np.isclose(phases[25], 0.0), "runtime phase wrap")
    check(np.array_equal(runtime.last_action, previous_action), "runtime retains previous routed action")
    check(runtime.policy_step == 1000, "runtime policy step advanced exactly 1000")
    runtime.disable()
    runtime.enable()
    reset_output = runtime.step(transport.receive_state())
    check(reset_output.policy_step == 0 and np.isclose(reset_output.phase, 0.0), "enable resets phase clock")
    check(np.array_equal(reset_output.swing_observation[36:48], np.zeros(12)), "enable resets last_action")

    blocker_runtime = Go2PolicyRuntime(PACKAGE_DIR)
    blocker_runtime.enable()
    missing_velocity_state = transport.receive_state()
    missing_velocity_state.base_lin_vel = None
    try:
        blocker_runtime.step(missing_velocity_state)
    except RuntimeError as exc:
        check("REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED" in str(exc), "missing base velocity is rejected")
    else:
        raise AssertionError("runtime accepted missing base linear velocity")

    unverified_imu_state = transport.receive_state()
    unverified_imu_state.imu_gyro_frame = "TODO_VERIFY_ON_ROBOT"
    try:
        blocker_runtime.step(unverified_imu_state)
    except RuntimeError as exc:
        check("gyro frame" in str(exc), "unverified IMU gyro frame is rejected")
    else:
        raise AssertionError("runtime accepted unverified IMU frame")

    skewed_velocity_state = transport.receive_state()
    skewed_velocity_state.base_lin_vel_timestamp = skewed_velocity_state.timestamp - 0.05
    try:
        blocker_runtime.step(skewed_velocity_state)
    except RuntimeError as exc:
        check("skew" in str(exc), "unsynchronized base velocity is rejected")
    else:
        raise AssertionError("runtime accepted unsynchronized base velocity")

    stale_state = transport.receive_state()
    stale_state.timestamp = time.monotonic() - 1.0
    try:
        blocker_runtime.step(stale_state)
    except TimeoutError:
        check(True, "stale state is rejected")
    else:
        raise AssertionError("runtime accepted stale state")


def benchmark_two_actors(runner: DualPolicyRunner) -> None:
    rng = np.random.default_rng(731)
    observation = rng.standard_normal((1, 54)).astype(np.float32)
    for _ in range(20):
        runner.actor_actions(observation, observation)
    samples_ms = np.empty(1000, dtype=np.float64)
    for index in range(samples_ms.size):
        start = time.perf_counter_ns()
        runner.actor_actions(observation, observation)
        samples_ms[index] = (time.perf_counter_ns() - start) / 1.0e6
    mean_ms = float(np.mean(samples_ms))
    p95_ms = float(np.percentile(samples_ms, 95.0))
    meets_50hz = p95_ms < 20.0
    check(meets_50hz, "two-actor CPU inference p95 is below 20 ms")
    print(
        f"CPU TWO-ACTOR BENCHMARK: iterations=1000 mean_ms={mean_ms:.6f} "
        f"p95_ms={p95_ms:.6f} budget_ms=20.000000 meets_50hz={meets_50hz}"
    )


def main() -> None:
    torch.set_num_threads(1)
    with (PACKAGE_DIR / "deploy_config.yaml").open("r") as stream:
        config = yaml.safe_load(stream)
    router = GaitRouter(PACKAGE_DIR / "deploy_config.yaml")
    runner = DualPolicyRunner(PACKAGE_DIR, device="cpu")
    check(True, "both TorchScript policies load on CPU")
    check_static_contracts(config, router)
    check_observation_and_policy(config, router, runner)
    default = np.asarray(config["robot"]["default_joint_angles"], dtype=np.float32)
    check_mapping_and_disabled_commands(default)
    check_simulation_safety(config)
    check_deployment_target_limiters(config)
    check_runtime_rollout(config)
    benchmark_two_actors(runner)
    forbidden = ("isaacgym", "legged_gym", "rsl_rl_marl", "unitree_sdk2py")
    check(all(name not in sys.modules for name in forbidden), "standalone test imports no training/SDK package")
    print(f"OFFLINE DEPLOYMENT TEST: PASS ({PASS_COUNT} checks)")


if __name__ == "__main__":
    main()
