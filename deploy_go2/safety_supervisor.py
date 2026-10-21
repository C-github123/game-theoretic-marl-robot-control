"""Simulation-only policy safety checks; real-robot thresholds remain TODO."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import yaml


class SafetyViolation(RuntimeError):
    pass


class SafetySupervisor:
    """Fail closed for MuJoCo tests, without claiming hardware thresholds."""

    simulation_max_abs_roll_pitch_rad = 1.0
    simulation_min_base_height_m = 0.12
    simulation_joint_limit_margin_rad = 0.05
    simulation_torque_limit_margin_nm = 0.10
    simulation_consecutive_inference_misses = 3
    real_robot_thresholds_status = "TODO_VERIFY_ON_ROBOT"

    def __init__(self, config_path: Union[str, Path]) -> None:
        with Path(config_path).open("r") as stream:
            config = yaml.safe_load(stream)
        order = config["robot"]["isaac_gym_dof_order"]
        limits = {entry["name"]: entry for entry in config["robot"]["urdf_joint_limits"]}
        self.lower = np.asarray([limits[name]["lower"] for name in order], dtype=np.float32)
        self.upper = np.asarray([limits[name]["upper"] for name in order], dtype=np.float32)
        self.torque_limits = np.asarray(
            [limits[name]["effort"] for name in order], dtype=np.float32
        )
        self.max_state_age_s = 0.10
        self.max_inference_ms = float(config["control"]["policy_dt"]) * 1000.0
        self._consecutive_inference_misses = 0

    @staticmethod
    def _finite(name: str, value: Optional[Sequence[float]]) -> None:
        if value is None or not np.isfinite(np.asarray(value)).all():
            raise SafetyViolation(f"{name} is missing or contains NaN/Inf")

    def validate(
        self,
        *,
        state,
        q_training: Sequence[float],
        joint_tau_training: Optional[Sequence[float]] = None,
        q_target_training: Sequence[float],
        roll_pitch_yaw: Sequence[float],
        policy_arrays: Iterable[Sequence[float]] = (),
        inference_ms: float = 0.0,
        allow_training_equivalent_targets: bool = False,
    ) -> np.ndarray:
        if state.age_seconds > self.max_state_age_s:
            raise SafetyViolation(f"stale LowState: {state.age_seconds:.6f}s")
        self._finite("joint q", q_training)
        self._finite("joint dq", state.joint_dq)
        torque_value = state.joint_tau if joint_tau_training is None else joint_tau_training
        self._finite("joint torque", torque_value)
        self._finite("IMU quaternion", state.imu_quaternion)
        self._finite("IMU gyro", state.imu_gyro)
        self._finite("base velocity", state.base_lin_vel)
        self._finite("q target", q_target_training)
        for index, value in enumerate(policy_arrays):
            self._finite(f"policy array {index}", value)
        if not np.isfinite(inference_ms):
            raise SafetyViolation("policy inference latency is NaN/Inf")
        if inference_ms > self.max_inference_ms:
            self._consecutive_inference_misses += 1
        else:
            self._consecutive_inference_misses = 0
        if self._consecutive_inference_misses >= self.simulation_consecutive_inference_misses:
            raise SafetyViolation(
                f"policy inference exceeded {self.max_inference_ms:.6f}ms for "
                f"{self._consecutive_inference_misses} consecutive simulation steps"
            )

        q = np.asarray(q_training, dtype=np.float32)
        tau = np.asarray(torque_value, dtype=np.float32)
        target = np.asarray(q_target_training, dtype=np.float32)
        margin = self.simulation_joint_limit_margin_rad
        if np.any(q < self.lower - margin) or np.any(q > self.upper + margin):
            bad = np.flatnonzero((q < self.lower - margin) | (q > self.upper + margin))
            details = ", ".join(
                f"index={index} q={q[index]:.7f} limit=[{self.lower[index]:.7f},{self.upper[index]:.7f}]"
                for index in bad
            )
            raise SafetyViolation(f"simulated joint state exceeded URDF limit margin: {details}")
        torque_bad = np.flatnonzero(
            np.abs(tau) > self.torque_limits + self.simulation_torque_limit_margin_nm
        )
        if torque_bad.size:
            details = ", ".join(
                f"index={index} tau={tau[index]:.7f} "
                f"limit={self.torque_limits[index]:.7f}"
                for index in torque_bad
            )
            raise SafetyViolation(f"simulated joint torque exceeded training limit: {details}")
        target_bad = np.flatnonzero((target < self.lower) | (target > self.upper))
        if target_bad.size and not allow_training_equivalent_targets:
            details = ", ".join(
                f"index={index} target={target[index]:.7f} "
                f"limit=[{self.lower[index]:.7f},{self.upper[index]:.7f}]"
                for index in target_bad
            )
            raise SafetyViolation(f"q target exceeds URDF joint limits: {details}")

        rpy = np.asarray(roll_pitch_yaw, dtype=np.float32)
        if not np.isfinite(rpy).all():
            raise SafetyViolation("base orientation contains NaN/Inf")
        if np.max(np.abs(rpy[:2])) > self.simulation_max_abs_roll_pitch_rad:
            raise SafetyViolation("simulated base orientation is excessive")
        if state.base_position_world is not None:
            self._finite("base position", state.base_position_world)
            if float(state.base_position_world[2]) < self.simulation_min_base_height_m:
                raise SafetyViolation("simulated base height indicates a fall")
        return target_bad
