"""Synthetic finite state source for server-only runtime validation."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .base import RobotState, RobotTransport

try:
    from ..motor_mapping import TRAINING_DOF_ORDER
except (ImportError, ValueError):
    from motor_mapping import TRAINING_DOF_ORDER


class DryRunTransport(RobotTransport):
    def __init__(self, default_q: np.ndarray, policy_dt: float = 0.02) -> None:
        self.default_q = np.asarray(default_q, dtype=np.float32).reshape(12)
        self.policy_dt = float(policy_dt)
        self.sequence = 0

    def receive_state(self, timeout: Optional[float] = None) -> RobotState:
        del timeout
        t = self.sequence * self.policy_dt
        phase = 2.0 * np.pi * t
        offsets = np.arange(12, dtype=np.float32) * 0.17
        joint_q = self.default_q + 0.01 * np.sin(phase + offsets)
        joint_dq = 0.01 * 2.0 * np.pi * np.cos(phase + offsets)
        received_at = time.monotonic()
        state = RobotState(
            imu_quaternion=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            imu_gyro=np.asarray([0.01 * np.sin(phase), 0.0, 0.0], dtype=np.float32),
            imu_accelerometer=np.asarray([0.0, 0.0, -9.81], dtype=np.float32),
            joint_q=joint_q.astype(np.float32),
            joint_dq=joint_dq.astype(np.float32),
            timestamp=received_at,
            joint_order=TRAINING_DOF_ORDER,
            imu_quaternion_order="wxyz",
            imu_gyro_frame="base",
            base_lin_vel=np.asarray([0.30, 0.0, 0.0], dtype=np.float32),
            base_lin_vel_frame="base",
            base_lin_vel_timestamp=received_at,
            base_position_world=np.asarray([0.0, 0.0, 0.32], dtype=np.float32),
            joint_tau=np.zeros(12, dtype=np.float32),
            source_tick=self.sequence,
            sequence=self.sequence,
        )
        self.sequence += 1
        return state
