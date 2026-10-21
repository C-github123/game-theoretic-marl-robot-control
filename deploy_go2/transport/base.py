"""Transport-neutral state contract with command output disabled by design."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Optional, Tuple

import numpy as np


class CommandDisabledError(RuntimeError):
    pass


@dataclass
class RobotState:
    imu_quaternion: np.ndarray
    imu_gyro: np.ndarray
    imu_accelerometer: np.ndarray
    joint_q: np.ndarray
    joint_dq: np.ndarray
    timestamp: float
    joint_order: Tuple[str, ...]
    imu_quaternion_order: str
    imu_gyro_frame: str
    base_lin_vel: Optional[np.ndarray] = None
    base_lin_vel_frame: str = "UNAVAILABLE"
    # Same monotonic clock domain as timestamp when supplied by another estimator.
    base_lin_vel_timestamp: Optional[float] = None
    base_position_world: Optional[np.ndarray] = None
    # Estimated/measured actuator torque in ``joint_order`` (N m).
    joint_tau: Optional[np.ndarray] = None
    source_tick: Optional[int] = None
    sequence: int = 0

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.monotonic() - float(self.timestamp))


class RobotTransport(ABC):
    """State input abstraction. Command output is unconditionally disabled."""

    commands_enabled = False

    @abstractmethod
    def receive_state(self, timeout: Optional[float] = None) -> RobotState:
        raise NotImplementedError

    def send_command(self, command: Any) -> None:
        del command
        raise CommandDisabledError(
            "Real LowCmd is disabled in this read-only deployment stage"
        )

    def close(self) -> None:
        return None
