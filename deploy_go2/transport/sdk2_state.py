"""Read-only Unitree SDK2 LowState subscriber. This module never imports LowCmd."""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from .base import RobotState, RobotTransport

try:
    from ..motor_mapping import SDK_DOF_ORDER
except (ImportError, ValueError):
    from motor_mapping import SDK_DOF_ORDER


class SDK2UnavailableError(RuntimeError):
    pass


class SDK2StateTransport(RobotTransport):
    """Subscribe to `rt/lowstate`; publisher/LowCmd symbols are never created."""

    def __init__(
        self,
        interface: str,
        topic: str = "rt/lowstate",
        queue_depth: int = 10,
    ) -> None:
        try:
            from unitree_sdk2py.core.channel import (
                ChannelFactoryInitialize,
                ChannelSubscriber,
            )
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
        except ImportError as exc:
            raise SDK2UnavailableError(
                "unitree_sdk2py is not installed. See requirements-sdk2.txt and README.md"
            ) from exc

        self._condition = threading.Condition()
        self._latest: Optional[RobotState] = None
        self._sequence = 0
        self._last_returned_sequence = -1
        ChannelFactoryInitialize(0, interface)
        self._subscriber = ChannelSubscriber(topic, LowState_)
        self._subscriber.Init(self._on_low_state, int(queue_depth))

    def _on_low_state(self, message) -> None:
        received_at = time.monotonic()
        q = np.asarray([message.motor_state[i].q for i in range(12)], dtype=np.float32)
        dq = np.asarray([message.motor_state[i].dq for i in range(12)], dtype=np.float32)
        tau = np.asarray(
            [message.motor_state[i].tau_est for i in range(12)], dtype=np.float32
        )
        state = RobotState(
            imu_quaternion=np.asarray(message.imu_state.quaternion, dtype=np.float32).copy(),
            imu_gyro=np.asarray(message.imu_state.gyroscope, dtype=np.float32).copy(),
            imu_accelerometer=np.asarray(
                message.imu_state.accelerometer, dtype=np.float32
            ).copy(),
            joint_q=q,
            joint_dq=dq,
            joint_tau=tau,
            timestamp=received_at,
            joint_order=SDK_DOF_ORDER,
            # Existing Unitree deployment code identifies this array as wxyz.
            imu_quaternion_order="wxyz",
            # SDK2 IDL has no physical frame metadata. Runtime must refuse this
            # value until the target Go2 axes are verified.
            imu_gyro_frame="TODO_VERIFY_ON_ROBOT",
            base_lin_vel=None,
            base_lin_vel_frame="UNAVAILABLE",
            source_tick=int(message.tick),
            sequence=-1,
        )
        with self._condition:
            state.sequence = self._sequence
            self._latest = state
            self._sequence += 1
            self._condition.notify_all()

    def receive_state(self, timeout: Optional[float] = None) -> RobotState:
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        with self._condition:
            while self._latest is None or self._latest.sequence <= self._last_returned_sequence:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0.0:
                    raise TimeoutError("No fresh rt/lowstate packet before timeout")
                self._condition.wait(remaining)
            state = self._latest
            self._last_returned_sequence = state.sequence
            return state
