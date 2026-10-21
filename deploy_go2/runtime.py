"""Transport-neutral 50 Hz Go2 dual-policy runtime (no motor output)."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

try:
    from .motor_mapping import (
        SDK_DOF_ORDER,
        TRAINING_DOF_ORDER,
        sdk_values_to_training,
    )
    from .obs_builder import ObservationBuilder
    from .policy_runner import DualPolicyRunner
    from .transport.base import RobotState
except ImportError:
    from motor_mapping import SDK_DOF_ORDER, TRAINING_DOF_ORDER, sdk_values_to_training
    from obs_builder import ObservationBuilder
    from policy_runner import DualPolicyRunner
    from transport.base import RobotState


@dataclass
class RuntimeOutput:
    policy_step: int
    phase: float
    swing_observation: np.ndarray
    stance_observation: np.ndarray
    swing_action: np.ndarray
    stance_action: np.ndarray
    routed_action: np.ndarray
    q_target: np.ndarray


class Go2PolicyRuntime:
    policy_dt = 0.02
    policy_frequency_hz = 50.0

    def __init__(
        self,
        package_dir: Union[str, Path, None] = None,
        commands: Optional[Sequence[float]] = None,
        max_state_age_s: float = 0.10,
        max_signal_skew_s: float = 0.02,
        policy_dir: Union[str, Path, None] = None,
    ) -> None:
        if package_dir is None:
            package_dir = Path(__file__).resolve().parent
        self.package_dir = Path(package_dir)
        self.obs_builder = ObservationBuilder(self.package_dir / "deploy_config.yaml")
        self.policy_runner = DualPolicyRunner(
            self.package_dir, device="cpu", policy_dir=policy_dir
        )
        self.router = self.policy_runner.router
        if not np.isclose(self.router.policy_dt, self.policy_dt):
            raise ValueError("deploy config policy_dt is not 0.02 s")
        self.commands = np.asarray(
            [0.0, 0.0, 0.0] if commands is None else commands, dtype=np.float32
        ).reshape(3)
        self.max_state_age_s = float(max_state_age_s)
        self.max_signal_skew_s = float(max_signal_skew_s)
        self._state_lock = threading.Lock()
        self._generation = 0
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="go2_offline_inference")
        self.enabled = False
        self.policy_step = 0
        self.last_action = np.zeros(12, dtype=np.float32)

    def enable(self) -> None:
        with self._state_lock:
            self._generation += 1
            self.policy_step = 0
            self.last_action.fill(0.0)
            self.enabled = True

    def disable(self) -> None:
        with self._state_lock:
            self._generation += 1
            self.enabled = False

    def close(self) -> None:
        self.disable()
        self._executor.shutdown(wait=False)

    @staticmethod
    def _training_joint_values(values: np.ndarray, order) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(12)
        order_tuple = tuple(order)
        if order_tuple == TRAINING_DOF_ORDER:
            return values.copy()
        if order_tuple == SDK_DOF_ORDER:
            return sdk_values_to_training(values, SDK_DOF_ORDER).astype(np.float32)
        raise ValueError("RobotState joint_order is neither training nor confirmed SDK order")

    @staticmethod
    def _quaternion_xyzw(state: RobotState) -> np.ndarray:
        quaternion = np.asarray(state.imu_quaternion, dtype=np.float32).reshape(4)
        if state.imu_quaternion_order == "xyzw":
            return quaternion
        if state.imu_quaternion_order == "wxyz":
            return quaternion[[1, 2, 3, 0]]
        raise ValueError("IMU quaternion order is not confirmed")

    def step(self, state: RobotState, deadline_s: Optional[float] = None) -> RuntimeOutput:
        """Reject late/superseded results before committing action history.

        Worker inference cannot publish commands or mutate runtime history. A
        timeout does not forcibly interrupt Torch; its result becomes unusable.
        The transport remains responsible for its reviewed fault-state policy.
        """
        budget = self.policy_dt if deadline_s is None else float(deadline_s)
        if not np.isfinite(budget) or budget <= 0.0:
            raise ValueError("deadline_s must be finite and positive")
        deadline = time.monotonic() + budget
        if state is None or not isinstance(state, RobotState):
            raise ValueError("a valid RobotState message is required")
        with self._state_lock:
            if not self.enabled:
                raise RuntimeError("runtime is disabled; call enable() first")
            self._generation += 1
            generation = self._generation
            policy_step = self.policy_step
            last_action = self.last_action.copy()
            commands = self.commands.copy()
        # Snapshot arrays as the caller may reuse receive buffers.
        import copy
        snapshot = copy.deepcopy(state)
        future = self._executor.submit(self._compute_step, snapshot, policy_step, last_action, commands)
        try:
            output = future.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout as exc:
            if future.done():
                raise
            future.cancel()
            raise TimeoutError("policy inference missed its deadline; result discarded") from exc
        with self._state_lock:
            if time.monotonic() > deadline:
                raise TimeoutError("policy result arrived after deadline; discarded")
            if not self.enabled or generation != self._generation:
                raise RuntimeError("policy result superseded or stopped; discarded")
            self.last_action = output.routed_action.copy()
            self.policy_step = policy_step + 1
        return output

    def _compute_step(self, state: RobotState, policy_step: int,
                      last_action: np.ndarray, commands: np.ndarray) -> RuntimeOutput:
        if not np.isfinite(float(state.timestamp)):
            raise ValueError("RobotState timestamp must be finite")
        if state.age_seconds > self.max_state_age_s:
            raise TimeoutError(
                f"RobotState is stale ({state.age_seconds:.6f}s > {self.max_state_age_s:.6f}s)"
            )
        if state.base_lin_vel is None:
            raise RuntimeError("REAL_BASE_LINEAR_VELOCITY_SOURCE_REQUIRED")
        if state.base_lin_vel_frame not in ("base", "body"):
            raise RuntimeError("base linear velocity is not confirmed in base/body frame")
        if state.base_lin_vel_timestamp is None:
            raise RuntimeError("base linear velocity has no synchronization timestamp")
        if not np.isfinite(float(state.base_lin_vel_timestamp)):
            raise ValueError("base velocity timestamp must be finite")
        signal_skew = abs(float(state.base_lin_vel_timestamp) - float(state.timestamp))
        if signal_skew > self.max_signal_skew_s:
            raise RuntimeError(
                f"base velocity/LowState skew is {signal_skew:.6f}s, "
                f"limit is {self.max_signal_skew_s:.6f}s"
            )
        if state.imu_gyro_frame not in ("base", "body"):
            raise RuntimeError("Go2 IMU gyro frame is not confirmed for policy use")

        q = self._training_joint_values(state.joint_q, state.joint_order)
        dq = self._training_joint_values(state.joint_dq, state.joint_order)
        phase = float(np.asarray(self.router.phase_from_step(policy_step)))
        common = {
            "phase": phase,
            "base_lin_vel_body": np.asarray(state.base_lin_vel, dtype=np.float32),
            "base_ang_vel_body": np.asarray(state.imu_gyro, dtype=np.float32),
            "commands": commands,
            "dof_pos": q,
            "dof_vel": dq,
            "last_action": last_action,
            "imu_quaternion_xyzw": self._quaternion_xyzw(state),
        }
        swing_obs = self.obs_builder.build(role="swing", **common)
        stance_obs = self.obs_builder.build(role="stance", **common)
        action_data = self.policy_runner.run(
            swing_obs, stance_obs, np.asarray([phase], dtype=np.float32)
        )
        swing_action = action_data["swing_action"][0].copy()
        stance_action = action_data["stance_action"][0].copy()
        routed_action = action_data["routed_action"][0].copy()
        q_target = self.policy_runner.position_targets(routed_action).reshape(12)
        output = RuntimeOutput(
            policy_step=policy_step,
            phase=phase,
            swing_observation=swing_obs,
            stance_observation=stance_obs,
            swing_action=swing_action,
            stance_action=stance_action,
            routed_action=routed_action,
            q_target=q_target,
        )
        return output
