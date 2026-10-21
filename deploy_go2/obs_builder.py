"""Build the two role-specific 54-D observations used during MAPPO training."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import yaml

try:
    from .gait_router import GaitRouter
except ImportError:  # Direct execution/import with deploy_go2 on sys.path.
    from gait_router import GaitRouter


def quat_rotate_inverse_xyzw(quaternion_xyzw: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Isaac Gym `quat_rotate_inverse` convention for one unit quaternion."""
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64).reshape(-1)
    value = np.asarray(vector, dtype=np.float64).reshape(-1)
    if quaternion.shape != (4,) or value.shape != (3,):
        raise ValueError("quaternion_xyzw must be [4] and vector must be [3]")
    if not np.isfinite(quaternion).all() or not np.isfinite(value).all():
        raise ValueError("quaternion/vector must be finite")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1.0e-8:
        raise ValueError("quaternion norm is zero")
    quaternion = quaternion / norm
    xyz = quaternion[:3]
    w = quaternion[3]
    result = (
        value * (2.0 * w * w - 1.0)
        - 2.0 * w * np.cross(xyz, value)
        + 2.0 * xyz * np.dot(xyz, value)
    )
    return result.astype(np.float32)


class ObservationBuilder:
    """Stateless, hardware-independent construction of one actor observation."""

    def __init__(self, config_path: Union[str, Path, None] = None) -> None:
        if config_path is None:
            config_path = Path(__file__).resolve().with_name("deploy_config.yaml")
        self.config_path = Path(config_path)
        with self.config_path.open("r") as stream:
            self.config = yaml.safe_load(stream)
        observation = self.config["observation"]
        robot = self.config["robot"]
        self.num_obs = int(observation["num_obs"])
        self.lin_vel_scale = float(observation["lin_vel_scale"])
        self.ang_vel_scale = float(observation["ang_vel_scale"])
        self.command_scale = np.asarray(observation["command_scale"], dtype=np.float32)
        self.dof_pos_scale = float(observation["dof_pos_scale"])
        self.dof_vel_scale = float(observation["dof_vel_scale"])
        self.clip_observations = float(observation["clip_observations"])
        self.default_dof_pos = np.asarray(
            robot["default_joint_angles"], dtype=np.float32
        )
        self.gait_router = GaitRouter(self.config_path)

    @staticmethod
    def _vector(name: str, value: np.ndarray, length: int) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (length,):
            raise ValueError(f"{name} must have shape [{length}], got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite")
        return array

    def build(
        self,
        *,
        role: str,
        phase: float,
        base_lin_vel_body: np.ndarray,
        base_ang_vel_body: np.ndarray,
        commands: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        last_action: np.ndarray,
        projected_gravity_body: Optional[np.ndarray] = None,
        imu_quaternion_xyzw: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build one observation; base linear velocity must be supplied explicitly."""
        if role not in ("swing", "stance"):
            raise ValueError("role must be 'swing' or 'stance'")
        if not np.isfinite(phase):
            raise ValueError("phase must be finite")

        base_lin_vel = self._vector("base_lin_vel_body", base_lin_vel_body, 3)
        base_ang_vel = self._vector("base_ang_vel_body", base_ang_vel_body, 3)
        commands_array = self._vector("commands", commands, 3)
        dof_pos_array = self._vector("dof_pos", dof_pos, 12)
        dof_vel_array = self._vector("dof_vel", dof_vel, 12)
        last_action_array = self._vector("last_action", last_action, 12)

        if projected_gravity_body is None:
            if imu_quaternion_xyzw is None:
                raise ValueError(
                    "Provide projected_gravity_body or IMU orientation as "
                    "imu_quaternion_xyzw"
                )
            gravity = quat_rotate_inverse_xyzw(
                imu_quaternion_xyzw, np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
            )
        else:
            if imu_quaternion_xyzw is not None:
                raise ValueError(
                    "Provide only one of projected_gravity_body and imu_quaternion_xyzw"
                )
            gravity = self._vector("projected_gravity_body", projected_gravity_body, 3)

        stance_mask, swing_mask = self.gait_router.role_masks(float(phase))
        role_mask = swing_mask[0] if role == "swing" else stance_mask[0]
        base_phase = float(np.mod(phase, 1.0))

        observation = np.concatenate(
            (
                base_lin_vel * self.lin_vel_scale,
                base_ang_vel * self.ang_vel_scale,
                gravity,
                commands_array * self.command_scale,
                (dof_pos_array - self.default_dof_pos) * self.dof_pos_scale,
                dof_vel_array * self.dof_vel_scale,
                last_action_array,
                role_mask,
                np.asarray(
                    [
                        np.sin(2.0 * np.pi * base_phase),
                        np.cos(2.0 * np.pi * base_phase),
                    ],
                    dtype=np.float32,
                ),
            )
        ).astype(np.float32)
        if observation.shape != (self.num_obs,):
            raise RuntimeError(
                f"Observation is {observation.shape}, expected ({self.num_obs},)"
            )
        observation = np.clip(
            observation, -self.clip_observations, self.clip_observations
        ).astype(np.float32)
        if not np.isfinite(observation).all():
            raise ValueError("constructed observation is not finite")
        return observation
