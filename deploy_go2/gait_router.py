"""Training-faithful Go2 trot clock, role masks, and two-actor routing."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import yaml


ArrayLike = Union[np.ndarray, float, int]


class GaitRouter:
    """Reproduce GO2Robot/GO2RobotMAPPO phase and action routing on CPU."""

    def __init__(self, config_path: Union[str, Path, None] = None) -> None:
        if config_path is None:
            config_path = Path(__file__).resolve().with_name("deploy_config.yaml")
        with Path(config_path).open("r") as stream:
            config = yaml.safe_load(stream)

        gait = config["gait"]
        control = config["control"]
        robot = config["robot"]
        self.gait_period = float(gait["gait_period"])
        self.stance_phase_threshold = float(gait["stance_phase_threshold"])
        self.smoothing_window = float(gait["action_smoothing_phase_window"])
        self.canonical_leg_order = tuple(gait["canonical_leg_order"])
        self.phase_offsets = np.asarray(
            [gait["phase_offsets"][leg] for leg in self.canonical_leg_order],
            dtype=np.float32,
        )
        self.policy_dt = float(control["policy_dt"])
        self.clip_actions = float(control["clip_actions"])
        self.dof_names = tuple(robot["isaac_gym_dof_order"])

        leg_to_id = {leg: index for index, leg in enumerate(self.canonical_leg_order)}
        self.dof_leg_ids = np.asarray(
            [leg_to_id[name.split("_", 1)[0]] for name in self.dof_names],
            dtype=np.int64,
        )
        if self.phase_offsets.shape != (4,) or self.dof_leg_ids.shape != (12,):
            raise ValueError("Expected four canonical legs and twelve actuated joints")

    @staticmethod
    def _phase_batch(phase: ArrayLike) -> np.ndarray:
        array = np.asarray(phase, dtype=np.float32)
        if array.ndim == 0:
            array = array.reshape(1)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError("phase must be a finite scalar or 1-D array")
        return np.mod(array, 1.0)

    def phase_from_step(self, policy_step: ArrayLike) -> np.ndarray:
        """Match `(episode_length_buf * policy_dt) % period / period`."""
        steps = np.asarray(policy_step, dtype=np.float64)
        if not np.isfinite(steps).all() or np.any(steps < 0):
            raise ValueError("policy_step must be finite and non-negative")
        return np.asarray(
            np.mod(steps * self.policy_dt, self.gait_period) / self.gait_period,
            dtype=np.float32,
        )

    def phase_from_elapsed_seconds(self, elapsed_seconds: ArrayLike) -> np.ndarray:
        elapsed = np.asarray(elapsed_seconds, dtype=np.float64)
        if not np.isfinite(elapsed).all() or np.any(elapsed < 0.0):
            raise ValueError("elapsed_seconds must be finite and non-negative")
        return np.asarray(
            np.mod(elapsed, self.gait_period) / self.gait_period,
            dtype=np.float32,
        )

    def leg_phase(self, phase: ArrayLike) -> np.ndarray:
        base_phase = self._phase_batch(phase)
        return np.mod(base_phase[:, None] + self.phase_offsets[None, :], 1.0)

    def role_masks(self, phase: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """Return hard `(stance_mask, swing_mask)` in FL/FR/RL/RR order."""
        leg_phase = self.leg_phase(phase)
        stance = leg_phase < self.stance_phase_threshold
        swing = np.logical_not(stance)
        return stance.astype(np.float32), swing.astype(np.float32)

    def stance_weight(self, phase: ArrayLike) -> np.ndarray:
        """Match GO2RobotMAPPO._stance_weight_by_canonical_leg exactly."""
        leg_phase = self.leg_phase(phase)
        threshold = self.stance_phase_threshold
        window = self.smoothing_window
        if window <= 0.0:
            return (leg_phase < threshold).astype(np.float32)

        window = min(float(window), 0.25)
        half_window = 0.5 * window
        stance_weight = (leg_phase < threshold).astype(np.float32)

        down = np.logical_and(
            leg_phase >= threshold - half_window,
            leg_phase <= threshold + half_window,
        )
        down_weight = (threshold + half_window - leg_phase) / window
        stance_weight = np.where(down, down_weight, stance_weight)

        wrap_start = 1.0 - window
        up = leg_phase >= wrap_start
        up_weight = (leg_phase - wrap_start) / window
        stance_weight = np.where(up, up_weight, stance_weight)
        return np.clip(stance_weight, 0.0, 1.0).astype(np.float32)

    def route(
        self,
        swing_action: np.ndarray,
        stance_action: np.ndarray,
        phase: ArrayLike,
    ) -> np.ndarray:
        """Clip, blend by leg, and clip exactly as the training environment."""
        swing = np.asarray(swing_action, dtype=np.float32)
        stance = np.asarray(stance_action, dtype=np.float32)
        was_unbatched = swing.ndim == 1
        if was_unbatched:
            swing = swing[None, :]
            stance = stance[None, :]
        if swing.shape != stance.shape or swing.ndim != 2 or swing.shape[1] != 12:
            raise ValueError(
                f"swing/stance actions must have matching [batch, 12] shapes, got "
                f"{swing.shape} and {stance.shape}"
            )
        if not np.isfinite(swing).all() or not np.isfinite(stance).all():
            raise ValueError("actor actions must be finite")

        weights_by_leg = self.stance_weight(phase)
        if weights_by_leg.shape[0] == 1 and swing.shape[0] != 1:
            weights_by_leg = np.repeat(weights_by_leg, swing.shape[0], axis=0)
        if weights_by_leg.shape[0] != swing.shape[0]:
            raise ValueError("phase batch does not match action batch")

        swing = np.clip(swing, -self.clip_actions, self.clip_actions)
        stance = np.clip(stance, -self.clip_actions, self.clip_actions)
        weights_by_dof = weights_by_leg[:, self.dof_leg_ids]
        routed = weights_by_dof * stance + (1.0 - weights_by_dof) * swing
        routed = np.clip(routed, -self.clip_actions, self.clip_actions).astype(np.float32)
        return routed[0] if was_unbatched else routed
