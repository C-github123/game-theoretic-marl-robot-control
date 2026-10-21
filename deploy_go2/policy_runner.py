"""CPU TorchScript inference and training-faithful swing/stance blending."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch
import yaml

try:
    from .gait_router import GaitRouter
except ImportError:  # Direct execution/import with deploy_go2 on sys.path.
    from gait_router import GaitRouter


class DualPolicyRunner:
    def __init__(
        self,
        package_dir: Union[str, Path, None] = None,
        device: str = "cpu",
        policy_dir: Union[str, Path, None] = None,
    ) -> None:
        if package_dir is None:
            package_dir = Path(__file__).resolve().parent
        self.package_dir = Path(package_dir)
        self.device = torch.device(device)
        if self.device.type != "cpu":
            raise ValueError("This pre-deployment runner is intentionally CPU-only")
        # Batch-one MLP inference is substantially more deterministic and much
        # faster here without a large CPU worker pool.
        torch.set_num_threads(1)

        with (self.package_dir / "deploy_config.yaml").open("r") as stream:
            self.config = yaml.safe_load(stream)
        self.router = GaitRouter(self.package_dir / "deploy_config.yaml")
        self.default_dof_pos = np.asarray(
            self.config["robot"]["default_joint_angles"], dtype=np.float32
        )
        self.action_scale = float(self.config["control"]["action_scale"])
        self.num_obs = int(self.config["observation"]["num_obs"])

        policy_dir = (
            self.package_dir / "policies"
            if policy_dir is None
            else Path(policy_dir).resolve(strict=True)
        )
        self.policy_dir = policy_dir
        self.swing_policy = torch.jit.load(
            str(policy_dir / "policy_swing.pt"), map_location=self.device
        ).eval()
        self.stance_policy = torch.jit.load(
            str(policy_dir / "policy_stance.pt"), map_location=self.device
        ).eval()
        warmup_observation = torch.zeros(
            (1, self.num_obs), dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            self.swing_policy(warmup_observation)
            self.stance_policy(warmup_observation)

    def _observation_tensor(self, name: str, observation: np.ndarray) -> torch.Tensor:
        array = np.asarray(observation, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[1] != self.num_obs:
            raise ValueError(
                f"{name} observation must be [batch, {self.num_obs}], got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} observation must be finite")
        return torch.from_numpy(array).to(self.device)

    def actor_actions(
        self, swing_observation: np.ndarray, stance_observation: np.ndarray
    ) -> Dict[str, np.ndarray]:
        swing_obs = self._observation_tensor("swing", swing_observation)
        stance_obs = self._observation_tensor("stance", stance_observation)
        if swing_obs.shape[0] != stance_obs.shape[0]:
            raise ValueError("swing and stance observation batch sizes differ")
        with torch.no_grad():
            swing = self.swing_policy(swing_obs)
            stance = self.stance_policy(stance_obs)
        if tuple(swing.shape) != (swing_obs.shape[0], 12):
            raise RuntimeError(f"swing actor returned {tuple(swing.shape)}")
        if tuple(stance.shape) != (stance_obs.shape[0], 12):
            raise RuntimeError(f"stance actor returned {tuple(stance.shape)}")
        if not torch.isfinite(swing).all() or not torch.isfinite(stance).all():
            raise RuntimeError("actor output contains NaN or Inf")
        return {
            "swing": swing.cpu().numpy().astype(np.float32),
            "stance": stance.cpu().numpy().astype(np.float32),
        }

    def run(
        self,
        swing_observation: np.ndarray,
        stance_observation: np.ndarray,
        phase: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        actions = self.actor_actions(swing_observation, stance_observation)
        routed = self.router.route(actions["swing"], actions["stance"], phase)
        return {
            "swing_action": actions["swing"],
            "stance_action": actions["stance"],
            "routed_action": routed,
        }

    def position_targets(self, routed_action: np.ndarray) -> np.ndarray:
        action = np.asarray(routed_action, dtype=np.float32)
        if action.shape[-1] != 12 or not np.isfinite(action).all():
            raise ValueError("routed_action must be finite with final dimension 12")
        target = self.default_dof_pos + self.action_scale * action
        if not np.isfinite(target).all():
            raise RuntimeError("position target contains NaN or Inf")
        return target.astype(np.float32)
