"""Go2 MAPPO dynamic-safety metric and minimal dynamics randomization."""

from __future__ import annotations

import numpy as np
import torch

from isaacgym.torch_utils import torch_rand_float

from legged_gym.envs.go2.dynamic_joint_safety import (
    compute_directional_dynamic_penalty,
    compute_dynamic_joint_safety,
)
from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO
from legged_gym.envs.go2.go2_env_sim2real_safe import GO2RobotSim2RealSafe


class GO2RobotSim2RealDynamicsRobust(GO2RobotSim2RealSafe):
    """Adds metrics/reward without changing 54D observations or MAPPO actors."""

    safety_metric_names = GO2RobotSim2RealSafe.safety_metric_names + (
        "dynamic_unsafe_event_rate",
        "minimum_dynamic_safety_margin",
        "dynamic_penalty_activation_rate",
    )

    def _process_dof_props(self, props, env_id):
        props = super()._process_dof_props(props, env_id)
        if not bool(self.cfg.domain_rand.dynamics_robust_randomization):
            return props
        if env_id == 0:
            self._nominal_dof_damping = props["damping"].copy()
            self._nominal_dof_friction = props["friction"].copy()
        damping_range = self.cfg.domain_rand.joint_damping_range
        friction_range = self.cfg.domain_rand.joint_friction_range
        props["damping"][:] = np.random.uniform(
            damping_range[0], damping_range[1], size=len(props)
        )
        props["friction"][:] = np.random.uniform(
            friction_range[0], friction_range[1], size=len(props)
        )
        return props

    def _process_rigid_body_props(self, props, env_id):
        nominal_base_mass = float(props[0].mass)
        props = super()._process_rigid_body_props(props, env_id)
        if env_id == 0:
            self.base_mass_offset_samples = np.zeros(self.num_envs, dtype=np.float32)
            self.base_com_offset_samples = np.zeros(
                (self.num_envs, 3), dtype=np.float32
            )
        self.base_mass_offset_samples[env_id] = (
            float(props[0].mass) - nominal_base_mass
        )
        if bool(self.cfg.domain_rand.dynamics_robust_randomization):
            ranges = self.cfg.domain_rand.base_com_offset_range
            offsets = np.asarray(
                [np.random.uniform(axis[0], axis[1]) for axis in ranges],
                dtype=np.float32,
            )
            props[0].com.x += float(offsets[0])
            props[0].com.y += float(offsets[1])
            props[0].com.z += float(offsets[2])
            self.base_com_offset_samples[env_id] = offsets
        return props

    def _init_mappo_buffers(self):
        super()._init_mappo_buffers()
        joint_shape = (self.num_envs, self.num_actions)
        scalar = lambda: torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.distance_to_lower = torch.zeros(joint_shape, device=self.device)
        self.distance_to_upper = torch.zeros_like(self.distance_to_lower)
        self.velocity_toward_lower = torch.zeros_like(self.distance_to_lower)
        self.velocity_toward_upper = torch.zeros_like(self.distance_to_lower)
        self.estimated_braking_distance_lower = torch.zeros_like(
            self.distance_to_lower
        )
        self.estimated_braking_distance_upper = torch.zeros_like(
            self.distance_to_lower
        )
        self.dynamic_safety_margin_lower = torch.zeros_like(self.distance_to_lower)
        self.dynamic_safety_margin_upper = torch.zeros_like(self.distance_to_lower)
        self.dynamic_safety_margin = torch.zeros_like(self.distance_to_lower)
        self.dynamic_unsafe_joint = torch.zeros(
            joint_shape, dtype=torch.bool, device=self.device
        )
        self.dynamic_penalty_active = torch.zeros_like(self.dynamic_unsafe_joint)
        self.dynamic_penalty_by_joint = torch.zeros_like(self.distance_to_lower)
        self.episode_dynamic_unsafe_steps = scalar()
        self.episode_dynamic_penalty_steps = scalar()
        self.episode_min_dynamic_margin = torch.full(
            (self.num_envs,), float("inf"), device=self.device
        )

        self.motor_strength_scale = torch.ones(joint_shape, device=self.device)
        self.kp_scale = torch.ones(joint_shape, device=self.device)
        self.kd_scale = torch.ones(joint_shape, device=self.device)
        self.control_latency = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._previous_routed_action = torch.zeros(joint_shape, device=self.device)
        self._sample_control_randomization(
            torch.arange(self.num_envs, device=self.device)
        )

    def _uniform_joint_scale(self, env_ids, bounds):
        return torch_rand_float(
            float(bounds[0]), float(bounds[1]),
            (len(env_ids), self.num_actions), device=self.device,
        )

    def _sample_control_randomization(self, env_ids):
        if len(env_ids) == 0:
            return
        enabled = bool(self.cfg.domain_rand.dynamics_robust_randomization)
        if enabled:
            self.motor_strength_scale[env_ids] = self._uniform_joint_scale(
                env_ids, self.cfg.domain_rand.motor_strength_range
            )
            self.kp_scale[env_ids] = self._uniform_joint_scale(
                env_ids, self.cfg.domain_rand.kp_scale_range
            )
            self.kd_scale[env_ids] = self._uniform_joint_scale(
                env_ids, self.cfg.domain_rand.kd_scale_range
            )
            latency_bounds = self.cfg.domain_rand.control_latency_steps
            self.control_latency[env_ids] = torch.randint(
                int(latency_bounds[0]), int(latency_bounds[1]) + 1,
                (len(env_ids),), device=self.device,
            )
        else:
            self.motor_strength_scale[env_ids] = 1.0
            self.kp_scale[env_ids] = 1.0
            self.kd_scale[env_ids] = 1.0
            self.control_latency[env_ids] = 0
        self._previous_routed_action[env_ids] = 0.0

    def _route_actions(self, actions):
        # Bypass GO2RobotSim2RealSafe._route_actions so target safety is
        # calculated from the action that actually reaches the delayed plant.
        routed_now = GO2RobotMAPPO._route_actions(self, actions)
        delayed = torch.where(
            (self.control_latency > 0).unsqueeze(1),
            self._previous_routed_action,
            routed_now,
        )
        self._previous_routed_action[:] = routed_now
        self._update_pre_physics_safety(delayed)
        return delayed

    def _compute_torques(self, actions):
        if self.cfg.control.control_type != "P":
            raise RuntimeError("SIM2REAL_DYNAMICS_ROBUST requires position targets")
        position = (
            self.p_gains.unsqueeze(0)
            * self.kp_scale
            * (self.safe_q_target - self.dof_pos)
        )
        damping = (
            self.d_gains.unsqueeze(0) * self.kd_scale * self.dof_vel
        )
        torques = self.motor_strength_scale * (position - damping)
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _update_post_physics_safety(self):
        super()._update_post_physics_safety()
        values = compute_dynamic_joint_safety(
            self.dof_pos,
            self.dof_vel,
            self.physical_dof_pos_limits[:, 0],
            self.physical_dof_pos_limits[:, 1],
            reaction_time_s=float(
                self.cfg.sim2real_safety.dynamic_metric_reaction_time_s
            ),
            braking_accel_rad_s2=float(
                self.cfg.sim2real_safety.dynamic_metric_braking_accel_rad_s2
            ),
        )
        for name, value in values.items():
            getattr(self, name)[:] = value
        band = float(
            self.cfg.sim2real_safety.dynamic_penalty_proximity_band_rad
        )
        penalty = compute_directional_dynamic_penalty(
            values, proximity_band_rad=band
        )
        self.dynamic_unsafe_joint[:] = penalty["dynamic_unsafe_joint"]
        self.dynamic_penalty_active[:] = penalty["dynamic_penalty_active"]
        self.dynamic_penalty_by_joint[:] = penalty["dynamic_penalty_by_joint"]
        self.episode_dynamic_unsafe_steps += torch.any(
            self.dynamic_unsafe_joint, dim=1
        ).float()
        self.episode_dynamic_penalty_steps += torch.any(
            self.dynamic_penalty_by_joint > 0.0, dim=1
        ).float()
        self.episode_min_dynamic_margin[:] = torch.minimum(
            self.episode_min_dynamic_margin,
            self.dynamic_safety_margin.min(dim=1).values,
        )

    def _reward_dynamic_joint_safety(self):
        return self.dynamic_penalty_by_joint.mean(dim=1)

    def compute_reward(self):
        super().compute_reward()
        scale = float(self.reward_scales.get("dynamic_joint_safety", 0.0))
        self.sim2real_step_reward_terms["dynamic_joint_safety_penalty"] = (
            self._reward_dynamic_joint_safety() * scale
        )
        self.sim2real_pre_reset_snapshot.update(
            {
                "distance_to_lower": self.distance_to_lower.clone(),
                "distance_to_upper": self.distance_to_upper.clone(),
                "velocity_toward_lower": self.velocity_toward_lower.clone(),
                "velocity_toward_upper": self.velocity_toward_upper.clone(),
                "estimated_braking_distance_lower": (
                    self.estimated_braking_distance_lower.clone()
                ),
                "estimated_braking_distance_upper": (
                    self.estimated_braking_distance_upper.clone()
                ),
                "dynamic_safety_margin": self.dynamic_safety_margin.clone(),
                "dynamic_unsafe_joint": self.dynamic_unsafe_joint.clone(),
                "dynamic_penalty_active": self.dynamic_penalty_active.clone(),
                "motor_strength_scale": self.motor_strength_scale.clone(),
                "kp_scale": self.kp_scale.clone(),
                "kd_scale": self.kd_scale.clone(),
                "control_latency_steps": self.control_latency.clone(),
            }
        )

    def get_sim2real_step_metrics(self):
        metrics = super().get_sim2real_step_metrics()
        metrics.update(
            {
                "dynamic_unsafe_event": torch.any(
                    self.dynamic_unsafe_joint, dim=1
                ),
                "minimum_dynamic_safety_margin": self.dynamic_safety_margin.min(
                    dim=1
                ).values,
                "dynamic_penalty_activation": torch.any(
                    self.dynamic_penalty_by_joint > 0.0, dim=1
                ),
            }
        )
        return metrics

    def reset_idx(self, env_ids):
        if len(env_ids) > 0 and hasattr(self, "episode_dynamic_unsafe_steps"):
            steps = self.episode_safety_steps[env_ids].clamp_min(1.0)
            dynamic_metrics = {
                "sim2real_dynamic_unsafe_event_rate": (
                    self.episode_dynamic_unsafe_steps[env_ids] / steps
                ).mean(),
                "sim2real_dynamic_penalty_activation_rate": (
                    self.episode_dynamic_penalty_steps[env_ids] / steps
                ).mean(),
                "sim2real_min_dynamic_safety_margin": (
                    self.episode_min_dynamic_margin[env_ids].mean()
                ),
            }
        else:
            dynamic_metrics = None
        super().reset_idx(env_ids)
        if len(env_ids) == 0 or not hasattr(self, "episode_dynamic_unsafe_steps"):
            return
        self.extras.setdefault("episode", {}).update(dynamic_metrics)
        self.episode_dynamic_unsafe_steps[env_ids] = 0.0
        self.episode_dynamic_penalty_steps[env_ids] = 0.0
        self.episode_min_dynamic_margin[env_ids] = float("inf")
        self._sample_control_randomization(env_ids)
