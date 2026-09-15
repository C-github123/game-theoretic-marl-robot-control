"""Isaac Gym plant-parameter facade with 200 Hz identification telemetry."""

from __future__ import annotations

import numpy as np
import torch

from isaacgym import gymtorch

from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO
from legged_gym.envs.go2.go2_env_sim2real_dynamics_robust import (
    GO2RobotSim2RealDynamicsRobust,
)


DEFAULT_SETTING = {
    "name": "nominal",
    "motor_strength_scale": 1.0,
    "torque_limit_scale": 1.0,
    "kp_scale": 1.0,
    "kd_scale": 1.0,
    "joint_damping": 0.0,
    "joint_friction": 0.0,
    "ground_friction": 1.0,
    "restitution": 0.0,
    "base_mass_scale": 1.0,
    "base_com_x_m": 0.0,
    "base_com_y_m": 0.0,
    "base_com_z_m": 0.0,
    "link_mass_scale": 1.0,
    "control_latency_steps": 0,
}


class GO2RobotSim2RealSystemID(GO2RobotSim2RealDynamicsRobust):
    """Applies explicit per-environment dynamics settings without training."""

    def _setting(self, env_id: int) -> dict:
        settings = list(getattr(self.cfg.system_id, "settings", []))
        supplied = settings[env_id] if env_id < len(settings) else {}
        return {**DEFAULT_SETTING, **supplied}

    def _process_rigid_shape_props(self, props, env_id):
        props = super()._process_rigid_shape_props(props, env_id)
        setting = self._setting(env_id)
        if env_id == 0:
            self.system_id_ground_friction = np.zeros(self.num_envs, dtype=np.float32)
            self.system_id_restitution = np.zeros(self.num_envs, dtype=np.float32)
        for shape in props:
            shape.friction = float(setting["ground_friction"])
            shape.restitution = float(setting["restitution"])
        self.system_id_ground_friction[env_id] = float(setting["ground_friction"])
        self.system_id_restitution[env_id] = float(setting["restitution"])
        return props

    def _process_dof_props(self, props, env_id):
        props = super()._process_dof_props(props, env_id)
        if env_id == 0:
            self._system_id_nominal_damping = props["damping"].copy()
            self._system_id_nominal_friction = props["friction"].copy()
            self.system_id_joint_damping = np.zeros(
                (self.num_envs, len(props)), dtype=np.float32
            )
            self.system_id_joint_friction = np.zeros_like(
                self.system_id_joint_damping
            )
        setting = self._setting(env_id)
        props["damping"][:] = self._system_id_nominal_damping + float(
            setting["joint_damping"]
        )
        props["friction"][:] = self._system_id_nominal_friction + float(
            setting["joint_friction"]
        )
        self.system_id_joint_damping[env_id] = props["damping"]
        self.system_id_joint_friction[env_id] = props["friction"]
        return props

    def _process_rigid_body_props(self, props, env_id):
        props = super()._process_rigid_body_props(props, env_id)
        setting = self._setting(env_id)
        props[0].mass *= float(setting["base_mass_scale"])
        props[0].com.x += float(setting["base_com_x_m"])
        props[0].com.y += float(setting["base_com_y_m"])
        props[0].com.z += float(setting["base_com_z_m"])
        link_mass_scale = float(setting["link_mass_scale"])
        for body in props[1:]:
            body.mass *= link_mass_scale
        if env_id == 0:
            self.system_id_base_mass_kg = np.zeros(self.num_envs, dtype=np.float32)
            self.system_id_base_com_m = np.zeros((self.num_envs, 3), dtype=np.float32)
            self.system_id_total_link_mass_kg = np.zeros(
                self.num_envs, dtype=np.float32
            )
        self.system_id_base_mass_kg[env_id] = float(props[0].mass)
        self.system_id_base_com_m[env_id] = (
            float(props[0].com.x),
            float(props[0].com.y),
            float(props[0].com.z),
        )
        self.system_id_total_link_mass_kg[env_id] = sum(
            float(body.mass) for body in props[1:]
        )
        return props

    def _init_mappo_buffers(self):
        super()._init_mappo_buffers()
        self.torque_limit_scale = torch.ones(
            self.num_envs, self.num_actions, device=self.device
        )
        self._two_steps_previous_routed_action = torch.zeros_like(self.actions)
        self._system_id_ready = True
        self._apply_system_id_control_settings(
            torch.arange(self.num_envs, device=self.device)
        )
        self._system_id_capture = False
        self._system_id_samples = []
        self._system_id_previous_dq = self.dof_vel.clone()
        self._system_id_physics_step = 0

    def _apply_system_id_control_settings(self, env_ids):
        for env_id_tensor in env_ids:
            env_id = int(env_id_tensor)
            setting = self._setting(env_id)
            self.motor_strength_scale[env_id] = float(
                setting["motor_strength_scale"]
            )
            self.kp_scale[env_id] = float(setting["kp_scale"])
            self.kd_scale[env_id] = float(setting["kd_scale"])
            self.torque_limit_scale[env_id] = float(
                setting["torque_limit_scale"]
            )
            latency = int(setting["control_latency_steps"])
            if latency not in (0, 1, 2):
                raise ValueError("system ID control latency must be 0, 1, or 2")
            self.control_latency[env_id] = latency
        self._previous_routed_action[env_ids] = 0.0
        self._two_steps_previous_routed_action[env_ids] = 0.0

    def _sample_control_randomization(self, env_ids):
        if not hasattr(self, "_system_id_ready"):
            return super()._sample_control_randomization(env_ids)
        self._apply_system_id_control_settings(env_ids)

    def _route_actions(self, actions):
        routed_now = GO2RobotMAPPO._route_actions(self, actions)
        latency = self.control_latency.unsqueeze(1)
        delayed = torch.where(latency == 1, self._previous_routed_action, routed_now)
        delayed = torch.where(
            latency == 2, self._two_steps_previous_routed_action, delayed
        )
        self._two_steps_previous_routed_action[:] = self._previous_routed_action
        self._previous_routed_action[:] = routed_now
        self._update_pre_physics_safety(delayed)
        return delayed

    def _compute_torques(self, actions):
        position = (
            self.p_gains.unsqueeze(0)
            * self.kp_scale
            * (self.safe_q_target - self.dof_pos)
        )
        damping = self.d_gains.unsqueeze(0) * self.kd_scale * self.dof_vel
        requested = self.motor_strength_scale * (position - damping)
        limits = self.torque_limits.unsqueeze(0) * self.torque_limit_scale
        return torch.maximum(torch.minimum(requested, limits), -limits)

    def _reset_dofs(self, env_ids):
        if not bool(getattr(self.cfg.system_id, "deterministic_reset", False)):
            return super()._reset_dofs(env_ids)
        self.dof_pos[env_ids] = self.default_dof_pos
        self.dof_vel[env_ids] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _reset_root_states(self, env_ids):
        if not bool(getattr(self.cfg.system_id, "deterministic_reset", False)):
            return super()._reset_root_states(env_ids)
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        self.root_states[env_ids, 7:13] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def start_system_id_capture(self):
        self._system_id_samples = []
        self._system_id_previous_dq = self.dof_vel.clone()
        self._system_id_physics_step = 0
        self._system_id_capture = True

    def stop_system_id_capture(self):
        self._system_id_capture = False

    def _after_simulation_substep(self):
        if not getattr(self, "_system_id_capture", False):
            return
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        physics_dt = float(self.cfg.sim.dt)
        qacc = (self.dof_vel - self._system_id_previous_dq) / physics_dt
        self._system_id_previous_dq[:] = self.dof_vel

        calf_indices = torch.as_tensor(
            [i for i, name in enumerate(self.dof_names) if "calf" in name],
            dtype=torch.long,
            device=self.device,
        )
        leg_ids = self.dof_leg_ids[calf_indices]
        feet_order_indices = self.canonical_leg_to_foot_index[leg_ids]
        foot_body_indices = self.feet_indices[feet_order_indices]
        contact_force = self.contact_forces[:, foot_body_indices, 2].clamp_min(0.0)
        lower = self.physical_dof_pos_limits[calf_indices, 0]
        upper = self.physical_dof_pos_limits[calf_indices, 1]
        q = self.dof_pos[:, calf_indices]
        repeated_base_vx = self.root_states[:, 7].unsqueeze(1).expand_as(q)
        repeated_phase = self.phase.unsqueeze(1).expand_as(q)
        sample = torch.stack(
            (
                q,
                self.dof_vel[:, calf_indices],
                qacc[:, calf_indices],
                self.safe_q_target[:, calf_indices],
                self.torques[:, calf_indices],
                contact_force,
                repeated_base_vx,
                repeated_phase,
                self.action_route_stance_weight[:, calf_indices],
                q - lower,
                upper - q,
            ),
            dim=-1,
        )
        # One device transfer per physics step avoids serializing eleven GPU
        # synchronizations in the evaluator. Shape: [env, calf, field].
        self._system_id_samples.append(sample.detach().cpu())
        self._system_id_physics_step += 1
