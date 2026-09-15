"""Go2 MAPPO environment with shared deployment target safety semantics."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO


PROJECT_ROOT = Path(__file__).resolve().parents[5]
DEPLOYMENT_DIR = PROJECT_ROOT / "deploy_go2"
if str(DEPLOYMENT_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_DIR))

from deployment_joint_safety import apply_joint_target_limiter  # noqa: E402


class GO2RobotSim2RealSafe(GO2RobotMAPPO):
    """Minimal safe-target fine-tuning facade; actor/critic shapes are unchanged."""

    safety_metric_names = (
        "raw_target_violation_rate",
        "physical_target_violation_rate",
        "limiter_activation_rate",
        "smooth_limiter_intervention_rate",
        "limiter_joint_fraction",
        "max_raw_target_exceed",
        "actual_joint_limit_violation_count",
        "joint_limit_proximity_rate",
        "role_switch_target_jump",
        "inactive_actor_action_rms",
    )

    def _process_dof_props(self, props, env_id):
        # The base class replaces its stored limits with the reward's 90% soft
        # interval.  Preserve a separate exact URDF/PhysX physical envelope.
        if env_id == 0:
            limits = torch.zeros(
                len(props), 2, dtype=torch.float, device=self.device,
                requires_grad=False,
            )
            limits[:, 0] = torch.as_tensor(
                props["lower"].copy(), dtype=torch.float, device=self.device
            )
            limits[:, 1] = torch.as_tensor(
                props["upper"].copy(), dtype=torch.float, device=self.device
            )
            self.physical_dof_pos_limits = limits
        return super()._process_dof_props(props, env_id)

    def _init_mappo_buffers(self):
        super()._init_mappo_buffers()
        shape = (self.num_envs, self.num_actions)
        self.raw_q_target = torch.zeros(shape, dtype=torch.float, device=self.device)
        self.safe_q_target = torch.zeros_like(self.raw_q_target)
        self.safety_target_delta = torch.zeros_like(self.raw_q_target)
        self.raw_target_exceed = torch.zeros_like(self.raw_q_target)
        self.physical_target_exceed = torch.zeros_like(self.raw_q_target)
        self.limiter_active = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.actual_joint_violation = torch.zeros_like(self.limiter_active)
        self.actual_joint_exceed = torch.zeros_like(self.raw_q_target)
        self.joint_limit_proximity = torch.zeros_like(self.limiter_active)
        self.role_switch_joint_mask = torch.zeros_like(self.limiter_active)
        self.role_switch_target_jump_by_joint = torch.zeros_like(self.raw_q_target)
        self.inactive_action_square_sum = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.inactive_action_count = torch.zeros_like(self.inactive_action_square_sum)
        self.sim2real_fall_this_step = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        self._previous_role_identity = torch.zeros_like(self.limiter_active)
        self._previous_raw_q_target = torch.zeros_like(self.raw_q_target)
        self._previous_target_valid = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        scalar = lambda: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.episode_safety_steps = scalar()
        self.episode_raw_violation_steps = scalar()
        self.episode_physical_target_violation_steps = scalar()
        self.episode_limiter_activation_steps = scalar()
        self.episode_limiter_active_joints = scalar()
        self.episode_max_raw_exceed = scalar()
        self.episode_actual_violation_count = scalar()
        self.episode_proximity_steps = scalar()
        self.episode_role_switch_jump_sum = scalar()
        self.episode_role_switch_joint_count = scalar()
        self.episode_inactive_square_sum = scalar()
        self.episode_inactive_count = scalar()
        self.episode_fall_count = scalar()
        self.episode_base_vx_sum = scalar()
        self.episode_vx_tracking_error_sum = scalar()
        self.sim2real_step_reward_terms = {}

    @property
    def safe_lower(self):
        return self.physical_dof_pos_limits[:, 0] + float(
            self.cfg.sim2real_safety.margin_rad
        )

    @property
    def safe_upper(self):
        return self.physical_dof_pos_limits[:, 1] - float(
            self.cfg.sim2real_safety.margin_rad
        )

    def _route_actions(self, actions):
        routed = super()._route_actions(actions)
        self._update_pre_physics_safety(routed)
        return routed

    def _update_pre_physics_safety(self, routed):
        raw_target = self.default_dof_pos + float(self.cfg.control.action_scale) * routed
        limited = apply_joint_target_limiter(
            raw_target,
            self.physical_dof_pos_limits[:, 0],
            self.physical_dof_pos_limits[:, 1],
            mode=self.cfg.sim2real_safety.limiter_mode,
            margin_rad=float(self.cfg.sim2real_safety.margin_rad),
            smooth_width_rad=float(self.cfg.sim2real_safety.smooth_width_rad),
        )
        self.raw_q_target[:] = limited.raw_q_target
        self.safe_q_target[:] = limited.safe_q_target
        self.safety_target_delta[:] = limited.delta_q
        self.limiter_active[:] = limited.active
        self.raw_target_exceed[:] = torch.relu(raw_target - self.safe_upper)
        self.raw_target_exceed += torch.relu(self.safe_lower - raw_target)
        physical_lower = self.physical_dof_pos_limits[:, 0]
        physical_upper = self.physical_dof_pos_limits[:, 1]
        self.physical_target_exceed[:] = torch.relu(raw_target - physical_upper)
        self.physical_target_exceed += torch.relu(physical_lower - raw_target)

        role_identity = self.action_route_stance_weight >= 0.5
        role_switch = role_identity != self._previous_role_identity
        role_switch &= self._previous_target_valid.unsqueeze(1)
        jump = torch.abs(raw_target - self._previous_raw_q_target)
        self.role_switch_joint_mask[:] = role_switch
        self.role_switch_target_jump_by_joint[:] = jump * role_switch.float()

        swing_inactive = role_identity.float()
        stance_inactive = (~role_identity).float()
        self.inactive_action_square_sum[:] = torch.sum(
            torch.square(self.actions_swing) * swing_inactive
            + torch.square(self.actions_stance) * stance_inactive,
            dim=1,
        )
        self.inactive_action_count[:] = swing_inactive.sum(1) + stance_inactive.sum(1)

        self.episode_safety_steps += 1.0
        self.episode_raw_violation_steps += torch.any(
            self.raw_target_exceed > 0.0, dim=1
        ).float()
        self.episode_physical_target_violation_steps += torch.any(
            self.physical_target_exceed > 0.0, dim=1
        ).float()
        self.episode_limiter_activation_steps += torch.any(
            self.limiter_active, dim=1
        ).float()
        self.episode_limiter_active_joints += self.limiter_active.sum(1).float()
        self.episode_max_raw_exceed[:] = torch.maximum(
            self.episode_max_raw_exceed,
            self.raw_target_exceed.max(dim=1).values,
        )
        self.episode_role_switch_jump_sum += self.role_switch_target_jump_by_joint.sum(1)
        self.episode_role_switch_joint_count += role_switch.sum(1).float()
        self.episode_inactive_square_sum += self.inactive_action_square_sum
        self.episode_inactive_count += self.inactive_action_count

        self._previous_role_identity[:] = role_identity
        self._previous_raw_q_target[:] = raw_target
        self._previous_target_valid[:] = True

    def _compute_torques(self, actions):
        if self.cfg.control.control_type != "P":
            raise RuntimeError("SIM2REAL_SAFE_FINETUNE requires position targets")
        torques = self.p_gains * (self.safe_q_target - self.dof_pos)
        torques -= self.d_gains * self.dof_vel
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _update_post_physics_safety(self):
        tolerance = float(self.cfg.sim2real_safety.actual_joint_limit_tolerance_rad)
        lower = self.physical_dof_pos_limits[:, 0]
        upper = self.physical_dof_pos_limits[:, 1]
        self.actual_joint_exceed[:] = torch.relu(lower - self.dof_pos)
        self.actual_joint_exceed += torch.relu(self.dof_pos - upper)
        self.actual_joint_violation[:] = self.actual_joint_exceed > tolerance
        band = float(self.cfg.sim2real_safety.joint_limit_proximity_band_rad)
        distance = torch.minimum(self.dof_pos - lower, upper - self.dof_pos)
        self.joint_limit_proximity[:] = distance < band
        self.sim2real_fall_this_step[:] = (
            (self.reset_buf.bool() & ~self.time_out_buf.bool())
            | (self.root_states[:, 2] < 0.12)
            | (torch.abs(self.rpy[:, 0]) > 0.8)
            | (torch.abs(self.rpy[:, 1]) > 1.0)
        )

        self.episode_actual_violation_count += self.actual_joint_violation.sum(1).float()
        self.episode_proximity_steps += torch.any(
            self.joint_limit_proximity, dim=1
        ).float()
        self.episode_fall_count += self.sim2real_fall_this_step.float()
        self.episode_base_vx_sum += self.base_lin_vel[:, 0]
        self.episode_vx_tracking_error_sum += torch.abs(
            self.commands[:, 0] - self.base_lin_vel[:, 0]
        )

    def compute_reward(self):
        # Called after check_termination and before reset_idx.
        self._update_post_physics_safety()
        # Exact pre-reset state used by offline fall/startup audits. External
        # evaluators read this after step(); tensors are cloned because a
        # terminating environment is reset before step() returns.
        self.sim2real_pre_reset_snapshot = {
            "phase": self.phase.clone(),
            "base_height": self.root_states[:, 2].clone(),
            "rpy": self.rpy.clone(),
            "base_lin_vel": self.base_lin_vel.clone(),
            "base_ang_vel": self.base_ang_vel.clone(),
            "raw_q_target": self.raw_q_target.clone(),
            "safe_q_target": self.safe_q_target.clone(),
            "actual_q": self.dof_pos.clone(),
            "joint_velocity": self.dof_vel.clone(),
            "torque": self.torques.clone(),
            "swing_action": self.actions_swing.clone(),
            "stance_action": self.actions_stance.clone(),
            "routed_action": self.actions.clone(),
            "limiter_active": self.limiter_active.clone(),
            "raw_target_exceed": self.raw_target_exceed.clone(),
            "physical_target_exceed": self.physical_target_exceed.clone(),
            "actual_joint_exceed": self.actual_joint_exceed.clone(),
            "role_switch_joint_mask": self.role_switch_joint_mask.clone(),
            "role_switch_target_jump": self.role_switch_target_jump_by_joint.clone(),
            "foot_contact": (
                self.contact_forces[:, self.feet_indices, 2] > 1.0
            ).clone(),
            "termination_contact_force_max": torch.norm(
                self.contact_forces[:, self.termination_contact_indices, :], dim=-1
            ).max(dim=1).values.clone(),
            "fall": self.sim2real_fall_this_step.clone(),
            "actual_violation": torch.any(
                self.actual_joint_violation, dim=1
            ).clone(),
        }
        component_specs = {
            "velocity_tracking_reward": ("tracking_lin_vel", self._reward_tracking_lin_vel),
            "orientation_reward": ("orientation", self._reward_orientation),
            "joint_limit_penalty": ("dof_pos_limits", self._reward_dof_pos_limits),
            "joint_limit_proximity_penalty": (
                "joint_limit_proximity",
                self._reward_joint_limit_proximity,
            ),
            "raw_target_penalty": (
                "raw_target_violation",
                self._reward_raw_target_violation,
            ),
        }
        self.sim2real_step_reward_terms = {
            output_name: reward_fn() * float(self.reward_scales.get(reward_name, 0.0))
            for output_name, (reward_name, reward_fn) in component_specs.items()
        }
        super().compute_reward()
        self.sim2real_step_reward_terms["total_reward"] = self.rew_buf.clone()

    def _reward_raw_target_violation(self):
        return self.raw_target_exceed.mean(dim=1)

    def _reward_joint_limit_proximity(self):
        band = float(self.cfg.sim2real_safety.joint_limit_proximity_band_rad)
        lower = self.physical_dof_pos_limits[:, 0]
        upper = self.physical_dof_pos_limits[:, 1]
        distance = torch.minimum(self.dof_pos - lower, upper - self.dof_pos)
        return torch.relu((band - distance) / band).mean(dim=1)

    def get_sim2real_step_metrics(self):
        role_count = self.role_switch_joint_mask.sum(1).clamp_min(1).float()
        return {
            "raw_target_violation": torch.any(self.raw_target_exceed > 0.0, dim=1),
            "physical_target_violation": torch.any(
                self.physical_target_exceed > 0.0, dim=1
            ),
            "limiter_activation": torch.any(self.limiter_active, dim=1),
            "smooth_limiter_intervention": torch.any(self.limiter_active, dim=1),
            "limiter_joint_fraction": self.limiter_active.float().mean(dim=1),
            "max_raw_target_exceed": self.raw_target_exceed.max(dim=1).values,
            "max_physical_target_exceed": self.physical_target_exceed.max(dim=1).values,
            "actual_joint_limit_violation_count": self.actual_joint_violation.sum(1),
            "max_actual_joint_limit_exceed": self.actual_joint_exceed.max(dim=1).values,
            "joint_limit_proximity": torch.any(self.joint_limit_proximity, dim=1),
            "role_switch_target_jump": self.role_switch_target_jump_by_joint.sum(1)
            / role_count,
            "role_switch_joint_count": self.role_switch_joint_mask.sum(1),
            "inactive_actor_action_square_sum": self.inactive_action_square_sum,
            "inactive_actor_action_count": self.inactive_action_count,
            "fall": self.sim2real_fall_this_step,
        }

    def reset_idx(self, env_ids):
        if len(env_ids) > 0 and hasattr(self, "episode_safety_steps"):
            steps = self.episode_safety_steps[env_ids].clamp_min(1.0)
            joint_samples = steps * float(self.num_actions)
            role_count = self.episode_role_switch_joint_count[env_ids].clamp_min(1.0)
            inactive_count = self.episode_inactive_count[env_ids].clamp_min(1.0)
            safety_episode_metrics = {
                "sim2real_raw_target_violation_rate": (
                    self.episode_raw_violation_steps[env_ids] / steps
                ).mean(),
                "sim2real_physical_target_violation_rate": (
                    self.episode_physical_target_violation_steps[env_ids] / steps
                ).mean(),
                "sim2real_limiter_activation_rate": (
                    self.episode_limiter_activation_steps[env_ids] / steps
                ).mean(),
                "sim2real_smooth_limiter_intervention_rate": (
                    self.episode_limiter_activation_steps[env_ids] / steps
                ).mean(),
                "sim2real_limiter_joint_fraction": (
                    self.episode_limiter_active_joints[env_ids] / joint_samples
                ).mean(),
                "sim2real_max_raw_target_exceed": self.episode_max_raw_exceed[
                    env_ids
                ].mean(),
                "sim2real_actual_joint_limit_violation_count": (
                    self.episode_actual_violation_count[env_ids].mean()
                ),
                "sim2real_joint_limit_proximity_rate": (
                    self.episode_proximity_steps[env_ids] / steps
                ).mean(),
                "sim2real_role_switch_target_jump": (
                    self.episode_role_switch_jump_sum[env_ids] / role_count
                ).mean(),
                "sim2real_inactive_actor_action_rms": torch.sqrt(
                    self.episode_inactive_square_sum[env_ids] / inactive_count
                ).mean(),
                "sim2real_fall_rate": torch.clamp(
                    self.episode_fall_count[env_ids], max=1.0
                ).mean(),
                "sim2real_mean_vx": (self.episode_base_vx_sum[env_ids] / steps).mean(),
                "sim2real_vx_tracking_error": (
                    self.episode_vx_tracking_error_sum[env_ids] / steps
                ).mean(),
            }
        super().reset_idx(env_ids)
        if len(env_ids) == 0 or not hasattr(self, "episode_safety_steps"):
            return
        self.extras.setdefault("episode", {}).update(safety_episode_metrics)
        for name in (
            "episode_safety_steps",
            "episode_raw_violation_steps",
            "episode_physical_target_violation_steps",
            "episode_limiter_activation_steps",
            "episode_limiter_active_joints",
            "episode_max_raw_exceed",
            "episode_actual_violation_count",
            "episode_proximity_steps",
            "episode_role_switch_jump_sum",
            "episode_role_switch_joint_count",
            "episode_inactive_square_sum",
            "episode_inactive_count",
            "episode_fall_count",
            "episode_base_vx_sum",
            "episode_vx_tracking_error_sum",
        ):
            getattr(self, name)[env_ids] = 0.0
        self._previous_target_valid[env_ids] = False
