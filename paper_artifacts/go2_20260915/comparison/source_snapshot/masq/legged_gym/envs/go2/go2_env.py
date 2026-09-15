"""
GO2 environment with role-based reward decomposition (RMARL Phase 1).

This file is part of the RMARL modification of unitree_rl_gym.
It is structured to mirror the humanoid env files (g1_env.py, h1_env.py)
so that the same reward decomposition can be ported across robots.

Phase 1 keeps a SINGLE policy and SINGLE critic (vanilla rsl_rl PPO).
The novelty is the reward function: rewards are split into three blocks
that map to the lambda_R / lambda_C / lambda_G structure in the paper:

  - Dynamics rewards (lambda_R):    shared, role-agnostic stability/tracking.
  - Collaborative rewards (lambda_C): role-aware but not zero-sum
                                       (swing terms gated to swing feet,
                                        stance terms gated to stance feet).
  - Adversarial rewards (lambda_G):  zero-sum pair between swing and stance
                                      roles (one wants foot off the ground,
                                      the other wants foot on).

The role assignment is dynamic (per foot, per timestep) and is derived
from the gait phase clock, NOT from contact. We use the prescribed-phase
convention so the reward signal exists even when the policy hasn't yet
learned to make contact.

Gait: trot. Diagonal pair A = {FL, RR}, diagonal pair B = {FR, RL}.
Pair A is at phase p; pair B is at phase (p + 0.5) mod 1.
"""

import numpy as np
import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil


class GO2Robot(LeggedRobot):

    # ------------------------------------------------------------------
    #                  Foot / phase initialization
    # ------------------------------------------------------------------
    def _init_foot(self):
        """Set up per-foot rigid body state pointers and trot-gait offsets.

        We build self.foot_phase_offset of shape (feet_num,) so that
            phase_per_foot[env, i] = (self.phase[env] + foot_phase_offset[i]) % 1
        This is robust to whatever order Isaac Gym returns the foot bodies in.
        """
        self.feet_num = len(self.feet_indices)

        # Look up foot names (we need them to assign trot diagonal pairs).
        body_names = self.gym.get_actor_rigid_body_names(
            self.envs[0], self.actor_handles[0]
        )
        feet_names = [body_names[idx] for idx in self.feet_indices.cpu().numpy()]

        # Trot: FL + RR are one diagonal (offset 0); FR + RL are the other
        # (offset 0.5). Names in the Go2 URDF are FL_foot / FR_foot / RL_foot
        # / RR_foot, so prefix matching is enough.
        offsets = []
        for name in feet_names:
            if name.startswith("FL") or name.startswith("RR"):
                offsets.append(0.0)
            elif name.startswith("FR") or name.startswith("RL"):
                offsets.append(0.5)
            else:
                raise RuntimeError(
                    f"Foot '{name}' did not match FL/FR/RL/RR. "
                    f"Update GO2Robot._init_foot for your URDF naming."
                )
        self.foot_phase_offset = torch.tensor(
            offsets, dtype=torch.float, device=self.device
        )  # shape (feet_num,)
        self.feet_names = feet_names  # kept for debugging only

        # Rigid-body state pointers (same pattern as the humanoid envs).
        rigid_body_state = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state)
        self.rigid_body_states_view = self.rigid_body_states.view(
            self.num_envs, -1, 13
        )
        self.feet_state = self.rigid_body_states_view[:, self.feet_indices, :]
        self.feet_pos = self.feet_state[:, :, :3]
        self.feet_vel = self.feet_state[:, :, 7:10]

    def _init_buffers(self):
        super()._init_buffers()
        self._init_foot()

    def update_feet_state(self):
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.feet_state = self.rigid_body_states_view[:, self.feet_indices, :]
        self.feet_pos = self.feet_state[:, :, :3]
        self.feet_vel = self.feet_state[:, :, 7:10]

    def _post_physics_step_callback(self):
        """Update foot state and gait clock every physics step."""
        self.update_feet_state()

        period = self.cfg.rewards.gait_period          # seconds
        self.phase = (self.episode_length_buf * self.dt) % period / period  # (num_envs,)
        # Per-foot phase: shape (num_envs, feet_num)
        self.leg_phase = (
            self.phase.unsqueeze(1) + self.foot_phase_offset.unsqueeze(0)
        ) % 1.0

        return super()._post_physics_step_callback()

    # ------------------------------------------------------------------
    #                       Phase masks (role labels)
    # ------------------------------------------------------------------
    def _phase_masks(self):
        """Returns three masks of shape (num_envs, feet_num):
            is_stance      : prescribed stance phase from gait clock
            is_swing       : prescribed swing phase  from gait clock
            in_contact     : actual contact (vertical force > 1 N)

        Stance/swing are role labels; in_contact is what actually happened.
        Their disagreement is what _reward_contact penalizes.
        """
        is_stance = self.leg_phase < self.cfg.rewards.stance_phase_threshold
        is_swing = ~is_stance
        in_contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        return is_stance, is_swing, in_contact

    # ------------------------------------------------------------------
    #                       Observations
    # ------------------------------------------------------------------
    def _get_noise_scale_vec(self, cfg):
        """Same layout as base LeggedRobot, plus 2 zero-noise phase entries."""
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.0  # commands
        noise_vec[12:12 + self.num_actions] = (
            noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        )
        noise_vec[12 + self.num_actions:12 + 2 * self.num_actions] = (
            noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        )
        noise_vec[12 + 2 * self.num_actions:12 + 3 * self.num_actions] = 0.0
        # last 2 entries are sin_phase, cos_phase — deterministic, zero noise
        return noise_vec

    def compute_observations(self):
        """Standard 48-d obs + (sin_phase, cos_phase) = 50."""
        sin_phase = torch.sin(2 * np.pi * self.phase).unsqueeze(1)
        cos_phase = torch.cos(2 * np.pi * self.phase).unsqueeze(1)

        self.obs_buf = torch.cat(
            (
                self.base_lin_vel * self.obs_scales.lin_vel,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
                sin_phase,
                cos_phase,
            ),
            dim=-1,
        )
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    # ==================================================================
    #                          REWARD FUNCTIONS
    # ==================================================================
    # Naming convention: every reward function returns the per-env raw
    # signal (NOT yet multiplied by its scale or by self.dt — that is done
    # by LeggedRobot.compute_reward). The block (R / C / G) is in the
    # docstring AND in the reward-scale comment in go2_config.py.
    # ==================================================================

    # ---- Dynamics block (lambda_R) -----------------------------------

    def _reward_alive(self):
        """Constant per-step reward for not having terminated. (R)"""
        return torch.ones(self.num_envs, dtype=torch.float, device=self.device)

    def _reward_dynamics_balance(self):
        """Penalize tilt MORE during single/double-diagonal support phases.

        Trot has periods where only one diagonal is grounded. The base
        orientation reward weights all timesteps equally; this one
        emphasizes the moments when balance is hardest. (R)
        """
        is_stance, _, _ = self._phase_masks()
        # Number of feet *prescribed* to be stance this step (0..feet_num).
        stance_count = is_stance.sum(dim=1).float()
        # Higher penalty when fewer stance feet (single support is hardest).
        # Map stance_count = feet_num -> 0.5x, stance_count = 0 -> 1.5x.
        weight = 1.0 + 0.5 * (1.0 - stance_count / self.feet_num)
        tilt_sq = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        return weight * tilt_sq

    def _reward_pitch(self):
        """Pitch-only penalty enabled by the shared Go2 reward config. (R)"""
        return torch.square(self.projected_gravity[:, 0])

    # ---- Collaborative block (lambda_C) ------------------------------

    def _reward_contact(self):
        """Reward agreement between prescribed phase and actual contact. (C)

        Per foot: +1 if in_contact == is_stance (correct), 0 otherwise.
        Sum over feet, max value = feet_num. This is what makes the gait
        clock actually drive behavior; without it the policy can ignore
        the phase signal entirely.
        """
        is_stance, _, in_contact = self._phase_masks()
        agree = ~(in_contact ^ is_stance)  # XNOR
        return agree.float().sum(dim=1)

    def _reward_swing_clearance(self):
        """Penalize swing feet that are not at target height. (C)

        Replaces feet_swing_height. Only applied to feet whose prescribed
        role is swing this timestep, so stance feet aren't punished for
        being on the ground.
        """
        _, is_swing, _ = self._phase_masks()
        target_z = self.cfg.rewards.swing_height_target
        z_err_sq = torch.square(self.feet_pos[:, :, 2] - target_z)
        return torch.sum(z_err_sq * is_swing.float(), dim=1)

    def _reward_stance_no_slip(self):
        """Penalize horizontal foot motion of stance-role feet. (C)

        Replaces contact_no_vel. Uses prescribed stance role rather than
        actual contact; this gives a denser signal early in training when
        contacts are unreliable.
        """
        is_stance, _, _ = self._phase_masks()
        # xy velocity squared, per foot
        slip_sq = torch.sum(torch.square(self.feet_vel[:, :, :2]), dim=2)
        return torch.sum(slip_sq * is_stance.float(), dim=1)

    def _reward_swing_smooth(self):
        """Penalize jerky vertical motion of swing feet. (C)"""
        _, is_swing, _ = self._phase_masks()
        z_vel_sq = torch.square(self.feet_vel[:, :, 2])
        return torch.sum(z_vel_sq * is_swing.float(), dim=1)

    # ---- Adversarial block (lambda_G, zero-sum pair) -----------------

    def _reward_adv_swing_load(self):
        """Adversarial: swing role wants its foot to carry NO normal force. (G)

        Returns sum of |F_z| over swing-role feet, NORMALIZED by
        max_contact_force so the magnitude is symmetric with
        _reward_adv_stance_load (both bounded by feet_num after normalization).
        Apply a NEGATIVE scale in the config so high force => penalty.
        """
        _, is_swing, _ = self._phase_masks()
        f_z = torch.abs(self.contact_forces[:, self.feet_indices, 2])
        f_z = torch.clamp(f_z, max=self.cfg.rewards.max_contact_force)
        return torch.sum(f_z * is_swing.float(), dim=1) / self.cfg.rewards.max_contact_force

    def _reward_adv_stance_load(self):
        """Adversarial: stance role wants its foot to carry normal force. (G)

        Returns sum of |F_z| over stance-role feet, CLIPPED to a sensible
        per-foot maximum so the reward saturates rather than encouraging
        hard impacts.
        Apply a POSITIVE scale in the config so high force = high reward
        for stance role.

        Together with _reward_adv_swing_load, this forms the zero-sum
        pair: when force is correctly assigned to stance feet only, both
        terms contribute positively; misassignment hurts both.
        """
        is_stance, _, _ = self._phase_masks()
        f_z = torch.abs(self.contact_forces[:, self.feet_indices, 2])
        # Clip so the stance role cannot game this by slamming into ground.
        f_z = torch.clamp(f_z, max=self.cfg.rewards.max_contact_force)
        # Normalize by clip value so reward magnitude is O(stance_count).
        return torch.sum(f_z * is_stance.float(), dim=1) / self.cfg.rewards.max_contact_force

    # ---- Convenience: hip joint regularization (kept from humanoid) ----

    def _reward_hip_pos(self):
        """Regularize hip joint deviation from default. Quadruped version.

        For Go2 the hip joints are dofs 0, 3, 6, 9 (one per leg).
        Adjust if the URDF dof ordering changes.
        """
        return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]]), dim=1)
