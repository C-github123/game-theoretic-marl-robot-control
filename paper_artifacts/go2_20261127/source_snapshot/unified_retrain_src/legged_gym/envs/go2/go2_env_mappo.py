import numpy as np
import torch

from isaacgym import gymtorch
from isaacgym.torch_utils import quat_rotate_inverse

from legged_gym.envs.go2.go2_env import GO2Robot
from rsl_rl_marl.utils import apply_reward_allocation, route_actions_by_leg


class RunningMeanStd:
    """Welford-style true running mean.

    NOTE: With a true running mean, the influence of new batches decays as
    1/total_count. After millions of steps the mean stops moving, which
    fossilizes early statistics. For non-stationary signals (s_prog rises
    over training) this gives a persistently biased z-score. Prefer
    `EmaMeanStd` for MAPPO normalization.
    """

    def __init__(self, device, eps=1e-6):
        self.mean = torch.zeros((), dtype=torch.float, device=device)
        self.var = torch.ones((), dtype=torch.float, device=device)
        self.count = torch.tensor(eps, dtype=torch.float, device=device)
        self.eps = eps

    def update(self, x):
        x = x.detach()
        batch_mean = torch.mean(x)
        batch_var = torch.var(x, unbiased=False)
        batch_count = torch.tensor(x.numel(), dtype=torch.float, device=x.device)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count

        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + torch.square(delta) * self.count * batch_count / total_count

        self.mean = new_mean
        self.var = m_2 / total_count
        self.count = total_count

    def normalize(self, x, update=True):
        if update:
            self.update(x)
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


class EmaMeanStd:
    """Exponential moving-average mean and variance.

    Effective window ~ 1 / (1 - decay) batches. With decay=0.999 and ~96k
    samples per batch (num_envs=4096, num_steps_per_env=24), the window is
    ~1000 batches, which tracks training drift without being noisy.
    """

    def __init__(self, device, decay=0.999, eps=1e-6):
        self.mean = torch.zeros((), dtype=torch.float, device=device)
        self.var = torch.ones((), dtype=torch.float, device=device)
        self.decay = decay
        self.eps = eps
        self.initialized = False

    def update(self, x):
        x = x.detach()
        batch_mean = torch.mean(x)
        batch_var = torch.var(x, unbiased=False)
        if not self.initialized:
            self.mean = batch_mean
            self.var = batch_var
            self.initialized = True
            return
        d = self.decay
        # EMA of mean
        new_mean = d * self.mean + (1.0 - d) * batch_mean
        # EMA of second moment about the previous mean (a stable proxy)
        diff = batch_mean - self.mean
        new_var = d * (self.var + (1.0 - d) * diff * diff) + (1.0 - d) * batch_var
        self.mean = new_mean
        self.var = new_var

    def normalize(self, x, update=True):
        if update:
            self.update(x)
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


class GO2RobotMAPPO(GO2Robot):
    """Go2 environment facade for two-actor swing/stance MAPPO.

    Keeps the Phase 1 reward functions and gait clock, but exposes:
      - identity-indexed local observations for swing and stance actors;
      - one centralized critic observation;
      - per-agent reward streams (cooperative one-sided Q decomposition);
      - action routing from two full 12-dof actor outputs.
    """

    canonical_leg_names = ("FL", "FR", "RL", "RR")

    # ------------------------------------------------------------------
    #                     Initialization and maps
    # ------------------------------------------------------------------
    def _init_buffers(self):
        super()._init_buffers()
        self._init_mappo_buffers()

    def _init_mappo_buffers(self):
        self.num_local_obs = self.cfg.env.num_local_observations
        self.num_global_obs = self.cfg.env.num_global_observations

        if not hasattr(self, "phase"):
            self.phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.leg_phase = (
            self.phase.unsqueeze(1) + self.foot_phase_offset.unsqueeze(0)
        ) % 1.0

        self._build_leg_index_maps()

        self.obs_swing_buf = torch.zeros(
            self.num_envs, self.num_local_obs, dtype=torch.float, device=self.device
        )
        self.obs_stance_buf = torch.zeros_like(self.obs_swing_buf)
        self.global_obs_buf = torch.zeros(
            self.num_envs, self.num_global_obs, dtype=torch.float, device=self.device
        )
        self.rew_swing_buf = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.rew_stance_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_swing_reward_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_stance_reward_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_joint_reward_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_shared_reward_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_swing_role_reward_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_stance_role_reward_buf = torch.zeros_like(self.rew_swing_buf)
        self.actions_swing = torch.zeros_like(self.actions)
        self.actions_stance = torch.zeros_like(self.actions)
        self.action_route_stance_weight = torch.zeros_like(self.actions)

        cfg_m = self.cfg.rewards_mappo
        rms_decay = getattr(cfg_m, "rms_decay", None)
        if rms_decay is not None:
            self.prog_rms = EmaMeanStd(self.device, decay=rms_decay)
            self.pose_rms = EmaMeanStd(self.device, decay=rms_decay)
        else:
            self.prog_rms = RunningMeanStd(self.device)
            self.pose_rms = RunningMeanStd(self.device)

        self.episode_s_prog_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_s_pose_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_s_prog_bar_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_s_pose_bar_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_q_prog_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_q_pose_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_raw_q_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_q_t_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_q_abs_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_q_clip_frac_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_stance_q_contribution_buf = torch.zeros_like(
            self.rew_swing_buf
        )
        self.episode_swing_q_contribution_buf = torch.zeros_like(
            self.rew_swing_buf
        )
        self.episode_allocated_q_sum_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_adv_sum_buf = torch.zeros_like(self.rew_swing_buf)
        self.episode_role_gap_buf = torch.zeros_like(self.rew_swing_buf)
        self.reward_allocation_step_metrics = {}

        self.compute_observations()

    def _build_leg_index_maps(self):
        leg_name_to_id = {name: i for i, name in enumerate(self.canonical_leg_names)}

        dof_leg_ids = []
        for dof_name in self.dof_names:
            leg_name = dof_name.split("_", 1)[0]
            if leg_name not in leg_name_to_id:
                raise RuntimeError(
                    f"Could not infer leg prefix from dof '{dof_name}'. "
                    "Expected FL/FR/RL/RR-prefixed Go2 joints."
                )
            dof_leg_ids.append(leg_name_to_id[leg_name])
        self.dof_leg_ids = torch.tensor(
            dof_leg_ids, dtype=torch.long, device=self.device
        )

        foot_name_to_index = {}
        for index, foot_name in enumerate(self.feet_names):
            leg_name = foot_name.split("_", 1)[0]
            foot_name_to_index[leg_name] = index
        canonical_to_foot = []
        for leg_name in self.canonical_leg_names:
            if leg_name not in foot_name_to_index:
                raise RuntimeError(
                    f"Could not find foot body for canonical leg '{leg_name}'. "
                    f"Known feet: {self.feet_names}"
                )
            canonical_to_foot.append(foot_name_to_index[leg_name])
        self.canonical_leg_to_foot_index = torch.tensor(
            canonical_to_foot, dtype=torch.long, device=self.device
        )

    # ------------------------------------------------------------------
    #                       Observations
    # ------------------------------------------------------------------
    def _get_noise_scale_vec(self, cfg):
        """Noise layout for local MAPPO actor obs.

        Layout:
        base lin vel(3), base ang vel(3), gravity(3), commands(3),
        full dof pos(12), full dof vel(12), last actions(12),
        role mask(4), phase(2).
        """
        self.add_noise = self.cfg.noise.add_noise
        noise_vec = torch.zeros(
            self.cfg.env.num_local_observations,
            dtype=torch.float,
            device=self.device,
        )
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[0:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0.0
        noise_vec[12:24] = (
            noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        )
        noise_vec[24:36] = (
            noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        )
        noise_vec[36:48] = 0.0  # previous actions are deterministic inputs
        noise_vec[48:54] = 0.0  # role mask and phase features
        return noise_vec

    def _phase_features(self):
        if not hasattr(self, "phase"):
            self.phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        sin_phase = torch.sin(2 * np.pi * self.phase).unsqueeze(1)
        cos_phase = torch.cos(2 * np.pi * self.phase).unsqueeze(1)
        return sin_phase, cos_phase

    def _canonical_role_masks(self):
        is_stance, is_swing, _ = self._phase_masks()
        foot_order = self.canonical_leg_to_foot_index
        return is_stance[:, foot_order], is_swing[:, foot_order]

    def _joint_mask_from_leg_mask(self, leg_mask):
        return leg_mask[:, self.dof_leg_ids].float()

    def _compose_local_obs(self, leg_mask):
        sin_phase, cos_phase = self._phase_features()
        obs = torch.cat(
            (
                self.base_lin_vel * self.obs_scales.lin_vel,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
                leg_mask.float(),
                sin_phase,
                cos_phase,
            ),
            dim=-1,
        )
        if obs.shape[1] != self.num_local_obs:
            raise RuntimeError(
                f"Local MAPPO obs has dim {obs.shape[1]}, expected {self.num_local_obs}"
            )
        if self.add_noise:
            obs += (2 * torch.rand_like(obs) - 1) * self.noise_scale_vec
        return obs

    def _compose_global_obs(self, stance_mask):
        sin_phase, cos_phase = self._phase_features()
        obs = torch.cat(
            (
                self.base_lin_vel * self.obs_scales.lin_vel,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands[:, :3] * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
                stance_mask.float(),
                sin_phase,
                cos_phase,
            ),
            dim=-1,
        )
        if obs.shape[1] != self.num_global_obs:
            raise RuntimeError(
                f"Global MAPPO obs has dim {obs.shape[1]}, expected {self.num_global_obs}"
            )
        return obs

    def compute_observations(self):
        stance_mask, swing_mask = self._canonical_role_masks()
        self.obs_swing_buf = self._compose_local_obs(swing_mask)
        self.obs_stance_buf = self._compose_local_obs(stance_mask)
        self.global_obs_buf = self._compose_global_obs(stance_mask)

        self.obs_buf = self.obs_swing_buf
        self.privileged_obs_buf = self.global_obs_buf

    def get_multi_agent_observations(self):
        return {"swing": self.obs_swing_buf, "stance": self.obs_stance_buf}

    def get_global_observations(self):
        return self.global_obs_buf

    # ------------------------------------------------------------------
    #                         Action routing
    # ------------------------------------------------------------------
    def _stance_weight_by_canonical_leg(self):
        phase = self.leg_phase[:, self.canonical_leg_to_foot_index]
        threshold = self.cfg.rewards.stance_phase_threshold
        window = getattr(self.cfg.mappo, "action_smoothing_phase_window", 0.0)
        if window <= 0.0:
            return (phase < threshold).float()

        window = min(float(window), 0.25)
        half_window = 0.5 * window
        stance_weight = (phase < threshold).float()

        down = (phase >= threshold - half_window) & (phase <= threshold + half_window)
        down_weight = (threshold + half_window - phase) / window
        stance_weight = torch.where(down, down_weight, stance_weight)

        wrap_start = 1.0 - window
        up = phase >= wrap_start
        up_weight = (phase - wrap_start) / window
        stance_weight = torch.where(up, up_weight, stance_weight)
        return torch.clamp(stance_weight, 0.0, 1.0)

    def _route_actions(self, actions):
        clip_actions = self.cfg.normalization.clip_actions
        if isinstance(actions, dict):
            swing = torch.clip(actions["swing"], -clip_actions, clip_actions).to(self.device)
            stance = torch.clip(actions["stance"], -clip_actions, clip_actions).to(self.device)
        else:
            swing = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
            stance = swing

        stance_weight = self._stance_weight_by_canonical_leg()
        routed = route_actions_by_leg(
            swing,
            stance,
            stance_weight,
            self.dof_leg_ids,
        )
        self.actions_swing[:] = swing
        self.actions_stance[:] = stance
        self.action_route_stance_weight[:] = stance_weight[:, self.dof_leg_ids]
        return torch.clip(routed, -clip_actions, clip_actions).to(self.device)

    def step(self, actions):
        is_multi_agent_step = isinstance(actions, dict)
        self.extras = {}
        self.actions = self._route_actions(actions)

        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(
                self.sim, gymtorch.unwrap_tensor(self.torques)
            )
            self.gym.simulate(self.sim)
            if self.cfg.env.test:
                elapsed_time = self.gym.get_elapsed_time(self.sim)
                sim_time = self.gym.get_sim_time(self.sim)
                if sim_time - elapsed_time > 0:
                    import time

                    time.sleep(sim_time - elapsed_time)

            if self.device == "cpu":
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_swing_buf = torch.clip(self.obs_swing_buf, -clip_obs, clip_obs)
        self.obs_stance_buf = torch.clip(self.obs_stance_buf, -clip_obs, clip_obs)
        self.global_obs_buf = torch.clip(self.global_obs_buf, -clip_obs, clip_obs)
        self.obs_buf = self.obs_swing_buf
        self.privileged_obs_buf = self.global_obs_buf

        if is_multi_agent_step:
            return (
                self.get_multi_agent_observations(),
                self.global_obs_buf,
                self.get_multi_agent_rewards(),
                self.reset_buf,
                self.extras,
            )
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    # ------------------------------------------------------------------
    #                         Per-agent rewards
    # ------------------------------------------------------------------
    def _reward_role(self, name):
        roles = getattr(self.cfg.rewards, "mappo_roles", None)
        if roles is not None:
            if name in getattr(roles, "swing", []):
                return "swing"
            if name in getattr(roles, "stance", []):
                return "stance"
            if name in getattr(roles, "both", []):
                return "both"
        return "both"

    def _reward_log_role(self, name):
        roles = getattr(self.cfg.rewards, "mappo_logging_roles", None)
        if roles is not None:
            if name in getattr(roles, "swing", []):
                return "swing"
            if name in getattr(roles, "stance", []):
                return "stance"
            if name in getattr(roles, "global_terms", []):
                return "global"
        role = self._reward_role(name)
        if role in ("swing", "stance"):
            return role
        return "global"

    def get_reward_log_roles(self):
        return {
            name: self._reward_log_role(name)
            for name in self.episode_sums.keys()
        }

    def _reward_gait_contact(self):
        """Penalize mismatch between actual contact and reference gait contact."""
        is_stance, _, in_contact = self._phase_masks()
        c_t = in_contact.float()
        c_t_ref = is_stance.float()
        return torch.sum(torch.square(c_t - c_t_ref), dim=-1)

    # ------------------------------------------------------------------
    # NEW REWARDS to break the trot-in-place attractor
    # ------------------------------------------------------------------
    def _reward_forward_progress(self):
        """Monotone forward-progress reward, routed via `shared` (both agents).

        Unlike tracking_lin_vel, which is bell-shaped around the commanded
        velocity and flattens away from it, this term is monotone in the
        forward projection of base velocity onto the commanded heading. This
        gives a non-saturating gradient that the trot-in-place behavior
        cannot satisfy without actually moving.

        Clamped to [0, 1] so overshoot is not rewarded and slipping/falling
        backward is not penalized further (the bell-curve tracker handles
        the upper end of the speed range).
        """
        cmd_xy = self.commands[:, :2]
        cmd_norm = torch.norm(cmd_xy, dim=1).clamp(min=1e-3)
        cmd_unit = cmd_xy / cmd_norm.unsqueeze(-1)
        # base_lin_vel is already in the base frame; commands are too,
        # so a direct dot product is the projection in the commanded heading.
        proj_vel = (self.base_lin_vel[:, :2] * cmd_unit).sum(-1)
        active = (cmd_norm > 0.05).float()
        return torch.clamp(proj_vel, min=0.0, max=1.0) * active

    def _reward_swing_step_progress(self):
        """Reward swing feet for protracting in the commanded direction.

        Direct, swing-owned, monotone signal that kills the "lift in place"
        attractor at its source. Sums the base-frame foot velocity projection
        onto the commanded heading, over only those feet currently in the
        swing phase. Clamped per env so a single hyperactive foot cannot
        dominate the reward.
        """
        _, swing_mask, _ = self._phase_masks()
        foot_order = self.canonical_leg_to_foot_index
        swing_canonical = swing_mask[:, foot_order].float()  # (N, 4)

        n_feet = len(self.feet_indices)
        foot_vel_world = self.feet_vel  # (N, F, 3), refreshed in _post_physics_step_callback()

        base_quat_exp = self.base_quat.unsqueeze(1).expand(-1, n_feet, -1).reshape(-1, 4)
        foot_vel_base = quat_rotate_inverse(
            base_quat_exp, foot_vel_world.reshape(-1, 3)
        ).view(self.num_envs, n_feet, 3)

        cmd_xy = self.commands[:, :2]
        cmd_norm = torch.norm(cmd_xy, dim=1).clamp(min=1e-3)
        cmd_unit = cmd_xy / cmd_norm.unsqueeze(-1)            # (N, 2)

        foot_proj = (foot_vel_base[:, :, :2] * cmd_unit.unsqueeze(1)).sum(-1)  # (N, F)
        active = (cmd_norm > 0.05).float()

        # Sum over the (1 or 2) feet currently in swing, then clamp.
        contrib = (foot_proj * swing_canonical).sum(-1)
        return torch.clamp(contrib, min=0.0, max=2.0) * active


    def _reward_pitch(self):
        """Pitch-only penalty for front-low/back-high body posture."""
        return torch.square(self.projected_gravity[:, 0])

    # ------------------------------------------------------------------
    def _assign_agent_rewards(self, swing_reward, stance_reward):
        self.rew_swing_buf[:] = swing_reward
        self.rew_stance_buf[:] = stance_reward
        self.rew_buf[:] = 0.5 * (self.rew_swing_buf + self.rew_stance_buf)
        self.episode_swing_reward_buf += self.rew_swing_buf
        self.episode_stance_reward_buf += self.rew_stance_buf
        self.episode_joint_reward_buf += self.rew_buf

    def _set_reward_allocation_step_metrics(
        self,
        raw_q,
        clipped_q,
        q_clip_fraction,
        stance_q_contribution,
        swing_q_contribution,
        allocated_q_sum,
    ):
        self.reward_allocation_step_metrics = {
            "raw_q_mean": raw_q.mean(),
            "clipped_q_mean": clipped_q.mean(),
            "q_clip_fraction": q_clip_fraction.mean(),
            "stance_q_contribution_mean": stance_q_contribution.mean(),
            "swing_q_contribution_mean": swing_q_contribution.mean(),
            "allocated_q_sum_mean": allocated_q_sum.mean(),
            "joint_reward_mean": self.rew_buf.mean(),
            "stance_reward_mean": self.rew_stance_buf.mean(),
            "swing_reward_mean": self.rew_swing_buf.mean(),
        }

    def _decompose_scaled_reward_terms(self):
        """Compute one-step reward decomposition without side effects beyond the
        reward functions themselves. This method intentionally mirrors
        LeggedRobot.compute_reward(), but routes each scaled term into:
          - shared_reward: R_D / shared task reward
          - swing_role_reward: C_swing / swing-specific role reward
          - stance_role_reward: C_stance / stance-specific role reward

        The routing is controlled by cfg.rewards.mappo_roles. Terms listed in
        mappo_roles.both remain shared. Terms listed in mappo_roles.swing or
        mappo_roles.stance become role-specific MAPPO shaping terms.
        """
        shared_reward = torch.zeros_like(self.rew_buf)
        swing_role_reward = torch.zeros_like(self.rew_buf)
        stance_role_reward = torch.zeros_like(self.rew_buf)
        # MASQ's independent reward audit consumes these exact scaled samples.
        self.mappo_step_reward_terms = {}

        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.mappo_step_reward_terms[name] = rew.clone()
            self.rew_buf += rew
            self.episode_sums[name] += rew

            role = self._reward_role(name)
            if role == "swing":
                swing_role_reward += rew
            elif role == "stance":
                stance_role_reward += rew
            else:
                shared_reward += rew

        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)
            shared_reward = torch.clip(shared_reward, min=0.0)

        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.mappo_step_reward_terms["termination"] = rew.clone()
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
            # Termination is a global task constraint, not a role-specific term.
            shared_reward += rew

        return shared_reward, swing_role_reward, stance_role_reward

    def _zero_sum_schedule_scale(self):
        """Return a scalar tensor for optional zero-sum warmup/ramp scheduling.

        The runner writes env.current_learning_iteration before each rollout.
        If that attribute is absent, the schedule defaults to the final value.
        """
        cfg_m = self.cfg.rewards_mappo
        final_scale = float(getattr(cfg_m, "adv_q_scale", 0.0))
        warmup_iter = int(getattr(cfg_m, "zero_sum_warmup_iter", 0))
        ramp_end_iter = int(getattr(cfg_m, "zero_sum_ramp_end_iter", warmup_iter))
        iteration = getattr(self, "current_learning_iteration", None)

        if iteration is None:
            multiplier = 1.0
        elif iteration < warmup_iter:
            multiplier = 0.0
        elif ramp_end_iter > warmup_iter and iteration < ramp_end_iter:
            multiplier = float(iteration - warmup_iter) / float(ramp_end_iter - warmup_iter)
        else:
            multiplier = 1.0
        return final_scale * multiplier

    def compute_reward(self):
        # Clean decomposition used by the current experimental design:
        #
        #   PPO baseline:        r = R_D
        #   MAPPO baseline:      r_stance = R_D + lambda_c * C_stance
        #                        r_swing  = R_D + lambda_c * C_swing
        #   Zero-sum MAPPO:      r_stance = R_D + lambda_c * C_stance + q_t
        #                        r_swing  = R_D + lambda_c * C_swing  - q_t
        #
        # q_prog/q_pose are retained only as diagnostics derived from
        # S_prog/S_pose. They are NOT added to r_stance/r_swing anymore.
        shared, swing_role, stance_role = self._decompose_scaled_reward_terms()
        cfg_m = self.cfg.rewards_mappo

        if not cfg_m.enable_q_reward:
            zero = torch.zeros_like(shared)
            self.episode_shared_reward_buf += shared
            self.episode_swing_role_reward_buf += zero
            self.episode_stance_role_reward_buf += zero
            self._assign_agent_rewards(shared, shared)
            self._set_reward_allocation_step_metrics(
                zero, zero, zero, zero, zero, zero
            )
            return

        role_reward_scale = float(getattr(cfg_m, "lambda_c", 1.0))
        if not bool(getattr(cfg_m, "enable_role_reward", True)):
            swing_role = torch.zeros_like(shared)
            stance_role = torch.zeros_like(shared)
        else:
            swing_role = role_reward_scale * swing_role
            stance_role = role_reward_scale * stance_role

        self.episode_shared_reward_buf += shared
        self.episode_swing_role_reward_buf += swing_role
        self.episode_stance_role_reward_buf += stance_role

        s_prog = self._reward_tracking_lin_vel()
        if cfg_m.alpha1 > 0:
            v_x = self.base_lin_vel[:, 0]
            s_prog = s_prog + cfg_m.alpha1 * torch.clamp(
                v_x, min=0.0, max=cfg_m.v_max
            )

        orient_pen = self._reward_orientation()
        angvel_pen = self._reward_ang_vel_xy()
        height_pen = self._reward_base_height()

        s_pose_orient = torch.exp(-orient_pen / (cfg_m.sigma_rp**2 + 1e-8))
        s_pose_angvel = torch.exp(-angvel_pen / (cfg_m.sigma_omega**2 + 1e-8))
        s_pose_height = torch.exp(-height_pen / (cfg_m.sigma_z**2 + 1e-8))

        w_orient = float(getattr(cfg_m, "w_pose_orientation", 1.0))
        w_angvel = float(getattr(cfg_m, "w_pose_angvel", 0.0))
        w_height = float(getattr(cfg_m, "w_pose_height", 1.0))
        w_sum = max(w_orient + w_angvel + w_height, 1e-6)
        s_pose = (
            w_orient * s_pose_orient
            + w_angvel * s_pose_angvel
            + w_height * s_pose_height
        ) / w_sum

        if cfg_m.normalize_scores:
            is_training = getattr(self, "training", True)
            s_prog_bar = self.prog_rms.normalize(s_prog, update=is_training)
            s_pose_bar = self.pose_rms.normalize(s_pose, update=is_training)
        else:
            s_prog_bar, s_pose_bar = s_prog, s_pose

        self.episode_s_prog_buf += s_prog
        self.episode_s_pose_buf += s_pose
        self.episode_s_prog_bar_buf += s_prog_bar
        self.episode_s_pose_bar_buf += s_pose_bar

        # Diagnostic-only transformed scores. These show what the old q_prog
        # and q_pose shaping magnitudes would have been, but they do not alter
        # agent rewards in this clean PPO -> MAPPO -> zero-sum comparison.
        q_prog = float(getattr(cfg_m, "q_prog_scale", 0.0)) * torch.clamp(
            s_prog_bar, min=0.0
        )
        q_pose = float(getattr(cfg_m, "q_pose_scale", 0.0)) * torch.clamp(
            s_pose_bar, min=0.0
        )

        q_t_raw = s_prog_bar - float(cfg_m.kappa) * s_pose_bar
        if bool(getattr(cfg_m, "enable_zero_sum_reward", True)):
            raw_q = self._zero_sum_schedule_scale() * q_t_raw
        else:
            raw_q = torch.zeros_like(shared)

        # Clip the final signed zero-sum reward, not the raw score. This keeps
        # q_t interpretable on the same scale as other per-step reward terms.
        q_clip = float(getattr(cfg_m, "q_clip", 0.0))
        q_clip_frac = torch.zeros_like(shared)
        q_t = raw_q
        if q_clip > 0.0:
            q_clip_frac = (torch.abs(q_t) >= (q_clip - 1e-6)).float()
            q_t = torch.clamp(q_t, min=-q_clip, max=q_clip)

        q_stance_coef = float(getattr(cfg_m, "q_stance_coef", 1.0))
        q_swing_coef = float(getattr(cfg_m, "q_swing_coef", -1.0))
        if (
            bool(getattr(cfg_m, "one_sided_zero_sum", False))
            and q_stance_coef == 1.0
            and q_swing_coef == -1.0
        ):
            # Preserve direct-config users of the legacy flag as well as CLI users.
            q_swing_coef = 0.0
        allocation = apply_reward_allocation(
            shared + stance_role,
            shared + swing_role,
            q_t,
            q_stance_coef,
            q_swing_coef,
        )
        r_stance = allocation.stance_reward
        r_swing = allocation.swing_reward

        self.episode_q_prog_buf += q_prog
        self.episode_q_pose_buf += q_pose
        self.episode_raw_q_buf += raw_q
        self.episode_q_t_buf += q_t
        self.episode_q_abs_buf += torch.abs(q_t)
        self.episode_q_clip_frac_buf += q_clip_frac
        self.episode_stance_q_contribution_buf += allocation.stance_q_contribution
        self.episode_swing_q_contribution_buf += allocation.swing_q_contribution
        self.episode_allocated_q_sum_buf += allocation.allocated_q_sum
        # Legacy name retained, but the value is now the actual allocated sum.
        self.episode_adv_sum_buf += allocation.allocated_q_sum
        self.episode_role_gap_buf += r_stance - r_swing

        self._assign_agent_rewards(r_swing, r_stance)
        self._set_reward_allocation_step_metrics(
            raw_q,
            q_t,
            q_clip_frac,
            allocation.stance_q_contribution,
            allocation.swing_q_contribution,
            allocation.allocated_q_sum,
        )

    def get_multi_agent_rewards(self):
        return {
            "swing": self.rew_swing_buf,
            "stance": self.rew_stance_buf,
            "joint": self.rew_buf,
        }

    def reset_idx(self, env_ids):
        if len(env_ids) > 0:
            # Keep MAPPO episode extras in the same format as PPO/rsl_rl:
            # infos["episode"] contains already-normalized episode scalars.
            # Do not export raw accumulated episode_sums as a separate group.
            denom = max(float(self.max_episode_length_s), 1e-6)
            episode_metrics = {
                "num_episodes": torch.tensor(
                    float(len(env_ids)), dtype=torch.float, device=self.device
                ),
                "mean_episode_length": self.episode_length_buf[env_ids]
                .float()
                .mean(),
                "rew_swing_agent": self.episode_swing_reward_buf[env_ids]
                .mean()
                / denom,
                "rew_stance_agent": self.episode_stance_reward_buf[env_ids]
                .mean()
                / denom,
                "rew_joint_agent": self.episode_joint_reward_buf[env_ids]
                .mean()
                / denom,
                "rew_shared": self.episode_shared_reward_buf[env_ids].mean() / denom,
                "rew_swing_role": self.episode_swing_role_reward_buf[env_ids].mean() / denom,
                "rew_stance_role": self.episode_stance_role_reward_buf[env_ids].mean() / denom,
                "rew_s_prog": self.episode_s_prog_buf[env_ids].mean() / denom,
                "rew_s_pose": self.episode_s_pose_buf[env_ids].mean() / denom,
                "rew_s_prog_bar": self.episode_s_prog_bar_buf[env_ids].mean() / denom,
                "rew_s_pose_bar": self.episode_s_pose_bar_buf[env_ids].mean() / denom,
                "rew_q_prog": self.episode_q_prog_buf[env_ids].mean() / denom,
                "rew_q_pose": self.episode_q_pose_buf[env_ids].mean() / denom,
                "rew_raw_q": self.episode_raw_q_buf[env_ids].mean() / denom,
                "rew_q_t": self.episode_q_t_buf[env_ids].mean() / denom,
                "rew_q_abs": self.episode_q_abs_buf[env_ids].mean() / denom,
                "rew_q_clip_frac": self.episode_q_clip_frac_buf[env_ids].mean() / denom,
                "rew_stance_q_contribution": self.episode_stance_q_contribution_buf[
                    env_ids
                ].mean()
                / denom,
                "rew_swing_q_contribution": self.episode_swing_q_contribution_buf[
                    env_ids
                ].mean()
                / denom,
                "rew_allocated_q_sum": self.episode_allocated_q_sum_buf[
                    env_ids
                ].mean()
                / denom,
                "rew_adv_sum": self.episode_adv_sum_buf[env_ids].mean() / denom,
                "rew_role_gap": self.episode_role_gap_buf[env_ids].mean() / denom,
            }
        super().reset_idx(env_ids)
        if len(env_ids) == 0:
            return
        self.extras.setdefault("episode", {}).update(episode_metrics)
        self.episode_swing_reward_buf[env_ids] = 0.0
        self.episode_stance_reward_buf[env_ids] = 0.0
        self.episode_joint_reward_buf[env_ids] = 0.0
        self.episode_shared_reward_buf[env_ids] = 0.0
        self.episode_swing_role_reward_buf[env_ids] = 0.0
        self.episode_stance_role_reward_buf[env_ids] = 0.0
        self.actions_swing[env_ids] = 0.0
        self.actions_stance[env_ids] = 0.0
        self.action_route_stance_weight[env_ids] = 0.0
        self.episode_s_prog_buf[env_ids] = 0.0
        self.episode_s_pose_buf[env_ids] = 0.0
        self.episode_s_prog_bar_buf[env_ids] = 0.0
        self.episode_s_pose_bar_buf[env_ids] = 0.0
        self.episode_q_prog_buf[env_ids] = 0.0
        self.episode_q_pose_buf[env_ids] = 0.0
        self.episode_raw_q_buf[env_ids] = 0.0
        self.episode_q_t_buf[env_ids] = 0.0
        self.episode_q_abs_buf[env_ids] = 0.0
        self.episode_q_clip_frac_buf[env_ids] = 0.0
        self.episode_stance_q_contribution_buf[env_ids] = 0.0
        self.episode_swing_q_contribution_buf[env_ids] = 0.0
        self.episode_allocated_q_sum_buf[env_ids] = 0.0
        self.episode_adv_sum_buf[env_ids] = 0.0
        self.episode_role_gap_buf[env_ids] = 0.0
        self.phase[env_ids] = 0.0
        self.leg_phase[env_ids] = (
            self.phase[env_ids].unsqueeze(1)
            + self.foot_phase_offset.unsqueeze(0)
        ) % 1.0
