from __future__ import annotations

import numpy as np
import torch
from isaacgym import gymtorch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO
from rsl_rl_marl.utils import compose_leg_actions


class GO2RobotMASQ(GO2RobotMAPPO):
    """MASQ-style four-leg cooperative MARL environment facade.

    This implements only the requested structural formulation. It is not
    labelled a MASQ reproduction because paper-specific details have not yet
    been checked one by one.
    """

    agent_names = ("FL", "FR", "RL", "RR")
    baseline_name = "MASQ-style four-leg cooperative MARL baseline"

    def _build_leg_index_maps(self):
        """Build and validate the leg-to-joint map from the loaded Go2 asset."""
        super()._build_leg_index_maps()
        if len(set(self.dof_names)) != len(self.dof_names):
            raise RuntimeError("Duplicate names in loaded DoF asset")
        self.canonical_leg_to_dof_indices = {}
        self.canonical_leg_to_dof_names = {}
        all_indices = []
        for leg_id, agent in enumerate(self.agent_names):
            expected_names = [f"{agent}_{joint}_joint" for joint in ("hip", "thigh", "calf")]
            if any(name not in self.dof_names for name in expected_names):
                raise RuntimeError(f"Missing named joints: {expected_names}; asset={self.dof_names}")
            indices = torch.tensor([self.dof_names.index(name) for name in expected_names], device=self.device)
            if indices.numel() != self.cfg.env.num_agent_actions:
                raise RuntimeError(
                    f"Loaded asset maps {agent} to {indices.numel()} DoFs; "
                    f"expected {self.cfg.env.num_agent_actions}. "
                    f"Asset DoFs: {self.dof_names}"
                )
            index_list = [int(index) for index in indices.cpu().tolist()]
            name_list = [self.dof_names[index] for index in index_list]
            if any(not name.startswith(f"{agent}_") for name in name_list):
                raise RuntimeError(
                    f"Invalid {agent} joint mapping: {name_list}"
                )
            self.canonical_leg_to_dof_indices[agent] = tuple(index_list)
            self.canonical_leg_to_dof_names[agent] = tuple(name_list)
            all_indices.extend(index_list)

        if sorted(all_indices) != list(range(self.num_actions)):
            raise RuntimeError(
                "Canonical leg mapping must cover each robot action exactly once; "
                f"got {all_indices} for {self.num_actions} actions"
            )

    def _init_mappo_buffers(self):
        self.num_local_obs = self.cfg.env.num_local_observations
        self.num_global_obs = self.cfg.env.num_global_observations
        self.num_agent_actions = self.cfg.env.num_agent_actions

        if not hasattr(self, "phase"):
            self.phase = torch.zeros(
                self.num_envs, dtype=torch.float, device=self.device
            )
        self.leg_phase = (
            self.phase.unsqueeze(1) + self.foot_phase_offset.unsqueeze(0)
        ) % 1.0
        self._build_leg_index_maps()

        self.leg_identity = torch.eye(
            len(self.agent_names), dtype=torch.float, device=self.device
        )
        self.obs_leg_buf = {
            agent: torch.zeros(
                self.num_envs,
                self.num_local_obs,
                dtype=torch.float,
                device=self.device,
            )
            for agent in self.agent_names
        }
        self.global_obs_buf = torch.zeros(
            self.num_envs,
            self.num_global_obs,
            dtype=torch.float,
            device=self.device,
        )
        self.actions_by_leg = {
            agent: torch.zeros(
                self.num_envs,
                self.num_agent_actions,
                dtype=torch.float,
                device=self.device,
            )
            for agent in self.agent_names
        }
        # All keys alias the same tensor, making shared reward an enforced
        # data contract rather than four independently maintained copies.
        self.rew_leg_buf = {
            agent: self.rew_buf for agent in self.agent_names
        }
        self.episode_team_reward_buf = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.compute_observations()

    def _get_noise_scale_vec(self, cfg):
        self.add_noise = self.cfg.noise.add_noise
        noise_vec = torch.zeros(
            self.cfg.env.num_local_observations,
            dtype=torch.float,
            device=self.device,
        )
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[0:3] = (
            noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        )
        noise_vec[3:6] = (
            noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        )
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[12:24] = (
            noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
        )
        noise_vec[24:36] = (
            noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        )
        return noise_vec

    def _common_robot_obs(self):
        return (
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.base_ang_vel * self.obs_scales.ang_vel,
            self.projected_gravity,
            self.commands[:, :3] * self.commands_scale,
            (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
            self.dof_vel * self.obs_scales.dof_vel,
            self.actions,
        )

    def compute_observations(self):
        stance_mask, _ = self._canonical_role_masks()
        sin_phase = torch.sin(2 * np.pi * self.phase).unsqueeze(1)
        cos_phase = torch.cos(2 * np.pi * self.phase).unsqueeze(1)
        common = self._common_robot_obs()

        self.global_obs_buf = torch.cat(
            common + (stance_mask.float(), sin_phase, cos_phase), dim=-1
        )
        if self.global_obs_buf.shape[1] != self.num_global_obs:
            raise RuntimeError(
                f"MASQ global obs has dim {self.global_obs_buf.shape[1]}, "
                f"expected {self.num_global_obs}"
            )

        # Sample actor-side proprioceptive noise once. Thus the four actor
        # observations have an identical 54D robot-state prefix and differ
        # only in their fixed 4D leg identity.
        actor_robot_obs = self.global_obs_buf
        if self.add_noise:
            actor_robot_obs = actor_robot_obs + (
                2 * torch.rand_like(actor_robot_obs) - 1
            ) * self.noise_scale_vec[: self.num_global_obs]

        for leg_id, agent in enumerate(self.agent_names):
            identity = self.leg_identity[leg_id].expand(self.num_envs, -1)
            obs = torch.cat((actor_robot_obs, identity), dim=-1)
            if obs.shape[1] != self.num_local_obs:
                raise RuntimeError(
                    f"MASQ {agent} actor obs has dim {obs.shape[1]}, "
                    f"expected {self.num_local_obs}"
                )
            self.obs_leg_buf[agent] = obs

        self.obs_buf = self.obs_leg_buf[self.agent_names[0]]
        self.privileged_obs_buf = self.global_obs_buf

    def get_multi_agent_observations(self):
        return self.obs_leg_buf

    def get_global_observations(self):
        return self.global_obs_buf

    def _route_actions(self, actions):
        clip_actions = self.cfg.normalization.clip_actions
        if not isinstance(actions, dict):
            if actions.shape != (self.num_envs, self.num_actions):
                raise ValueError(
                    "single-policy action must have shape "
                    f"({self.num_envs}, {self.num_actions}), got {tuple(actions.shape)}"
                )
            return torch.clip(actions, -clip_actions, clip_actions).to(self.device)

        ordered_actions = {}
        for agent in self.agent_names:
            action = actions[agent]
            expected = (self.num_envs, self.num_agent_actions)
            if action.shape != expected:
                raise ValueError(
                    f"{agent} action must have shape {expected}, got {tuple(action.shape)}"
                )
            ordered_actions[agent] = torch.clip(
                action, -clip_actions, clip_actions
            ).to(self.device)

        routed = compose_leg_actions(
            ordered_actions, self.agent_names, self.dof_leg_ids,
            self.canonical_leg_to_dof_indices,
        )
        for agent in self.agent_names:
            self.actions_by_leg[agent].copy_(ordered_actions[agent])
        return torch.clip(routed, -clip_actions, clip_actions)

    def step(self, actions):
        is_multi_agent_step = isinstance(actions, dict)
        self.extras = {}
        self.actions = self._route_actions(actions)

        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(
                self.torques.shape
            )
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
        for agent in self.agent_names:
            self.obs_leg_buf[agent] = torch.clip(
                self.obs_leg_buf[agent], -clip_obs, clip_obs
            )
        self.global_obs_buf = torch.clip(
            self.global_obs_buf, -clip_obs, clip_obs
        )
        self.obs_buf = self.obs_leg_buf[self.agent_names[0]]
        self.privileged_obs_buf = self.global_obs_buf

        if is_multi_agent_step:
            return (
                self.get_multi_agent_observations(),
                self.global_obs_buf,
                self.get_multi_agent_rewards(),
                self.reset_buf,
                self.extras,
            )
        return (
            self.obs_buf,
            self.privileged_obs_buf,
            self.rew_buf,
            self.reset_buf,
            self.extras,
        )

    def compute_reward(self):
        # Match the two-role Cooperative MAPPO joint objective exactly while
        # omitting q_t: mean(R_D + C_swing, R_D + C_stance).
        shared, swing_role, stance_role = self._decompose_scaled_reward_terms()
        role_scale = float(getattr(self.cfg.rewards_mappo, "lambda_c", 1.0))
        self.rew_buf[:] = shared + 0.5 * role_scale * (
            swing_role + stance_role
        )
        self.episode_team_reward_buf += self.rew_buf
        self.mappo_step_reward_terms.update(
            {
                "masq_team_total": self.rew_buf.clone(),
                "masq_q_t": torch.zeros_like(self.rew_buf),
            }
        )

    def get_multi_agent_rewards(self):
        rewards = {agent: self.rew_leg_buf[agent] for agent in self.agent_names}
        rewards["team"] = self.rew_buf
        return rewards

    def agent_reward_gap(self):
        rewards = torch.stack(
            [self.rew_leg_buf[agent] for agent in self.agent_names], dim=0
        )
        return rewards.max(dim=0).values - rewards.min(dim=0).values

    def reset_idx(self, env_ids):
        if len(env_ids) > 0:
            denom = max(float(self.max_episode_length_s), 1e-6)
            team_reward = self.episode_team_reward_buf[env_ids].mean() / denom
            episode_metrics = {
                "num_episodes": torch.tensor(
                    float(len(env_ids)), dtype=torch.float, device=self.device
                ),
                "mean_episode_length": self.episode_length_buf[env_ids]
                .float()
                .mean(),
                "rew_team_agent": team_reward,
            }

        LeggedRobot.reset_idx(self, env_ids)
        if len(env_ids) == 0:
            return
        self.extras.setdefault("episode", {}).update(episode_metrics)
        self.episode_team_reward_buf[env_ids] = 0.0
        for agent in self.agent_names:
            self.actions_by_leg[agent][env_ids] = 0.0
        self.phase[env_ids] = 0.0
        self.leg_phase[env_ids] = (
            self.phase[env_ids].unsqueeze(1)
            + self.foot_phase_offset.unsqueeze(0)
        ) % 1.0

    def get_baseline_metadata(self):
        active_reward_terms = sorted(self.reward_scales.keys())
        return {
            "baseline_name": self.baseline_name,
            "reproduction_status": "core-formulation baseline; not a MASQ reproduction",
            "agents": list(self.agent_names),
            "actor_observation_dim": int(self.num_local_obs),
            "global_critic_observation_dim": int(self.num_global_obs),
            "action_dim_per_agent": int(self.num_agent_actions),
            "joint_action_dim": int(self.num_actions),
            "reward": (
                "identical R_D + 0.5 * lambda_c * "
                "(C_swing + C_stance) team reward "
                "for all four agents"
            ),
            "active_reward_terms": active_reward_terms,
            "zero_sum_q_t": False,
            "critic": "one shared centralized value network",
            "actors": (
                "one shared-parameter leg actor evaluated four times for "
                "decentralized leg-policy execution"
            ),
            "actor_parameter_sets": 1,
            "critic_parameter_sets": 1,
            "canonical_leg_to_dof_indices": {
                agent: list(indices)
                for agent, indices in self.canonical_leg_to_dof_indices.items()
            },
            "canonical_leg_to_dof_names": {
                agent: list(names)
                for agent, names in self.canonical_leg_to_dof_names.items()
            },
            "unverified_masq_details": [
                "paper-specific observation preprocessing",
                "paper-specific network and optimizer details",
                "paper-specific reward weights and environment randomization",
            ],
        }
