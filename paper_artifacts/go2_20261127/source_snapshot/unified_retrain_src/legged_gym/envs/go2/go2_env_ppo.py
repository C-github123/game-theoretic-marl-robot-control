"""Single actor/critic with common task reward R_D and direct joint actions."""
import torch

from .go2_env_mappo import GO2RobotMAPPO


class GO2RobotPPO(GO2RobotMAPPO):
    def _route_actions(self, actions):
        if isinstance(actions, dict):
            raise TypeError("Single-agent PPO requires one joint action tensor")
        actions = torch.clamp(actions, -self.cfg.normalization.clip_actions, self.cfg.normalization.clip_actions).to(self.device)
        self.actions_swing[:] = actions
        self.actions_stance[:] = actions
        return actions

    def get_observations(self):
        return self.obs_stance_buf

    def step(self, actions):
        _, critic_obs, reward, done, info = super().step(actions)
        return self.get_observations(), critic_obs, reward, done, info
