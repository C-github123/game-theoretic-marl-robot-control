from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal

from .multi_agent_actor_critic import _build_mlp


class SharedLegActor(nn.Module):
    """One stochastic 3-DoF policy evaluated once for each leg."""

    def __init__(
        self,
        num_actor_obs: int,
        num_agent_actions: int,
        hidden_dims: Iterable[int],
        activation: str,
        init_noise_std: float,
    ):
        super().__init__()
        self.network = _build_mlp(
            num_actor_obs,
            num_agent_actions,
            hidden_dims,
            activation,
        )
        self.log_std = nn.Parameter(
            torch.log(init_noise_std * torch.ones(num_agent_actions))
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.network(obs)


class MASQActorCritic(nn.Module):
    """One shared leg actor and one shared centralized team critic."""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_agent_actions: int,
        agent_names: Sequence[str] = ("FL", "FR", "RL", "RR"),
        actor_hidden_dims: Iterable[int] = (512, 256, 128),
        critic_hidden_dims: Iterable[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        **_: object,
    ):
        super().__init__()
        self.agent_names = tuple(agent_names)
        self.num_actor_obs = int(num_actor_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_agent_actions = int(num_agent_actions)

        self.shared_actor = SharedLegActor(
            self.num_actor_obs,
            self.num_agent_actions,
            actor_hidden_dims,
            activation,
            init_noise_std,
        )
        self.critic = _build_mlp(
            self.num_critic_obs, 1, critic_hidden_dims, activation
        )

    def reset(self, dones=None):
        return

    @property
    def actors(self) -> Dict[str, SharedLegActor]:
        """Leg-labelled views used for structural audits; all alias one module."""
        return {agent: self.shared_actor for agent in self.agent_names}

    def actor_for_leg(self, agent: str) -> SharedLegActor:
        if agent not in self.agent_names:
            raise KeyError(f"Unknown MASQ leg agent '{agent}'")
        return self.shared_actor

    @property
    def actor_parameters(self) -> Tuple[nn.Parameter, ...]:
        return tuple(self.shared_actor.parameters())

    @property
    def critic_parameters(self) -> Iterable[nn.Parameter]:
        return self.critic.parameters()

    def _distribution(self, agent: str, obs: torch.Tensor) -> Normal:
        if agent not in self.agent_names:
            raise KeyError(f"Unknown MASQ leg agent '{agent}'")
        mean = self.shared_actor(obs)
        std = torch.exp(self.shared_actor.log_std).expand_as(mean)
        return Normal(mean, std)

    def act(
        self,
        obs: Dict[str, torch.Tensor],
        deterministic: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        actions = {}
        log_probs = {}
        for agent in self.agent_names:
            dist = self._distribution(agent, obs[agent])
            action = dist.mean if deterministic else dist.sample()
            actions[agent] = action
            log_probs[agent] = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return actions, log_probs

    def act_inference(
        self,
        obs: Dict[str, torch.Tensor],
        deterministic: bool = True,
    ) -> Dict[str, torch.Tensor]:
        actions, _ = self.act(obs, deterministic=deterministic)
        return actions

    def evaluate_actor(
        self,
        agent: str,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self._distribution(agent, obs)
        return (
            dist.log_prob(actions).sum(dim=-1, keepdim=True),
            dist.entropy().sum(dim=-1, keepdim=True),
        )

    def evaluate(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs)
