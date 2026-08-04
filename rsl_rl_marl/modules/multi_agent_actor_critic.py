from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.distributions import Normal


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "elu":
        return nn.ELU()
    if name == "relu":
        return nn.ReLU()
    if name == "selu":
        return nn.SELU()
    if name == "crelu":
        return nn.CELU()
    if name == "lrelu":
        return nn.LeakyReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported activation '{name}'")


def _build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: Iterable[int],
    activation: str,
) -> nn.Sequential:
    layers = []
    last_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(last_dim, hidden_dim))
        layers.append(_activation(activation))
        last_dim = hidden_dim
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


class MultiAgentActorCritic(nn.Module):
    """Two Gaussian actors with two role-specific centralized critics.

    The two policies intentionally output full action vectors.  The env owns
    the leg-role routing and discards or blends inactive joints.  The swing
    critic estimates the swing return, while the stance critic estimates the
    stance return.
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: Iterable[int] = (512, 256, 128),
        critic_hidden_dims: Iterable[int] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        **_: object,
    ):
        super().__init__()
        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs
        self.num_actions = num_actions

        self.swing_actor = _build_mlp(
            num_actor_obs, num_actions, actor_hidden_dims, activation
        )
        self.stance_actor = _build_mlp(
            num_actor_obs, num_actions, actor_hidden_dims, activation
        )
        self.swing_critic = _build_mlp(
            num_critic_obs, 1, critic_hidden_dims, activation
        )
        self.stance_critic = _build_mlp(
            num_critic_obs, 1, critic_hidden_dims, activation
        )

        init_log_std = torch.log(init_noise_std * torch.ones(num_actions))
        self.swing_log_std = nn.Parameter(init_log_std.clone())
        self.stance_log_std = nn.Parameter(init_log_std.clone())

    def reset(self, dones=None):
        return

    @property
    def actor_parameters(self) -> Dict[str, Iterable[nn.Parameter]]:
        return {
            "swing": list(self.swing_actor.parameters()) + [self.swing_log_std],
            "stance": list(self.stance_actor.parameters()) + [self.stance_log_std],
        }

    @property
    def critic_parameters(self) -> Iterable[nn.Parameter]:
        return list(self.swing_critic.parameters()) + list(self.stance_critic.parameters())

    def _actor_and_std(self, agent: str) -> Tuple[nn.Module, torch.Tensor]:
        if agent == "swing":
            return self.swing_actor, self.swing_log_std
        if agent == "stance":
            return self.stance_actor, self.stance_log_std
        raise KeyError(f"Unknown MAPPO agent '{agent}'")

    def _distribution(self, agent: str, obs: torch.Tensor) -> Normal:
        actor, log_std = self._actor_and_std(agent)
        mean = actor(obs)
        std = torch.exp(log_std).expand_as(mean)
        return Normal(mean, std)

    def act(
        self,
        obs: Dict[str, torch.Tensor],
        deterministic: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        actions = {}
        log_probs = {}
        for agent in ("swing", "stance"):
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
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy

    def evaluate(
        self,
        critic_obs: torch.Tensor,
        agent: Optional[str] = None,
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        if agent == "swing":
            return self.swing_critic(critic_obs)
        if agent == "stance":
            return self.stance_critic(critic_obs)
        if agent is not None:
            raise KeyError(f"Unknown MAPPO critic agent '{agent}'")
        return {
            "swing": self.swing_critic(critic_obs),
            "stance": self.stance_critic(critic_obs),
        }
