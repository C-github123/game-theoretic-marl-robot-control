from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import torch


@dataclass
class MultiAgentTransition:
    obs: Dict[str, torch.Tensor]
    critic_obs: torch.Tensor
    actions: Dict[str, torch.Tensor]
    log_probs: Dict[str, torch.Tensor]
    values: Dict[str, torch.Tensor]
    rewards: Optional[Dict[str, torch.Tensor]] = None
    dones: Optional[torch.Tensor] = None


class MultiAgentRolloutStorage:
    """Rollout storage for two actors and two role-specific critics."""

    agents = ("swing", "stance")

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape,
        critic_obs_shape,
        action_shape,
        device: str,
    ):
        self.device = device
        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env
        self.step = 0

        actor_obs_shape = tuple(actor_obs_shape)
        critic_obs_shape = tuple(critic_obs_shape)
        action_shape = tuple(action_shape)

        self.obs = {
            agent: torch.zeros(
                num_transitions_per_env, num_envs, *actor_obs_shape, device=device
            )
            for agent in self.agents
        }
        self.critic_obs = torch.zeros(
            num_transitions_per_env, num_envs, *critic_obs_shape, device=device
        )
        self.actions = {
            agent: torch.zeros(
                num_transitions_per_env, num_envs, *action_shape, device=device
            )
            for agent in self.agents
        }
        self.log_probs = {
            agent: torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
            for agent in self.agents
        }

        self.rewards = {
            agent: torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
            for agent in self.agents
        }
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.values = {
            agent: torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
            for agent in self.agents
        }
        self.returns = {
            agent: torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
            for agent in self.agents
        }
        self.advantages = {
            agent: torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
            for agent in self.agents
        }

    def add_transitions(self, transition: MultiAgentTransition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise RuntimeError("Rollout storage overflow. Call clear() after update().")
        if transition.rewards is None or transition.dones is None:
            raise ValueError("Transition must include rewards and dones before storage.")

        for agent in self.agents:
            self.obs[agent][self.step].copy_(transition.obs[agent])
            self.actions[agent][self.step].copy_(transition.actions[agent])
            self.log_probs[agent][self.step].copy_(transition.log_probs[agent])
            self.rewards[agent][self.step].copy_(transition.rewards[agent])
            self.values[agent][self.step].copy_(transition.values[agent])
        self.critic_obs[self.step].copy_(transition.critic_obs)
        self.dones[self.step].copy_(transition.dones)
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def compute_returns(
        self,
        last_values: Dict[str, torch.Tensor],
        gamma: float,
        lam: float,
        normalize_advantages: bool = True,
    ) -> None:
        if self.step != self.num_transitions_per_env:
            raise RuntimeError(
                "Cannot compute returns before storage is full: "
                f"{self.step}/{self.num_transitions_per_env}"
            )

        for agent in self.agents:
            advantage = torch.zeros(self.num_envs, 1, device=self.device)
            for step in reversed(range(self.num_transitions_per_env)):
                next_values = (
                    last_values[agent] if step == self.num_transitions_per_env - 1
                    else self.values[agent][step + 1]
                )
                next_non_terminal = 1.0 - self.dones[step]
                delta = (
                    self.rewards[agent][step]
                    + next_non_terminal * gamma * next_values
                    - self.values[agent][step]
                )
                advantage = delta + next_non_terminal * gamma * lam * advantage
                self.advantages[agent][step] = advantage
                self.returns[agent][step] = advantage + self.values[agent][step]

            if normalize_advantages:
                adv = self.advantages[agent]
                self.advantages[agent] = (adv - adv.mean()) / (adv.std() + 1e-8)

    def mini_batch_generator(
        self,
        num_mini_batches: int,
        num_epochs: int,
    ) -> Iterator[Dict[str, object]]:
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        if mini_batch_size == 0:
            raise ValueError(
                f"num_mini_batches={num_mini_batches} is too large for batch "
                f"size {batch_size}"
            )

        flat = {
            "obs": {
                agent: self.obs[agent].flatten(0, 1)
                for agent in self.agents
            },
            "actions": {
                agent: self.actions[agent].flatten(0, 1)
                for agent in self.agents
            },
            "old_log_probs": {
                agent: self.log_probs[agent].flatten(0, 1)
                for agent in self.agents
            },
            "advantages": {
                agent: self.advantages[agent].flatten(0, 1)
                for agent in self.agents
            },
            "returns": {
                agent: self.returns[agent].flatten(0, 1)
                for agent in self.agents
            },
            "critic_obs": self.critic_obs.flatten(0, 1),
            "old_values": {
                agent: self.values[agent].flatten(0, 1)
                for agent in self.agents
            },
        }

        for _ in range(num_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, mini_batch_size):
                end = start + mini_batch_size
                batch_idx = indices[start:end]
                yield {
                    **({"old_means": {a: t.flatten(0, 1)[batch_idx] for a, t in self.old_means.items()},
                        "old_stds": {a: t.flatten(0, 1)[batch_idx] for a, t in self.old_stds.items()}}
                       if hasattr(self, "old_means") else {}),
                    "obs": {
                        agent: flat["obs"][agent][batch_idx]
                        for agent in self.agents
                    },
                    "actions": {
                        agent: flat["actions"][agent][batch_idx]
                        for agent in self.agents
                    },
                    "old_log_probs": {
                        agent: flat["old_log_probs"][agent][batch_idx]
                        for agent in self.agents
                    },
                    "advantages": {
                        agent: flat["advantages"][agent][batch_idx]
                        for agent in self.agents
                    },
                    "returns": {
                        agent: flat["returns"][agent][batch_idx]
                        for agent in self.agents
                    },
                    "critic_obs": flat["critic_obs"][batch_idx],
                    "old_values": {
                        agent: flat["old_values"][agent][batch_idx]
                        for agent in self.agents
                    },
                }
