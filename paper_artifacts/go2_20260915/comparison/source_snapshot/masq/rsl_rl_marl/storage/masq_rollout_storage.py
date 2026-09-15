from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence

import torch


@dataclass
class MASQTransition:
    obs: Dict[str, torch.Tensor]
    critic_obs: torch.Tensor
    actions: Dict[str, torch.Tensor]
    log_probs: Dict[str, torch.Tensor]
    value: torch.Tensor
    reward: Optional[torch.Tensor] = None
    dones: Optional[torch.Tensor] = None


class MASQRolloutStorage:
    """Four leg evaluations with one shared reward, value, return and GAE."""

    def __init__(
        self,
        agent_names: Sequence[str],
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape,
        critic_obs_shape,
        action_shape,
        device: str,
    ):
        self.agent_names = tuple(agent_names)
        self.device = device
        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env
        self.step = 0

        actor_obs_shape = tuple(actor_obs_shape)
        critic_obs_shape = tuple(critic_obs_shape)
        action_shape = tuple(action_shape)
        rollout_shape = (num_transitions_per_env, num_envs)

        self.obs = {
            agent: torch.zeros(*rollout_shape, *actor_obs_shape, device=device)
            for agent in self.agent_names
        }
        self.actions = {
            agent: torch.zeros(*rollout_shape, *action_shape, device=device)
            for agent in self.agent_names
        }
        self.log_probs = {
            agent: torch.zeros(*rollout_shape, 1, device=device)
            for agent in self.agent_names
        }
        self.critic_obs = torch.zeros(
            *rollout_shape, *critic_obs_shape, device=device
        )
        self.rewards = torch.zeros(*rollout_shape, 1, device=device)
        self.dones = torch.zeros(*rollout_shape, 1, device=device)
        self.values = torch.zeros(*rollout_shape, 1, device=device)
        self.returns = torch.zeros(*rollout_shape, 1, device=device)
        self.advantages = torch.zeros(*rollout_shape, 1, device=device)

    def add_transitions(self, transition: MASQTransition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise RuntimeError("Rollout storage overflow. Call clear() after update().")
        if transition.reward is None or transition.dones is None:
            raise ValueError("Transition must include shared reward and dones.")

        for agent in self.agent_names:
            self.obs[agent][self.step].copy_(transition.obs[agent])
            self.actions[agent][self.step].copy_(transition.actions[agent])
            self.log_probs[agent][self.step].copy_(transition.log_probs[agent])
        self.critic_obs[self.step].copy_(transition.critic_obs)
        self.rewards[self.step].copy_(transition.reward)
        self.dones[self.step].copy_(transition.dones)
        self.values[self.step].copy_(transition.value)
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def compute_returns(
        self,
        last_value: torch.Tensor,
        gamma: float,
        lam: float,
        normalize_advantages: bool = True,
    ) -> None:
        if self.step != self.num_transitions_per_env:
            raise RuntimeError(
                "Cannot compute returns before storage is full: "
                f"{self.step}/{self.num_transitions_per_env}"
            )

        advantage = torch.zeros(self.num_envs, 1, device=self.device)
        for step in reversed(range(self.num_transitions_per_env)):
            next_value = (
                last_value
                if step == self.num_transitions_per_env - 1
                else self.values[step + 1]
            )
            next_non_terminal = 1.0 - self.dones[step]
            delta = (
                self.rewards[step]
                + next_non_terminal * gamma * next_value
                - self.values[step]
            )
            advantage = delta + next_non_terminal * gamma * lam * advantage
            self.advantages[step] = advantage
            self.returns[step] = advantage + self.values[step]

        if normalize_advantages:
            # Match the frozen proposed implementation (torch.std correction=1).
            std = self.advantages.std(unbiased=True)
            self.advantages = (
                self.advantages - self.advantages.mean()
            ) / (std + 1e-8)

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int
    ) -> Iterator[Dict[str, object]]:
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches
        if mini_batch_size == 0:
            raise ValueError(
                f"num_mini_batches={num_mini_batches} is too large for "
                f"batch size {batch_size}"
            )

        flat_obs = {
            agent: self.obs[agent].flatten(0, 1)
            for agent in self.agent_names
        }
        flat_actions = {
            agent: self.actions[agent].flatten(0, 1)
            for agent in self.agent_names
        }
        flat_log_probs = {
            agent: self.log_probs[agent].flatten(0, 1)
            for agent in self.agent_names
        }
        flat_critic_obs = self.critic_obs.flatten(0, 1)
        flat_advantages = self.advantages.flatten(0, 1)
        flat_returns = self.returns.flatten(0, 1)
        flat_values = self.values.flatten(0, 1)

        for _ in range(num_epochs):
            indices = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, mini_batch_size):
                batch_idx = indices[start : start + mini_batch_size]
                yield {
                    **({"old_means": {a: t.flatten(0, 1)[batch_idx] for a, t in self.old_means.items()},
                        "old_stds": {a: t.flatten(0, 1)[batch_idx] for a, t in self.old_stds.items()}}
                       if hasattr(self, "old_means") else {}),
                    "obs": {
                        agent: flat_obs[agent][batch_idx]
                        for agent in self.agent_names
                    },
                    "actions": {
                        agent: flat_actions[agent][batch_idx]
                        for agent in self.agent_names
                    },
                    "old_log_probs": {
                        agent: flat_log_probs[agent][batch_idx]
                        for agent in self.agent_names
                    },
                    "critic_obs": flat_critic_obs[batch_idx],
                    "advantages": flat_advantages[batch_idx],
                    "returns": flat_returns[batch_idx],
                    "old_values": flat_values[batch_idx],
                }
