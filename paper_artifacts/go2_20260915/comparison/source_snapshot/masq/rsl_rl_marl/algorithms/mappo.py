from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl_marl.storage import MultiAgentRolloutStorage
from rsl_rl_marl.storage.multi_agent_rollout_storage import MultiAgentTransition


class MAPPO:
    agents = ("swing", "stance")

    def __init__(
        self,
        actor_critic: nn.Module,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        critic_target: str = "role",
        inactive_role_regularization_coef: float = 0.0,
        inactive_role_obs_start: int = 48,
        inactive_role_obs_count: int = 4,
        device: str = "cpu",
        **_: object,
    ):
        self.device = device
        self.actor_critic = actor_critic.to(device)
        self.storage = None
        self.transition = None

        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.clip_param = clip_param
        self.gamma = gamma
        self.lam = lam
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.schedule = schedule
        self.desired_kl = desired_kl
        self.inactive_role_regularization_coef = float(
            inactive_role_regularization_coef
        )
        self.inactive_role_obs_start = int(inactive_role_obs_start)
        self.inactive_role_obs_count = int(inactive_role_obs_count)
        if critic_target != "role":
            critic_target = "role"
        self.critic_target = critic_target

        actor_params = self.actor_critic.actor_parameters
        self.swing_optimizer = optim.Adam(actor_params["swing"], lr=learning_rate)
        self.stance_optimizer = optim.Adam(actor_params["stance"], lr=learning_rate)
        self.critic_optimizer = optim.Adam(
            self.actor_critic.critic_parameters, lr=learning_rate
        )

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape,
        critic_obs_shape,
        action_shape,
    ) -> None:
        self.storage = MultiAgentRolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            self.device,
        )

    def _to_device_dict(self, tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {key: value.to(self.device) for key, value in tensors.items()}

    def act(
        self,
        obs: Dict[str, torch.Tensor],
        critic_obs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        obs = self._to_device_dict(obs)
        critic_obs = critic_obs.to(self.device)
        with torch.no_grad():
            actions, log_probs = self.actor_critic.act(obs)
            values = self.actor_critic.evaluate(critic_obs)
        self.transition = MultiAgentTransition(
            obs={agent: obs[agent].detach() for agent in self.agents},
            critic_obs=critic_obs.detach(),
            actions={agent: actions[agent].detach() for agent in self.agents},
            log_probs={agent: log_probs[agent].detach() for agent in self.agents},
            values={agent: values[agent].detach() for agent in self.agents},
        )
        return {agent: actions[agent].detach() for agent in self.agents}

    def process_env_step(
        self,
        rewards: Dict[str, torch.Tensor],
        dones: torch.Tensor,
        infos: Dict[str, torch.Tensor],
    ) -> None:
        if self.storage is None:
            raise RuntimeError("Call init_storage() before process_env_step().")
        if self.transition is None:
            raise RuntimeError("Call act() before process_env_step().")

        rewards = self._to_device_dict(rewards)
        dones = dones.to(self.device)
        shaped_rewards = {}
        for agent in self.agents:
            reward = rewards[agent]
            if reward.dim() == 1:
                reward = reward.unsqueeze(-1)
            shaped_rewards[agent] = reward

        if "time_outs" in infos:
            time_outs = infos["time_outs"].to(self.device)
            if time_outs.dim() == 1:
                time_outs = time_outs.unsqueeze(-1)
            for agent in self.agents:
                shaped_rewards[agent] = (
                    shaped_rewards[agent]
                    + self.gamma * self.transition.values[agent] * time_outs
                )

        if dones.dim() == 1:
            dones = dones.unsqueeze(-1)
        self.transition.rewards = shaped_rewards
        self.transition.dones = dones.float()
        self.storage.add_transitions(self.transition)
        self.actor_critic.reset(dones)
        self.transition = None

    def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
        if self.storage is None:
            raise RuntimeError("Call init_storage() before compute_returns().")
        with torch.no_grad():
            last_values = self.actor_critic.evaluate(last_critic_obs.to(self.device))
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def _critic_target(self, mini_batch: Dict[str, object], agent: str) -> torch.Tensor:
        if agent not in self.agents:
            raise KeyError(f"Unknown MAPPO critic target agent '{agent}'")
        return mini_batch["returns"][agent]

    def _maybe_update_learning_rate(self, approx_kl: torch.Tensor) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        kl = approx_kl.mean().item()
        if kl > 2.0 * self.desired_kl:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif kl < 0.5 * self.desired_kl and kl > 0.0:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for optimizer in (
            self.swing_optimizer,
            self.stance_optimizer,
            self.critic_optimizer,
        ):
            for param_group in optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def _actor_update(
        self,
        agent: str,
        optimizer: optim.Optimizer,
        params,
        mini_batch: Dict[str, object],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = mini_batch["obs"][agent]
        actions = mini_batch["actions"][agent]
        old_log_probs = mini_batch["old_log_probs"][agent]
        advantages = mini_batch["advantages"][agent]

        log_probs, entropy = self.actor_critic.evaluate_actor(agent, obs, actions)
        ratio = torch.exp(log_probs - old_log_probs)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        actor_loss = torch.max(surrogate, surrogate_clipped).mean()
        entropy_loss = entropy.mean()
        inactive_loss = torch.zeros((), dtype=actor_loss.dtype, device=actor_loss.device)
        if self.inactive_role_regularization_coef > 0.0:
            start = self.inactive_role_obs_start
            stop = start + self.inactive_role_obs_count
            if obs.shape[-1] < stop:
                raise RuntimeError(
                    "inactive-role regularization observation slice is outside "
                    f"the actor observation: [{start}:{stop}] vs {obs.shape[-1]}"
                )
            if actions.shape[-1] % self.inactive_role_obs_count != 0:
                raise RuntimeError(
                    "action dimension must be divisible by the number of role-mask legs"
                )
            role_active = torch.clamp(obs[:, start:stop], 0.0, 1.0)
            inactive_mask = (1.0 - role_active).repeat_interleave(
                actions.shape[-1] // self.inactive_role_obs_count, dim=1
            )
            actor = (
                self.actor_critic.swing_actor
                if agent == "swing"
                else self.actor_critic.stance_actor
            )
            actor_mean = actor(obs)
            inactive_loss = (
                torch.square(actor_mean) * inactive_mask
            ).sum() / inactive_mask.sum().clamp_min(1.0)

        loss = (
            actor_loss
            - self.entropy_coef * entropy_loss
            + self.inactive_role_regularization_coef * inactive_loss
        )

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        optimizer.step()

        approx_kl = (old_log_probs - log_probs.detach()).abs()
        return (
            actor_loss.detach(),
            entropy_loss.detach(),
            approx_kl,
            inactive_loss.detach(),
        )

    def _critic_update(self, mini_batch: Dict[str, object]) -> torch.Tensor:
        values = self.actor_critic.evaluate(mini_batch["critic_obs"])
        value_losses = []
        for agent in self.agents:
            value = values[agent]
            target = self._critic_target(mini_batch, agent)
            old_value = mini_batch["old_values"][agent]
            if self.use_clipped_value_loss:
                value_clipped = old_value + (value - old_value).clamp(
                    -self.clip_param, self.clip_param
                )
                loss = torch.max(
                    (value - target).pow(2),
                    (value_clipped - target).pow(2),
                ).mean()
            else:
                loss = (target - value).pow(2).mean()
            value_losses.append(loss)

        value_loss = 0.5 * (value_losses[0] + value_losses[1])
        self.critic_optimizer.zero_grad()
        (self.value_loss_coef * value_loss).backward()
        nn.utils.clip_grad_norm_(
            self.actor_critic.critic_parameters, self.max_grad_norm
        )
        self.critic_optimizer.step()
        return value_loss.detach()

    def update(self) -> Dict[str, float]:
        if self.storage is None:
            raise RuntimeError("Call init_storage() before update().")

        losses = {
            "swing_actor_loss": 0.0,
            "stance_actor_loss": 0.0,
            "critic_loss": 0.0,
            "swing_entropy": 0.0,
            "stance_entropy": 0.0,
            "swing_inactive_role_loss": 0.0,
            "stance_inactive_role_loss": 0.0,
            "kl": 0.0,
        }
        num_updates = 0
        actor_params = self.actor_critic.actor_parameters

        for mini_batch in self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        ):
            swing_actor_loss, swing_entropy, swing_kl, swing_inactive_loss = self._actor_update(
                "swing",
                self.swing_optimizer,
                actor_params["swing"],
                mini_batch,
            )
            stance_actor_loss, stance_entropy, stance_kl, stance_inactive_loss = self._actor_update(
                "stance",
                self.stance_optimizer,
                actor_params["stance"],
                mini_batch,
            )
            critic_loss = self._critic_update(mini_batch)
            approx_kl = 0.5 * (swing_kl.mean() + stance_kl.mean())
            self._maybe_update_learning_rate(approx_kl)

            losses["swing_actor_loss"] += swing_actor_loss.item()
            losses["stance_actor_loss"] += stance_actor_loss.item()
            losses["critic_loss"] += critic_loss.item()
            losses["swing_entropy"] += swing_entropy.item()
            losses["stance_entropy"] += stance_entropy.item()
            losses["swing_inactive_role_loss"] += swing_inactive_loss.item()
            losses["stance_inactive_role_loss"] += stance_inactive_loss.item()
            losses["kl"] += approx_kl.item()
            num_updates += 1

        for key in losses:
            losses[key] /= max(1, num_updates)
        self.storage.clear()
        return losses
