from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl_marl.storage.masq_rollout_storage import (
    MASQRolloutStorage,
    MASQTransition,
)


class MASQ:
    """PPO update for four evaluations of one shared leg policy and team value."""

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
        device: str = "cpu",
        **_: object,
    ):
        self.device = device
        self.actor_critic = actor_critic.to(device)
        self.agent_names = tuple(actor_critic.agent_names)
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

        self.actor_optimizer = optim.Adam(
            self.actor_critic.actor_parameters, lr=learning_rate
        )
        self.critic_optimizer = optim.Adam(
            self.actor_critic.critic_parameters, lr=learning_rate
        )
        self.last_update_stats = {}
        self.gradient_audit = None

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape,
        critic_obs_shape,
        action_shape,
    ) -> None:
        self.storage = MASQRolloutStorage(
            self.agent_names,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            self.device,
        )

    def _to_device_dict(self, tensors):
        return {key: value.to(self.device) for key, value in tensors.items()}

    def act(self, obs, critic_obs):
        obs = self._to_device_dict(obs)
        critic_obs = critic_obs.to(self.device)
        with torch.no_grad():
            actions, log_probs = self.actor_critic.act(obs)
            value = self.actor_critic.evaluate(critic_obs)
        self.transition = MASQTransition(
            obs={agent: obs[agent].detach() for agent in self.agent_names},
            critic_obs=critic_obs.detach(),
            actions={
                agent: actions[agent].detach() for agent in self.agent_names
            },
            log_probs={
                agent: log_probs[agent].detach() for agent in self.agent_names
            },
            value=value.detach(),
        )
        return {
            agent: actions[agent].detach() for agent in self.agent_names
        }

    def process_env_step(self, rewards, dones, infos):
        if self.storage is None or self.transition is None:
            raise RuntimeError("Call init_storage() and act() before env step processing.")

        rewards = self._to_device_dict(rewards)
        shared_reward = rewards.get("team", rewards[self.agent_names[0]])
        shared_ptr = shared_reward.data_ptr()
        for agent in self.agent_names:
            reward = rewards[agent]
            if reward.shape != shared_reward.shape:
                raise RuntimeError(
                    f"{agent} reward shape {tuple(reward.shape)} does not match "
                    f"team reward {tuple(shared_reward.shape)}"
                )
            if reward.data_ptr() != shared_ptr and not torch.equal(
                reward, shared_reward
            ):
                raise RuntimeError(
                    "MASQ requires an identical shared team reward for every leg"
                )

        if shared_reward.dim() == 1:
            shared_reward = shared_reward.unsqueeze(-1)
        dones = dones.to(self.device)
        if "time_outs" in infos:
            time_outs = infos["time_outs"].to(self.device)
            if time_outs.dim() == 1:
                time_outs = time_outs.unsqueeze(-1)
            shared_reward = (
                shared_reward
                + self.gamma * self.transition.value * time_outs
            )
        if dones.dim() == 1:
            dones = dones.unsqueeze(-1)

        self.transition.reward = shared_reward
        self.transition.dones = dones.float()
        self.storage.add_transitions(self.transition)
        self.actor_critic.reset(dones)
        self.transition = None

    def compute_returns(self, last_critic_obs):
        if self.storage is None:
            raise RuntimeError("Call init_storage() before compute_returns().")
        with torch.no_grad():
            last_value = self.actor_critic.evaluate(
                last_critic_obs.to(self.device)
            )
        self.storage.compute_returns(last_value, self.gamma, self.lam)

    def _actor_objective(
        self, agent: str, mini_batch: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_probs, entropy = self.actor_critic.evaluate_actor(
            agent,
            mini_batch["obs"][agent],
            mini_batch["actions"][agent],
        )
        old_log_probs = mini_batch["old_log_probs"][agent]
        ratio = torch.exp(log_probs - old_log_probs)
        advantages = mini_batch["advantages"]
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        actor_loss = torch.max(surrogate, surrogate_clipped).mean()
        entropy_mean = entropy.mean()
        loss = actor_loss - self.entropy_coef * entropy_mean
        approx_kl = (old_log_probs - log_probs.detach()).abs()
        return loss, actor_loss, entropy_mean, approx_kl

    @staticmethod
    def _grad_vector(loss, parameters):
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                          for p, g in zip(parameters, gradients)])

    def _audit_gradient(self, objectives, surrogates, entropies, aggregate):
        parameters = self.actor_critic.actor_parameters
        network = tuple(self.actor_critic.shared_actor.network.parameters())
        full = [self._grad_vector(loss, parameters) for loss in objectives]
        expected = torch.stack(full).mean(0)
        actual = self._grad_vector(aggregate, parameters)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
        self.gradient_audit = {
            "source": "first actual formal PPO minibatch; no extra optimizer steps",
            "rtol": 1e-4, "atol": 1e-6,
            "mean_gradient_max_abs_error": float((actual - expected).abs().max()),
            "aggregate_gradient_norm": float(actual.norm()),
            "per_leg_surrogate_network_gradient_norm": {
                a: float(self._grad_vector(loss, network).norm())
                for a, loss in zip(self.agent_names, surrogates)},
            "per_leg_full_gradient_norm": {a: float(g.norm()) for a, g in zip(self.agent_names, full)},
            "per_leg_entropy_gradient_norm": {
                a: float(self._grad_vector(-self.entropy_coef * entropy, parameters).norm())
                for a, entropy in zip(self.agent_names, entropies)},
            "actor_parameter_sets": 1, "actor_optimizer_count": 1,
            "critic_optimizer_count": 1, "aggregation": "arithmetic mean of four objectives",
            "status": "PASS",
        }

    def _critic_update(
        self, mini_batch: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        value = self.actor_critic.evaluate(mini_batch["critic_obs"])
        target = mini_batch["returns"]
        old_value = mini_batch["old_values"]
        if self.use_clipped_value_loss:
            value_clipped = old_value + (value - old_value).clamp(
                -self.clip_param, self.clip_param
            )
            value_loss = torch.max(
                (value - target).pow(2),
                (value_clipped - target).pow(2),
            ).mean()
        else:
            value_loss = (target - value).pow(2).mean()

        self.critic_optimizer.zero_grad()
        (self.value_loss_coef * value_loss).backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.actor_critic.critic_parameters, self.max_grad_norm
        )
        self.critic_optimizer.step()
        return value_loss.detach(), grad_norm.detach()

    def _maybe_update_learning_rate(self, approx_kl: torch.Tensor) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        kl = approx_kl.item()
        if kl > 2.0 * self.desired_kl:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0.0 < kl < 0.5 * self.desired_kl:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for optimizer in [self.actor_optimizer, self.critic_optimizer]:
            for param_group in optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def update(self) -> Dict[str, float]:
        if self.storage is None:
            raise RuntimeError("Call init_storage() before update().")
        losses = {
            "critic_loss": 0.0,
            "kl": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
        }
        for agent in self.agent_names:
            losses[f"{agent}_actor_loss"] = 0.0
            losses[f"{agent}_entropy"] = 0.0

        num_updates = 0
        for mini_batch in self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        ):
            actor_objectives = []
            surrogates, entropies = [], []
            kls = []
            for agent in self.agent_names:
                objective, actor_loss, entropy, approx_kl = self._actor_objective(
                    agent, mini_batch
                )
                actor_objectives.append(objective)
                surrogates.append(actor_loss)
                entropies.append(entropy)
                losses[f"{agent}_actor_loss"] += actor_loss.item()
                losses[f"{agent}_entropy"] += entropy.item()
                kls.append(approx_kl.mean())

            # All four leg samples contribute to one loss and one optimizer
            # step on exactly the same actor parameter set.
            shared_actor_objective = torch.stack(actor_objectives).mean()
            auditing = self.gradient_audit is None
            if auditing:
                self._audit_gradient(actor_objectives, surrogates, entropies, shared_actor_objective)
                actor_before = torch.cat([p.detach().flatten() for p in self.actor_critic.actor_parameters]).clone()
                critic_before = torch.cat([p.detach().flatten() for p in self.actor_critic.critic_parameters]).clone()
            self.actor_optimizer.zero_grad()
            shared_actor_objective.backward()
            actor_grad_norm = nn.utils.clip_grad_norm_(
                self.actor_critic.actor_parameters, self.max_grad_norm
            )
            self.actor_optimizer.step()

            critic_loss, critic_grad_norm = self._critic_update(mini_batch)
            if auditing:
                self.gradient_audit.update({
                    "actor_update_norm": float((torch.cat([p.detach().flatten() for p in self.actor_critic.actor_parameters]) - actor_before).norm()),
                    "critic_update_norm": float((torch.cat([p.detach().flatten() for p in self.actor_critic.critic_parameters]) - critic_before).norm()),
                    "actor_preclip_gradient_norm": float(actor_grad_norm),
                    "critic_preclip_gradient_norm": float(critic_grad_norm),
                    "critic_value_loss": float(critic_loss),
                })
            mean_kl = torch.stack(kls).mean()
            self._maybe_update_learning_rate(mean_kl)
            losses["critic_loss"] += critic_loss.item()
            losses["kl"] += mean_kl.item()
            losses["actor_grad_norm"] += actor_grad_norm.item()
            losses["critic_grad_norm"] += critic_grad_norm.item()
            num_updates += 1

        for key in losses:
            losses[key] /= max(1, num_updates)
        self.last_update_stats = {
            "actor_grad_norm": losses["actor_grad_norm"],
            "critic_grad_norm": losses["critic_grad_norm"],
            "value_loss": losses["critic_loss"],
            "actor_agents_in_update": self.agent_names,
            "actor_loss_term_count": len(self.agent_names),
        }
        if not all(torch.isfinite(torch.tensor(v)) for v in losses.values()):
            raise FloatingPointError("Non-finite formal PPO losses")
        self.storage.clear()
        return losses
