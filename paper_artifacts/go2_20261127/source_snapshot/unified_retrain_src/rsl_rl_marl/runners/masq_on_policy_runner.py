from __future__ import annotations

import copy
import csv
import json
import os
import random
import numpy as np
import statistics
import time
from collections import deque
from typing import Dict, Optional

import torch
from unified.main_controller import atomic as atomic_json

from rsl_rl_marl.algorithms import MASQ
from rsl_rl_marl.modules import MASQActorCritic

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None


class MASQOnPolicyRunner:
    """On-policy runner for the four-leg cooperative MASQ-style baseline."""

    def __init__(
        self,
        env,
        train_cfg: Dict,
        log_dir: Optional[str] = None,
        device: str = "cpu",
    ):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.runner_cfg = train_cfg["runner"]
        self.device = device
        self.env = env
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.rewbuffer = deque(maxlen=100)
        self.lenbuffer = deque(maxlen=100)
        self.reward_audit = {"checked_rollouts": 0, "max_abs_error": 0.0}

        required = (
            "agent_names",
            "num_agent_actions",
            "get_multi_agent_observations",
            "get_global_observations",
        )
        missing = [name for name in required if not hasattr(env, name)]
        if missing:
            raise TypeError(f"MASQ environment is missing: {', '.join(missing)}")
        self.agent_names = tuple(env.agent_names)
        if self.agent_names != ("FL", "FR", "RL", "RR"):
            raise ValueError(
                "MASQ leg agents must use canonical order FL, FR, RL, RR"
            )

        num_actor_obs = getattr(env, "num_local_obs", env.num_obs)
        num_critic_obs = getattr(
            env, "num_global_obs", env.num_privileged_obs
        )
        if num_actor_obs != 58 or num_critic_obs != 54:
            raise ValueError(
                "go2_masq requires 58D leg-actor observations and 54D "
                f"global-critic observations, got {num_actor_obs}D/{num_critic_obs}D"
            )
        if env.num_agent_actions != 3:
            raise ValueError(
                f"go2_masq requires 3 actions per leg, got {env.num_agent_actions}"
            )
        actor_critic = MASQActorCritic(
            num_actor_obs,
            num_critic_obs,
            env.num_agent_actions,
            agent_names=self.agent_names,
            **self.policy_cfg,
        )
        actor_module_ids = {
            id(actor_critic.actor_for_leg(agent)) for agent in self.agent_names
        }
        actor_parameter_ids = {
            tuple(id(parameter) for parameter in actor_critic.actor_for_leg(agent).parameters())
            for agent in self.agent_names
        }
        if len(actor_module_ids) != 1 or len(actor_parameter_ids) != 1:
            raise RuntimeError("All MASQ leg evaluations must share one actor")
        self.alg = MASQ(actor_critic, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.runner_cfg["num_steps_per_env"]
        self.save_interval = self.runner_cfg["save_interval"]
        self.alg.init_storage(
            env.num_envs,
            self.num_steps_per_env,
            [num_actor_obs],
            [num_critic_obs],
            [env.num_agent_actions],
        )
        self.cur_reward_sum = torch.zeros(
            env.num_envs, dtype=torch.float, device=self.device
        )
        self.cur_episode_length = torch.zeros(
            env.num_envs, dtype=torch.float, device=self.device
        )

        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)
            self._write_metadata()
            if SummaryWriter is not None:
                self.writer = SummaryWriter(
                    log_dir=self.log_dir, flush_secs=10
                )

    def _metadata(self):
        if hasattr(self.env, "get_baseline_metadata"):
            metadata = self.env.get_baseline_metadata()
        else:
            metadata = {}
        metadata.update(
            {
                "algorithm_hyperparameters": {
                    "gamma": self.alg.gamma,
                    "gae_lambda": self.alg.lam,
                    "clip": self.alg.clip_param,
                    "learning_rate": self.alg_cfg["learning_rate"],
                    "epochs": self.alg.num_learning_epochs,
                    "mini_batches": self.alg.num_mini_batches,
                },
                "configured_training_iterations": self.runner_cfg.get(
                    "max_iterations"
                ),
                "configured_environment_count": self.env.num_envs,
                "seed": self.cfg.get("seed"),
                "actor_parameter_sets": 1,
                "critic_parameter_sets": 1,
            }
        )
        return metadata

    def _write_metadata(self):
        path = os.path.join(self.log_dir, "masq_style_implementation.json")
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(self._metadata(), stream, indent=2, sort_keys=True)
            stream.write("\n")

    def _record_scalar(self, tag: str, value, iteration: int) -> None:
        if torch.is_tensor(value):
            value = value.detach().mean().item()
        if self.writer is not None:
            self.writer.add_scalar(tag, float(value), iteration)

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = False,
    ) -> None:
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf,
                high=int(self.env.max_episode_length),
            )

        obs = {
            agent: value.to(self.device)
            for agent, value in self.env.get_multi_agent_observations().items()
        }
        critic_obs = self.env.get_global_observations().to(self.device)
        self.alg.actor_critic.train()
        start_iter = self.current_learning_iteration
        end_iter = start_iter + num_learning_iterations

        try:
            for iteration in range(start_iter, end_iter):
                self.env.current_learning_iteration = iteration
                collection_start = time.time()
                team_reward_sum = torch.zeros((), device=self.device)
                done_sum = torch.zeros((), device=self.device)
                episode_info = {}
                common = torch.zeros(3, device=self.device)

                for rollout_step in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, critic_obs, rewards, dones, infos = self.env.step(
                        actions
                    )
                    obs = {
                        agent: value.to(self.device)
                        for agent, value in obs.items()
                    }
                    critic_obs = critic_obs.to(self.device)
                    rewards = {
                        key: value.to(self.device)
                        for key, value in rewards.items()
                    }
                    dones = dones.to(self.device)
                    if rollout_step == 0:
                        self._audit_reward(rewards)
                        for name, tensor in dict(obs, critic_obs=critic_obs).items():
                            if not torch.isfinite(tensor).all():
                                raise FloatingPointError(f"Non-finite {name} at iteration {iteration}")
                        for agent in self.agent_names:
                            torch.testing.assert_close(obs[agent][:, :54], obs['FL'][:, :54], rtol=0, atol=0)
                    stance, _, _ = self.env._phase_masks()
                    slip = (self.env.feet_vel[:, :, :2].norm(dim=2) * stance.float()).sum(1) / stance.float().sum(1).clamp(min=1)
                    common += torch.stack(((self.env.commands[:, :2] - self.env.base_lin_vel[:, :2]).norm(dim=1).mean(),
                                           slip.mean(), self.env.projected_gravity[:, 0].square().mean()))
                    self.alg.process_env_step(rewards, dones, infos)

                    team_reward = rewards["team"]
                    team_reward_sum += team_reward.mean()
                    done_sum += dones.float().mean()
                    self.cur_reward_sum += team_reward
                    self.cur_episode_length += 1
                    done_ids = (dones > 0).nonzero(
                        as_tuple=False
                    ).flatten()
                    if len(done_ids) > 0:
                        self.rewbuffer.extend(
                            self.cur_reward_sum[done_ids]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        self.lenbuffer.extend(
                            self.cur_episode_length[done_ids]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        self.cur_reward_sum[done_ids] = 0.0
                        self.cur_episode_length[done_ids] = 0.0
                    if isinstance(infos.get("episode"), dict):
                        episode_info = infos["episode"]

                collection_time = time.time() - collection_start
                learning_start = time.time()
                self.alg.compute_returns(critic_obs)
                losses = self.alg.update()
                learning_time = time.time() - learning_start
                self.current_learning_iteration = iteration + 1
                self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
                self.tot_time += collection_time + learning_time
                self.common_metrics = (common / self.num_steps_per_env).tolist()
                self._log_iteration(
                    iteration,
                    losses,
                    team_reward_sum / self.num_steps_per_env,
                    done_sum.item() / self.num_steps_per_env,
                    collection_time,
                    learning_time,
                    episode_info,
                )
                if self.log_dir and iteration == start_iter:
                    atomic_json(os.path.join(self.log_dir, 'gradient_audit.json'), self.alg.gradient_audit)
                if self.log_dir and (iteration % 25 == 0 or iteration + 1 == end_iter):
                    atomic_json(os.path.join(self.log_dir, 'progress.json'), {
                        'iteration': iteration + 1, 'target': end_iter,
                        'environment_transitions': self.tot_timesteps, 'pid': os.getpid(),
                        'updated_unix': time.time(), 'reward_audit': self.reward_audit})

                if (
                    self.log_dir is not None
                    and self.current_learning_iteration % self.save_interval == 0
                ):
                    self.save(
                        os.path.join(
                            self.log_dir,
                            f"model_{self.current_learning_iteration}.pt",
                        )
                    )

            if self.log_dir is not None:
                self.save(os.path.join(self.log_dir, f"model_{end_iter}.pt"))
        finally:
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()

    def _log_iteration(
        self,
        iteration,
        losses,
        mean_team_reward,
        mean_done_rate,
        collection_time,
        learning_time,
        episode_info,
    ):
        actor_loss = statistics.mean(
            losses[f"{agent}_actor_loss"] for agent in self.agent_names
        )
        entropy = statistics.mean(
            losses[f"{agent}_entropy"] for agent in self.agent_names
        )
        elapsed = collection_time + learning_time
        fps = int(
            self.num_steps_per_env * self.env.num_envs / max(elapsed, 1e-9)
        )
        train_reward = (
            statistics.mean(self.rewbuffer)
            if self.rewbuffer
            else mean_team_reward.item()
        )
        mean_length = (
            statistics.mean(self.lenbuffer)
            if self.lenbuffer
            else self.env.episode_length_buf.float().mean().item()
        )

        self._record_scalar("Loss/value_function", losses["critic_loss"], iteration)
        self._record_scalar("Loss/surrogate", actor_loss, iteration)
        self._record_scalar("Loss/entropy", entropy, iteration)
        self._record_scalar("Loss/learning_rate", self.alg.learning_rate, iteration)
        self._record_scalar("Loss/kl", losses["kl"], iteration)
        self._record_scalar("Train/mean_reward", train_reward, iteration)
        self._record_scalar("Train/mean_episode_length", mean_length, iteration)
        self._record_scalar("MASQ/Train/mean_team_reward", mean_team_reward, iteration)
        self._record_scalar("MASQ/Train/mean_done_rate", mean_done_rate, iteration)
        self._record_scalar("Perf/total_fps", fps, iteration)
        for agent in self.agent_names:
            self._record_scalar(
                f"MASQ/Loss/{agent}_surrogate",
                losses[f"{agent}_actor_loss"],
                iteration,
            )
            self._record_scalar(
                f"MASQ/Loss/{agent}_entropy",
                losses[f"{agent}_entropy"],
                iteration,
            )
        for key, value in sorted(episode_info.items()):
            if torch.is_tensor(value) and value.numel() == 1:
                self._record_scalar(f"Episode/{key}", value, iteration)

        if self.log_dir:
            row = {'iteration': iteration + 1, 'environment_transitions': self.tot_timesteps,
                   'mean_episode_reward': train_reward, 'mean_episode_length': mean_length,
                   'team_reward': float(mean_team_reward), 'done_rate': mean_done_rate,
                   'velocity_tracking_error': self.common_metrics[0], 'foot_slip': self.common_metrics[1],
                   'pitch_rms': self.common_metrics[2] ** 0.5, 'actor_loss': actor_loss,
                   'critic_loss': losses['critic_loss'], 'entropy': entropy,
                   'learning_rate': self.alg.learning_rate, 'kl': losses['kl'],
                   'actor_gradient_norm': losses['actor_grad_norm'], 'critic_gradient_norm': losses['critic_grad_norm'],
                   'collection_seconds': collection_time, 'learning_seconds': learning_time, 'fps': fps}
            if not all(np.isfinite(v) for v in row.values()):
                raise FloatingPointError('Non-finite training scalar')
            csv_path = os.path.join(self.log_dir, 'training_curves.csv')
            existed = os.path.exists(csv_path)
            with open(csv_path, 'a') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if not existed:
                    writer.writeheader()
                writer.writerow(row)

        if iteration % max(1, self.save_interval // 5) == 0:
            print(
                f"MASQ-style iter {iteration} | "
                f"value={losses['critic_loss']:.4f} "
                f"surrogate={actor_loss:.4f} "
                f"rew_team={mean_team_reward.item():.4f} "
                f"done_rate={mean_done_rate:.4f} fps={fps}"
            )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        actor_critic = self.alg.actor_critic
        probe = None
        if self.current_learning_iteration == 3000:
            observations = {a: x[:16].detach().clone() for a, x in self.env.get_multi_agent_observations().items()}
            critic_observations = self.env.get_global_observations()[:16].detach().clone()
            with torch.no_grad():
                probe = {'observations': observations, 'critic_observations': critic_observations,
                         'actions': actor_critic.act_inference(observations),
                         'value': actor_critic.evaluate(critic_observations),
                         'std': actor_critic.shared_actor.log_std.exp().clone(),
                         'source': 'actual final formal rollout observations, before save'}
        torch.save(
            {
                # Explicit components make the one-actor/one-critic checkpoint
                # contract auditable. The combined key is kept for simple
                # whole-module loading and forward compatibility.
                "shared_actor_state_dict": actor_critic.shared_actor.state_dict(),
                "global_critic_state_dict": actor_critic.critic.state_dict(),
                "model_state_dict": actor_critic.state_dict(),
                "shared_actor_optimizer_state_dict": (
                    self.alg.actor_optimizer.state_dict()
                ),
                "critic_optimizer_state_dict": self.alg.critic_optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "current_iteration": self.current_learning_iteration,
                "learning_rate": self.alg.learning_rate,
                "gradient_audit": self.alg.gradient_audit,
                "reward_audit": self.reward_audit,
                "formal_probe": probe,
                "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                              "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()},
                "simulator_state_saved": False,
                "training_state": {
                    "total_timesteps": self.tot_timesteps,
                    "total_time": self.tot_time,
                    "reward_buffer": list(self.rewbuffer),
                    "episode_length_buffer": list(self.lenbuffer),
                    "current_reward_sum": self.cur_reward_sum,
                    "current_episode_length": self.cur_episode_length,
                },
                # This implementation does not normalize observations or
                # returns outside the environment, so there is no learned
                # normalization state to serialize.
                "normalization_state": None,
                "implementation_metadata": self._metadata(),
                "infos": {},
            },
            path + '.tmp',
        )
        os.replace(path + '.tmp', path)

    def load(self, path: str, load_optimizer: bool = True):
        loaded = torch.load(path, map_location=self.device)
        if "model_state_dict" in loaded:
            self.alg.actor_critic.load_state_dict(loaded["model_state_dict"])
        else:
            self.alg.actor_critic.shared_actor.load_state_dict(
                loaded["shared_actor_state_dict"]
            )
            self.alg.actor_critic.critic.load_state_dict(
                loaded["global_critic_state_dict"]
            )
        if load_optimizer:
            if "shared_actor_optimizer_state_dict" in loaded:
                self.alg.actor_optimizer.load_state_dict(
                    loaded["shared_actor_optimizer_state_dict"]
                )
            if "critic_optimizer_state_dict" in loaded:
                self.alg.critic_optimizer.load_state_dict(
                    loaded["critic_optimizer_state_dict"]
                )
        self.current_learning_iteration = loaded.get(
            "current_iteration", loaded.get("iter", 0)
        )
        training_state = loaded.get("training_state", {})
        self.tot_timesteps = training_state.get("total_timesteps", 0)
        self.tot_time = training_state.get("total_time", 0.0)
        self.rewbuffer.extend(training_state.get("reward_buffer", []))
        self.lenbuffer.extend(training_state.get("episode_length_buffer", []))
        self.alg.learning_rate = loaded.get('learning_rate', self.alg.actor_optimizer.param_groups[0]['lr'])
        self.alg.gradient_audit = loaded.get('gradient_audit')
        self.reward_audit = loaded.get('reward_audit', self.reward_audit)
        if load_optimizer and 'rng_state' in loaded:
            rng = loaded['rng_state']
            random.setstate(rng['python'])
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])
        # Physics is not serialized: new simulator episodes start at zero.
        # Saved per-environment accumulators are preserved in the checkpoint
        # for audit, but must not be added to unrelated reset episodes.
        self.cur_reward_sum.zero_()
        self.cur_episode_length.zero_()
        return loaded.get("infos", {})

    def _audit_reward(self, rewards):
        terms = self.env.mappo_step_reward_terms
        roles = self.env.cfg.rewards.mappo_roles
        shared = torch.zeros_like(rewards['team'])
        swing, stance = shared.clone(), shared.clone()
        # Independent reducer over snapshots, not another reward-function call.
        for name in self.env.reward_names:
            tensor = terms[name]
            if name in roles.swing:
                swing += tensor
            elif name in roles.stance:
                stance += tensor
            else:
                shared += tensor
        if self.env.cfg.rewards.only_positive_rewards:
            shared.clamp_(min=0)
        if 'termination' in terms:
            shared += terms['termination']
        expected = shared + 0.5 * float(self.env.cfg.rewards_mappo.lambda_c) * (swing + stance)
        for agent, reward in rewards.items():
            torch.testing.assert_close(reward, expected, rtol=1e-5, atol=1e-6)
            if not torch.isfinite(reward).all():
                raise FloatingPointError(f'Non-finite {agent} reward')
        self.reward_audit['checked_rollouts'] += 1
        self.reward_audit['max_abs_error'] = max(self.reward_audit['max_abs_error'], float((expected - rewards['team']).abs().max()))
        if self.log_dir and self.reward_audit['checked_rollouts'] == 1:
            torch.save({'scaled_terms': {k: v[:8].cpu() for k, v in terms.items()},
                        'independent_team_reward': expected[:8].cpu(),
                        'actual_team_reward': rewards['team'][:8].cpu(),
                        'dt': self.env.dt, 'reward_scales_after_dt': self.env.reward_scales,
                        'role_scale': self.env.cfg.rewards_mappo.lambda_c},
                       os.path.join(self.log_dir, 'formal_reward_samples.pt'))

    def get_inference_policy(self, device: Optional[str] = None):
        device = self.device if device is None else device
        self.alg.actor_critic.eval()

        def policy(obs):
            obs = {agent: value.to(device) for agent, value in obs.items()}
            with torch.no_grad():
                return self.alg.actor_critic.act_inference(obs)

        return policy

    def export_policies_as_jit(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        actor = copy.deepcopy(
            self.alg.actor_critic.shared_actor.network
        ).cpu()
        torch.jit.script(actor).save(
            os.path.join(path, "policy_shared_leg.pt")
        )
