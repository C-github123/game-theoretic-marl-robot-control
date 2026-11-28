from __future__ import annotations

import copy
import csv
import itertools
import json
import math
import os
import re
import statistics
import time
from collections import deque
from datetime import datetime
from typing import Dict, Optional

import torch

try:
    import numpy.typing as npt

    class _FakeNDArray:
        def __class_getitem__(cls, item):
            return cls

    if not hasattr(npt, "NDArray") or not hasattr(npt.NDArray, "__class_getitem__"):
        npt.NDArray = _FakeNDArray
except Exception:  # pragma: no cover - plotting compatibility shim
    pass

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional at runtime
    plt = None

from rsl_rl_marl.algorithms import MAPPO
from rsl_rl_marl.modules import MultiAgentActorCritic
from rsl_rl_marl.utils.reward_allocation import allocation_constants
from rsl_rl_marl.utils.normalizer_checkpoint import normalizer_state, restore_normalizers
from rsl_rl_marl.utils.reproducibility import (
    build_resolved_config,
    write_resolved_config,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - tensorboard is optional for tests
    SummaryWriter = None


class MAPPOOnPolicyRunner:
    """On-policy runner for the Go2 swing/stance MAPPO setup."""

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
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.reward_log_roles = {}
        self.scalar_history = {}
        self.run_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        if self.log_dir is not None:
            existing_config = os.path.join(self.log_dir, "resolved_config.json")
            try:
                with open(existing_config, encoding="utf-8") as stream:
                    previous_start = json.load(stream).get("start_time")
                if previous_start:
                    self.run_started_at = str(previous_start)
            except (OSError, ValueError, TypeError):
                pass
        self.rewbuffer = deque(maxlen=100)
        self.lenbuffer = deque(maxlen=100)
        self.cur_reward_sum = torch.zeros(
            env.num_envs, dtype=torch.float, device=self.device
        )
        self.cur_episode_length = torch.zeros(
            env.num_envs, dtype=torch.float, device=self.device
        )

        if not hasattr(env, "get_multi_agent_observations"):
            raise TypeError(
                "MAPPOOnPolicyRunner requires an env with "
                "get_multi_agent_observations()."
            )

        num_actor_obs = getattr(env, "num_local_obs", env.num_obs)
        num_critic_obs = getattr(env, "num_global_obs", env.num_privileged_obs)
        if num_critic_obs is None:
            num_critic_obs = num_actor_obs

        actor_critic = MultiAgentActorCritic(
            num_actor_obs,
            num_critic_obs,
            env.num_actions,
            **self.policy_cfg,
        )
        self.alg = MAPPO(actor_critic, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.runner_cfg["num_steps_per_env"]
        self.save_interval = self.runner_cfg["save_interval"]
        self.alg.init_storage(
            env.num_envs,
            self.num_steps_per_env,
            [num_actor_obs],
            [num_critic_obs],
            [env.num_actions],
        )

        if hasattr(env, "get_reward_log_roles"):
            self.reward_log_roles = env.get_reward_log_roles()

        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)
            if SummaryWriter is not None:
                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            self._write_resolved_run_config(status="initialized")

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = False,
    ) -> None:
        end_iter = self.current_learning_iteration + num_learning_iterations
        run_error = None
        self._write_resolved_run_config(status="running")
        try:
            if init_at_random_ep_len:
                self.env.episode_length_buf = torch.randint_like(
                    self.env.episode_length_buf,
                    high=int(self.env.max_episode_length),
                )

            obs = self.env.get_multi_agent_observations()
            critic_obs = self.env.get_global_observations()
            obs = {agent: tensor.to(self.device) for agent, tensor in obs.items()}
            critic_obs = critic_obs.to(self.device)
            self.alg.actor_critic.train()

            start_iter = self.current_learning_iteration
            end_iter = start_iter + num_learning_iterations
            for iteration in range(start_iter, end_iter):
                setattr(self.env, "current_learning_iteration", iteration)
                iter_start = time.time()
                reward_sums = {
                    "swing": torch.zeros((), device=self.device),
                    "stance": torch.zeros((), device=self.device),
                    "joint": torch.zeros((), device=self.device),
                }
                episode_stats = {
                    "num_episodes": 0.0,
                    "mean_episode_length": 0.0,
                }
                episode_term_stats = {"num_episodes": 0.0, "terms": {}}
                done_rate = torch.zeros((), device=self.device)

                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, critic_obs, rewards, dones, infos = self.env.step(actions)
                    obs = {agent: tensor.to(self.device) for agent, tensor in obs.items()}
                    critic_obs = critic_obs.to(self.device)
                    rewards = {
                        agent: rewards[agent].to(self.device)
                        for agent in ("swing", "stance")
                    }
                    dones = dones.to(self.device)
                    infos = {
                        key: value.to(self.device) if torch.is_tensor(value) else value
                        for key, value in infos.items()
                    }
                    self.alg.process_env_step(rewards, dones, infos)
                    joint_rewards = 0.5 * (rewards["swing"] + rewards["stance"])
                    reward_sums["swing"] += rewards["swing"].mean()
                    reward_sums["stance"] += rewards["stance"].mean()
                    reward_sums["joint"] += joint_rewards.mean()

                    # PPO-style convergence buffers: completed episode return
                    # and completed episode length, averaged over a rolling
                    # window. These are not reward-component accumulators.
                    self.cur_reward_sum += joint_rewards
                    self.cur_episode_length += 1
                    done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
                    if len(done_ids) > 0:
                        self.rewbuffer.extend(
                            self.cur_reward_sum[done_ids].detach().cpu().tolist()
                        )
                        self.lenbuffer.extend(
                            self.cur_episode_length[done_ids].detach().cpu().tolist()
                        )
                        self.cur_reward_sum[done_ids] = 0.0
                        self.cur_episode_length[done_ids] = 0.0

                    done_rate += dones.float().mean()
                    self._accumulate_episode_stats(episode_stats, episode_term_stats, infos)

                collection_time = time.time() - iter_start
                learning_start = time.time()
                self.alg.compute_returns(critic_obs)
                losses = self.alg.update()
                learning_time = time.time() - learning_start
                elapsed = collection_time + learning_time
                self.tot_time += elapsed
                self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
                self.current_learning_iteration = iteration + 1

                self._log_iteration(
                    iteration,
                    losses,
                    reward_sums,
                    episode_stats,
                    episode_term_stats,
                    done_rate.item() / self.num_steps_per_env,
                    collection_time,
                    learning_time,
                )

                # Keep PNG reward plots visible while training is still running.
                # Default: refresh every 10 iterations. Override with
                # runner.plot_interval in the train config. Set <=0 to disable.
                plot_interval = int(self.runner_cfg.get("plot_interval", 10))
                if (
                    self.log_dir is not None
                    and plot_interval > 0
                    and ((iteration + 1) % plot_interval == 0 or iteration == start_iter)
                ):
                    try:
                        self._export_reward_plots()
                        if self.writer is not None:
                            self.writer.flush()
                    except Exception as plot_exc:
                        print(f"Warning: failed to refresh reward plots: {plot_exc}")

                if self.log_dir is not None and self.current_learning_iteration % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

            if self.log_dir is not None:
                self.save(os.path.join(self.log_dir, f"model_{end_iter}.pt"))
        except BaseException as exc:
            run_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if self.log_dir is not None:
                try:
                    self._export_reward_plots()
                except Exception as plot_exc:
                    print(f"Warning: failed to export reward plots: {plot_exc}")
                try:
                    self._export_zero_sum_compare_artifacts()
                except Exception as summary_exc:
                    print(f"Warning: failed to export zero-sum summary: {summary_exc}")
                try:
                    self._write_resolved_run_config(
                        status="failed" if run_error else "completed",
                        ended_at=datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                        error=run_error,
                    )
                except Exception as config_exc:
                    print(f"Warning: failed to finalize resolved config: {config_exc}")
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()

    def _write_resolved_run_config(
        self,
        *,
        status: str,
        ended_at: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        if self.log_dir is None:
            return
        resolved = build_resolved_config(
            self.env,
            self.cfg,
            self.log_dir,
            started_at=self.run_started_at,
            ended_at=ended_at,
            status=status,
            error=error,
        )
        resolved["current_learning_iteration"] = int(
            self.current_learning_iteration
        )
        write_resolved_config(self.log_dir, resolved)

    def record_already_complete(self) -> None:
        """Finalize metadata when a resumed checkpoint already meets the target."""

        self._write_resolved_run_config(
            status="completed",
            ended_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None

    def _accumulate_episode_stats(
        self,
        episode_stats: Dict[str, float],
        episode_term_stats: Dict[str, object],
        infos: Dict[str, object],
    ) -> None:
        episode_info = infos.get("episode")
        if not isinstance(episode_info, dict):
            return

        num_episodes = episode_info.get("num_episodes")
        if num_episodes is None:
            return
        if torch.is_tensor(num_episodes):
            num_episodes = float(num_episodes.item())
        else:
            num_episodes = float(num_episodes)
        if num_episodes <= 0.0:
            return

        episode_stats["num_episodes"] += num_episodes
        value = episode_info.get("mean_episode_length")
        if value is not None:
            if torch.is_tensor(value):
                value = float(value.item())
            else:
                value = float(value)
            episode_stats["mean_episode_length"] += num_episodes * value

        # PPO/rsl_rl-style episode logging: keep every scalar from
        # infos["episode"]. This preserves reward entries such as
        # rew_base_height and metadata such as max_command_x. MAPPO-specific
        # copies are written later under MAPPO/*, so the PPO-like Episode/*
        # section remains complete.
        episode_term_stats["num_episodes"] += num_episodes
        term_sums = episode_term_stats["terms"]
        for key, value in episode_info.items():
            if key in ("num_episodes", "mean_episode_length"):
                continue
            if torch.is_tensor(value):
                if value.numel() != 1:
                    continue
                value = float(value.item())
            else:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
            term_sums[key] = term_sums.get(key, 0.0) + num_episodes * value

    def _finalize_episode_stats(
        self, episode_stats: Dict[str, float]
    ) -> Dict[str, float]:
        num_episodes = episode_stats["num_episodes"]
        if num_episodes <= 0.0:
            return {}
        return {
            key: value / num_episodes
            for key, value in episode_stats.items()
            if key != "num_episodes"
        }

    def _finalize_episode_term_stats(
        self, episode_term_stats: Dict[str, object]
    ) -> Dict[str, float]:
        num_episodes = float(episode_term_stats["num_episodes"])
        if num_episodes <= 0.0:
            return {}
        return {
            key: value / num_episodes
            for key, value in episode_term_stats["terms"].items()
        }

    def _record_scalar(self, tag: str, value: float, iteration: int) -> None:
        self.scalar_history.setdefault(tag, []).append((iteration, float(value)))
        if self.writer is not None:
            self.writer.add_scalar(tag, value, iteration)

    def _reward_role_from_episode_key(self, key: str) -> str:
        if not key.startswith("rew_"):
            return "global"
        name = key[len("rew_") :]
        manual_roles = {
            "swing_agent": "swing",
            "stance_agent": "stance",
            "joint_agent": "global",
            "shared": "global",
            "swing_role": "swing",
            "stance_role": "stance",
            "s_prog": "global",
            "s_pose": "global",
            "s_prog_bar": "global",
            "s_pose_bar": "global",
            "q_prog": "global",
            "q_pose": "global",
            "raw_q": "global",
            "q_t": "global",
            "q_abs": "global",
            "q_clip_frac": "global",
            "stance_q_contribution": "stance",
            "swing_q_contribution": "swing",
            "allocated_q_sum": "global",
            "adv_sum": "global",
            "role_gap": "global",
        }
        if name in manual_roles:
            return manual_roles[name]
        role = self.reward_log_roles.get(name, "global")
        if role in ("swing", "stance"):
            return role
        return "global"

    def _episode_reward_role(self, tag: str) -> str:
        if not tag.startswith("Episode/"):
            return "global"
        return self._reward_role_from_episode_key(tag[len("Episode/") :])

    def _mappo_role_tag(self, key: str) -> Optional[str]:
        if not key.startswith("rew_"):
            return None
        role = self._reward_role_from_episode_key(key)
        group = {"swing": "Swing", "stance": "Stance"}.get(role, "Global")
        return f"MAPPO/{group}/{key}"

    def _plot_group_specs(self):
        swing_tags = sorted(
            tag for tag in self.scalar_history.keys() if tag.startswith("MAPPO/Swing/")
        )
        stance_tags = sorted(
            tag for tag in self.scalar_history.keys() if tag.startswith("MAPPO/Stance/")
        )
        global_tags = sorted(
            tag for tag in self.scalar_history.keys() if tag.startswith("MAPPO/Global/")
        )
        for tag in (
            "Train/mean_reward",
            "Train/mean_episode_length",
            "MAPPO/Train/mean_swing_reward",
            "MAPPO/Train/mean_stance_reward",
            "MAPPO/Train/mean_joint_reward",
            "MAPPO/Train/mean_done_rate",
            "MAPPO/Train/mean_alive_rate",
        ):
            if tag in self.scalar_history and tag not in global_tags:
                global_tags.append(tag)

        ppo_total_tags = [
            tag
            for tag in (
                "Train/mean_reward",
                "MAPPO/Train/mean_swing_reward",
                "MAPPO/Train/mean_stance_reward",
            )
            if tag in self.scalar_history
        ]
        return {
            "swing": {
                "title": "MAPPO Swing Rewards",
                "filename": "swing_rewards.png",
                "tags": swing_tags,
                "secondary_tags": set(),
            },
            "stance": {
                "title": "MAPPO Stance Rewards",
                "filename": "stance_rewards.png",
                "tags": stance_tags,
                "secondary_tags": set(),
            },
            "global": {
                "title": "MAPPO Global Rewards and PPO-style Convergence",
                "filename": "global_rewards.png",
                "tags": global_tags,
                "secondary_tags": {"Train/mean_episode_length"},
            },
            "shared_breakdown": {
                "title": "Shared Reward and Role-specific Add-ons",
                "filename": "shared_reward_breakdown.png",
                "tags": [
                    tag
                    for tag in (
                        "MAPPO/Global/rew_shared",
                        "MAPPO/Swing/rew_swing_role",
                        "MAPPO/Stance/rew_stance_role",
                        "MAPPO/Global/rew_s_prog_bar",
                        "MAPPO/Global/rew_s_pose_bar",
                        "MAPPO/Global/rew_q_prog",
                        "MAPPO/Global/rew_q_pose",
                        "MAPPO/Global/rew_q_t",
                        "MAPPO/Global/rew_q_abs",
                        "MAPPO/Train/mean_joint_episode_reward",
                    )
                    if tag in self.scalar_history
                ],
                "secondary_tags": set(),
            },
            "ppo_total": {
                "title": "PPO-style Total Reward",
                "filename": "ppo_total_rewards.png",
                "tags": ppo_total_tags,
                "secondary_tags": set(),
            },
        }

    def _export_reward_plots(self) -> None:
        if plt is None or self.log_dir is None or not self.scalar_history:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        for spec in self._plot_group_specs().values():
            tags = [tag for tag in spec["tags"] if tag in self.scalar_history]
            if not tags:
                continue
            self._save_plot(
                os.path.join(self.log_dir, spec["filename"]),
                spec["title"],
                tags,
                spec["secondary_tags"],
            )

    def _save_plot(
        self,
        output_path: str,
        title: str,
        tags,
        secondary_tags,
    ) -> None:
        fig, ax = plt.subplots(figsize=(16, 9))
        ax2 = None
        legend_handles = []
        legend_labels = []
        color_cycle = itertools.cycle(plt.cm.tab20.colors)
        tag_colors = {tag: next(color_cycle) for tag in tags}
        for tag in tags:
            points = self.scalar_history.get(tag, [])
            if not points:
                continue
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            target_ax = ax
            if tag in secondary_tags:
                if ax2 is None:
                    ax2 = ax.twinx()
                    ax2.set_ylabel("Episode Length")
                target_ax = ax2
            label = tag.replace("Episode/", "").replace("Train/", "")
            linestyle = "--" if tag in secondary_tags else "-"
            (line,) = target_ax.plot(
                xs,
                ys,
                color=tag_colors[tag],
                linestyle=linestyle,
                linewidth=1.8,
                label=label,
            )
            legend_handles.append(line)
            legend_labels.append(label)

        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Normalized episode reward rate")
        ax.grid(True, alpha=0.3)
        if legend_handles:
            ax.legend(
                legend_handles,
                legend_labels,
                loc="upper left",
                fontsize=8,
                ncol=2,
                frameon=False,
            )
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _safe_run_name(self) -> str:
        run_name = str(self.runner_cfg.get("run_name", "") or "run")
        if self.log_dir is not None:
            base = os.path.basename(os.path.normpath(self.log_dir))
            if base:
                match = re.match(r"^[A-Z][a-z]{2}\d{2}_\d{2}-\d{2}-\d{2}_(.+)$", base)
                run_name = match.group(1) if match else base
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name)

    def _compare_dir(self) -> str:
        compare_dir = self.runner_cfg.get(
            "zero_sum_compare_dir", "experiments/zero_sum_compare"
        )
        return os.path.abspath(os.path.expanduser(str(compare_dir)))

    def _cfg_float(self, name: str, default: float = 0.0) -> float:
        cfg = getattr(self.env.cfg, "rewards_mappo", None)
        return float(getattr(cfg, name, default)) if cfg is not None else default

    def _last_window_mean(self, tag_candidates, window: int) -> float:
        for tag in tag_candidates:
            points = self.scalar_history.get(tag, [])
            if not points:
                continue
            points = sorted(points, key=lambda item: item[0])
            values = [float(value) for _, value in points[-window:]]
            values = [value for value in values if math.isfinite(value)]
            if values:
                return sum(values) / len(values)
        return float("nan")

    def _last_window_std(self, tag_candidates, window: int) -> float:
        for tag in tag_candidates:
            points = self.scalar_history.get(tag, [])
            if not points:
                continue
            points = sorted(points, key=lambda item: item[0])
            values = [float(value) for _, value in points[-window:]]
            values = [value for value in values if math.isfinite(value)]
            if len(values) >= 2:
                return statistics.pstdev(values)
            if values:
                return 0.0
        return float("nan")

    def _series_for_tags(self, tag_candidates):
        for tag in tag_candidates:
            points = self.scalar_history.get(tag, [])
            if points:
                return sorted(points, key=lambda item: item[0])
        return []

    def _t90_from_series(self, target: float) -> float:
        if not math.isfinite(target):
            return float("nan")
        threshold = 0.9 * target
        series = self._series_for_tags(
            [
                "MAPPO/Train/mean_joint_episode_reward",
                "MAPPO/Train/mean_joint_reward",
                "Train/mean_reward",
            ]
        )
        for iteration, value in series:
            value = float(value)
            if math.isfinite(value) and value >= threshold:
                return float(iteration)
        return float("nan")

    def _format_csv_value(self, value) -> str:
        if isinstance(value, float):
            if math.isnan(value):
                return ""
            return f"{value:.8g}"
        return str(value)

    def _read_csv_rows(self, path: str):
        if not os.path.exists(path):
            return []
        with open(path, "r", newline="") as f:
            return list(csv.DictReader(f))

    def _write_csv_rows(self, path: str, fieldnames, rows) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: self._format_csv_value(row.get(key, "")) for key in fieldnames})

    def _export_scalar_history_csv(self) -> None:
        if self.log_dir is None or not self.scalar_history:
            return
        path = os.path.join(self.log_dir, "scalar_history.csv")
        rows = []
        for tag, points in sorted(self.scalar_history.items()):
            for iteration, value in points:
                rows.append({"tag": tag, "iteration": iteration, "value": float(value)})
        self._write_csv_rows(path, ["tag", "iteration", "value"], rows)

    def _run_curve_rows(self, run_id: str):
        joint = dict(
            self._series_for_tags(
                [
                    "MAPPO/Train/mean_joint_episode_reward",
                    "MAPPO/Train/mean_joint_reward",
                    "Train/mean_reward",
                ]
            )
        )
        reward = dict(self._series_for_tags(["Train/mean_reward"]))
        ep_len = dict(self._series_for_tags(["Train/mean_episode_length"]))
        done = dict(self._series_for_tags(["MAPPO/Train/mean_done_rate"]))
        shared = dict(self._series_for_tags(["MAPPO/Global/rew_shared", "Episode/rew_shared"]))
        swing_role = dict(self._series_for_tags(["MAPPO/Swing/rew_swing_role", "Episode/rew_swing_role"]))
        stance_role = dict(self._series_for_tags(["MAPPO/Stance/rew_stance_role", "Episode/rew_stance_role"]))
        s_prog_bar = dict(self._series_for_tags(["MAPPO/Global/rew_s_prog_bar", "Episode/rew_s_prog_bar"]))
        s_pose_bar = dict(self._series_for_tags(["MAPPO/Global/rew_s_pose_bar", "Episode/rew_s_pose_bar"]))
        q_prog = dict(self._series_for_tags(["MAPPO/Global/rew_q_prog", "Episode/rew_q_prog"]))
        q_pose = dict(self._series_for_tags(["MAPPO/Global/rew_q_pose", "Episode/rew_q_pose"]))
        raw_q = dict(self._series_for_tags(["MAPPO/Global/rew_raw_q", "Episode/rew_raw_q"]))
        q_t = dict(self._series_for_tags(["MAPPO/Global/rew_q_t", "Episode/rew_q_t"]))
        q_abs = dict(self._series_for_tags(["MAPPO/Global/rew_q_abs", "Episode/rew_q_abs"]))
        q_clip_frac = dict(self._series_for_tags(["MAPPO/Global/rew_q_clip_frac", "Episode/rew_q_clip_frac"]))
        stance_q_contribution = dict(self._series_for_tags(["MAPPO/Stance/rew_stance_q_contribution", "Episode/rew_stance_q_contribution"]))
        swing_q_contribution = dict(self._series_for_tags(["MAPPO/Swing/rew_swing_q_contribution", "Episode/rew_swing_q_contribution"]))
        allocated_q_sum = dict(self._series_for_tags(["MAPPO/Global/rew_allocated_q_sum", "Episode/rew_allocated_q_sum"]))
        swing_agent = dict(self._series_for_tags(["MAPPO/Swing/rew_swing_agent", "Episode/rew_swing_agent", "MAPPO/Train/mean_swing_episode_reward"]))
        stance_agent = dict(self._series_for_tags(["MAPPO/Stance/rew_stance_agent", "Episode/rew_stance_agent", "MAPPO/Train/mean_stance_episode_reward"]))
        pitch = dict(self._series_for_tags(["MAPPO/Global/rew_pitch", "Episode/rew_pitch"]))
        orientation = dict(self._series_for_tags(["MAPPO/Global/rew_orientation", "Episode/rew_orientation"]))
        adv_sum = dict(self._series_for_tags(["MAPPO/Global/rew_adv_sum", "Episode/rew_adv_sum"]))
        role_gap = dict(self._series_for_tags(["MAPPO/Global/rew_role_gap", "Episode/rew_role_gap"]))
        iterations = sorted(
            set(joint) | set(reward) | set(ep_len) | set(done) | set(shared)
            | set(swing_role) | set(stance_role) | set(s_prog_bar) | set(s_pose_bar) | set(q_prog) | set(q_pose) | set(raw_q) | set(q_t) | set(q_abs) | set(q_clip_frac) | set(stance_q_contribution) | set(swing_q_contribution) | set(allocated_q_sum) | set(swing_agent) | set(stance_agent) | set(pitch) | set(orientation) | set(adv_sum) | set(role_gap)
        )
        q_cfg = getattr(self.env.cfg, "rewards_mappo", None)
        allocation = allocation_constants(
            getattr(q_cfg, "q_stance_coef", 1.0),
            getattr(q_cfg, "q_swing_coef", -1.0),
        )
        group_name = str(
            getattr(q_cfg, "reward_allocation_group", "proposed_zero_sum")
        )
        rows = []
        for iteration in iterations:
            rows.append(
                {
                    "run": run_id,
                    "iteration": int(iteration),
                    "group_name": group_name,
                    **allocation,
                    "mean_joint_reward": float(joint.get(iteration, float("nan"))),
                    "mean_reward": float(reward.get(iteration, float("nan"))),
                    "episode_length": float(ep_len.get(iteration, float("nan"))),
                    "done_rate": float(done.get(iteration, float("nan"))),
                    "shared": float(shared.get(iteration, float("nan"))),
                    "swing_role": float(swing_role.get(iteration, float("nan"))),
                    "stance_role": float(stance_role.get(iteration, float("nan"))),
                    "s_prog_bar": float(s_prog_bar.get(iteration, float("nan"))),
                    "s_pose_bar": float(s_pose_bar.get(iteration, float("nan"))),
                    "q_prog": float(q_prog.get(iteration, float("nan"))),
                    "q_pose": float(q_pose.get(iteration, float("nan"))),
                    "raw_q": float(raw_q.get(iteration, float("nan"))),
                    "q_t": float(q_t.get(iteration, float("nan"))),
                    "q_abs": float(q_abs.get(iteration, float("nan"))),
                    "q_clip_frac": float(q_clip_frac.get(iteration, float("nan"))),
                    "stance_q_contribution": float(stance_q_contribution.get(iteration, float("nan"))),
                    "swing_q_contribution": float(swing_q_contribution.get(iteration, float("nan"))),
                    "allocated_q_sum": float(allocated_q_sum.get(iteration, float("nan"))),
                    "swing_agent": float(swing_agent.get(iteration, float("nan"))),
                    "stance_agent": float(stance_agent.get(iteration, float("nan"))),
                    "pitch": float(pitch.get(iteration, float("nan"))),
                    "orientation": float(orientation.get(iteration, float("nan"))),
                    "adv_sum": float(adv_sum.get(iteration, float("nan"))),
                    "role_gap": float(role_gap.get(iteration, float("nan"))),
                }
            )
        return rows

    def _summary_row(self, run_id: str, baseline_target: float) -> Dict[str, object]:
        window = int(self.runner_cfg.get("final_metric_window", 300))
        window = max(window, 1)
        row = {
            "run": run_id,
            "log_dir": self.log_dir or "",
            "group_name": str(
                getattr(
                    getattr(self.env.cfg, "rewards_mappo", None),
                    "reward_allocation_group",
                    "proposed_zero_sum",
                )
            ),
            "q_stance_coef": self._cfg_float("q_stance_coef", 1.0),
            "q_swing_coef": self._cfg_float("q_swing_coef", -1.0),
            "allocation_sum": self._cfg_float("q_stance_coef", 1.0)
            + self._cfg_float("q_swing_coef", -1.0),
            "allocation_gap": self._cfg_float("q_stance_coef", 1.0)
            - self._cfg_float("q_swing_coef", -1.0),
            "abs_allocation_strength": abs(
                self._cfg_float("q_stance_coef", 1.0)
            )
            + abs(self._cfg_float("q_swing_coef", -1.0)),
            "lambda_c": self._cfg_float("lambda_c", 1.0),
            "q_prog_scale": self._cfg_float("q_prog_scale", 0.0),
            "q_pose_scale": self._cfg_float("q_pose_scale", 0.0),
            "adv_q_scale": self._cfg_float("adv_q_scale", 0.0),
            "kappa": self._cfg_float("kappa", 0.0),
            "q_clip": self._cfg_float("q_clip", 0.0),
            "zero_sum_warmup_iter": self._cfg_float("zero_sum_warmup_iter", 0.0),
            "zero_sum_ramp_end_iter": self._cfg_float("zero_sum_ramp_end_iter", 0.0),
            "alpha1": self._cfg_float("alpha1", 0.0),
            "w_pose_orientation": self._cfg_float("w_pose_orientation", 1.0),
            "w_pose_angvel": self._cfg_float("w_pose_angvel", 0.0),
            "w_pose_height": self._cfg_float("w_pose_height", 1.0),
            "final_window": float(window),
            "final_mean_joint_reward": self._last_window_mean(
                [
                    "MAPPO/Train/mean_joint_episode_reward",
                    "MAPPO/Train/mean_joint_reward",
                    "Train/mean_reward",
                ],
                window,
            ),
            "final_episode_length": self._last_window_mean(["Train/mean_episode_length"], window),
            "final_done_rate": self._last_window_mean(["MAPPO/Train/mean_done_rate"], window),
            "shared_mean": self._last_window_mean(
                ["MAPPO/Global/rew_shared", "Episode/rew_shared"], window
            ),
            "swing_role_mean": self._last_window_mean(
                ["MAPPO/Swing/rew_swing_role", "Episode/rew_swing_role"], window
            ),
            "stance_role_mean": self._last_window_mean(
                ["MAPPO/Stance/rew_stance_role", "Episode/rew_stance_role"], window
            ),
            "s_prog_bar_mean": self._last_window_mean(
                ["MAPPO/Global/rew_s_prog_bar", "Episode/rew_s_prog_bar"], window
            ),
            "s_pose_bar_mean": self._last_window_mean(
                ["MAPPO/Global/rew_s_pose_bar", "Episode/rew_s_pose_bar"], window
            ),
            "final_tracking_lin_vel": self._last_window_mean(
                ["MAPPO/Stance/rew_tracking_lin_vel", "Episode/rew_tracking_lin_vel"],
                window,
            ),
            "final_forward_progress": self._last_window_mean(
                ["MAPPO/Stance/rew_forward_progress", "Episode/rew_forward_progress"],
                window,
            ),
            "final_swing_step_progress": self._last_window_mean(
                ["MAPPO/Swing/rew_swing_step_progress", "Episode/rew_swing_step_progress"],
                window,
            ),
            "final_swing_clearance": self._last_window_mean(
                ["MAPPO/Swing/rew_swing_clearance", "Episode/rew_swing_clearance"],
                window,
            ),
            "final_action_rate": self._last_window_mean(
                ["MAPPO/Global/rew_action_rate", "Episode/rew_action_rate"],
                window,
            ),
            "final_torques": self._last_window_mean(
                ["MAPPO/Global/rew_torques", "Episode/rew_torques"],
                window,
            ),
            "final_ang_vel_xy": self._last_window_mean(
                ["MAPPO/Stance/rew_ang_vel_xy", "Episode/rew_ang_vel_xy"],
                window,
            ),
            "q_prog_mean": self._last_window_mean(
                ["MAPPO/Global/rew_q_prog", "Episode/rew_q_prog"], window
            ),
            "q_pose_mean": self._last_window_mean(
                ["MAPPO/Global/rew_q_pose", "Episode/rew_q_pose"], window
            ),
            "raw_q_mean": self._last_window_mean(
                ["MAPPO/Global/rew_raw_q", "Episode/rew_raw_q"], window
            ),
            "q_mean": self._last_window_mean(
                ["MAPPO/Global/rew_q_t", "Episode/rew_q_t"], window
            ),
            "q_abs_mean": self._last_window_mean(
                ["MAPPO/Global/rew_q_abs", "Episode/rew_q_abs"], window
            ),
            "q_std": self._last_window_std(
                ["MAPPO/Global/rew_q_t", "Episode/rew_q_t"], window
            ),
            "q_clip_frac_mean": self._last_window_mean(
                ["MAPPO/Global/rew_q_clip_frac", "Episode/rew_q_clip_frac"], window
            ),
            "stance_q_contribution_mean": self._last_window_mean(
                ["MAPPO/Stance/rew_stance_q_contribution", "Episode/rew_stance_q_contribution"], window
            ),
            "swing_q_contribution_mean": self._last_window_mean(
                ["MAPPO/Swing/rew_swing_q_contribution", "Episode/rew_swing_q_contribution"], window
            ),
            "allocated_q_sum_mean": self._last_window_mean(
                ["MAPPO/Global/rew_allocated_q_sum", "Episode/rew_allocated_q_sum"], window
            ),
            "swing_agent_mean": self._last_window_mean(
                ["MAPPO/Swing/rew_swing_agent", "Episode/rew_swing_agent", "MAPPO/Train/mean_swing_episode_reward"], window
            ),
            "stance_agent_mean": self._last_window_mean(
                ["MAPPO/Stance/rew_stance_agent", "Episode/rew_stance_agent", "MAPPO/Train/mean_stance_episode_reward"], window
            ),
            "pitch_mean": self._last_window_mean(
                ["MAPPO/Global/rew_pitch", "Episode/rew_pitch"], window
            ),
            "orientation_mean": self._last_window_mean(
                ["MAPPO/Global/rew_orientation", "Episode/rew_orientation"], window
            ),
            "adv_sum_mean": self._last_window_mean(
                ["MAPPO/Global/rew_adv_sum", "Episode/rew_adv_sum"], window
            ),
            "role_reward_gap": self._last_window_mean(
                ["MAPPO/Global/rew_role_gap", "Episode/rew_role_gap"], window
            ),
        }
        row["T90_vs_baseline"] = self._t90_from_series(baseline_target)
        if math.isfinite(baseline_target) and baseline_target != 0.0:
            row["final_reward_ratio_vs_baseline"] = row["final_mean_joint_reward"] / baseline_target
        else:
            row["final_reward_ratio_vs_baseline"] = float("nan")
        return row

    def _find_baseline_target(self, existing_rows) -> float:
        candidates = []
        for row in existing_rows:
            try:
                adv_q = float(row.get("adv_q_scale", "nan"))
                reward = float(row.get("final_mean_joint_reward", "nan"))
            except ValueError:
                continue
            name = row.get("run", "").lower()
            # Method names such as ``zero_sum_q0015`` also contain ``q0``.
            # Treating that substring as a baseline marker pairs later runs
            # with the wrong denominator and convergence target.
            is_baseline = abs(adv_q) < 1e-12 or "baseline" in name
            if is_baseline and math.isfinite(reward):
                candidates.append(reward)
        if candidates:
            return candidates[-1]
        return float("nan")

    def _write_summary_markdown(self, path: str, rows) -> None:
        columns = [
            "run",
            "group_name",
            "q_stance_coef",
            "q_swing_coef",
            "allocation_sum",
            "abs_allocation_strength",
            "adv_q_scale",
            "kappa",
            "T90_vs_baseline",
            "final_reward_ratio_vs_baseline",
            "final_mean_joint_reward",
            "final_done_rate",
            "shared_mean",
            "swing_role_mean",
            "stance_role_mean",
            "s_prog_bar_mean",
            "s_pose_bar_mean",
            "final_tracking_lin_vel",
            "final_swing_clearance",
            "q_mean",
            "q_abs_mean",
            "q_std",
            "q_clip_frac_mean",
            "stance_q_contribution_mean",
            "swing_q_contribution_mean",
            "allocated_q_sum_mean",
            "swing_agent_mean",
            "stance_agent_mean",
            "pitch_mean",
            "orientation_mean",
            "adv_sum_mean",
        ]
        lines = []
        lines.append("# Zero-sum MAPPO comparison")
        lines.append("")
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
        for row in rows:
            values = [self._format_csv_value(row.get(column, "")) for column in columns]
            lines.append("| " + " | ".join(values) + " |")
        lines.append("")
        lines.append("Allocation diagnostics report the actual allocated q sum; non-zero-sum groups are not expected to have adv_sum_mean close to zero.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")

    def _export_convergence_compare_plot(self, path: str, curve_rows) -> None:
        if plt is None or not curve_rows:
            return
        grouped = {}
        for row in curve_rows:
            run = row.get("run", "run")
            try:
                iteration = int(float(row.get("iteration", "nan")))
                value = float(row.get("mean_joint_reward", "nan"))
            except ValueError:
                continue
            if math.isfinite(value):
                grouped.setdefault(run, []).append((iteration, value))
        if not grouped:
            return
        fig, ax = plt.subplots(figsize=(16, 9))
        for run, points in sorted(grouped.items()):
            points = sorted(points)
            xs = [item[0] for item in points]
            ys = [item[1] for item in points]
            label = re.sub(r"^[A-Z][a-z]{2}\d{2}_\d{2}-\d{2}-\d{2}_", "", run)
            ax.plot(xs, ys, linewidth=1.8, label=label)
        ax.set_title("Zero-sum MAPPO convergence comparison")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Mean joint reward")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)

    def _export_zero_sum_terms_plot(self, path: str) -> None:
        if plt is None or not self.scalar_history:
            return
        plot_specs = [
            ("MAPPO/Swing/rew_swing_role", "Episode/rew_swing_role", "swing_role"),
            ("MAPPO/Stance/rew_stance_role", "Episode/rew_stance_role", "stance_role"),
            ("MAPPO/Global/rew_s_prog_bar", "Episode/rew_s_prog_bar", "s_prog_bar"),
            ("MAPPO/Global/rew_s_pose_bar", "Episode/rew_s_pose_bar", "s_pose_bar"),
            ("MAPPO/Global/rew_q_t", "Episode/rew_q_t", "q_t"),
            ("MAPPO/Global/rew_q_abs", "Episode/rew_q_abs", "abs_q_t"),
            ("MAPPO/Global/rew_q_clip_frac", "Episode/rew_q_clip_frac", "q_clip_frac"),
            ("MAPPO/Swing/rew_swing_agent", "Episode/rew_swing_agent", "swing_agent"),
            ("MAPPO/Stance/rew_stance_agent", "Episode/rew_stance_agent", "stance_agent"),
            ("MAPPO/Global/rew_pitch", "Episode/rew_pitch", "pitch"),
            ("MAPPO/Global/rew_orientation", "Episode/rew_orientation", "orientation"),
            ("MAPPO/Global/rew_q_prog", "Episode/rew_q_prog", "q_prog"),
            ("MAPPO/Global/rew_q_pose", "Episode/rew_q_pose", "q_pose"),
            ("MAPPO/Global/rew_raw_q", "Episode/rew_raw_q", "raw_q"),
            ("MAPPO/Stance/rew_stance_q_contribution", "Episode/rew_stance_q_contribution", "stance_q_contribution"),
            ("MAPPO/Swing/rew_swing_q_contribution", "Episode/rew_swing_q_contribution", "swing_q_contribution"),
            ("MAPPO/Global/rew_allocated_q_sum", "Episode/rew_allocated_q_sum", "allocated_q_sum"),
            ("MAPPO/Global/rew_adv_sum", "Episode/rew_adv_sum", "adv_sum"),
            ("MAPPO/Global/rew_role_gap", "Episode/rew_role_gap", "role_gap"),
        ]
        series = []
        for primary_tag, fallback_tag, label in plot_specs:
            points = self._series_for_tags([primary_tag, fallback_tag])
            if points:
                series.append((label, points))
        if not series:
            return

        fig, ax = plt.subplots(figsize=(16, 9))
        for label, points in series:
            xs = [item[0] for item in points]
            ys = [item[1] for item in points]
            linestyle = "--" if label in {"adv_sum", "role_gap", "s_prog_bar", "s_pose_bar"} else "-"
            linewidth = 2.0 if label in {"abs_q_t", "q_t", "s_prog_bar", "s_pose_bar"} else 1.8
            ax.plot(xs, ys, linewidth=linewidth, linestyle=linestyle, label=label)
        ax.set_title("Zero-sum reward terms")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Episode-average value")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, frameon=False, ncol=2)
        fig.tight_layout()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)

    def _export_zero_sum_compare_artifacts(self) -> None:
        if self.log_dir is None or not self.scalar_history:
            return
        self._export_scalar_history_csv()
        compare_dir = self._compare_dir()
        os.makedirs(compare_dir, exist_ok=True)
        run_id = self._safe_run_name()

        curves_path = os.path.join(compare_dir, "curves.csv")
        curve_fields = [
            "run",
            "iteration",
            "group_name",
            "q_stance_coef",
            "q_swing_coef",
            "allocation_sum",
            "allocation_gap",
            "abs_allocation_strength",
            "mean_joint_reward",
            "mean_reward",
            "episode_length",
            "done_rate",
            "shared",
            "swing_role",
            "stance_role",
            "s_prog_bar",
            "s_pose_bar",
            "q_prog",
            "q_pose",
            "raw_q",
            "q_t",
            "q_abs",
            "q_clip_frac",
            "stance_q_contribution",
            "swing_q_contribution",
            "allocated_q_sum",
            "swing_agent",
            "stance_agent",
            "pitch",
            "orientation",
            "adv_sum",
            "role_gap",
        ]
        curve_rows = [row for row in self._read_csv_rows(curves_path) if row.get("run") != run_id]
        curve_rows.extend(self._run_curve_rows(run_id))
        self._write_csv_rows(curves_path, curve_fields, curve_rows)

        summary_path = os.path.join(compare_dir, "summary.csv")
        summary_fields = [
            "run",
            "log_dir",
            "group_name",
            "q_stance_coef",
            "q_swing_coef",
            "allocation_sum",
            "allocation_gap",
            "abs_allocation_strength",
            "lambda_c",
            "q_prog_scale",
            "q_pose_scale",
            "adv_q_scale",
            "kappa",
            "q_clip",
            "zero_sum_warmup_iter",
            "zero_sum_ramp_end_iter",
            "alpha1",
            "w_pose_orientation",
            "w_pose_angvel",
            "w_pose_height",
            "final_window",
            "T90_vs_baseline",
            "final_reward_ratio_vs_baseline",
            "final_mean_joint_reward",
            "final_episode_length",
            "final_done_rate",
            "shared_mean",
            "swing_role_mean",
            "stance_role_mean",
            "s_prog_bar_mean",
            "s_pose_bar_mean",
            "final_tracking_lin_vel",
            "final_forward_progress",
            "final_swing_step_progress",
            "final_swing_clearance",
            "final_action_rate",
            "final_torques",
            "final_ang_vel_xy",
            "q_prog_mean",
            "q_pose_mean",
            "raw_q_mean",
            "q_mean",
            "q_abs_mean",
            "q_std",
            "q_clip_frac_mean",
            "stance_q_contribution_mean",
            "swing_q_contribution_mean",
            "allocated_q_sum_mean",
            "swing_agent_mean",
            "stance_agent_mean",
            "pitch_mean",
            "orientation_mean",
            "adv_sum_mean",
            "role_reward_gap",
        ]
        old_summary_rows = [row for row in self._read_csv_rows(summary_path) if row.get("run") != run_id]
        baseline_target = self._find_baseline_target(old_summary_rows)
        new_row = self._summary_row(run_id, baseline_target)
        summary_rows = old_summary_rows + [new_row]
        if not math.isfinite(baseline_target):
            baseline_target = self._find_baseline_target(summary_rows)
        if math.isfinite(baseline_target):
            refreshed_rows = []
            for row in summary_rows:
                if row.get("run") == run_id:
                    row = self._summary_row(run_id, baseline_target)
                else:
                    try:
                        reward = float(row.get("final_mean_joint_reward", "nan"))
                    except ValueError:
                        reward = float("nan")
                    if math.isfinite(reward) and baseline_target != 0.0:
                        row["final_reward_ratio_vs_baseline"] = reward / baseline_target
                refreshed_rows.append(row)
            summary_rows = refreshed_rows
        self._write_csv_rows(summary_path, summary_fields, summary_rows)
        self._write_summary_markdown(os.path.join(compare_dir, "summary.md"), summary_rows)
        self._export_convergence_compare_plot(
            os.path.join(compare_dir, "convergence_compare.png"), curve_rows
        )
        self._export_zero_sum_terms_plot(
            os.path.join(compare_dir, "zero_sum_terms.png")
        )
        print(f"Zero-sum comparison artifacts written to: {compare_dir}")

    def _mean_policy_std(self) -> float:
        actor_critic = self.alg.actor_critic
        std_values = []
        for attr_name in ("swing_log_std", "stance_log_std"):
            log_std = getattr(actor_critic, attr_name, None)
            if log_std is None:
                continue
            std_values.append(torch.exp(log_std.detach()).mean())
        if not std_values:
            return 0.0
        return torch.stack(std_values).mean().item()

    def _log_iteration(
        self,
        iteration: int,
        losses: Dict[str, float],
        reward_sums: Dict[str, torch.Tensor],
        episode_stats: Dict[str, float],
        episode_term_stats: Dict[str, object],
        mean_done_rate: float,
        collection_time: float,
        learning_time: float,
    ) -> None:
        episode_means = self._finalize_episode_stats(episode_stats)
        episode_term_means = self._finalize_episode_term_stats(episode_term_stats)
        elapsed = collection_time + learning_time
        num_steps = self.num_steps_per_env * self.env.num_envs
        total_fps = int(num_steps / max(elapsed, 1e-9))

        # Keep PPO/rsl_rl TensorBoard groups intact:
        #   Loss/, Policy/, Perf/, Train/, Episode/
        # MAPPO-only diagnostics are kept under MAPPO/* so they remain
        # visible without mixing into PPO's main sections.
        swing_surrogate = float(losses.get("swing_actor_loss", 0.0))
        stance_surrogate = float(losses.get("stance_actor_loss", 0.0))
        mean_surrogate = 0.5 * (swing_surrogate + stance_surrogate)
        mean_entropy = 0.5 * (
            float(losses.get("swing_entropy", 0.0))
            + float(losses.get("stance_entropy", 0.0))
        )

        self._record_scalar("Loss/value_function", losses.get("critic_loss", 0.0), iteration)
        self._record_scalar("Loss/surrogate", mean_surrogate, iteration)
        self._record_scalar("Loss/entropy", mean_entropy, iteration)
        self._record_scalar("Loss/learning_rate", self.alg.learning_rate, iteration)
        self._record_scalar("Loss/kl", losses.get("kl", 0.0), iteration)

        self._record_scalar("MAPPO/Loss/swing_surrogate", swing_surrogate, iteration)
        self._record_scalar("MAPPO/Loss/stance_surrogate", stance_surrogate, iteration)
        self._record_scalar("MAPPO/Loss/swing_entropy", losses.get("swing_entropy", 0.0), iteration)
        self._record_scalar("MAPPO/Loss/stance_entropy", losses.get("stance_entropy", 0.0), iteration)

        self._record_scalar("Policy/mean_noise_std", self._mean_policy_std(), iteration)

        self._record_scalar("Perf/total_fps", total_fps, iteration)
        self._record_scalar("Perf/collection time", collection_time, iteration)
        self._record_scalar("Perf/learning_time", learning_time, iteration)

        if len(self.rewbuffer) > 0:
            mean_reward = statistics.mean(self.rewbuffer)
        else:
            mean_reward = reward_sums["joint"].item() / self.num_steps_per_env
        self._record_scalar("Train/mean_reward", mean_reward, iteration)

        for key, value in sorted(reward_sums.items()):
            self._record_scalar(
                f"MAPPO/Train/mean_{key}_reward",
                value.item() / self.num_steps_per_env,
                iteration,
            )

        if len(self.lenbuffer) > 0:
            mean_episode_length = statistics.mean(self.lenbuffer)
        else:
            mean_episode_length = episode_means.get(
                "mean_episode_length",
                self.env.episode_length_buf.float().mean().item(),
            )
        self._record_scalar("Train/mean_episode_length", mean_episode_length, iteration)
        self._record_scalar("MAPPO/Train/mean_done_rate", mean_done_rate, iteration)
        self._record_scalar("MAPPO/Train/mean_alive_rate", 1.0 - mean_done_rate, iteration)

        q_cfg = getattr(self.env.cfg, "rewards_mappo", None)
        if q_cfg is not None:
            constants = allocation_constants(
                getattr(q_cfg, "q_stance_coef", 1.0),
                getattr(q_cfg, "q_swing_coef", -1.0),
            )
            for name, value in constants.items():
                self._record_scalar(f"MAPPO/Allocation/{name}", value, iteration)

        for key, value in sorted(episode_term_means.items()):
            self._record_scalar(f"Episode/{key}", value, iteration)
            role_tag = self._mappo_role_tag(key)
            if role_tag is not None:
                self._record_scalar(role_tag, value, iteration)

        legacy_episode_aliases = {
            "rew_swing_agent": "MAPPO/Train/mean_swing_episode_reward",
            "rew_stance_agent": "MAPPO/Train/mean_stance_episode_reward",
            "rew_joint_agent": "MAPPO/Train/mean_joint_episode_reward",
        }
        for key, tag in legacy_episode_aliases.items():
            if key in episode_term_means:
                self._record_scalar(tag, episode_term_means[key], iteration)

        if iteration % max(1, self.save_interval // 5) == 0:
            log_line = (
                f"MAPPO iter {iteration} | "
                f"value={losses['critic_loss']:.4f} "
                f"surrogate={mean_surrogate:.4f} "
                f"entropy={mean_entropy:.4f} "
                f"rew_joint={reward_sums['joint'].item() / self.num_steps_per_env:.4f} "
                f"done_rate={mean_done_rate:.4f} "
                f"fps={total_fps} "
                f"mean_rew={mean_reward:.4f} "
                f"ep_len={mean_episode_length:.2f}"
            )
            print(log_line)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "swing_optimizer_state_dict": self.alg.swing_optimizer.state_dict(),
                "stance_optimizer_state_dict": self.alg.stance_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.alg.critic_optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": {},
                "learning_rate": self.alg.learning_rate,
                "controller_mode": self.alg_cfg.get("controller_mode"),
                "normalizer_state_version": 1,
                **normalizer_state(self.env),
            },
            path,
        )

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        restore_normalizers(self.env, loaded_dict)
        if load_optimizer:
            if "swing_optimizer_state_dict" in loaded_dict:
                self.alg.swing_optimizer.load_state_dict(
                    loaded_dict["swing_optimizer_state_dict"]
                )
            if "stance_optimizer_state_dict" in loaded_dict:
                self.alg.stance_optimizer.load_state_dict(
                    loaded_dict["stance_optimizer_state_dict"]
                )
            if "critic_optimizer_state_dict" in loaded_dict:
                self.alg.critic_optimizer.load_state_dict(
                    loaded_dict["critic_optimizer_state_dict"]
                )
        self.current_learning_iteration = loaded_dict.get("iter", 0)
        if load_optimizer and "learning_rate" in loaded_dict:
            self.alg.learning_rate = float(loaded_dict["learning_rate"])
            for optimizer in (self.alg.swing_optimizer, self.alg.stance_optimizer, self.alg.critic_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = self.alg.learning_rate
        self.env.current_learning_iteration = self.current_learning_iteration
        return loaded_dict.get("infos", {})

    def get_inference_policy(self, device: Optional[str] = None):
        if device is None:
            device = self.device
        self.alg.actor_critic.eval()

        def policy(obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            obs_device = {agent: tensor.to(device) for agent, tensor in obs.items()}
            with torch.no_grad():
                actions = self.alg.actor_critic.act_inference(obs_device)
            return actions

        return policy

    def export_policies_as_jit(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        swing = copy.deepcopy(self.alg.actor_critic.swing_actor).cpu()
        stance = copy.deepcopy(self.alg.actor_critic.stance_actor).cpu()
        torch.jit.script(swing).save(os.path.join(path, "policy_swing.pt"))
        torch.jit.script(stance).save(os.path.join(path, "policy_stance.pt"))
