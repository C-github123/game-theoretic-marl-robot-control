#!/usr/bin/env python3
"""Real Isaac Gym + GPU PhysX smoke test for the Go2 MASQ-style baseline."""

from __future__ import annotations

import copy
import os
import tempfile

import isaacgym  # noqa: F401 - Isaac Gym must be imported before torch
import torch

from legged_gym.envs import *  # noqa: F401,F403 - registers tasks
from legged_gym.utils import class_to_dict, get_args, task_registry
from rsl_rl_marl.runners import MASQOnPolicyRunner


AGENTS = ("FL", "FR", "RL", "RR")


def _assert_fairness_config(env_cfg, train_cfg):
    mappo_env_cfg, mappo_train_cfg = task_registry.get_cfgs(name="go2_mappo")
    for section in ("terrain", "commands", "domain_rand", "control"):
        assert class_to_dict(getattr(env_cfg, section)) == class_to_dict(
            getattr(mappo_env_cfg, section)
        )
    assert class_to_dict(env_cfg.rewards.scales) == class_to_dict(
        mappo_env_cfg.rewards.scales
    )
    assert env_cfg.env.episode_length_s == mappo_env_cfg.env.episode_length_s

    expected_algorithm = {
        "gamma": 0.99,
        "lam": 0.95,
        "clip_param": 0.2,
        "learning_rate": 1.0e-3,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "entropy_coef": 0.01,
        "value_loss_coef": 1.0,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    }
    for name, expected in expected_algorithm.items():
        actual = getattr(train_cfg.algorithm, name)
        assert actual == expected, (name, actual, expected)
        assert actual == getattr(mappo_train_cfg.algorithm, name)
    assert train_cfg.policy.actor_hidden_dims == [512, 256, 128]
    assert train_cfg.policy.critic_hidden_dims == [512, 256, 128]
    assert train_cfg.policy.activation == "elu"
    assert train_cfg.runner.num_steps_per_env == 24
    assert train_cfg.runner.max_iterations == 3000
    assert train_cfg.runner.experiment_name == "paper_go2_masq_3seed"
    print("same environment/reward scales as go2_mappo: PASS")
    print(f"PPO fairness hyperparameters = {expected_algorithm}")
    print("PPO/MAPPO fairness configuration: PASS")
    print("formal experiment = paper_go2_masq_3seed, iterations = 3000: PASS")


def _assert_shared_actor(model):
    module_ids = {
        agent: id(model.actor_for_leg(agent)) for agent in AGENTS
    }
    parameter_ids = {
        agent: tuple(
            id(parameter)
            for parameter in model.actor_for_leg(agent).parameters()
        )
        for agent in AGENTS
    }
    assert len(set(module_ids.values())) == 1
    assert len(set(parameter_ids.values())) == 1
    assert len({id(actor) for actor in model.actors.values()}) == 1
    for agent in AGENTS:
        print(f"{agent} actor module id = {module_ids[agent]}")
        print(f"{agent} actor parameter ids = {parameter_ids[agent]}")
    print("shared actor parameters: PASS")


def _assert_observation_contract(env, observations, critic_observations):
    for agent in AGENTS:
        assert observations[agent].shape == (env.num_envs, 58)
        print(f"{agent} actor observation shape = {list(observations[agent].shape)}")
    assert critic_observations.shape == (env.num_envs, 54)
    for agent in AGENTS[1:]:
        assert torch.allclose(
            observations[AGENTS[0]][:, :54], observations[agent][:, :54]
        )
    identity = torch.eye(4, device=env.device)
    for leg_id, agent in enumerate(AGENTS):
        expected = identity[leg_id].expand(env.num_envs, -1)
        assert torch.equal(observations[agent][:, 54:], expected)
    print("actor observation dimension = 58: PASS")
    print("global critic observation dimension = 54: PASS")
    print("shared 54D robot state + distinct 4D leg identity: PASS")


def _assert_action_contract(env, model, observations):
    with torch.no_grad():
        outputs = model.act_inference(observations)
    for agent in AGENTS:
        assert outputs[agent].shape == (env.num_envs, 3)
        print(f"{agent} output shape = {list(outputs[agent].shape)}")

    print("canonical leg to DOF mapping:")
    for agent in AGENTS:
        indices = env.canonical_leg_to_dof_indices[agent]
        names = env.canonical_leg_to_dof_names[agent]
        print(f"  {agent}: indices={list(indices)}, names={list(names)}")

    probe = torch.tensor(
        [0.125, -0.25, 0.375], dtype=torch.float, device=env.device
    ).expand(env.num_envs, -1)
    all_indices = set(range(env.num_actions))
    for agent in AGENTS:
        isolated = {
            candidate: torch.zeros(
                env.num_envs,
                env.num_agent_actions,
                dtype=torch.float,
                device=env.device,
            )
            for candidate in AGENTS
        }
        isolated[agent] = probe
        routed = env._route_actions(isolated)
        own_indices = env.canonical_leg_to_dof_indices[agent]
        other_indices = sorted(all_indices.difference(own_indices))
        assert torch.allclose(routed[:, list(own_indices)], probe)
        assert torch.count_nonzero(routed[:, other_indices]).item() == 0
        print(f"{agent} output only controls {agent} joints: PASS")

    joint_action = env._route_actions(outputs)
    assert joint_action.shape == (env.num_envs, 12)
    print(f"joint action shape = {list(joint_action.shape)}: PASS")
    return outputs


def _assert_shared_reward(env, actions):
    _, _, rewards, _, _ = env.step(actions)
    team_reward = rewards["team"]
    max_difference = torch.zeros((), device=env.device)
    for agent in AGENTS:
        assert torch.allclose(rewards[agent], team_reward)
        max_difference = torch.maximum(
            max_difference,
            torch.max(torch.abs(rewards[agent] - team_reward)),
        )
    print("r_FL == r_FR == r_RL == r_RR: PASS")
    print(f"max_shared_reward_diff = {max_difference.item():.9g}")


def _assert_checkpoint_reload(env, runner):
    observations = {
        agent: value.detach().clone()
        for agent, value in env.get_multi_agent_observations().items()
    }
    critic_observations = env.get_global_observations().detach().clone()
    runner.alg.actor_critic.eval()
    with torch.no_grad():
        expected_actions = runner.alg.actor_critic.act_inference(observations)
        expected_value = runner.alg.actor_critic.evaluate(critic_observations)

    with tempfile.TemporaryDirectory(prefix="go2_masq_smoke_") as temp_dir:
        checkpoint = os.path.join(temp_dir, "model_smoke.pt")
        runner.save(checkpoint)
        assert os.path.isfile(checkpoint)
        payload = torch.load(checkpoint, map_location=runner.device)
        required_keys = {
            "shared_actor_state_dict",
            "global_critic_state_dict",
            "shared_actor_optimizer_state_dict",
            "critic_optimizer_state_dict",
            "current_iteration",
            "training_state",
            "normalization_state",
        }
        assert required_keys.issubset(payload)
        assert payload["current_iteration"] == runner.current_learning_iteration
        assert payload["shared_actor_optimizer_state_dict"]["state"]
        assert payload["critic_optimizer_state_dict"]["state"]
        print("checkpoint save: PASS")

        reloaded = MASQOnPolicyRunner(
            env,
            copy.deepcopy(runner.cfg),
            log_dir=None,
            device=runner.device,
        )
        reloaded.load(checkpoint, load_optimizer=True)
        reloaded.alg.actor_critic.eval()
        with torch.no_grad():
            actual_actions = reloaded.alg.actor_critic.act_inference(observations)
            actual_value = reloaded.alg.actor_critic.evaluate(critic_observations)
        assert reloaded.current_learning_iteration == runner.current_learning_iteration
        assert all(
            torch.allclose(expected_actions[agent], actual_actions[agent])
            for agent in AGENTS
        )
        assert torch.allclose(expected_value, actual_value)
        print("checkpoint reload: PASS")
        print("reload deterministic action consistency: PASS")
        print("reload global critic consistency: PASS")


def smoke_test(args):
    args.task = "go2_masq"
    args.num_envs = 8 if args.num_envs is None else args.num_envs
    args.max_iterations = 1
    args.headless = True

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    _assert_fairness_config(env_cfg, train_cfg)
    env_cfg.env.num_envs = int(args.num_envs)
    train_cfg.runner.num_steps_per_env = 24
    train_cfg.runner.max_iterations = 1
    env, _ = task_registry.make_env(
        name=args.task, args=args, env_cfg=env_cfg
    )
    runner = MASQOnPolicyRunner(
        env,
        class_to_dict(train_cfg),
        log_dir=None,
        device=args.rl_device,
    )
    model = runner.alg.actor_critic

    observations = env.get_multi_agent_observations()
    critic_observations = env.get_global_observations()
    _assert_shared_actor(model)
    _assert_observation_contract(env, observations, critic_observations)
    outputs = _assert_action_contract(env, model, observations)
    _assert_shared_reward(env, outputs)

    print("running 24-step Isaac Gym rollout + one PPO update ...")
    runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
    stats = runner.alg.last_update_stats
    assert stats["actor_agents_in_update"] == AGENTS
    assert stats["actor_loss_term_count"] == 4
    assert stats["actor_grad_norm"] > 0.0
    assert stats["critic_grad_norm"] > 0.0
    assert stats["value_loss"] > 0.0
    print("shared actor backward: PASS")
    print(f"actor grad norm = {stats['actor_grad_norm']:.9g}")
    print(f"actor losses included = {list(stats['actor_agents_in_update'])}")
    print("global critic backward: PASS")
    print(f"critic grad norm = {stats['critic_grad_norm']:.9g}")
    print(f"value loss = {stats['value_loss']:.9g}")

    _assert_checkpoint_reload(env, runner)
    print("MASQ real GPU smoke test: PASS")


if __name__ == "__main__":
    smoke_test(get_args())
