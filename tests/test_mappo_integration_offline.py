import os
import sys

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rsl_rl_marl.algorithms import MAPPO
from rsl_rl_marl.modules import MultiAgentActorCritic
from rsl_rl_marl.storage import MultiAgentRolloutStorage
from rsl_rl_marl.storage.multi_agent_rollout_storage import MultiAgentTransition
from rsl_rl_marl.utils import route_actions_by_leg


def test_action_routing_by_leg():
    swing = torch.zeros(2, 12)
    stance = torch.full((2, 12), 2.0)
    dof_leg_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    stance_weight = torch.tensor(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0, 1.0],
        ]
    )

    routed = route_actions_by_leg(swing, stance, stance_weight, dof_leg_ids)

    expected_env0 = torch.tensor([2, 2, 2, 0, 0, 0, 0, 0, 0, 2, 2, 2]).float()
    expected_env1 = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 0, 2, 2, 2]).float()
    assert torch.allclose(routed[0], expected_env0)
    assert torch.allclose(routed[1], expected_env1)
    print("PASS  route_actions_by_leg routes and blends by canonical leg")


def test_multi_agent_actor_critic_shapes():
    model = MultiAgentActorCritic(
        num_actor_obs=54,
        num_critic_obs=54,
        num_actions=12,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
    )
    obs = {"swing": torch.randn(5, 54), "stance": torch.randn(5, 54)}
    critic_obs = torch.randn(5, 54)

    actions, log_probs = model.act(obs)
    values = model.evaluate(critic_obs)

    assert actions["swing"].shape == (5, 12)
    assert actions["stance"].shape == (5, 12)
    assert log_probs["swing"].shape == (5, 1)
    assert log_probs["stance"].shape == (5, 1)
    assert values["swing"].shape == (5, 1)
    assert values["stance"].shape == (5, 1)
    assert model.evaluate(critic_obs, agent="swing").shape == (5, 1)
    assert model.evaluate(critic_obs, agent="stance").shape == (5, 1)
    print("PASS  MultiAgentActorCritic action/log_prob/value shapes")


def test_storage_returns_are_per_agent():
    storage = MultiAgentRolloutStorage(
        num_envs=2,
        num_transitions_per_env=3,
        actor_obs_shape=[54],
        critic_obs_shape=[54],
        action_shape=[12],
        device="cpu",
    )

    for step in range(3):
        transition = MultiAgentTransition(
            obs={"swing": torch.zeros(2, 54), "stance": torch.zeros(2, 54)},
            critic_obs=torch.zeros(2, 54),
            actions={"swing": torch.zeros(2, 12), "stance": torch.zeros(2, 12)},
            log_probs={"swing": torch.zeros(2, 1), "stance": torch.zeros(2, 1)},
            values={"swing": torch.zeros(2, 1), "stance": torch.zeros(2, 1)},
            rewards={
                "swing": torch.full((2, 1), float(step + 1)),
                "stance": torch.full((2, 1), float(10 * (step + 1))),
            },
            dones=torch.zeros(2, 1),
        )
        storage.add_transitions(transition)

    storage.compute_returns(
        last_values={"swing": torch.zeros(2, 1), "stance": torch.zeros(2, 1)},
        gamma=1.0,
        lam=1.0,
    )
    assert not torch.allclose(storage.returns["swing"], storage.returns["stance"])
    assert storage.returns["swing"][0, 0].item() == 6.0
    assert storage.returns["stance"][0, 0].item() == 60.0
    print("PASS  storage computes separate GAE/returns per reward stream")


def test_mappo_update_smoke():
    torch.manual_seed(0)
    model = MultiAgentActorCritic(
        num_actor_obs=54,
        num_critic_obs=54,
        num_actions=12,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
    )
    alg = MAPPO(
        model,
        num_learning_epochs=2,
        num_mini_batches=2,
        learning_rate=1e-3,
        device="cpu",
        schedule="fixed",
    )
    alg.init_storage(
        num_envs=4,
        num_transitions_per_env=4,
        actor_obs_shape=[54],
        critic_obs_shape=[54],
        action_shape=[12],
    )

    for _ in range(4):
        obs = {"swing": torch.randn(4, 54), "stance": torch.randn(4, 54)}
        critic_obs = torch.randn(4, 54)
        alg.act(obs, critic_obs)
        rewards = {
            "swing": torch.randn(4),
            "stance": torch.randn(4),
        }
        alg.process_env_step(rewards, torch.zeros(4), {})

    alg.compute_returns(torch.randn(4, 54))
    losses = alg.update()

    for key in (
        "swing_actor_loss",
        "stance_actor_loss",
        "critic_loss",
        "swing_entropy",
        "stance_entropy",
    ):
        assert key in losses
        assert torch.isfinite(torch.tensor(losses[key]))
    print("PASS  MAPPO update runs one full offline optimization cycle")


if __name__ == "__main__":
    test_action_routing_by_leg()
    test_multi_agent_actor_critic_shapes()
    test_storage_returns_are_per_agent()
    test_mappo_update_smoke()
    print("\nAll offline MAPPO tests passed.")
