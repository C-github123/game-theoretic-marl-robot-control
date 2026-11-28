from legged_gym.envs.go2.go2_config_mappo import (
    GO2RoughCfgMAPPO,
    GO2RoughCfgMAPPOPPO,
)


class GO2RoughCfgMASQ(GO2RoughCfgMAPPO):
    """Core-formulation MASQ-style four-leg cooperative MARL baseline."""

    class env(GO2RoughCfgMAPPO.env):
        # Current 54-d full robot/gait observation + 4-d fixed leg identity.
        num_local_observations = 58
        num_global_observations = 54
        num_observations = num_local_observations
        num_privileged_obs = num_global_observations
        num_actions = 12
        num_agent_actions = 3

    class rewards_mappo(GO2RoughCfgMAPPO.rewards_mappo):
        # The MASQ env directly aggregates both cooperative role components
        # into one team objective and never enters the q_t path.
        enable_q_reward = False
        enable_role_reward = True
        enable_zero_sum_reward = False
        adv_q_scale = 0.0


class GO2RoughCfgMASQPPO(GO2RoughCfgMAPPOPPO):
    runner_class_name = "MASQOnPolicyRunner"

    class policy(GO2RoughCfgMAPPOPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = "elu"

    class algorithm(GO2RoughCfgMAPPOPPO.algorithm):
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1.0e-3
        schedule = "adaptive"
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.0

    class runner(GO2RoughCfgMAPPOPPO.runner):
        policy_class_name = "MASQActorCritic"
        algorithm_class_name = "MASQ"
        experiment_name = "paper_go2_masq_3seed"
        run_name = ""
        num_steps_per_env = 24
        max_iterations = 3000
        save_interval = 50
