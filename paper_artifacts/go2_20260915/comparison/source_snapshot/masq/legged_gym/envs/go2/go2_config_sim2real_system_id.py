"""Deterministic, no-training configuration for targeted system ID."""

from legged_gym.envs.go2.go2_config_sim2real_dynamics_robust import (
    GO2RoughCfgDynamicsRobustD1,
    GO2RoughCfgDynamicsRobustPPO,
)


class GO2RoughCfgSim2RealSystemID(GO2RoughCfgDynamicsRobustD1):
    class env(GO2RoughCfgDynamicsRobustD1.env):
        episode_length_s = 21.0

    class noise(GO2RoughCfgDynamicsRobustD1.noise):
        add_noise = False

    class domain_rand(GO2RoughCfgDynamicsRobustD1.domain_rand):
        randomize_friction = False
        randomize_base_mass = False
        push_robots = False
        dynamics_robust_randomization = False

    class rewards(GO2RoughCfgDynamicsRobustD1.rewards):
        class scales(GO2RoughCfgDynamicsRobustD1.rewards.scales):
            dynamic_joint_safety = 0.0

    class sim2real_safety(GO2RoughCfgDynamicsRobustD1.sim2real_safety):
        label = "SIM2REAL_SYSTEM_ID"
        experiment_variant = "SYSTEM_ID"
        dynamic_joint_safety_penalty_scale = 0.0

    class system_id:
        # The evaluator fills one dict per vector environment before creation.
        settings = []
        deterministic_reset = True


class GO2RoughCfgSim2RealSystemIDPPO(GO2RoughCfgDynamicsRobustPPO):
    class runner(GO2RoughCfgDynamicsRobustPPO.runner):
        experiment_name = "rough_go2_mappo_sim2real_system_id"
        run_name = "SIM2REAL_SYSTEM_ID_NO_TRAINING"
        max_iterations = 0
