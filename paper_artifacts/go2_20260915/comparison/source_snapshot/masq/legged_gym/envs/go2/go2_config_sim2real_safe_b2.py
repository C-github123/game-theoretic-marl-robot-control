"""Fixed second-round SIM2REAL_SAFE_B2 configuration."""

from legged_gym.envs.go2.go2_config_sim2real_safe import (
    GO2RoughCfgSim2RealSafe,
    GO2RoughCfgSim2RealSafePPO,
)


class GO2RoughCfgSim2RealSafeB2(GO2RoughCfgSim2RealSafe):
    class sim2real_safety(GO2RoughCfgSim2RealSafe.sim2real_safety):
        label = "SIM2REAL_SAFE_B2"
        limiter_mode = "smooth_limit"
        margin_rad = 0.05
        raw_target_penalty_scale = -0.25

    class rewards(GO2RoughCfgSim2RealSafe.rewards):
        class scales(GO2RoughCfgSim2RealSafe.rewards.scales):
            raw_target_violation = -0.25
            joint_limit_proximity = -0.20


class GO2RoughCfgSim2RealSafeB2PPO(GO2RoughCfgSim2RealSafePPO):
    class algorithm(GO2RoughCfgSim2RealSafePPO.algorithm):
        learning_rate = 3.0e-5
        schedule = "fixed"
        inactive_role_regularization_coef = 0.0

    class runner(GO2RoughCfgSim2RealSafePPO.runner):
        experiment_name = "rough_go2_mappo_sim2real_safe_b2"
        run_name = "SIM2REAL_SAFE_B2_margin005_lr3e-5_seed3"
        max_iterations = 1500
        save_interval = 250
        save_completed_iterations = True
        plot_interval = 250
