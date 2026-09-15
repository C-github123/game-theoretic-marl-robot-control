"""SIM2REAL_DYNAMICS_ROBUST D1/D2/D3 experiment configurations."""

from legged_gym.envs.go2.go2_config_sim2real_safe import (
    GO2RoughCfgSim2RealSafe,
    GO2RoughCfgSim2RealSafePPO,
)


class GO2RoughCfgDynamicsRobustBase(GO2RoughCfgSim2RealSafe):
    class sim2real_safety(GO2RoughCfgSim2RealSafe.sim2real_safety):
        label = "SIM2REAL_DYNAMICS_ROBUST"
        limiter_mode = "smooth_limit"
        margin_rad = 0.02
        raw_target_penalty_scale = -0.25
        dynamic_metric_reaction_time_s = 0.02
        dynamic_metric_braking_accel_rad_s2 = 150.0
        dynamic_penalty_proximity_band_rad = 0.30
        dynamic_joint_safety_penalty_scale = 0.0

    class rewards(GO2RoughCfgSim2RealSafe.rewards):
        class scales(GO2RoughCfgSim2RealSafe.rewards.scales):
            raw_target_violation = -0.25
            joint_limit_proximity = -0.20
            dynamic_joint_safety = 0.0

        class mappo_roles(GO2RoughCfgSim2RealSafe.rewards.mappo_roles):
            both = GO2RoughCfgSim2RealSafe.rewards.mappo_roles.both + [
                "dynamic_joint_safety",
            ]

        class mappo_logging_roles(
            GO2RoughCfgSim2RealSafe.rewards.mappo_logging_roles
        ):
            global_terms = (
                GO2RoughCfgSim2RealSafe.rewards.mappo_logging_roles.global_terms
                + ["dynamic_joint_safety"]
            )

    class domain_rand(GO2RoughCfgSim2RealSafe.domain_rand):
        # Existing Candidate-B randomization remains active.
        randomize_friction = True
        friction_range = [0.5, 1.25]
        randomize_base_mass = False
        push_robots = True
        push_interval_s = 15
        max_push_vel_xy = 1.0

        # New randomization is enabled only in D2/D3.
        dynamics_robust_randomization = False
        motor_strength_range = [0.90, 1.05]
        kp_scale_range = [0.90, 1.10]
        kd_scale_range = [0.80, 1.20]
        joint_damping_range = [0.00, 0.15]
        joint_friction_range = [0.00, 0.25]
        robust_ground_friction_range = [0.40, 1.25]
        robust_added_mass_range = [-0.50, 0.50]
        base_com_offset_range = [
            [-0.010, 0.010],
            [-0.010, 0.010],
            [-0.005, 0.005],
        ]
        control_latency_steps = [0, 1]


class GO2RoughCfgDynamicsRobustD1(GO2RoughCfgDynamicsRobustBase):
    class sim2real_safety(GO2RoughCfgDynamicsRobustBase.sim2real_safety):
        experiment_variant = "D1"
        dynamic_joint_safety_penalty_scale = -0.50

    class rewards(GO2RoughCfgDynamicsRobustBase.rewards):
        class scales(GO2RoughCfgDynamicsRobustBase.rewards.scales):
            dynamic_joint_safety = -0.50


class GO2RoughCfgDynamicsRobustD2(GO2RoughCfgDynamicsRobustBase):
    class sim2real_safety(GO2RoughCfgDynamicsRobustBase.sim2real_safety):
        experiment_variant = "D2"

    class domain_rand(GO2RoughCfgDynamicsRobustBase.domain_rand):
        dynamics_robust_randomization = True
        friction_range = [0.40, 1.25]
        randomize_base_mass = True
        added_mass_range = [-0.50, 0.50]


class GO2RoughCfgDynamicsRobustD3(GO2RoughCfgDynamicsRobustD2):
    class sim2real_safety(GO2RoughCfgDynamicsRobustD2.sim2real_safety):
        experiment_variant = "D3"
        dynamic_joint_safety_penalty_scale = -0.50

    class rewards(GO2RoughCfgDynamicsRobustD2.rewards):
        class scales(GO2RoughCfgDynamicsRobustD2.rewards.scales):
            dynamic_joint_safety = -0.50


class GO2RoughCfgDynamicsRobustPPO(GO2RoughCfgSim2RealSafePPO):
    class algorithm(GO2RoughCfgSim2RealSafePPO.algorithm):
        learning_rate = 3.0e-5
        schedule = "fixed"
        inactive_role_regularization_coef = 0.0

    class runner(GO2RoughCfgSim2RealSafePPO.runner):
        experiment_name = "rough_go2_mappo_sim2real_dynamics_robust"
        run_name = "SIM2REAL_DYNAMICS_ROBUST"
        max_iterations = 300
        save_interval = 100
        save_completed_iterations = True
        plot_interval = 100
        final_metric_window = 100
        resume = False
