"""Independent SIM2REAL_SAFE_FINETUNE configuration for the formal Go2 MAPPO policy."""

from legged_gym.envs.go2.go2_config_mappo import (
    GO2RoughCfgMAPPO,
    GO2RoughCfgMAPPOPPO,
)


class GO2RoughCfgSim2RealSafe(GO2RoughCfgMAPPO):
    class sim2real_safety:
        label = "SIM2REAL_SAFE_FINETUNE"
        limiter_mode = "smooth_limit"
        margin_rad = 0.05
        smooth_width_rad = 0.20
        raw_target_penalty_scale = 0.0
        joint_limit_proximity_band_rad = 0.08
        actual_joint_limit_tolerance_rad = 1.0e-5

    class rewards(GO2RoughCfgMAPPO.rewards):
        class scales(GO2RoughCfgMAPPO.rewards.scales):
            # Common across A/B/C.  This is deliberately modest and only acts
            # inside the final proximity band next to the physical envelope.
            joint_limit_proximity = -0.20
            # Overridden per ablation: A=0, B/C use a modest negative scale.
            raw_target_violation = 0.0

        class mappo_roles(GO2RoughCfgMAPPO.rewards.mappo_roles):
            both = GO2RoughCfgMAPPO.rewards.mappo_roles.both + [
                "joint_limit_proximity",
                "raw_target_violation",
            ]

        class mappo_logging_roles(GO2RoughCfgMAPPO.rewards.mappo_logging_roles):
            global_terms = GO2RoughCfgMAPPO.rewards.mappo_logging_roles.global_terms + [
                "joint_limit_proximity",
                "raw_target_violation",
            ]

    class rewards_mappo(GO2RoughCfgMAPPO.rewards_mappo):
        # Exact formal checkpoint overrides from run_train_3seed.sh.
        adv_q_scale = 0.0015
        kappa = 0.20
        q_clip = 0.03
        # Fine-tuning iteration numbering restarts at zero; the source policy
        # has already completed the original warmup/ramp.
        zero_sum_warmup_iter = 0
        zero_sum_ramp_end_iter = 0


class GO2RoughCfgSim2RealSafePPO(GO2RoughCfgMAPPOPPO):
    class algorithm(GO2RoughCfgMAPPOPPO.algorithm):
        learning_rate = 1.0e-4
        # Keep the selected low fine-tune LR fixed instead of letting the
        # legacy adaptive schedule immediately raise it toward 1e-3.
        schedule = "fixed"
        inactive_role_regularization_coef = 0.0
        inactive_role_obs_start = 48
        inactive_role_obs_count = 4

    class runner(GO2RoughCfgMAPPOPPO.runner):
        experiment_name = "rough_go2_mappo_sim2real_safe"
        run_name = "SIM2REAL_SAFE_FINETUNE"
        max_iterations = 500
        save_interval = 100
        save_completed_iterations = True
        plot_interval = 50
        final_metric_window = 100
        zero_sum_compare_dir = "experiments/sim2real_safe_finetune/zero_sum_compare"
        resume = False

