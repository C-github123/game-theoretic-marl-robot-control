from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO


class GO2RoughCfgMAPPO(GO2RoughCfg):
    class env(GO2RoughCfg.env):
        # Local identity-indexed actor obs:
        # base lin/ang/gravity/commands = 12, full dof pos/vel = 24,
        # last actions = 12, role mask = 4, phase = 2.
        num_local_observations = 54
        # Central critic obs uses the same 54-d full-state layout.
        num_global_observations = 54
        num_observations = num_local_observations
        num_privileged_obs = num_global_observations
        num_actions = 12

    class mappo:
        # Phase units. 0 disables smoothing. 0.04 is 20 ms for a 0.5 s gait.
        action_smoothing_phase_window = 0.04

    class commands(GO2RoughCfg.commands):
        heading_command = False
        zero_small_commands = False

        class ranges(GO2RoughCfg.commands.ranges):
            # CHANGE 1: widen the command range out of the flat zone of
            # tracking_sigma. Previous [0.10, 0.30] gave exp(-0.04/0.25) ~ 0.85
            # for standing still vs 1.0 for perfect tracking - a 4 pp gain that
            # any small adversarial pressure can swamp. It also silently
            # disabled feet_air_time (gated by ||cmd|| > 0.1, strict).
            lin_vel_x = [0.30, 0.60]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class rewards(GO2RoughCfg.rewards):
        # Explicitly restate posture constraints in the MAPPO config so
        # train_mappo.py sees them directly from GO2RoughCfgMAPPO.
        base_height_target = 0.32

        class scales(GO2RoughCfg.rewards.scales):
            # Posture constraints for suppressing the front-low/back-high pose.
            orientation = -1.0
            dynamics_balance = -1.0
            pitch = -2.0
            base_height = -10.0

            # Existing.
            gait_contact = -0.5
            # CHANGE 2: monotone forward-progress signal in `shared` so the
            # gradient toward commanded motion does not flatten at the
            # tracking sweet spot. Scale chosen to be on par with
            # tracking_lin_vel so locomotion isn't dominated by gait-timing.
            forward_progress = 0.25
            # CHANGE 3: swing-owned step-extension signal. Directly rewards
            # protraction in the commanded heading. Kills the "lift in place"
            # attractor at the source.
            swing_step_progress = 0.10

        class mappo_roles:
            # Shared Block-R terms and role-coupled collaborative terms.
            both = [
                "tracking_lin_vel",
                "tracking_ang_vel",
                "alive",
                "lin_vel_z",
                "ang_vel_xy",
                "base_height",
                "torques",
                "dof_acc",
                "dof_vel",
                "action_rate",
                "dof_pos_limits",
                "collision",
                "dynamics_balance",
                "orientation",
                "pitch",
                "contact",
                "hip_pos",
                "forward_progress",  # NEW
            ]
            swing = [
                "swing_clearance",
                "swing_smooth",
                "adv_swing_load",
                "swing_step_progress",  # NEW
            ]
            stance = [
                "stance_no_slip",
                "adv_stance_load",
            ]

        class mappo_logging_roles:
            # Logger-only ownership map. This does NOT change training reward routing.
            swing = [
                "swing_clearance",
                "swing_smooth",
                "feet_air_time",
                "adv_swing_load",
                "swing_contact_mismatch",
                "early_touch_penalty",
                "late_liftoff_penalty",
                "action_rate_swing",
                "torques_swing",
                "dof_vel_swing",
                "dof_acc_swing",
                "dof_pos_limits_swing",
                "hip_pos_swing",
                "swing_do_nothing_penalty",
                "swing_step_progress",  # NEW (logged with swing terms)
            ]
            stance = [
                "stance_no_slip",
                "contact",
                "adv_stance_load",
                "dynamics_balance",
                "tracking_lin_vel",
                "tracking_ang_vel",
                "forward_progress",
                "base_height",
                "orientation",
                "pitch",
                "lin_vel_z",
                "ang_vel_xy",
                "action_rate_stance",
                "torques_stance",
                "dof_vel_stance",
                "dof_acc_stance",
                "dof_pos_limits_stance",
                "hip_pos_stance",
                "stance_do_nothing_penalty",
            ]
            global_terms = [
                "termination",
                "alive",
                "collision",
                "torques",
                "dof_acc",
                "dof_vel",
                "action_rate",
                "dof_pos_limits",
                "hip_pos",
                "do_nothing_penalty",
            ]

    class rewards_mappo:
        # Master switch. When false, both agents get self.rew_buf unchanged.
        enable_q_reward = True

        # Clean experimental decomposition:
        #   PPO-style ablation:      enable_q_reward = False
        #   MAPPO baseline:          R_D + lambda_c * C_role, adv_q_scale = 0
        #   Zero-sum MAPPO:          R_D + lambda_c * C_role ± q_t
        #
        # q_prog/q_pose below are diagnostic-only transformed S_prog/S_pose
        # magnitudes. They are logged but are NOT added to r_stance/r_swing.
        enable_role_reward = True
        enable_zero_sum_reward = True
        # Default allocation exactly reproduces the paper's proposed method:
        # stance receives +q_t and swing receives -q_t.
        q_stance_coef = 1.0
        q_swing_coef = -1.0
        reward_allocation_group = "proposed_zero_sum"
        lambda_c = 1.0
        q_prog_scale = 0.02
        q_pose_scale = 0.02
        # Small nonzero zero-sum scale for the main Zero-sum MAPPO run.
        # MAPPO baseline should pass --disable-zero-sum-reward or --adv-q-scale 0.0.
        # Previous 0.02 made abs_q_t around 0.5 and interfered with shared locomotion learning.
        adv_q_scale = 0.001

        # Weight of the posture side inside q_t. Suggested sweep: {0.10, 0.25}.
        kappa = 0.10
        # Clip the final signed zero-sum reward q_t after multiplying by
        # adv_q_scale. 0.0 disables clipping. For faster-convergence tests,
        # 0.03-0.10 is a safer range than the previous unbounded signal.
        q_clip = 0.03
        zero_sum_warmup_iter = 100
        zero_sum_ramp_end_iter = 500

        # Legacy compatibility flag. helpers.py resolves this to coefficients
        # (1, 0); new experiments should pass explicit coefficients instead.
        one_sided_zero_sum = False

        sigma_rp = 0.2
        sigma_omega = 0.5
        sigma_z = 0.05

        # Extra forward velocity contribution inside S_prog.
        alpha1 = 0.3
        v_max = 1.0

        # Weighted posture score components. Set one or two of these to 0.0
        # to ablate the posture side of the zero-sum term.
        w_pose_orientation = 1.0
        w_pose_angvel = 0.0
        w_pose_height = 1.0

        normalize_scores = True

        # CHANGE 5: use EMA for normalization, not a true running mean.
        # The previous Welford accumulator fossilized early statistics and
        # made q_t persistently one-sided (it never re-centered after the
        # iter ~500 transition). EMA half-life ~ 1 / (1 - 0.999) steps.
        rms_decay = 0.999


class GO2RoughCfgMAPPOPPO(GO2RoughCfgPPO):
    runner_class_name = "MAPPOOnPolicyRunner"

    class policy(GO2RoughCfgPPO.policy):
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = "elu"

    class algorithm(GO2RoughCfgPPO.algorithm):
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
        critic_target = "role"

    class runner(GO2RoughCfgPPO.runner):
        policy_class_name = "MultiAgentActorCritic"
        algorithm_class_name = "MAPPO"
        run_name = ""
        experiment_name = "rough_go2_mappo"
        num_steps_per_env = 24
        max_iterations = 1500
        save_interval = 50
        # Refresh PNG reward plots during training.
        plot_interval = 10
        # Shared folder used by every run to update comparison artifacts.
        zero_sum_compare_dir = "experiments/zero_sum_compare"
        final_metric_window = 300
