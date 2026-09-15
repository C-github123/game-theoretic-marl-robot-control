"""
Go2 configuration for RMARL Phase 1 (role-based reward decomposition).

Reward scales are organized into three labeled blocks that map directly to
the lambda_R / lambda_C / lambda_G structure in the paper. Section
identifiers in comments correspond to the methodology section of the paper.

To run pure ablations from this single file, set the scale of any block's
terms to 0 -- the env still computes them (cheap) but they don't affect
the gradient.
"""
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class GO2RoughCfg(LeggedRobotCfg):

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.42]  # x,y,z [m]
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,
            'RL_hip_joint': 0.1,
            'FR_hip_joint': -0.1,
            'RR_hip_joint': -0.1,

            'FL_thigh_joint': 0.8,
            'RL_thigh_joint': 1.0,
            'FR_thigh_joint': 0.8,
            'RR_thigh_joint': 1.0,

            'FL_calf_joint': -1.5,
            'RL_calf_joint': -1.5,
            'FR_calf_joint': -1.5,
            'RR_calf_joint': -1.5,
        }

    class env(LeggedRobotCfg.env):
        # base 48 (lin_vel, ang_vel, gravity, commands, dof_pos, dof_vel, actions)
        # + 2 (sin_phase, cos_phase) = 50.
        num_observations = 50
        num_privileged_obs = None  # symmetric for now; flip on later if you want
        num_actions = 12

    class control(LeggedRobotCfg.control):
        control_type = 'P'
        stiffness = {'joint': 20.}
        damping = {'joint': 0.5}
        action_scale = 0.25
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf"]
        terminate_after_contacts_on = ["base"]
        self_collisions = 1

    class rewards(LeggedRobotCfg.rewards):
        # Standard knobs
        soft_dof_pos_limit = 0.9
        base_height_target = 0.30
        max_contact_force = 100.0
        only_positive_rewards = False  # we want signed adversarial signals

        # RMARL-specific knobs
        gait_period = 0.5                  # seconds per full trot cycle
        stance_phase_threshold = 0.55      # phase < threshold -> prescribed stance
        swing_height_target = 0.08         # meters

        class scales(LeggedRobotCfg.rewards.scales):
            # We INHERIT from the base scales class so that any term we
            # don't list here keeps its base default. Explicit terms below
            # override; setting a term to 0.0 disables it.

            # ============ Dynamics block (lambda_R, shared) ============
            tracking_lin_vel    = 1.0
            tracking_ang_vel    = 0.5
            alive               = 0.15
            lin_vel_z           = -2.0
            ang_vel_xy          = -0.05
            base_height         = -10.0
            torques             = -0.0002
            dof_acc             = -2.5e-7
            dof_vel             = -1e-3
            action_rate         = -0.01
            dof_pos_limits      = -10.0
            collision           = -1.0     # inherited; restated for clarity
            dynamics_balance    = -1.0     # strengthened tilt penalty for pitch/roll posture
            pitch               = -1.0     # pitch-only penalty for front-low/back-high posture

            # ============ Collaborative block (lambda_C, role-aware) ============
            contact             = 0.18     # NEW for go2: phase/contact agreement
            swing_clearance     = -20.0    # NEW: replaces feet_swing_height
            stance_no_slip      = -0.2     # NEW: replaces contact_no_vel
            swing_smooth        = -0.05    # NEW
            hip_pos             = -1.0
            feet_air_time       = 0.0      # disabled; contact reward subsumes

            # ============ Adversarial block (lambda_G, zero-sum pair) ============
            # Both terms are normalized by max_contact_force so each is bounded
            # in [0, feet_num]. Equal-and-opposite scales => true zero-sum.
            adv_swing_load      = -1.0     # swing role: minimize own normal force
            adv_stance_load     = +1.0     # stance role: maximize own normal force

            # ============ Disabled (kept here for ablations) ============
            orientation         = -1.0     # direct body orientation penalty to suppress front-low posture
            # feet_swing_height (replaced by swing_clearance) — not redefined
            # contact_no_vel    (replaced by stance_no_slip)  — not redefined


class GO2RoughCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'rough_go2_rmarl'
        max_iterations = 1500
