import os
import copy
import torch
import numpy as np
import random
from isaacgym import gymapi
from isaacgym import gymutil

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from rsl_rl_marl.utils.reward_allocation import (
    resolve_reward_allocation_coefficients,
)

def class_to_dict(obj) -> dict:
    if not  hasattr(obj,"__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        element = []
        val = getattr(obj, key)
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)
        result[key] = element
    return result

def update_class_from_dict(obj, dict):
    for key, val in dict.items():
        attr = getattr(obj, key, None)
        if isinstance(attr, type):
            update_class_from_dict(attr, val)
        else:
            setattr(obj, key, val)
    return

def set_seed(seed):
    if seed == -1:
        seed = np.random.randint(0, 10000)
    print("Setting seed: {}".format(seed))
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_sim_params(args, cfg):
    # code from Isaac Gym Preview 2
    # initialize sim params
    sim_params = gymapi.SimParams()

    # set some values from args
    if args.physics_engine == gymapi.SIM_FLEX:
        if args.device != "cpu":
            print("WARNING: Using Flex with GPU instead of PHYSX!")
    elif args.physics_engine == gymapi.SIM_PHYSX:
        sim_params.physx.use_gpu = args.use_gpu
        sim_params.physx.num_subscenes = args.subscenes
    sim_params.use_gpu_pipeline = args.use_gpu_pipeline

    # if sim options are provided in cfg, parse them and update/override above:
    if "sim" in cfg:
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    # Override num_threads if passed on the command line
    if args.physics_engine == gymapi.SIM_PHYSX and args.num_threads > 0:
        sim_params.physx.num_threads = args.num_threads

    return sim_params

def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        #TODO sort by date to handle change of month
        runs.sort()
        if 'exported' in runs: runs.remove('exported')
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run==-1:
        load_run = last_run
    else:
        load_run = os.path.join(root, load_run)

    if checkpoint==-1:
        models = [file for file in os.listdir(load_run) if 'model' in file]
        models.sort(key=lambda m: '{0:0>15}'.format(m))
        model = models[-1]
    else:
        model = "model_{}.pt".format(checkpoint) 

    load_path = os.path.join(load_run, model)
    return load_path

def update_cfg_from_args(env_cfg, cfg_train, args):
    # seed
    if env_cfg is not None:
        if args.seed is not None:
            env_cfg.seed = args.seed
        # num envs
        if args.num_envs is not None:
            env_cfg.env.num_envs = args.num_envs

        # MAPPO mixed-game reward parameters. These are optional so the same
        # parser can still launch non-MAPPO tasks.
        if hasattr(env_cfg, "rewards_mappo"):
            q_cfg = env_cfg.rewards_mappo
            q_stance_coef, q_swing_coef = resolve_reward_allocation_coefficients(
                getattr(args, "q_stance_coef", None),
                getattr(args, "q_swing_coef", None),
                disable_zero_sum_reward=bool(
                    getattr(args, "disable_zero_sum_reward", False)
                ),
                one_sided_zero_sum=bool(
                    getattr(args, "one_sided_zero_sum", False)
                ),
                disable_q_reward=bool(getattr(args, "disable_q_reward", False)),
            )
            q_cfg.q_stance_coef = q_stance_coef
            q_cfg.q_swing_coef = q_swing_coef
            q_overrides = {
                "reward_allocation_group": getattr(
                    args, "reward_allocation_group", None
                ),
                "lambda_c": getattr(args, "role_reward_scale", None),
                "q_prog_scale": getattr(args, "q_prog_scale", None),
                "q_pose_scale": getattr(args, "q_pose_scale", None),
                "adv_q_scale": getattr(args, "adv_q_scale", None),
                "kappa": getattr(args, "q_kappa", None),
                "q_clip": getattr(args, "q_clip", None),
                "zero_sum_warmup_iter": getattr(args, "zero_sum_warmup_iter", None),
                "zero_sum_ramp_end_iter": getattr(args, "zero_sum_ramp_end_iter", None),
                "alpha1": getattr(args, "q_alpha1", None),
                "v_max": getattr(args, "q_v_max", None),
                "w_pose_orientation": getattr(args, "q_pose_orientation", None),
                "w_pose_angvel": getattr(args, "q_pose_angvel", None),
                "w_pose_height": getattr(args, "q_pose_height", None),
            }
            for key, value in q_overrides.items():
                if value is not None:
                    setattr(q_cfg, key, value)
            if getattr(args, "disable_q_reward", False):
                q_cfg.enable_q_reward = False
            if getattr(args, "disable_role_reward", False):
                q_cfg.enable_role_reward = False
            if getattr(args, "disable_zero_sum_reward", False):
                q_cfg.enable_zero_sum_reward = False
                q_cfg.adv_q_scale = 0.0
            if getattr(args, "no_q_normalize_scores", False):
                q_cfg.normalize_scores = False
            if getattr(args, "one_sided_zero_sum", False):
                q_cfg.one_sided_zero_sum = True
        if hasattr(env_cfg, "mappo"):
            smoothing = getattr(args, "action_smoothing_phase_window", None)
            if smoothing is not None:
                env_cfg.mappo.action_smoothing_phase_window = smoothing
        if hasattr(env_cfg, "rewards"):
            reward_overrides = {
                "base_height_target": getattr(args, "base_height_target", None),
                "gait_period": getattr(args, "gait_period", None),
                "stance_phase_threshold": getattr(args, "stance_phase_threshold", None),
                "swing_height_target": getattr(args, "swing_height_target", None),
            }
            for key, value in reward_overrides.items():
                if value is not None and hasattr(env_cfg.rewards, key):
                    setattr(env_cfg.rewards, key, value)
            if hasattr(env_cfg.rewards, "scales"):
                scale_overrides = {
                    "pitch": getattr(args, "pitch_scale", None),
                    "orientation": getattr(args, "orientation_scale", None),
                    "dynamics_balance": getattr(args, "dynamics_balance_scale", None),
                    "base_height": getattr(args, "base_height_scale", None),
                    "tracking_lin_vel": getattr(args, "tracking_lin_vel_scale", None),
                    "forward_progress": getattr(args, "forward_progress_scale", None),
                    "swing_step_progress": getattr(args, "swing_step_progress_scale", None),
                    "swing_clearance": getattr(args, "swing_clearance_scale", None),
                    "stance_no_slip": getattr(args, "stance_no_slip_scale", None),
                    "action_rate": getattr(args, "action_rate_scale", None),
                    "torques": getattr(args, "torques_scale", None),
                }
                for key, value in scale_overrides.items():
                    if value is not None and hasattr(env_cfg.rewards.scales, key):
                        setattr(env_cfg.rewards.scales, key, value)
    if cfg_train is not None:
        if args.seed is not None:
            cfg_train.seed = args.seed
        # alg runner parameters
        if args.max_iterations is not None:
            cfg_train.runner.max_iterations = args.max_iterations
        if getattr(args, "save_interval", None) is not None:
            if int(args.save_interval) <= 0:
                raise ValueError("--save-interval must be a positive integer")
            cfg_train.runner.save_interval = int(args.save_interval)
        if args.resume:
            cfg_train.runner.resume = args.resume
        if args.experiment_name is not None:
            cfg_train.runner.experiment_name = args.experiment_name
        if args.run_name is not None:
            cfg_train.runner.run_name = args.run_name
        if args.load_run is not None:
            cfg_train.runner.load_run = args.load_run
        if args.checkpoint is not None:
            cfg_train.runner.checkpoint = args.checkpoint
        if getattr(args, "zero_sum_compare_dir", None) is not None:
            cfg_train.runner.zero_sum_compare_dir = args.zero_sum_compare_dir
        if getattr(args, "final_metric_window", None) is not None:
            cfg_train.runner.final_metric_window = args.final_metric_window
        if getattr(args, "no_load_optimizer_on_resume", False):
            cfg_train.runner.no_load_optimizer_on_resume = True
        if hasattr(cfg_train, "algorithm"):
            algorithm_overrides = {
                "learning_rate": getattr(args, "mappo_learning_rate", None),
                "entropy_coef": getattr(args, "mappo_entropy_coef", None),
                "desired_kl": getattr(args, "mappo_desired_kl", None),
                "max_grad_norm": getattr(args, "mappo_max_grad_norm", None),
            }
            for key, value in algorithm_overrides.items():
                if value is not None and hasattr(cfg_train.algorithm, key):
                    setattr(cfg_train.algorithm, key, value)

    return env_cfg, cfg_train

def get_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "go2", "help": "Resume training or start testing from a checkpoint. Overrides config file if provided."},
        {"name": "--resume", "action": "store_true", "default": False,  "help": "Resume training from a checkpoint"},
        {"name": "--experiment_name", "type": str,  "help": "Name of the experiment to run or load. Overrides config file if provided."},
        {"name": "--run_name", "type": str,  "help": "Name of the run. Overrides config file if provided."},
        {"name": "--load_run", "type": str,  "help": "Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided."},
        {"name": "--checkpoint", "type": int,  "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided."},
        
        {"name": "--headless", "action": "store_true", "default": False, "help": "Force display off at all times"},
        {"name": "--horovod", "action": "store_true", "default": False, "help": "Use horovod for multi-gpu training"},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": 'Device used by the RL algorithm, (cpu, gpu, cuda:0, cuda:1 etc..)'},
        {"name": "--num_envs", "type": int, "help": "Number of environments to create. Overrides config file if provided."},
        {"name": "--seed", "type": int, "help": "Random seed. Overrides config file if provided."},
        {"name": "--max_iterations", "type": int, "help": "Maximum number of training iterations. Overrides config file if provided."},
        {"name": "--save-interval", "type": int, "help": "Checkpoint save interval in training iterations."},
        {"name": "--log-dir", "type": str, "help": "Exact MAPPO run directory. Defaults to the legacy timestamped logs path."},

        # MAPPO mixed-game reward sweep parameters.
        {"name": "--q-stance-coef", "type": float, "help": "Coefficient a multiplying q_t in the stance reward."},
        {"name": "--q-swing-coef", "type": float, "help": "Coefficient b multiplying q_t in the swing reward."},
        {"name": "--reward-allocation-group", "type": str, "help": "Reward-allocation group recorded in resolved configuration."},
        {"name": "--role-reward-scale", "type": float, "help": "lambda_c multiplier for C_stance/C_swing role rewards."},
        {"name": "--q-prog-scale", "type": float, "help": "Diagnostic scale for logged q_prog. Not added to agent rewards."},
        {"name": "--q-pose-scale", "type": float, "help": "Diagnostic scale for logged q_pose. Not added to agent rewards."},
        {"name": "--adv-q-scale", "type": float, "help": "Zero-sum adversarial term scale for q_t."},
        {"name": "--q-kappa", "type": float, "help": "Posture weight kappa inside q_t."},
        {"name": "--q-clip", "type": float, "help": "Clamp final signed q_t reward to [-q_clip, q_clip]. 0 disables clipping."},
        {"name": "--zero-sum-warmup-iter", "type": int, "help": "Iterations with q_t disabled before ramping zero-sum term."},
        {"name": "--zero-sum-ramp-end-iter", "type": int, "help": "Iteration where q_t reaches full adv_q_scale."},
        {"name": "--q-alpha1", "type": float, "help": "Forward velocity coefficient inside S_prog."},
        {"name": "--q-v-max", "type": float, "help": "Velocity clamp maximum inside S_prog."},
        {"name": "--q-pose-orientation", "type": float, "help": "Orientation weight inside S_pose."},
        {"name": "--q-pose-angvel", "type": float, "help": "Roll/pitch angular-velocity weight inside S_pose."},
        {"name": "--q-pose-height", "type": float, "help": "Base-height weight inside S_pose."},
        {"name": "--disable-q-reward", "action": "store_true", "default": False, "help": "Disable MAPPO role rewards and zero-sum rewards; both agents receive R_D only."},
        {"name": "--disable-role-reward", "action": "store_true", "default": False, "help": "Disable C_stance/C_swing role rewards while keeping q_t diagnostics."},
        {"name": "--disable-zero-sum-reward", "action": "store_true", "default": False, "help": "Disable only the ±q_t zero-sum term; use for MAPPO baseline."},
        {"name": "--no-q-normalize-scores", "action": "store_true", "default": False, "help": "Use raw S_prog/S_pose instead of EMA-normalized scores."},
        {"name": "--one-sided-zero-sum", "action": "store_true", "default": False, "help": "Add q_t to stance only (no subtraction from swing). Removes competing gradient on swing."},
        {"name": "--action-smoothing-phase-window", "type": float, "help": "Phase window for blending swing/stance actions near role transitions."},
        {"name": "--base-height-target", "type": float, "help": "Override reward base_height_target."},
        {"name": "--gait-period", "type": float, "help": "Override gait clock period in seconds."},
        {"name": "--stance-phase-threshold", "type": float, "help": "Override stance phase threshold."},
        {"name": "--swing-height-target", "type": float, "help": "Override swing foot height target."},
        {"name": "--pitch-scale", "type": float, "help": "Override reward scale for pitch penalty."},
        {"name": "--orientation-scale", "type": float, "help": "Override reward scale for orientation penalty."},
        {"name": "--dynamics-balance-scale", "type": float, "help": "Override reward scale for dynamics_balance penalty."},
        {"name": "--base-height-scale", "type": float, "help": "Override reward scale for base_height penalty."},
        {"name": "--tracking-lin-vel-scale", "type": float, "help": "Override reward scale for tracking_lin_vel."},
        {"name": "--forward-progress-scale", "type": float, "help": "Override reward scale for forward_progress."},
        {"name": "--swing-step-progress-scale", "type": float, "help": "Override reward scale for swing_step_progress."},
        {"name": "--swing-clearance-scale", "type": float, "help": "Override reward scale for swing_clearance."},
        {"name": "--stance-no-slip-scale", "type": float, "help": "Override reward scale for stance_no_slip."},
        {"name": "--action-rate-scale", "type": float, "help": "Override reward scale for action_rate."},
        {"name": "--torques-scale", "type": float, "help": "Override reward scale for torques."},
        {"name": "--mappo-learning-rate", "type": float, "help": "Override MAPPO optimizer learning rate."},
        {"name": "--mappo-entropy-coef", "type": float, "help": "Override MAPPO entropy coefficient."},
        {"name": "--mappo-desired-kl", "type": float, "help": "Override MAPPO adaptive KL target."},
        {"name": "--mappo-max-grad-norm", "type": float, "help": "Override MAPPO max gradient norm."},
        {"name": "--no-load-optimizer-on-resume", "action": "store_true", "default": False, "help": "When resuming, load policy weights but reinitialize optimizers from the current CLI/config."},
        {"name": "--zero-sum-compare-dir", "type": str, "help": "Folder for summary.csv, summary.md, and convergence_compare.png."},
        {"name": "--final-metric-window", "type": int, "help": "Number of final iterations averaged in summary.csv."},
        {"name": "--eval-scenario", "type": str, "help": "Robustness eval scenario: low_friction, push, command_change, or nominal."},
        {"name": "--eval-steps", "type": int, "help": "Number of policy steps for robustness eval."},
        {"name": "--eval-num-envs", "type": int, "help": "Number of environments for robustness eval."},
        {"name": "--eval-out", "type": str, "help": "CSV path for robustness eval metrics."},
        {"name": "--eval-run-label", "type": str, "help": "Label written to robustness eval CSV."},
        {"name": "--eval-group", "type": str, "help": "Reward-allocation group written to evaluation CSV."},
        {"name": "--eval-training-seed", "type": int, "help": "Training seed associated with the evaluated checkpoint."},
        {"name": "--video-out", "type": str, "help": "Output path for recorded policy video."},
        {"name": "--video-frames", "type": int, "help": "Number of rendered frames to save."},
        {"name": "--video-fps", "type": int, "help": "Frames per second for saved policy video."},
        {"name": "--video-width", "type": int, "help": "Video render width in pixels."},
        {"name": "--video-height", "type": int, "help": "Video render height in pixels."},
        {"name": "--video-warmup-steps", "type": int, "help": "Policy steps before recording starts."},
        {"name": "--camera-env-id", "type": int, "help": "Environment id followed by the recording camera."},
        {"name": "--camera-mode", "type": str, "help": "Recording camera mode: fixed or follow."},
        {"name": "--camera-back", "type": float, "help": "Camera offset behind the robot in meters."},
        {"name": "--camera-side", "type": float, "help": "Camera side offset from the robot in meters."},
        {"name": "--camera-height", "type": float, "help": "Camera height offset above the robot in meters."},
        {"name": "--camera-fov", "type": float, "help": "Horizontal field of view for the recording camera in degrees."},
        {"name": "--camera-target-x", "type": float, "help": "Camera look-at x offset from the robot base."},
        {"name": "--camera-target-y", "type": float, "help": "Camera look-at y offset from the robot base."},
        {"name": "--camera-target-z", "type": float, "help": "Camera look-at z offset from the robot base."},
        {"name": "--command-x", "type": float, "help": "Forward velocity command used while recording."},
        {"name": "--command-y", "type": float, "help": "Lateral velocity command used while recording."},
        {"name": "--command-yaw", "type": float, "help": "Yaw velocity command used while recording."},
    ]
    # parse arguments
    args = gymutil.parse_arguments(
        description="RL Policy",
        custom_parameters=custom_parameters)

    # name allignment
    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device=='cuda':
        args.sim_device += f":{args.sim_device_id}"
    return args

def export_policy_as_jit(actor_critic, path):
    if hasattr(actor_critic, 'memory_a'):
        # assumes LSTM: TODO add GRU
        exporter = PolicyExporterLSTM(actor_critic)
        exporter.export(path)
    else: 
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'policy_1.pt')
        model = copy.deepcopy(actor_critic.actor).to('cpu')
        traced_script_module = torch.jit.script(model)
        traced_script_module.save(path)


class PolicyExporterLSTM(torch.nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.actor = copy.deepcopy(actor_critic.actor)
        self.is_recurrent = actor_critic.is_recurrent
        self.memory = copy.deepcopy(actor_critic.memory_a.rnn)
        self.memory.cpu()
        self.register_buffer(f'hidden_state', torch.zeros(self.memory.num_layers, 1, self.memory.hidden_size))
        self.register_buffer(f'cell_state', torch.zeros(self.memory.num_layers, 1, self.memory.hidden_size))

    def forward(self, x):
        out, (h, c) = self.memory(x.unsqueeze(0), (self.hidden_state, self.cell_state))
        self.hidden_state[:] = h
        self.cell_state[:] = c
        return self.actor(out.squeeze(0))

    @torch.jit.export
    def reset_memory(self):
        self.hidden_state[:] = 0.
        self.cell_state[:] = 0.
 
    def export(self, path):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, 'policy_lstm_1.pt')
        self.to('cpu')
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)

    
