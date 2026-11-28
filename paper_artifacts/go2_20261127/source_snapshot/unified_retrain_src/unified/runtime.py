"""Isaac Gym construction shared by training, inference, and round-trip tests."""
import sys

from unified.config import overlay, preserve_reward_coefficients


def make_env(method, ec, tc, sim_device="cuda:0", low_friction=False):
    import isaacgym
    import torch
    from legged_gym.envs import task_registry
    from legged_gym.envs.go2.go2_config_mappo import GO2RoughCfgMAPPO, GO2RoughCfgMAPPOPPO
    from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO
    from legged_gym.envs.go2.go2_env_masq import GO2RobotMASQ
    from legged_gym.envs.go2.go2_env_ppo import GO2RobotPPO
    from legged_gym.utils import get_args

    cls = GO2RobotMASQ if method == "masq_baseline" else GO2RobotPPO if method == "single_agent_ppo" else GO2RobotMAPPO
    if low_friction:
        base_cls = cls

        class LowFriction(base_cls):
            def _process_rigid_shape_props(self, props, env_id):
                props = super()._process_rigid_shape_props(props, env_id)
                # Set before actor creation. All robot collision shapes use the same material.
                for shape in props:
                    shape.friction = .30
                return props

        cls = LowFriction
        ec["terrain"].update(static_friction=.30, dynamic_friction=.30)
        ec["domain_rand"]["randomize_friction"] = False
    env_cfg, train_cfg = GO2RoughCfgMAPPO(), GO2RoughCfgMAPPOPPO()
    overlay(env_cfg, ec)
    overlay(train_cfg, tc)
    task = "go2_unified"
    task_registry.register(task, cls, env_cfg, train_cfg)
    argv = sys.argv
    sys.argv = [argv[0], "--task", task, "--headless", "--seed", str(ec["seed"]),
                "--num_envs", str(ec["env"]["num_envs"]), "--sim_device", sim_device, "--rl_device", sim_device]
    try:
        args = get_args()
    finally:
        sys.argv = argv
    preserve_reward_coefficients(args, env_cfg.rewards_mappo)
    torch.set_num_threads(4)
    env, _ = task_registry.make_env(task, args=args, env_cfg=env_cfg)
    return env


def make_runner(method, env, tc, log_dir=None):
    if method == "masq_baseline":
        from rsl_rl_marl.runners.masq_on_policy_runner import MASQOnPolicyRunner
        cls = MASQOnPolicyRunner
    elif method == "single_agent_ppo":
        from rsl_rl.runners import OnPolicyRunner
        cls = OnPolicyRunner
    else:
        from rsl_rl_marl.runners import MAPPOOnPolicyRunner
        cls = MAPPOOnPolicyRunner
    return cls(env, tc, str(log_dir) if log_dir is not None else None, device=env.device)
