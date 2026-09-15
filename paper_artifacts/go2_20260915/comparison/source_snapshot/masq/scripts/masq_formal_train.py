"""Strict full-budget entry. Invoked by train_mappo with MASQ_PAPER_ROOT."""
import copy
import json
import os
from pathlib import Path
import torch
import legged_gym.envs  # register tasks before importing task_registry
from legged_gym.utils import task_registry
from legged_gym.utils.helpers import class_to_dict
from rsl_rl_marl.runners import MASQOnPolicyRunner
from scripts.masq_paper_provenance import atomic_json, sha256, now

FROZEN = Path('/data/xiuze_xia/jingwen/unitree_rl_gym/github_release/game-theoretic-marl-robot-control/runs/reward_allocation_full_20260827_211633/runs/proposed_zero_sum/seed_1/resolved_config.json')

def overlay(target, values):
    for key, value in values.items():
        if isinstance(target, dict):
            target[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and hasattr(target, key):
            overlay(getattr(target, key), value)
        else:
            setattr(target, key, copy.deepcopy(value))

def frozen_configs(seed):
    frozen = json.loads(FROZEN.read_text())
    env_cfg, train_cfg = task_registry.get_cfgs('go2_masq')
    overlay(env_cfg, frozen['environment_config'])
    overlay(train_cfg, frozen['training_config'])
    env_cfg.seed = train_cfg.seed = int(seed)
    env_cfg.env.num_envs = 4096
    env_cfg.env.num_observations = env_cfg.env.num_local_observations = 58
    env_cfg.env.num_global_observations = env_cfg.env.num_privileged_obs = 54
    env_cfg.env.num_agent_actions = 3
    env_cfg.rewards_mappo.enable_q_reward = False
    env_cfg.rewards_mappo.enable_zero_sum_reward = False
    env_cfg.rewards_mappo.adv_q_scale = 0.0
    env_cfg.rewards_mappo.reward_allocation_group = 'masq_style'
    train_cfg.runner_class_name = 'MASQOnPolicyRunner'
    train_cfg.runner.policy_class_name = 'MASQActorCritic'
    train_cfg.runner.algorithm_class_name = 'MASQ'
    train_cfg.runner.experiment_name = 'paper_go2_masq_3seed'
    train_cfg.runner.run_name = f'masq_style_s{seed}_3000'
    train_cfg.runner.save_interval = 250
    train_cfg.runner.max_iterations = 3000
    train_cfg.runner.num_steps_per_env = 24
    return env_cfg, train_cfg

def train(args):
    root = Path(os.environ['MASQ_PAPER_ROOT'])
    seed = int(args.seed)
    assert seed in (1, 2, 3) and args.task == 'go2_masq'
    assert args.num_envs == 4096 and args.max_iterations == 3000
    torch.set_num_threads(4)
    run = root / 'checkpoints' / f'masq_style_s{seed}_3000'
    run.mkdir(parents=True, exist_ok=True)
    env_cfg, train_cfg = frozen_configs(seed)
    before = {'environment': class_to_dict(env_cfg), 'training': class_to_dict(train_cfg),
              'frozen_proposed_config': str(FROZEN), 'frozen_proposed_config_sha256': sha256(FROZEN),
              'seed': seed, 'created_at': now(), 'total_environment_transitions': 3000 * 4096 * 24,
              'simulator_resume': 'new simulator/reset episodes; RNG and optimizers restored; not bitwise continuation'}
    config_path = run / 'resolved_config.json'
    if not config_path.exists():
        atomic_json(config_path, before)
    env, _ = task_registry.make_env(name='go2_masq', args=args, env_cfg=env_cfg)
    runner = MASQOnPolicyRunner(env, class_to_dict(train_cfg), str(run), device=args.rl_device)
    checkpoints = sorted(run.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[-1]))
    if checkpoints:
        runner.load(str(checkpoints[-1]))
        atomic_json(run / f'resume_at_{runner.current_learning_iteration}.json', {
            'checkpoint': str(checkpoints[-1]), 'sha256': sha256(checkpoints[-1]),
            'iteration': runner.current_learning_iteration, 'learning_rate': runner.alg.learning_rate,
            'timestamp': now(), 'physics_reset': True})
    remaining = 3000 - runner.current_learning_iteration
    assert remaining >= 0
    if remaining:
        runner.learn(remaining, init_at_random_ep_len=not checkpoints)
    assert runner.current_learning_iteration == 3000
    atomic_json(run / 'RUN_COMPLETE.json', {'iteration': 3000, 'seed': seed, 'completed_at': now(),
                'checkpoint_sha256': sha256(run / 'model_3000.pt'), 'config_sha256': sha256(config_path)})
