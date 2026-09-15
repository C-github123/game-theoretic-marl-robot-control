import os, sys, json, copy
from pathlib import Path
import isaacgym, torch
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
from kl_control import install, atomic, sha

ROOT = Path(os.environ['KL_ROOT']); SEED = int(os.environ['KL_SEED'])
RUN_NAME = os.environ['KL_RUN_NAME']; Q_SCALE=float(os.environ['KL_Q_SCALE'])
KAPPA=float(os.environ['KL_KAPPA']); Q_CLIP=float(os.environ['KL_Q_CLIP'])

def overlay(target, values):
    for k, v in values.items():
        if isinstance(target, dict): target[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and hasattr(target, k): overlay(getattr(target, k), v)
        else: setattr(target, k, copy.deepcopy(v))

def main():
    torch.set_num_threads(4); args=get_args()
    assert args.seed == SEED and args.num_envs == 4096 and args.max_iterations == 3000
    cfg=json.loads((ROOT/'configs'/f'ours_legacy_s{SEED}.json').read_text())
    ec,tc=task_registry.get_cfgs('go2_mappo')
    overlay(ec,cfg['environment_config']); overlay(tc,cfg['training_config'])
    ec.seed=tc.seed=SEED
    ec.rewards_mappo.adv_q_scale=Q_SCALE; ec.rewards_mappo.kappa=KAPPA; ec.rewards_mappo.q_clip=Q_CLIP
    tc.runner.experiment_name='paper_go2_zero_sum_hparam_sensitivity_analytic_kl'; tc.runner.run_name=RUN_NAME
    tc.algorithm.controller_mode='analytic_kl_v1'; args.log_dir=str(ROOT/'checkpoints'/RUN_NAME)
    args.zero_sum_compare_dir=str(ROOT/'checkpoints'/RUN_NAME/'comparison')
    env,_=task_registry.make_env(name='go2_mappo', args=args, env_cfg=ec)
    runner,tc=task_registry.make_mappo_alg_runner(env=env,args=args,train_cfg=tc)
    run=ROOT/'checkpoints'/RUN_NAME; run.mkdir(exist_ok=True)
    resolved={'environment':class_to_dict(ec),'training':class_to_dict(tc),'method':'ours_sensitivity',
      'seed':SEED,'controller_mode':'analytic_kl_v1','q_scale':Q_SCALE,'kappa':KAPPA,'q_clip':Q_CLIP,
      'actual_command':sys.argv,'total_environment_transitions':294912000}
    atomic(run/'controlled_resolved_config.json',resolved)
    assert class_to_dict(ec.rewards_mappo).get('adv_q_scale') == Q_SCALE
    assert class_to_dict(ec.rewards_mappo).get('kappa') == KAPPA
    assert class_to_dict(ec.rewards_mappo).get('q_clip') == Q_CLIP
    atomic(run/'parameter_override_assertion.json',{'passed':True,'q_scale':Q_SCALE,'kappa':KAPPA,'q_clip':Q_CLIP})
    ob=install(runner,'ours',SEED,run,'analytic_kl_v1')
    runner.learn(3000,init_at_random_ep_len=True)
    assert runner.current_learning_iteration == 3000
    atomic(run/'training_termination_summary.json',ob.summary())
    atomic(run/'RUN_COMPLETE.json',{'run_name':RUN_NAME,'seed':SEED,'controller_mode':'analytic_kl_v1',
      'q_scale':Q_SCALE,'kappa':KAPPA,'q_clip':Q_CLIP,'iteration':3000,
      'checkpoint_sha256':sha(run/'model_3000.pt'),'complete_budget':True})
if __name__ == '__main__': main()
