import os,sys,json,copy
from pathlib import Path
import isaacgym
import torch
from legged_gym.envs import *
from legged_gym.utils import get_args,task_registry
from legged_gym.utils.helpers import class_to_dict
from kl_control import install,atomic,sha
ROOT=Path(os.environ['KL_ROOT']);METHOD=os.environ['KL_METHOD'];SEED=int(os.environ['KL_SEED']);MODE=os.environ.get('KL_MODE','analytic_kl_v1')
def overlay(target,values):
 for k,v in values.items():
  if isinstance(target,dict):target[k]=copy.deepcopy(v)
  elif isinstance(v,dict) and hasattr(target,k):overlay(getattr(target,k),v)
  else:setattr(target,k,copy.deepcopy(v))
def frozen_configs(seed):
 cfg=json.loads((ROOT/'configs'/f'{METHOD}_legacy_s{seed}.json').read_text());task='go2_masq' if METHOD=='masq' else 'go2_mappo'
 ec,tc=task_registry.get_cfgs(task)
 overlay(ec,cfg['environment' if METHOD=='masq' else 'environment_config']);overlay(tc,cfg['training' if METHOD=='masq' else 'training_config']);ec.seed=tc.seed=seed
 return ec,tc

def main():
 torch.set_num_threads(4);task='go2_masq' if METHOD=='masq' else 'go2_mappo';args=get_args();assert args.seed==SEED and args.num_envs==4096 and args.max_iterations==3000
 name=f'{METHOD}_analytic_kl_s{SEED}_3000';run=ROOT/'checkpoints'/name;run.mkdir(exist_ok=True)
 assert not list(run.glob('model_*.pt')),'No implicit restart or legacy resume permitted'
 ec,tc=frozen_configs(SEED);tc.runner.experiment_name='masq_ours_kl_controlled';tc.runner.run_name=name
 if hasattr(tc.runner,'zero_sum_compare_dir'):tc.runner.zero_sum_compare_dir=str(run/'comparison')
 tc.algorithm.controller_mode=MODE
 if METHOD=='ours':
  # Paths only. Preserve the original runner and its model/env initialization order.
  args.log_dir=str(run);args.zero_sum_compare_dir=str(run/'comparison')
 env,_=task_registry.make_env(name=task,args=args,env_cfg=ec)
 if METHOD=='masq':
  from rsl_rl_marl.runners import MASQOnPolicyRunner
  runner=MASQOnPolicyRunner(env,class_to_dict(tc),str(run),device=args.rl_device)
 else:
  runner,tc=task_registry.make_mappo_alg_runner(env=env,args=args,train_cfg=tc)
 resolved={'environment':class_to_dict(ec),'training':class_to_dict(tc),'method':METHOD,'seed':SEED,'controller_mode':MODE,'legacy_source':str(ROOT/'configs'/f'{METHOD}_legacy_s{SEED}.json'),'actual_command':sys.argv,'total_environment_transitions':294912000,'source_freeze_sha256':sha(ROOT/'audit/source_freeze.json')}
 atomic(run/'controlled_resolved_config.json',resolved)
 base=json.loads((ROOT/'configs'/f'{METHOD}_legacy_s{SEED}.json').read_text());be=base['environment' if METHOD=='masq' else 'environment_config'];bt=base['training' if METHOD=='masq' else 'training_config']
 def differences(a,b,p=''):
  out=[]
  for k in set(a)|set(b):
   x,y=a.get(k),b.get(k);key=p+k
   if isinstance(x,dict) and isinstance(y,dict):out+=differences(x,y,key+'.')
   elif x!=y:out.append({'key':key,'legacy':x,'new':y})
  return out
 ds=differences(be,resolved['environment'],'environment.')+differences(bt,resolved['training'],'training.')
 allowed={'environment.init_member_classes','environment.seed','training.seed','training.runner.run_name','training.runner.experiment_name','training.runner.zero_sum_compare_dir','training.algorithm.controller_mode'}
 atomic(run/'config_diff.json',ds);assert all(d['key'] in allowed for d in ds),ds
 ob=install(runner,METHOD,SEED,run,MODE)
 runner.learn(3000,init_at_random_ep_len=True)
 assert runner.current_learning_iteration==3000
 atomic(run/'training_termination_summary.json',ob.summary())
 atomic(run/'RUN_COMPLETE.json',{'method':METHOD,'seed':SEED,'controller_mode':MODE,'iteration':3000,'checkpoint_sha256':sha(run/'model_3000.pt'),'complete_budget':True})
if __name__=='__main__':main()
