"""Pure CPU B750 calculation using inherited observation/router/filter code."""
import time
import numpy as np
from deploy_go2.obs_builder import ObservationBuilder
from deploy_go2.policy_runner import DualPolicyRunner
from deploy_go2.deployment_joint_safety import apply_joint_target_limiter

class PolicyCore:
 def __init__(self,package):
  self.builder=ObservationBuilder(package/'deploy_config.yaml');self.runner=DualPolicyRunner(package)
  cfg=self.runner.config;limits={x['name']:x for x in cfg['robot']['urdf_joint_limits']};order=cfg['robot']['isaac_gym_dof_order']
  self.lo=np.array([limits[k]['lower'] for k in order]);self.hi=np.array([limits[k]['upper'] for k in order])
 def compute(self,sample,policy_step):
  t={};obs={r:self.builder.build(role=r,**sample) for r in ['swing','stance']};t['t_obs_ready']=time.monotonic_ns();t['t_infer_start']=time.monotonic_ns()
  result=self.runner.run(obs['swing'],obs['stance'],np.array([sample['phase']]))
  t['t_infer_end']=time.monotonic_ns();raw=self.runner.position_targets(result['routed_action']).reshape(12)
  lim=apply_joint_target_limiter(raw,self.lo,self.hi,mode='smooth_limit',margin_rad=.02,smooth_width_rad=.20)
  alpha=min(1.,max(0.,(policy_step-25+1)/25.));target=self.runner.default_dof_pos+(lim.safe_q_target-self.runner.default_dof_pos)*alpha
  t['t_action_ready']=time.monotonic_ns()
  return {'obs':obs,'swing':result['swing_action'][0],'stance':result['stance_action'][0],'routed':result['routed_action'][0],'raw_q_target':raw,'q_target':target,'filter_delta':lim.delta_q,'times':t}
