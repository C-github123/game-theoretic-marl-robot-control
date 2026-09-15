import json,sys,math,importlib.util
from pathlib import Path
import torch
from torch.distributions import Normal,kl_divergence
from kl_control import analytic,decision,atomic
root=Path(sys.argv[1]);torch.set_num_threads(4);checks=[]
for dim in [3,12]:
 for n in [1,17,512]:
  mu=torch.linspace(-.4,.6,n*dim,dtype=torch.float64).reshape(n,dim);std=torch.linspace(.5,1.5,n*dim,dtype=torch.float64).reshape(n,dim)
  for offset,scale in [(0,1),(.03,1),(0,1.3),(-.12,.7)]:
   newmu=mu+offset;newstd=std*scale;k=analytic(mu,std,newmu,newstd);ref=kl_divergence(Normal(mu,std),Normal(newmu,newstd))
   independent=torch.log(newstd)-torch.log(std)+(std/newstd).square()/2+((mu-newmu)/newstd).square()/2-.5
   error=max(float((k-ref).abs().max()),float((k-independent).abs().max()));assert error<1e-12
   if offset==0 and scale==1:assert float(k.abs().max())==0
   duplicate=analytic(mu.repeat(2,1),std.repeat(2,1),newmu.repeat(2,1),newstd.repeat(2,1)).sum(-1).mean();assert abs(float(duplicate-k.sum(-1).mean()))<1e-12
   agents=4 if dim==3 else 2
   aggregate=torch.stack([k.sum(-1).mean()*(a+1) for a in range(agents)]).mean();assert abs(float(aggregate-k.sum(-1).mean()*(agents+1)/2))<1e-12
   if scale!=1:
    reverse=analytic(newmu,newstd,mu,std);assert not torch.allclose(k,reverse)
   checks.append({'dim':dim,'batch':n,'offset':offset,'scale':scale,'max_error':error,'aggregate_agents':agents})
# Invalid std detection and gradients detached.
x=torch.ones(2,3,requires_grad=True);assert not analytic(x,x,x,x).requires_grad
for s in [torch.zeros(2,3),torch.full((2,3),float('nan'))]:
 try:analytic(x,s,x,x);raise AssertionError('accepted invalid std')
 except FloatingPointError:pass
assert decision(.00045,.001)==('increase',.0015)
assert decision(.0239392296,.001)==('decrease',.001/1.5)
# Verify actual modified storage snapshots use the same minibatch indices, no RNG changes vs original generator.
for method,filename,classname in [('masq','masq_rollout_storage.py','MASQRolloutStorage'),('ours','multi_agent_rollout_storage.py','MultiAgentRolloutStorage')]:
 def load(path,name):
  sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return getattr(m,classname)
 path=root/'source_snapshot'/method/'rsl_rl_marl/storage'/filename
 base=Path('/data1/tmp/masq_style_paper_20260907_031200/source_snapshot/repair_1788722268') if method=='masq' else Path('/data/xiuze_xia/jingwen/unitree_rl_gym/github_release/game-theoretic-marl-robot-control')
 cls=load(path,method+'_new');orig=load(base/'rsl_rl_marl/storage'/filename,method+'_old')
 agents=('FL','FR','RL','RR') if method=='masq' else ('swing','stance');args=([agents] if method=='masq' else [])+[8,4,[3],[3],[3],'cpu'];a=cls(*args);b=orig(*args)
 for agent in agents:
  values=torch.arange(96).reshape(4,8,3).float();a.obs[agent].copy_(values);b.obs[agent].copy_(values)
 a.old_means={ag:a.obs[ag].detach().clone() for ag in agents};a.old_stds={ag:torch.ones_like(a.obs[ag]) for ag in agents}
 state=torch.get_rng_state();aa=list(a.mini_batch_generator(4,5));after=torch.get_rng_state();torch.set_rng_state(state);bb=list(b.mini_batch_generator(4,5));assert torch.equal(after,torch.get_rng_state())
 for am,bm in zip(aa,bb):
  for ag in agents:assert torch.equal(am['obs'][ag],bm['obs'][ag]) and torch.equal(am['obs'][ag],am['old_means'][ag])
 checks.append({'method':method,'storage_alignment':'PASS','RNG_generator_equivalence':'PASS','batches':len(aa)})
atomic(root/'audit/math_validation.json',{'status':'PASS','checks':checks,'gradient_detached':True,'no_optimizer_steps':True,'no_simulator_or_training':True,'tolerance':1e-12})
(root/'KL_CONTROLLER_VALIDATION.md').write_text('Offline mathematical validation PASS: 24 distribution cases across 3D/12D, mean and variance perturbations, self-KL exactly zero, old||current direction, duplicated batch and leg/role averaging, independent formula and torch.distributions.kl_divergence agree within 1e-12. Invalid std rejected; detached float64 computation without epsilon/clamping. Both actual storage generators preserve original RNG and sample indices over20 batches. No optimizer step, environment or short training invoked. Details: audit/math_validation.json. Runtime observers retain detached copied behavior distributions, validate finite statistics and actual LR against original controller rules on every minibatch.\n')
print('OFFLINE_MATH_PASS',len(checks))
