"""Dedicated controller intervention and inert observers; no training defaults changed."""
import csv,hashlib,json,math,random
from pathlib import Path
import numpy as np
import torch
MODES=('legacy_abs_logratio_v1','analytic_kl_v1')
def atomic(path,obj):
 p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tensor_hash(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def state_hashes(model):return {k:tensor_hash(v) for k,v in model.state_dict().items()}
@torch.no_grad()
def analytic(old_mu,old_std,mu,std):
 # Float64 arithmetic avoids self-KL cancellation; no epsilon or clipping.
 om,os,m,s=[x.detach().double() for x in (old_mu,old_std,mu,std)]
 if not all(bool(torch.isfinite(x).all()) for x in (om,os,m,s)) or not bool(((os>0)&(s>0)).all()):raise FloatingPointError('Non-finite distribution or nonpositive std')
 k=torch.log(s/os)+(os.square()+(om-m).square())/(2*s.square())-.5
 if float(k.min()) < -1e-12 or not bool(torch.isfinite(k).all()):raise FloatingPointError('Invalid analytic KL')
 return k

def decision(stat,lr,desired=.01):
 if stat>2*desired:return 'decrease',max(1e-5,lr/1.5)
 if 0<stat<.5*desired:return 'increase',min(1e-2,lr*1.5)
 return 'hold',lr

def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

class JsonLines:
 def __init__(self,p):self.f=open(p,'a',buffering=1024*1024)
 def write(self,x):self.f.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
 def flush(self):self.f.flush()

class TerminationObserver:
 def __init__(self,env,path,iteration=lambda:0):
  self.env=env;self.iteration=iteration;self.steps=0;self.rows=[];self.fixed=JsonLines(Path(path)/'fixed_env_pre_reset.jsonl');self.first=np.full(env.num_envs,-1,dtype=np.int64);self.totals={};original=env.check_termination
  def check():
   original();self.observe()
  env.check_termination=check
 def observe(self):
  e=self.env;self.steps+=1
  fail=e.reset_buf.bool() & ~e.time_out_buf.bool()
  neg=e.rpy[:,0]<-.8;pos=e.rpy[:,0]>.8;pitch=e.rpy[:,1].abs()>1
  contact=(torch.norm(e.contact_forces[:,e.termination_contact_indices,:],dim=-1)>1).any(dim=1)
  vals={'fall_count':fail.sum(),'negative_roll_count':(fail&neg).sum(),'positive_roll_count':(fail&pos).sum(),'pitch_count':(fail&pitch).sum(),'contact_count':(fail&contact).sum(),'other_count':(fail&~(neg|pos|pitch|contact)).sum(),'timeout_count':e.time_out_buf.sum(), 'early_negative_roll_count':(fail&neg&(e.episode_length_buf<25)).sum(), 'tracking_pre_reset':(e.commands[:,:2]-e.base_lin_vel[:,:2]).norm(dim=1).mean(),'gravity_square_pre_reset':e.projected_gravity[:,0].square().mean()}
  row={k:float(v) for k,v in vals.items()};self.rows.append(row)
  for k,v in row.items():self.totals[k]=self.totals.get(k,0)+v
  ids=fail.nonzero(as_tuple=False).flatten().cpu().numpy();new=ids[self.first[ids]<0];self.first[new]=self.steps
  it=self.iteration()
  if it%25==0 and (self.steps-1)%24==0:
   self.fixed.write({'iteration':it+1,'step':self.steps,'env_ids':list(range(min(16,e.num_envs))),'episode_length':e.episode_length_buf[:16].tolist(),'rpy':e.rpy[:16].tolist(),'height':e.root_states[:16,2].tolist(),'fall':fail[:16].tolist(),'tracking':(e.commands[:16,:2]-e.base_lin_vel[:16,:2]).norm(dim=1).tolist()});self.fixed.flush()
 def take(self):
  n=len(self.rows);result={k:sum(r[k] for r in self.rows)/(n if k.endswith('pre_reset') else 1) for k in self.rows[0]} if n else {};self.rows=[];return result
 def summary(self):return dict(self.totals,first_failure_step_per_env=self.first.tolist(),termination_reason_counts_overlap=True)
 def close(self):
  self.fixed.f.close()
  for log in getattr(self,'controller_logs',()):log.f.close()

def install(runner,method,seed,run,mode):
 assert mode in MODES
 run=Path(run);alg=runner.alg;model=alg.actor_critic;storage=alg.storage
 agents=tuple(model.agent_names) if method=='masq' else tuple(alg.agents)
 optimizers={k:getattr(alg,k+'_optimizer') for k in (('actor','critic') if method=='masq' else ('swing','stance','critic'))}
 assert alg.schedule=='adaptive' and alg.desired_kl==.01 and alg.learning_rate==.001
 storage.old_means={a:torch.zeros_like(storage.actions[a]) for a in agents};storage.old_stds={a:torch.zeros_like(storage.actions[a]) for a in agents}
 observer=TerminationObserver(runner.env,run,lambda:runner.current_learning_iteration)
 mb_log=JsonLines(run/'scheduler_minibatches.jsonl');train_log=JsonLines(run/'training_diagnostics.jsonl')
 observer.controller_logs=(mb_log,train_log)
 ctx={'collect':False,'old':{},'stats':{},'batch':None,'batch_n':0,'iteration_rows':[],'optimizer_stats':{}}
 original_dist=model._distribution
 def distribution(agent,obs):
  dist=original_dist(agent,obs)
  if ctx['collect']:ctx['old'][agent]=(dist.mean.detach().clone(),dist.stddev.detach().clone())
  elif ctx['batch'] is not None:
   mb=ctx['batch'];kl=analytic(mb['old_means'][agent],mb['old_stds'][agent],dist.mean,dist.stddev)
   ctx['stats'][agent]={'analytic_kl':float(kl.sum(-1).mean()),'kl_per_dim':kl.mean(0).cpu().tolist(),'kl_per_dim_mean':float(kl.mean()),'dimensions':int(kl.shape[-1])}
  return dist
 model._distribution=distribution
 original_act=alg.act
 def act(obs,critic_obs):
  ctx['collect']=True;ctx['old']={}
  try:out=original_act(obs,critic_obs)
  finally:ctx['collect']=False
  alg.transition.old_distributions=ctx['old'];return out
 alg.act=act
 original_add=storage.add_transitions
 def add(tr):
  for a in agents:
   mu,std=tr.old_distributions[a];storage.old_means[a][storage.step].copy_(mu);storage.old_stds[a][storage.step].copy_(std)
  return original_add(tr)
 storage.add_transitions=add
 original_gen=storage.mini_batch_generator
 def batches(n,e):
  for i,mb in enumerate(original_gen(n,e)):
   ctx.update(batch=mb,batch_n=i,stats={},optimizer_stats={});yield mb
  ctx['batch']=None
 storage.mini_batch_generator=batches
 original_eval=model.evaluate_actor
 def evaluate_actor(agent,obs,actions):
  logp,ent=original_eval(agent,obs,actions)
  if ctx['batch'] is not None:ctx['stats'][agent]['legacy_abs_logratio']=float((ctx['batch']['old_log_probs'][agent]-logp.detach()).abs().mean())
  return logp,ent
 model.evaluate_actor=evaluate_actor
 # Observe exactly the existing clip call, preserving its parameter iterator and return.
 original_clip=torch.nn.utils.clip_grad_norm_
 param_to_opt={id(p):name for name,opt in optimizers.items() for g in opt.param_groups for p in g['params']}
 def clip(parameters,*args,**kwargs):
  ps=list(parameters);out=original_clip(ps,*args,**kwargs)
  if ps:ctx.setdefault('preclip',{})[param_to_opt[id(ps[0])]]=float(out)
  return out
 torch.nn.utils.clip_grad_norm_=clip
 for name,opt in optimizers.items():
  original_step=opt.step
  def step(*args,_name=name,_opt=opt,_original=original_step,**kwargs):
   ps=[p for g in _opt.param_groups for p in g['params']];before=[p.detach().clone() for p in ps]
   used=[float(g['lr']) for g in _opt.param_groups];out=_original(*args,**kwargs)
   delta=float(torch.stack([(p.detach()-q).square().sum() for p,q in zip(ps,before)]).sum().sqrt())
   counters=sorted(set(int(s['step'].item()) for s in _opt.state.values() if 'step' in s))
   if not math.isfinite(delta):raise FloatingPointError('Nonfinite actual parameter update')
   ctx['optimizer_stats'][_name]={'lr_used':used,'step_counters':counters,'update_l2':delta,'preclip_gradient_norm':ctx.get('preclip',{}).get(_name)}
   return out
  opt.step=step
 original_schedule=alg._maybe_update_learning_rate
 def schedule(proxy):
  stats=ctx['stats'];assert set(stats)==set(agents)
  kl=sum(stats[a]['analytic_kl'] for a in agents)/len(agents);proxy_value=float(proxy)
  assert math.isclose(proxy_value,sum(stats[a]['legacy_abs_logratio'] for a in agents)/len(agents),rel_tol=2e-6,abs_tol=2e-7)
  before=float(alg.learning_rate);ad,alr=decision(kl,before,alg.desired_kl);pd,plr=decision(proxy_value,before,alg.desired_kl)
  chosen=torch.tensor(kl,dtype=torch.float64,device=proxy.device) if mode=='analytic_kl_v1' else proxy
  original_schedule(chosen)
  after=float(alg.learning_rate);assert after==(alr if mode=='analytic_kl_v1' else plr)
  assert all(all(x==before for x in st['lr_used']) for st in ctx['optimizer_stats'].values())
  assert len(ctx['optimizer_stats'])==len(optimizers)
  i=ctx['batch_n'];row={'method':method,'training_seed':seed,'controller_mode':mode,'iteration':runner.current_learning_iteration+1,'epoch':i//alg.num_mini_batches+1,'minibatch_index':i%alg.num_mini_batches+1,'global_minibatch':runner.current_learning_iteration*20+i+1,'optimizer_policy_identity':list(optimizers),'actual_lr_before':before,'actual_lr_after':after,'analytic_kl':kl,'legacy_abs_logratio':proxy_value,'policies':stats,'desired_kl':alg.desired_kl,'actual_schedule_decision':ad if mode=='analytic_kl_v1' else pd,'shadow_schedule_decision':pd if mode=='analytic_kl_v1' else ad,'analytic_decision':ad,'proxy_decision':pd,'optimizers':ctx['optimizer_stats']}
  mb_log.write(row);ctx['iteration_rows'].append(row)
 alg._maybe_update_learning_rate=schedule
 original_log=runner._log_iteration
 def log_iteration(*args,**kwargs):
  original_log(*args,**kwargs);rows=ctx['iteration_rows'];assert len(rows)==20
  losses=args[1];assert all(math.isfinite(float(x)) for x in losses.values())
  row={'method':method,'training_seed':seed,'controller_mode':mode,'iteration':runner.current_learning_iteration,'env_steps':runner.current_learning_iteration*4096*24,'episode_length':sum(runner.lenbuffer)/len(runner.lenbuffer) if runner.lenbuffer else None,'reward':sum(runner.rewbuffer)/len(runner.rewbuffer) if runner.rewbuffer else None,'losses':losses,'lr_before_min':min(x['actual_lr_before'] for x in rows),'lr_before_mean':sum(x['actual_lr_before'] for x in rows)/20,'lr_before_max':max(x['actual_lr_before'] for x in rows),'lr_after':rows[-1]['actual_lr_after'],'analytic_kl_mean':sum(x['analytic_kl'] for x in rows)/20,'proxy_mean':sum(x['legacy_abs_logratio'] for x in rows)/20,'decision_disagreement_fraction':sum(x['analytic_decision']!=x['proxy_decision'] for x in rows)/20,'termination':observer.take(),'std':{k:v.detach().exp().cpu().tolist() for k,v in model.named_parameters() if 'log_std' in k},'log_std':{k:v.detach().cpu().tolist() for k,v in model.named_parameters() if 'log_std' in k},'optimizers':{k:{'mean_update_l2':sum(x['optimizers'][k]['update_l2'] for x in rows)/20,'mean_preclip_gradient_norm':sum(x['optimizers'][k]['preclip_gradient_norm'] for x in rows)/20,'step_counters':rows[-1]['optimizers'][k]['step_counters']} for k in optimizers}}
  row['env_steps']=runner.current_learning_iteration*runner.env.num_envs*runner.num_steps_per_env
  train_log.write(row);train_log.flush();mb_log.flush();ctx['iteration_rows']=[]
  if runner.current_learning_iteration%25==0:atomic(run/'progress.json',{'iteration':runner.current_learning_iteration,'episode_length':row['episode_length'],'lr':row['lr_after'],'finite':True});print('CONTROLLED_PROGRESS',method,seed,runner.current_learning_iteration,row['episode_length'],row['lr_after'],flush=True)
 runner._log_iteration=log_iteration
 original_save=runner.save
 def save(path):
  original_save(path);state=torch.load(path,map_location='cpu');state['controller_mode']=mode;state['training_seed']=seed;state['method']=method;state['learning_rate']=alg.learning_rate;state['controller_rng_state']=rng_state();state['source_freeze_sha256']=sha(run/'source_manifest.json');torch.save(state,path)
 runner.save=save
 initial={'model_state_dict':model.state_dict(),'parameter_hashes':state_hashes(model),'iteration':0,'controller_mode':mode,'training_seed':seed,'method':method,'rng_state':rng_state()}
 torch.save(initial,run/'initial_state.pt');atomic(run/'initial_parameter_hashes.json',initial['parameter_hashes'])
 return observer
