"""Rebuild publication tables and figures, verifying raw evaluations (CPU only)."""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
SC=['nominal','low_friction','push_disturbance','command_change']
METRICS=['tracking_error','foot_slip','projected_gravity_x_rms','fall_event_frequency_percent','fallen_environment_percent']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_result(d,group,seed,sc):
 p=d/'scenario_result.json'; v=json.loads(p.read_text()); val=json.loads((d/'validation.json').read_text())
 assert val['status']=='PASS' and val['result_sha256']==sha(p)
 assert v['checkpoint_iteration']==3000 and v['num_envs']==512 and v['eval_steps']==1500 and v['evaluation_seed']==1 and v['training_seed']==seed and v['scenario']==sc
 ep=pd.read_csv(d/'per_episode_results.csv');st=pd.read_csv(d/'per_step_metrics.csv')
 assert len(st)==1500 and ep.episode_length_steps.sum()==768000
 falls=ep[ep.outcome=='fall'];assert len(falls)==v['fall_event_count']
 assert all(ep.checkpoint_sha256==v['checkpoint_sha256'])
 protocol=json.loads((d/'resolved_protocol.json').read_text())
 reference=json.loads((R/'comparison/eval/ours_analytic_kl_v1/seed_1/nominal/resolved_protocol.json').read_text())
 assert protocol['dependency_hashes']==reference['dependency_hashes']
 assert v['initial_reset_suppressed_count']==512 and v['time_limit_event_count']==0
 if sc=='push_disturbance':
  events=pd.read_csv(d/'recovery_events.csv');assert len(events)==7168==v['recovery_attempt_count'] and events.event_id.is_unique
  for outcome in ['success','failure','censored']:assert (events.outcome==outcome).sum()==v['recovery_'+outcome+'_count']
 if sc=='command_change':
  events=pd.read_csv(d/'per_switch_events.csv');assert len(events)==14848 and events.switch_event_id.is_unique
  assert all(events.command_sequence_sha256=='a635f811944373e31f6627852af011ca4ebbc1d79f8e27b6573fce54ae260968')
  for outcome in ['success','censored','excluded']:assert (events.outcome==outcome).sum()==v['settling_'+outcome+'_count']
 for metric in ['velocity_tracking_error','foot_slip']:assert math.isclose(st[metric].mean(),v[metric],rel_tol=1e-8,abs_tol=1e-10)
 assert math.isclose(np.sqrt(st.pitch_square.mean()),v['pitch_rms'],rel_tol=1e-8)
 return dict(group=group,training_seed=seed,scenario=sc,tracking_error=v['velocity_tracking_error'],foot_slip=v['foot_slip'],projected_gravity_x_rms=v['pitch_rms'],fall_event_frequency_percent=len(falls)/768000*100,fallen_environment_percent=falls.environment_id.nunique()/512*100,fall_event_count=len(falls),checkpoint_sha256=v['checkpoint_sha256'],source_result=str(p.relative_to(R)))
def summary(rows):
 f=pd.DataFrame(rows); out=[]
 for (g,s),x in f.groupby(['group','scenario'],sort=False):
  assert len(x)==3 and set(x.training_seed)=={1,2,3}
  d=dict(group=g,scenario=s,n_training_seeds=3)
  for m in METRICS:d[m+'_mean']=x[m].mean();d[m+'_sample_sd']=x[m].std(ddof=1)
  out.append(d)
 return f,pd.DataFrame(out)
def publish(rows,dest,name):
 dest.mkdir(parents=True,exist_ok=True);f,s=summary(rows)
 f.to_csv(dest/(name+'_per_seed.csv'),index=False,float_format='%.17g');s.to_csv(dest/(name+'_summary.csv'),index=False,float_format='%.17g')
 display=s[['group','scenario']].copy()
 for m in METRICS:display[m]=[f'{a:.6f} ± {b:.6f}' for a,b in zip(s[m+'_mean'],s[m+'_sample_sd'])]
 (dest/(name+'.md')).write_text('| '+' | '.join(display.columns)+' |\n| '+' | '.join(['---']*len(display.columns))+' |\n'+'\n'.join('| '+' | '.join(row)+' |' for row in display.itertuples(index=False,name=None))+'\n')
 tex=display.copy()
 for c in tex:tex[c]=tex[c].str.replace('_',r'\_',regex=False).str.replace('±',r'$\pm$',regex=False)
 tex.columns=[c.replace('_',r'\_') for c in tex.columns]
 (dest/(name+'.tex')).write_text(r'\resizebox{\textwidth}{!}{%'+'\n'+tex.to_latex(index=False,escape=False)+'}\n')
 return f,s
main=[]
for method,group in [('masq','MASQ-K'),('ours','Ours-K')]:
 for seed in [1,2,3]:
  for sc in SC:main.append(read_result(R/'comparison'/'eval'/f'{method}_analytic_kl_v1'/f'seed_{seed}'/sc,group,seed,sc))
f,ms=publish(main,R/'tables','main_comparison')
old=pd.read_csv(R/'comparison'/'paper_finalization'/'analytic_main_results.csv').set_index(['group','scenario'])
new=ms.set_index(['group','scenario'])
for c in old.columns:assert np.allclose(old[c],new.loc[old.index,c],rtol=1e-10,atol=1e-12)
# Missing runs are an error, never silently omitted or replaced by training rewards.
sens=[dict(x,group='C0') for x in main if x['group']=='Ours-K']
for group in ['QS_LOW','QS_HIGH','K_LOW','K_HIGH','QC_LOW','QC_HIGH']:
 for seed in [1,2,3]:
  for sc in SC:sens.append(read_result(R/'sensitivity'/'eval'/group/f'seed_{seed}'/sc,group,seed,sc))
f,ss=publish(sens,R/'tables','hyperparameter_sensitivity')
figdir=R/'figures';figdir.mkdir(exist_ok=True)
config=json.loads((R/'sensitivity'/'experiment_manifest.json').read_text())['configs']
LABELS={'tracking_error':'Tracking error (m/s)','foot_slip':'Foot slip (m/s)','projected_gravity_x_rms':'Projected-gravity-x RMS','fall_event_frequency_percent':'Fall events / environment-step (%)','fallen_environment_percent':'Environments with a fall (%)'}
for metric in METRICS:
 fig,axs=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
 for ax,(parameter,groups) in zip(axs,[('q_scale',['QS_LOW','C0','QS_HIGH']),('kappa',['K_LOW','C0','K_HIGH']),('q_clip',['QC_LOW','C0','QC_HIGH'])]):
  for sc in SC:
   subset=ss[ss.scenario==sc].set_index('group').loc[groups]
   ax.errorbar([config[g][parameter] for g in groups],subset[metric+'_mean'],yerr=subset[metric+'_sample_sd'],marker='o',capsize=3,label=sc)
  ax.set_xlabel(parameter);ax.set_ylabel(LABELS[metric]);ax.set_xticks([config[g][parameter] for g in groups]);ax.grid(alpha=.2)
 axs[-1].legend(fontsize=7);fig.suptitle('Mean ± sample SD across 3 training seeds')
 for ext in ['pdf','png']:fig.savefig(figdir/(metric+'_sensitivity.'+ext),dpi=220)
 plt.close(fig)
checks={'status':'PASS','comparison_evaluations_verified':24,'new_sensitivity_evaluations_verified':72,'reused_center_evaluations':12,'unique_sensitivity_configurations':7,'seeds':[1,2,3],'sample_sd_ddof':1,'original_main_table_reproduced':True}
(R/'VALIDATION.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks))
