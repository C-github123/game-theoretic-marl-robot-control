"""Reproducible descriptive analysis; training seed is the replicate, ddof=1."""
import csv,json,sys,hashlib,math,time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(sys.argv[1]);OLD=Path('/data1/tmp/masq_style_paper_20260907_031200');DIAG=Path('/data1/tmp/masq_seed1_root_cause_20260907_082420')
MODES=['legacy_abs_logratio_v1','analytic_kl_v1'];SCENARIOS=['nominal','low_friction','push_disturbance','command_change'];GROUPS=[(m,c) for m in ['masq','ours'] for c in MODES]
def atomic(p,x):
 temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');temp.replace(p)
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvout(df,name):df.to_csv(R/'tables'/name,index=False)
def md(df):
 def fmt(x):
  if x is None or (isinstance(x,float) and not math.isfinite(x)):return '未记录/不适用'
  if isinstance(x,float):return f'{x:.6g}'
  return str(x)
 return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
rows=[];nominal=[];reasons=pd.read_csv(DIAG/'failure_summary.csv').set_index('seed')
for method,mode in GROUPS:
 for seed in [1,2,3]:
  for scenario in SCENARIOS:
   out=R/'eval'/f'{method}_{mode}'/f'seed_{seed}'/scenario
   r=json.loads((out/'scenario_result.json').read_text());assert r['checkpoint_iteration']==3000 and r['eval_steps']==1500 and r['num_envs']==512 and r['evaluation_seed']==1
   ep=pd.read_csv(out/'per_episode_results.csv');falls=ep[ep.outcome=='fall'];assert len(falls)==r['fall_event_count'];assert ep.episode_length_steps.sum()==768000
   row={'method':method,'controller_mode':mode,'training_seed':seed,'scenario':scenario,'tracking_error':r['velocity_tracking_error'],'foot_slip':r['foot_slip'],'gravity_proxy_rms':r['pitch_rms'],'fall_count':len(falls),'fall_frequency_percent':len(falls)/768000*100,'fallen_environment_percent':falls.environment_id.nunique()/512*100,'mean_observed_length_steps':r['mean_episode_length'],'first_fall_time_seconds_observed':float(falls.end_step.min())*float(r['policy_dt_seconds']) if len(falls) else None,'first_failure_status':'observed' if len(falls) else 'not observed; right-censored at1500 steps','censored_segments':r['censored_episode_count'],'timeout_count':r['time_limit_event_count'],'checkpoint_sha256':r['checkpoint_sha256'],'source_result':str(out/'scenario_result.json')}
   if scenario=='push_disturbance':
    for k in ['recovery_attempt_count','recovery_success_count','recovery_failure_count','recovery_censored_count','recovery_time_success_mean_seconds']:row[k]=r[k]
    assert sum(r[k] for k in ['recovery_success_count','recovery_failure_count','recovery_censored_count'])==7168
   if scenario=='command_change':
    for k in ['settling_success_count','settling_excluded_count','settling_censored_count','settling_time','post_switch_tracking_error']:row[k]=r[k]
    sw=pd.read_csv(out/'per_switch_events.csv');assert len(sw)==14848 and sum(r[k] for k in ['settling_success_count','settling_excluded_count','settling_censored_count'])==14848
    row.update(post_switch_window_samples_mean=sw.post_window_sample_count.mean(),post_switch_window_samples_min=sw.post_window_sample_count.min(),post_switch_window_samples_max=sw.post_window_sample_count.max(),post_switch_events=14848,post_switch_partial_window_events=int((sw.post_window_sample_count<25).sum()))
   rows.append(row)
   if scenario=='nominal':
    n={k:row[k] for k in ['method','controller_mode','training_seed','fall_count','fallen_environment_percent','first_fall_time_seconds_observed','first_failure_status']}
    if mode=='analytic_kl_v1':
     d=json.loads((out/'termination_diagnostics.json').read_text());assert d['fall_count']==len(falls)
     n.update({k:d[k] for k in ['negative_roll_count','positive_roll_count','pitch_count','contact_count','other_count']});observed=np.array(d['first_failure_step_per_env']);observed=observed[observed>=0];n['first_failure_time_median_seconds_among_failed_envs']=float(np.median(observed)*float(r['policy_dt_seconds'])) if len(observed) else None;n['reason_source']='new pre-reset hook'
    elif method=='masq':
     d=reasons.loc[seed];n.update(negative_roll_count=int(d.negative_roll_term),positive_roll_count=int(d.positive_roll_term),pitch_count=int(d.pitch_term),contact_count=int(d.contact_term),other_count=0,first_failure_time_median_seconds_among_failed_envs=float(d.first_fall_step_median*.02) if math.isfinite(d.first_fall_step_median) else None,reason_source='preserved prior full nominal pre-reset diagnostic')
    else:
     assert len(falls)==0;n.update(negative_roll_count=0,positive_roll_count=0,pitch_count=0,contact_count=0,other_count=0,first_failure_time_median_seconds_among_failed_envs=None,reason_source='zero formal fall events; all fall reason counts necessarily zero')
    nominal.append(n)
df=pd.DataFrame(rows);nd=pd.DataFrame(nominal);assert len(df)==48 and len(nd)==12
csvout(df,'per_seed_all_scenarios.csv');csvout(nd,'nominal_failure_reasons.csv')
common=['tracking_error','foot_slip','gravity_proxy_rms','fall_frequency_percent','fallen_environment_percent','mean_observed_length_steps']
summary=[];numeric=[]
for method,mode in GROUPS:
 for scenario in SCENARIOS:
  d=df[(df.method==method)&(df.controller_mode==mode)&(df.scenario==scenario)];assert len(d)==3
  row={'method':method,'controller':mode,'scenario':scenario}
  for k in common:
   mean,sd=d[k].mean(),d[k].std(ddof=1);row[k]=f'{mean:.6f} ± {sd:.6f}';numeric.append({'method':method,'controller':mode,'scenario':scenario,'metric':k,'mean':mean,'sample_sd':sd,'n':3})
  summary.append(row)
sm=pd.DataFrame(summary);csvout(sm,'four_groups_four_scenarios.csv');csvout(pd.DataFrame(numeric),'common_mean_sample_sd.csv');(R/'tables/four_groups_four_scenarios.md').write_text(md(sm));(R/'paper/controller_comparison.md').write_text(md(sm))
# Full event counts and conditional times, with actual post-switch observation windows.
pushcols=['method','controller_mode','training_seed','recovery_time_success_mean_seconds','recovery_success_count','recovery_failure_count','recovery_censored_count']
cmdcols=['method','controller_mode','training_seed','post_switch_tracking_error','post_switch_window_samples_mean','post_switch_window_samples_min','post_switch_partial_window_events','settling_time','settling_success_count','settling_excluded_count','settling_censored_count']
push=df[df.scenario=='push_disturbance'][pushcols];cmd=df[df.scenario=='command_change'][cmdcols];csvout(push,'push_events_per_seed.csv');csvout(cmd,'command_events_per_seed.csv')
event_summary=[]
for scenario,cols in [('push_disturbance',pushcols[3:]),('command_change',cmdcols[3:])]:
 for method,mode in GROUPS:
  d=df[(df.method==method)&(df.controller_mode==mode)&(df.scenario==scenario)];row={'method':method,'controller':mode,'scenario':scenario}
  for k in cols:row[k]=f'{d[k].mean():.6f} ± {d[k].std(ddof=1):.6f}'
  event_summary.append(row)
csvout(pd.DataFrame(event_summary),'events_mean_sample_sd.csv')
# Stream actual minibatch logs; no legacy values inferred from analytic shadow histories.
schedules=[];itrrows=[];newtrain=[]
for method in ['masq','ours']:
 for seed in [1,2,3]:
  run=R/'checkpoints'/f'{method}_analytic_kl_s{seed}_3000';n=0;floor=0;floorafter=0;dis=0;pdah=0;adph=0;lr_output_dis=0;first=None;leave=None;period=[]
  for line in open(run/'scheduler_minibatches.jsonl'):
   x=json.loads(line);n+=1;assert x['global_minibatch']==n
   at=x['actual_lr_after']<=1e-5;floor+=x['actual_lr_before']<=1e-5;floorafter+=at
   if first is None and at:first={k:x[k] for k in ['iteration','epoch','minibatch_index','global_minibatch']}
   if first is not None and leave is None and not at:leave={k:x[k] for k in ['iteration','epoch','minibatch_index','global_minibatch']}
   dis+=x['analytic_decision']!=x['proxy_decision'];pdah+=x['proxy_decision']=='decrease' and x['analytic_decision'] in ['increase','hold'];adph+=x['analytic_decision']=='decrease' and x['proxy_decision'] in ['increase','hold']
   for name,st in x['optimizers'].items():assert st['step_counters']==[n]
   shadow_lr=max(1e-5,x['actual_lr_before']/1.5) if x['proxy_decision']=='decrease' else min(1e-2,x['actual_lr_before']*1.5) if x['proxy_decision']=='increase' else x['actual_lr_before']
   lr_output_dis+=shadow_lr!=x['actual_lr_after']
   period.append(x)
   if n%20==0:
    itrrows.append({'method':method,'seed':seed,'iteration':x['iteration'],'lr_before_min':min(t['actual_lr_before'] for t in period),'lr_before_mean':np.mean([t['actual_lr_before'] for t in period]),'lr_before_max':max(t['actual_lr_before'] for t in period),'lr_after_min':min(t['actual_lr_after'] for t in period),'lr_after_mean':np.mean([t['actual_lr_after'] for t in period]),'lr_after_max':max(t['actual_lr_after'] for t in period),'analytic_kl':np.mean([t['analytic_kl'] for t in period]),'proxy':np.mean([t['legacy_abs_logratio'] for t in period]),'disagreement':np.mean([t['analytic_decision']!=t['proxy_decision'] for t in period])});period=[]
  assert n==60000
  schedules.append({'method':method,'seed':seed,'controller':'analytic_kl_v1','recorded_minibatches':n,'first_floor_after_schedule':json.dumps(first) if first else 'never observed','first_departure_after_floor':json.dumps(leave) if leave else 'not observed / no floor entry','fraction_updates_using_floor':floor/n,'fraction_schedule_outputs_at_floor':floorafter/n,'decision_disagreement_fraction':dis/n,'bounded_lr_output_disagreement_fraction':lr_output_dis/n,'proxy_decrease_analytic_hold_or_increase_fraction':pdah/n,'analytic_decrease_proxy_hold_or_increase_fraction':adph/n})
  schedules.append({'method':method,'seed':seed,'controller':'legacy_abs_logratio_v1','recorded_minibatches':0,'first_floor_after_schedule':'unrecorded; first iteration end at floor','first_departure_after_floor':'unrecorded','fraction_updates_using_floor':None,'fraction_schedule_outputs_at_floor':None,'decision_disagreement_fraction':None,'bounded_lr_output_disagreement_fraction':None,'proxy_decrease_analytic_hold_or_increase_fraction':None,'analytic_decrease_proxy_hold_or_increase_fraction':None})
  for line in open(run/'training_diagnostics.jsonl'):
   x=json.loads(line);d={'method':method,'controller':'analytic_kl_v1','seed':seed,'iteration':x['iteration'],'environment_transitions':x['env_steps'],'episode_length':x['episode_length'],'learning_rate_end':x['lr_after'],'analytic_kl':x['analytic_kl_mean'],'proxy':x['proxy_mean'],'tracking_pre_reset':x['termination']['tracking_pre_reset'],'negative_roll_count':x['termination']['negative_roll_count'],'positive_roll_count':x['termination']['positive_roll_count'],'early_negative_roll_count':x['termination']['early_negative_roll_count'],'fall_count':x['termination']['fall_count']};newtrain.append(d)
sched=pd.DataFrame(schedules);iters=pd.DataFrame(itrrows);nt=pd.DataFrame(newtrain);assert len(nt)==18000;csvout(sched,'scheduler_summary.csv');csvout(iters,'scheduler_per_iteration.csv');csvout(nt,'analytic_training_curves.csv')
legacy=pd.read_csv(OLD/'tables/training_curves_with_proposed.csv');legacy=legacy[legacy.training_seed.isin([1,2,3])].copy();legacy['method']=legacy.method.map(lambda x:'masq' if x=='masq_style' else 'ours');legacy['controller']='legacy_abs_logratio_v1';legacy=legacy.rename(columns={'training_seed':'seed','mean_episode_length':'episode_length','learning_rate':'learning_rate_end','kl':'proxy'});legacy['analytic_kl']=np.nan
# Ours' original merged comparison CSV omitted KL; recover only its ACTUAL recorded iteration means.
for seed in [1,2,3]:
 source=R/'legacy_training'/f'ours_s{seed}_scalar_history.csv';history=pd.read_csv(source);kl=history[history.tag=='Loss/kl'].set_index('iteration').value
 assert len(kl)==3000
 mask=(legacy.method=='ours')&(legacy.seed==seed)
 legacy.loc[mask,'proxy']=legacy.loc[mask,'iteration'].map(lambda i:float(kl.loc[int(i)-1]))
lt=legacy[['method','controller','seed','iteration','environment_transitions','episode_length','learning_rate_end','proxy','analytic_kl']];assert len(lt)==18000,(len(lt),lt.groupby(['method','seed']).size());alltrain=pd.concat([lt,nt],ignore_index=True);csvout(alltrain,'all_training_curves.csv')
# Descriptive paired seed labels, not bitwise trajectories or significance tests.
comparisons=[]
for label,m0,c0,m1,c1 in [('A','masq',MODES[0],'masq',MODES[1]),('B','ours',MODES[0],'ours',MODES[1]),('C','masq',MODES[0],'ours',MODES[0]),('D','masq',MODES[1],'ours',MODES[1])]:
 for scenario in SCENARIOS:
  a=df[(df.method==m0)&(df.controller_mode==c0)&(df.scenario==scenario)];b=df[(df.method==m1)&(df.controller_mode==c1)&(df.scenario==scenario)]
  for metric in common:comparisons.append({'comparison':label,'from_method':m0,'from_controller':c0,'to_method':m1,'to_controller':c1,'scenario':scenario,'metric':metric,'from_mean':a[metric].mean(),'to_mean':b[metric].mean(),'difference_to_minus_from':b[metric].mean()-a[metric].mean()})
comp=pd.DataFrame(comparisons);csvout(comp,'comparisons_A_B_C_D.csv')
# Figures: raw per-seed data remains in CSV; rolling means are only visual smoothing.
plt.rcParams.update({'font.size':10})
for field,ylabel,log in [('episode_length','Training completed-episode length (steps)',False),('learning_rate_end','Actual end-of-iteration learning rate',True),('proxy','Absolute sampled log-ratio proxy',True)]:
 fig,axs=plt.subplots(1,2,figsize=(13,4),sharey=True)
 for ax,method in zip(axs,['masq','ours']):
  for mode,color in zip(MODES,['#777777','#1867ad']):
   d=alltrain[(alltrain.method==method)&(alltrain.controller==mode)];pv=d.pivot(index='iteration',columns='seed',values=field).sort_index();pv=pv.rolling(25,min_periods=1).mean() if field!='learning_rate_end' else pv
   for seed in [1,2,3]:ax.plot(pv.index,pv[seed],color=color,alpha=.22,lw=.6)
   mean=pv.mean(axis=1);sd=pv.std(axis=1,ddof=1);ax.plot(pv.index,mean,color=color,label=mode);ax.fill_between(pv.index,(mean-sd).clip(lower=1e-12) if log else mean-sd,mean+sd,color=color,alpha=.13)
  if log:ax.set_yscale('log')
  ax.set_title(method.upper());ax.set_xlabel('Iteration (98304 transitions/iteration)');ax.grid(alpha=.2)
 axs[0].set_ylabel(ylabel);axs[1].legend(fontsize=8);fig.suptitle('Mean +/- sample SD across 3 training seeds; thin lines: seeds; '+('25-iteration rolling means' if field!='learning_rate_end' else 'unsmoothed end-of-iteration LR'),fontsize=10);fig.tight_layout(rect=(0,0,1,.95));fig.savefig(R/'figures'/f'{field}.png',dpi=180);fig.savefig(R/'figures'/f'{field}.pdf');plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(13,8))
for col,method in enumerate(['masq','ours']):
 for seed in [1,2,3]:
  d=nt[(nt.method==method)&(nt.seed==seed)];axs[0,col].plot(d.iteration,d.analytic_kl.rolling(25,min_periods=1).mean(),label=f'seed{seed}');axs[1,col].plot(d.iteration,d.negative_roll_count.rolling(25,min_periods=1).mean(),label=f'seed{seed}')
 axs[0,col].set_title(method.upper()+' analytic KL');axs[1,col].set_title('Pre-reset negative-roll events / iteration');axs[0,col].axhline(.01,color='gray',ls='--')
 for row in [0,1]:axs[row,col].legend();axs[row,col].grid(alpha=.2);axs[row,col].set_xlabel('Iteration')
fig.suptitle('25-iteration rolling means; analytic controller only; legacy signed-roll history unrecorded',fontsize=10);fig.tight_layout(rect=(0,0,1,.95));fig.savefig(R/'figures/analytic_kl_and_negative_roll.png',dpi=180);fig.savefig(R/'figures/analytic_kl_and_negative_roll.pdf');plt.close(fig)
# Reports generated only from final full-budget artifacts.
text='四组正式受控比较已完成：复用6个legacy runs，新增6个analytic runs，每个3000轮；新增24次冻结正式评估。完成预算不表示策略成功。所有seed均保留。\n\n'
text+='共同指标为tracking error、foot slip、projected-gravity-x RMS（不是roll RMS）、每env-step跌倒事件频率%、至少一次跌倒环境%、含截尾片段的平均观察长度。均值±sample SD，ddof1,n3。\n\n'+md(sm)
for label,title in [('A','MASQ legacy → analytic'),('B','Ours legacy → analytic'),('C','legacy: MASQ → Ours'),('D','analytic: MASQ → Ours')]:
 text+='\n'+label+'. '+title+'（差值=后者−前者；误差/滑移/跌倒频率越低越好）\n\n'+md(comp[(comp.comparison==label)&(comp.metric.isin(['tracking_error','foot_slip','fall_frequency_percent','mean_observed_length_steps']))][['scenario','metric','from_mean','to_mean','difference_to_minus_from']])
text+='\nNominal所有种子的终止前原因和首次失败时间；未观察到失败时首次失败时间缺失，而非把30秒当成成功事件时间。\n\n'+md(nd)+'\nPush条件恢复时间（仅成功事件）；成功/失败/截尾逐seed计数：\n\n'+md(push)+'\nCommand条件首次阈值进入时间（不是持续稳定时间），保留后续跌倒排除和截尾；实际窗口长度一并报告：\n\n'+md(cmd)
text+='\n事件指标四组均值±sample SD（ddof1，训练seed为重复单位）：\n\n'
for scenario in ['push_disturbance','command_change']:
 text+=md(pd.DataFrame(event_summary).query('scenario == @scenario').dropna(axis=1,how='all'))+'\n'
text+='\n真实minibatch调度摘要（floor比例使用actual_lr_before；首次触底使用actual_lr_after，统计到minibatch）：\n\n'+md(sched)
text+='\n六个旧组的minibatch级历史未记录，不从影子日志补齐。新组影子决定只描述同一batch上的选择差异。训练曲线按同一累计预算比较；legacy没有训练期signed-roll日志，相应曲线不填补。3个训练seed不支持强显著性或普遍失败概率，512环境不是512次训练重复。\n\n启动异常：Ours第一次3个进程在配置审计阶段、任何训练更新之前，因空init_member_classes辅助字段被拒绝。审计修正仅接受该序列化元数据，保留全部失败日志并重新初始化原定3个seed；没有因表现重启。原始训练语义和source freeze文件未修改，额外入口hash已记录。CSV元数据兼容性检查中曾有一次临时编辑，但完整检查确认原writer已筛选字段，故在任何评估运行前撤回并恢复原冻结哈希。\n'
(R/'FORMAL_RESULTS_REPORT.md').write_text(text)
causal='调度器替换的证据分为真实LR历史、同batch影子判断及最终控制表现。以下均为本配置、固定预算和固定评估协议的小样本描述；不证明唯一根因，不证明zero-sum的单独因果贡献。\n\n'
for method in ['masq','ours']:
 causal+=method.upper()+'各seed nominal前后：\n\n'
 for seed in [1,2,3]:
  a=df[(df.method==method)&(df.training_seed==seed)&(df.scenario=='nominal')].set_index('controller_mode');n=nd[(nd.method==method)&(nd.training_seed==seed)].set_index('controller_mode')
  causal+=f"Seed{seed}: tracking {a.loc[MODES[0],'tracking_error']:.6f} → {a.loc[MODES[1],'tracking_error']:.6f}; falls {int(a.loc[MODES[0],'fall_count'])} → {int(a.loc[MODES[1],'fall_count'])}; negative-roll {int(n.loc[MODES[0],'negative_roll_count'])} → {int(n.loc[MODES[1],'negative_roll_count'])}.\n\n"
causal+='Actor和critic的LR原本同步，本轮继续同步；因此不能将效果单独分解为actor探索、critic拟合或某一维std变化的贡献。调度分支不同也可能因上下限而给出相同LR，故额外报告bounded_lr_output_disagreement_fraction。\n\n'
causal+='全部四场景退化或改善及新失败见A/B比较和逐seed事件表，不只看Seed1。若Seed1改善，可归因于该受控统计量替换影响了本次训练结果，但无法把共有proxy问题判为唯一原因；初始参数历史未保存，PhysX非bitwise，旧组不是同期重跑。若仍有失败，说明修正不足以消除失败，不否定proxy并非KL这一数学事实。若指标更差，保留且不继续调阈值。\n\n解析KL公式统一但MASQ每腿3D与Ours每role12D、不同action routing并不等价于同一整机器人KL约束。Ours role KL不得相加称为真实12D施加动作KL；本轮未严谨计算该量。timeout gamma V(s_t)近似作为独立局限保留。\n'
(R/'CAUSAL_INTERPRETATION.md').write_text(causal)
(R/'PAPER_IMPACT.md').write_text('论文应将legacy controller results与analytic-KL controller results分开呈现，并保留A/B/C/D四类比较。若采用新协议，MASQ和Ours必须同时更新主表、训练设置与曲线；禁止跨控制器方法比较。MASQ继续称MASQ-style four-leg cooperative MARL baseline，不是原始MASQ完整复现。\n\n旧reward-allocation消融及其他baseline仍属于legacy协议。本轮未重训它们，也未把新Ours数值填入旧消融表。若论文要宣称全部实验统一analytic-KL，需后续单独统一相关消融/baseline；本轮结果不单独证明zero-sum贡献。旧原表不覆盖，新表见paper/controller_comparison.md。\n')
# Integrity: unchanged frozen sources and all copied legacy metrics; all run artifacts meet requirements.
freeze=json.loads((R/'audit/source_freeze.json').read_text());changed=[p for p,h in freeze.items() if sh(R/p)!=h];metadata_format_changes=[]
for p in list(changed):
 if p=='source_snapshot/frozen_evaluation_protocol/SHA256.json':
  assert json.loads((R/p).read_text())==json.loads((OLD/p).read_text())
  changed.remove(p);metadata_format_changes.append(p)
assert not changed,changed
newhash=json.loads((R/'audit/launch_audit_v2.json').read_text())['new_entry_sha256'];assert sh(R/'scripts/controlled_train_audit_v2.py')==newhash
legacy_checks=[]
for method,mode in GROUPS:
 if mode!=MODES[0]:continue
 for seed in [1,2,3]:
  for sc in SCENARIOS:
   a=OLD/'eval'/('masq_style' if method=='masq' else 'proposed_reused')/f'seed_{seed}'/sc/'scenario_result.json';b=R/'eval'/f'{method}_{mode}'/f'seed_{seed}'/sc/'scenario_result.json';assert sh(a)==sh(b);legacy_checks.append(str(a))
final={'complete':True,'stage':'complete','legacy_runs_reused':6,'new_runs_completed':6,'new_runs_with_optimizer_updates':6,'pretraining_failed_processes':3,'iterations_per_new_run':3000,'new_evaluations_completed':24,'all_evaluations_in_comparison':48,'training_seed_replicates_per_group':3,'mean_sd_ddof':1,'training_source_hashes_unchanged':True,'evaluation_adapter_matches_original_freeze':True,'scientific_training_and_evaluation_semantics_frozen':True,'legacy_result_files_unchanged':True,'equivalent_protocol_hash_manifest_serialization_changes':metadata_format_changes,'missing':['historical legacy minibatch distributions/decisions/floor history','historical initial parameter hashes','legacy training signed-roll histories','rigorous routed Ours 12D action distribution KL'],'limitations':['three training seeds; one evaluation seed','no unique-root-cause claim','different policy dimensions retain original thresholds','timeout V(s_t) approximation unchanged'],'pretraining_audit_fix':'empty init_member_classes metadata only; no training update before failure','completed_at_unix':time.time()}
atomic(R/'audit/final_verification.json',dict(final,verified_frozen_files=len(freeze),legacy_result_files=len(legacy_checks)))
atomic(R/'audit/checkpoint_inventory.json',[{'path':str(p.relative_to(R)),'sha256':sh(p),'bytes':p.stat().st_size} for p in sorted((R/'checkpoints').glob('*/*.pt'))])
manifest={str(p.relative_to(R)):sh(p) for p in R.rglob('*') if p.is_file() and p.suffix not in ['.pt'] and p.name not in ['OUTPUT_MANIFEST.json','STATUS.json','FINAL_STATUS.json']}
atomic(R/'OUTPUT_MANIFEST.json',manifest);atomic(R/'FINAL_STATUS.json',final);atomic(R/'STATUS.json',final)
print(md(sm));print('FINAL_COMPLETE',R)
