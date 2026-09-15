"""Offline-only paper finalization. Never imports simulation or training code."""
import json, hashlib, sys, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(sys.argv[1]); P=R/'paper_finalization';P.mkdir(exist_ok=True)
(P/'figures').mkdir(exist_ok=True);(P/'scripts').mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def dump(name,x): (P/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def save(name,df):df.to_csv(P/name,index=False,float_format='%.17g')
def md(df):
 def v(x):return '—' if pd.isna(x) else f'{x:.6f}' if isinstance(x,float) else str(x)
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(v(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
def tex(df,name,caption,label):
 if len(df)>24:
  parts=[]
  for g in df.group.unique():
   tmp=name+'.part';tex(df[df.group==g],tmp,caption+' '+g+'.',label+'-'+g)
   parts.append((P/tmp).read_text());(P/tmp).unlink()
  (P/name).write_text('\n'.join(parts));return
 def esc(x):return str(x).replace('_',r'\_').replace('%',r'\%').replace('±',r'$\pm$')
 s='\\begin{table*}[t]\n\\centering\\scriptsize\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{'+'l'*len(df.columns)+'}\n\\toprule\n'
 s+=' & '.join(map(esc,df.columns))+r' \\'+'\n\\midrule\n'
 s+='\n'.join(' & '.join(map(esc,row))+r' \\' for row in df.itertuples(index=False,name=None))
 s+='\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n';(P/name).write_text(s)
# Protect every existing experiment file, including logs and checkpoints.
before={str(p.relative_to(R)):sha(p) for p in R.rglob('*') if p.is_file() and P not in p.parents}
dump('ORIGINAL_FILES_MANIFEST.json',before)
oldmanifest=json.loads((R/'OUTPUT_MANIFEST.json').read_text());assert all(before[k]==v for k,v in oldmanifest.items())
readset=set()
def read(p):
 p=Path(p);readset.add(p);return p.read_text()
def js(p):return json.loads(read(p))
for n in ['FORMAL_RESULTS_REPORT.md','CAUSAL_INTERPRETATION.md','FINAL_STATUS.json','EXPERIMENT_PROTOCOL.md','SINGLE_FACTOR_DIFF.md','PAPER_IMPACT.md','audit/legacy_runs.json','audit/source_reuse.json','audit/checkpoint_inventory.json'] :read(R/n)
assert js(R/'FINAL_STATUS.json')['complete']
MODES=['legacy_abs_logratio_v1','analytic_kl_v1'];SC=['nominal','low_friction','push_disturbance','command_change'];G=['MASQ-L','MASQ-K','Ours-L','Ours-K']
fields={'tracking_error':'velocity_tracking_error','foot_slip':'foot_slip','projected_gravity_x_rms':'pitch_rms','fall_event_frequency_percent':'fall_rate_per_env_step','fallen_environment_percent':None,'observed_length_steps':'mean_episode_length'}
rows=[]
for m in ['masq','ours']:
 for mode in MODES:
  for seed in [1,2,3]:
   for sc in SC:
    q=R/'eval'/f'{m}_{mode}'/f'seed_{seed}'/sc;x=js(q/'scenario_result.json');ep=pd.read_csv(q/'per_episode_results.csv');readset.add(q/'per_episode_results.csv')
    assert x['checkpoint_iteration']==3000 and x['num_envs']==512 and x['eval_steps']==1500 and x['evaluation_seed']==1
    falls=ep[ep.outcome=='fall'];assert len(falls)==x['fall_event_count'] and ep.episode_length_steps.sum()==768000
    row={'group':('MASQ' if m=='masq' else 'Ours')+('-K' if mode==MODES[1] else '-L'),'method':m,'controller':mode,'training_seed':seed,'scenario':sc,'checkpoint_sha256':x['checkpoint_sha256'],'source_result':str(q/'scenario_result.json')}
    for k,v in fields.items():row[k]=len(falls)/768000 if k=='fall_event_frequency_percent' else x[v] if v else falls.environment_id.nunique()/512*100
    row['fall_event_frequency_percent']*=100
    row.update(fall_count=len(falls),fallen_environment_count=falls.environment_id.nunique(),env_step_denominator=768000,environment_denominator=512)
    if sc=='push_disturbance':
     for k in ['recovery_time_success_mean_seconds','recovery_success_count','recovery_failure_count','recovery_censored_count']:row[k]=x[k]
     row['event_denominator']=7168
    if sc=='command_change':
     for k in ['post_switch_tracking_error','settling_time','settling_success_count','settling_excluded_count','settling_censored_count']:row[k]=x[k]
     sw=pd.read_csv(q/'per_switch_events.csv');readset.add(q/'per_switch_events.csv')
     row.update(event_denominator=14848,actual_window_mean_steps=sw.post_window_sample_count.mean(),actual_window_min_steps=sw.post_window_sample_count.min(),actual_window_max_steps=sw.post_window_sample_count.max(),partial_window_events=int((sw.post_window_sample_count<25).sum()))
    rows.append(row)
df=pd.DataFrame(rows).rename(columns={'settling_time':'conditional_first_threshold_entry_seconds'})
assert len(df)==48
save('per_seed_results.csv',df)
# Cross-check the previous full-precision extraction, but compute the new tables from raw files above.
prior=pd.read_csv(R/'tables/per_seed_all_scenarios.csv');readset.add(R/'tables/per_seed_all_scenarios.csv')
for row in df.itertuples():
 a=prior[(prior.method==row.method)&(prior.controller_mode==row.controller)&(prior.training_seed==row.training_seed)&(prior.scenario==row.scenario)].iloc[0]
 assert abs(a.tracking_error-row.tracking_error)<1e-14 and a.fall_count==row.fall_count
metrics=list(fields)[:5];summary=[]
for group in G:
 for sc in SC:
  d=df[(df.group==group)&(df.scenario==sc)];z={'group':group,'scenario':sc,'n_training_seeds':3}
  for k in list(fields):z[k+'_mean']=d[k].mean();z[k+'_sample_sd']=d[k].std(ddof=1)
  summary.append(z)
s=pd.DataFrame(summary);save('analytic_main_results.csv',s[s.group.isin(['MASQ-K','Ours-K'])].drop(columns=['observed_length_steps_mean','observed_length_steps_sample_sd']))
save('observed_length_supplement.csv',s[['group','scenario','observed_length_steps_mean','observed_length_steps_sample_sd']])
def display_summary(groups):
 z=s[s.group.isin(groups)][['group','scenario']].copy()
 for k in metrics:z[k]=s.loc[z.index,k+'_mean'].map(lambda v:f'{v:.6f}')+' ± '+s.loc[z.index,k+'_sample_sd'].map(lambda v:f'{v:.6f}')
 return z
main=display_summary(['MASQ-K','Ours-K']);(P/'analytic_main_results.md').write_text(md(main))
caption='Analytic-KL comparison. Mean $\\pm$ sample SD over three training seeds (ddof=1). Fall frequency is events per environment-step times 100; fallen environments are unique environments with a fall divided by 512 times 100. Gravity is projected-gravity-x RMS, not an angle. All checkpoints are iteration 3000.'
tex(main.rename(columns={'projected_gravity_x_rms':'Gravity-x RMS','fall_event_frequency_percent':'Fall freq. (%)','fallen_environment_percent':'Fallen env. (%)','tracking_error':'Tracking','foot_slip':'Slip'}),'analytic_main_results.tex',caption,'tab:analytic_main')
contrasts=[]
for label,a,b in [('A','MASQ-L','MASQ-K'),('B','Ours-L','Ours-K'),('C','MASQ-L','Ours-L'),('D','MASQ-K','Ours-K')]:
 for sc in SC:
  for k in list(fields):
   aa=s[(s.group==a)&(s.scenario==sc)].iloc[0];bb=s[(s.group==b)&(s.scenario==sc)].iloc[0];av=aa[k+'_mean'];bv=bb[k+'_mean']
   percent='percent' in k
   contrasts.append({'comparison':label,'from_group':a,'to_group':b,'scenario':sc,'metric':k,'from_mean':av,'from_sample_sd':aa[k+'_sample_sd'],'to_mean':bv,'to_sample_sd':bb[k+'_sample_sd'],'difference_to_minus_from':bv-av,'difference_unit':'percentage points' if percent else 'original metric units','relative_difference_percent':(bv-av)/av*100 if av!=0 and not percent else None,'relative_difference_note':'omitted for percentage metrics or zero denominator' if percent or av==0 else '100*(to-from)/from; descriptive group-mean comparison','n_training_seeds':3})
c=pd.DataFrame(contrasts);save('controller_sensitivity.csv',c);save('analytic_differences.csv',c[c.comparison=='D'])
tex(display_summary(G).rename(columns={'projected_gravity_x_rms':'Gravity-x RMS','fall_event_frequency_percent':'Fall freq. (%)','fallen_environment_percent':'Fallen env. (%)','tracking_error':'Tracking','foot_slip':'Slip'}),'controller_sensitivity.tex','Controller sensitivity; L: legacy absolute log-ratio proxy, K: analytic KL. Mean $\\pm$ sample SD over three training seeds. Percentage metrics use the same denominators as the main table.','tab:controller_sensitivity')
events=[]
for group in G:
 for sc,keys in [('push_disturbance',['recovery_time_success_mean_seconds','recovery_success_count','recovery_failure_count','recovery_censored_count']),('command_change',['post_switch_tracking_error','actual_window_mean_steps','actual_window_min_steps','actual_window_max_steps','partial_window_events','conditional_first_threshold_entry_seconds','settling_success_count','settling_excluded_count','settling_censored_count'])]:
  d=df[(df.group==group)&(df.scenario==sc)]
  for k in keys:
   events.append({'group':group,'scenario':sc,'metric':k,'mean':d[k].mean(),'sample_sd':d[k].std(ddof=1),'n_training_seeds':3,'sum_across_seeds':d[k].sum() if 'count' in k or k=='partial_window_events' else None,'event_denominator_per_seed':7168 if sc=='push_disturbance' else 14848,'event_denominator_three_seeds':21504 if sc=='push_disturbance' else 44544,'definition':'success-conditioned time' if 'seconds' in k else 'mean actual observations per switch; target 25' if k=='actual_window_mean_steps' else 'frozen v2/command-change-v3 definition'})
e=pd.DataFrame(events);save('event_results.csv',e);(P/'event_results.md').write_text(md(e));tex(e[['group','scenario','metric','mean','sample_sd']].round(6),'event_results.tex','Event summaries across three training seeds. Conditional times include successes only; counts and windows are fully specified in event results CSV.','tab:events')
event_diffs=[]
for label,a,b in [('A','MASQ-L','MASQ-K'),('B','Ours-L','Ours-K'),('C','MASQ-L','Ours-L'),('D','MASQ-K','Ours-K')]:
 for x in e[e.group==a].itertuples():
  y=e[(e.group==b)&(e.scenario==x.scenario)&(e.metric==x.metric)].iloc[0]
  event_diffs.append({'comparison':label,'from_group':a,'to_group':b,'scenario':x.scenario,'metric':x.metric,'from_mean':x.mean,'from_sample_sd':x.sample_sd,'to_mean':y['mean'],'to_sample_sd':y['sample_sd'],'difference_to_minus_from':y['mean']-x.mean,'relative_difference_percent':100*(y['mean']-x.mean)/x.mean if x.mean!=0 else None,'relative_difference_note':'zero baseline: undefined' if x.mean==0 else 'descriptive relative difference of seed means; not causal or a percentage-point difference'})
save('event_differences.csv',pd.DataFrame(event_diffs))
# Exact seed-2 chronology from existing episode records; no simulator replay.
res=[];falltables=[];config_audit={}
for sc in SC:
 q=R/'eval/masq_analytic_kl_v1/seed_2'/sc;ep=pd.read_csv(q/'per_episode_results.csv');f=ep[ep.outcome=='fall'].copy();ph=js(q/'physics_and_events.json');cfg=js(q/'resolved_config.json');term=js(q/'termination_diagnostics.json')
 push=ph['pushes'][0]['zero_based_step']+1 if ph['pushes'] else None;switch=ph['command_switches'][0]['zero_based_step']+1 if ph['command_switches'] else None
 assert set(f.environment_id)=={24,135}
 for env in [24,135]:
  z=f[f.environment_id==env];res.append({'scenario':sc,'environment_id':env,'fall_count':len(z),'first_fall_step':int(z.end_step.min()),'last_fall_step':int(z.end_step.max()),'first_episode_failures':int((z.start_step==1).sum()),'post_reset_failures':int((z.start_step>1).sum()),'min_failed_segment_steps':int(z.episode_length_steps.min()),'max_failed_segment_steps':int(z.episode_length_steps.max()),'first_push_step':push,'falls_before_first_push':int((z.end_step<push).sum()) if push else None,'falls_at_or_after_first_push':int((z.end_step>=push).sum()) if push else None,'first_command_switch_step':switch,'falls_before_first_switch':int((z.end_step<switch).sum()) if switch else None,'falls_at_or_after_first_switch':int((z.end_step>=switch).sum()) if switch else None})
 f['scenario']=sc;falltables.append(f)
 fixed=[json.loads(l) for l in read(q/'fixed_env_pre_reset.jsonl').splitlines()];ids=sorted(set(i for x in fixed for i in x['env_ids']))
 config_audit[sc]={'init_state':cfg['init_state'],'domain_rand':cfg['domain_rand'],'noise':cfg['noise'],'terrain':{k:cfg['terrain'][k] for k in ['mesh_type','static_friction','dynamic_friction']},'actual_ground':ph['actual_ground_application'],'robot_shape_friction_env0_only':ph['robot_shape_friction'],'fixed_detailed_state_env_ids':ids,'termination_counts':{k:v for k,v in term.items() if k.endswith('_count')},'actual_failed_env_initial_state':'not recorded','failed_env_mass_shape_readback':'not recorded'}
r=pd.DataFrame(res);save('seed2_failure_chronology.csv',r);save('seed2_all_fall_events.csv',pd.concat(falltables));dump('seed2_config_evidence.json',config_audit)
failed=pd.read_csv(R/'eval/masq_analytic_kl_v1/seed_2/push_disturbance/recovery_events.csv');failed=failed[failed.outcome=='failure'];assert len(failed)==1 and int(failed.iloc[0].environment_id)==24 and int(failed.iloc[0].end_step)==106
save('seed2_push_failed_recovery.csv',failed)
# Read actual controller/config snapshots and real minibatch evidence.
for m in ['masq','ours']:
 for seed in [1,2,3]:
  q=R/'checkpoints'/f'{m}_analytic_kl_s{seed}_3000';cfg=js(q/'controlled_resolved_config.json');assert cfg['training']['algorithm']['controller_mode']=='analytic_kl_v1';assert cfg['total_environment_transitions']==294912000
  read(q/'config_diff.json')
log=R/'checkpoints/masq_analytic_kl_s1_3000/scheduler_minibatches.jsonl';readset.add(log)
with open(log) as f:
 for i,line in enumerate(f,1):
  if i==6:example=json.loads(line);break
assert example['actual_schedule_decision']=='increase' if 'actual_schedule_decision' in example else example['analytic_decision']=='increase'
dump('actual_minibatch_example.json',example)
sched=pd.read_csv(R/'tables/scheduler_summary.csv');readset.add(R/'tables/scheduler_summary.csv');save('scheduler_evidence.csv',sched)
source=R/'source_snapshot/masq/legged_gym/envs/base/legged_robot.py';read(source);read(R/'source_snapshot/masq/legged_gym/envs/go2/go2_env_masq.py');read(R/'scripts/controlled_eval.py')
seed2='''四场景失败均集中于相同的环境 ID 24、135，合计 2/512=0.390625%。全程事件数分别为 22、97、22、96，全部保留。两环境的首次失败均为第 6、7 个 measured step（约 0.12、0.14 秒）。每场景只有 2 次首次片段失败，其余为 reset 后再次失败；不是 22/97/22/96 个独立失败环境条件。

Push 首次施加在 zero-based step 100，即事件表第 101 步。20 次跌倒在此之前，2 次在之后（环境 24，第 106、122 步）。唯一失败的 push 恢复事件从 101 到 106 步；122 步的跌倒仍计入全程总数，但不是另一次失败恢复事件。Nominal 对应的晚两次跌倒在 106、121 步；这种相似不能证明 push 没有影响，也不能把 push 场景全部 22 次跌倒解释为 push 导致。

Command 首次切换在 zero-based step 50，即事件表第 51 步。首次失败都早于切换；后续事件的时间分类见下表。后续跌倒与切换时间重叠不等于切换是其原因。所有启动、重启和扰动后的跌倒仍保留在正式总数。

配置中 base 初始位置 z=0.42、quaternion=(0,0,0,1)，joint 默认角与 domain randomization 开关在四场景相同；randomize_friction=False、randomize_base_mass=False、observation noise=False。Nominal/push/command 地面静/动摩擦为 1/1；low-friction 为 0.35/0.30，所以四场景摩擦并非全部相同。保存的 robot shape friction 回读仅针对 env 0，不能冒称逐环境 24/135 的实际摩擦回读。没有证据将两环境解释为抽到特殊摩擦/质量随机化桶。

源码 reset_idx 调用 _reset_dofs 和 _reset_root_states，每次重新采样 joint default×Uniform(0.5,1.5)，以及六维基座速度 Uniform(-0.5,0.5)。固定地面和已创建 actor 属性不在该 reset 路径重新随机化；但关节和速度不是固定不变的初始扰动。相同 evaluation seed 与相同配置不足以证明失败环境实际初始样本逐值相同：详细 reset 前日志仅覆盖环境 0–15，未覆盖 24、135；未保存它们的完整初始 joint/root 状态或每次 reset RNG 快照。不进行仿真重放，因此这些值无法从现有记录确认。

结论限于：残余失败集中在本次评估同一小部分环境轨迹上，区别于 legacy Seed 1 全部 512 环境启动失败。不能确定哪个具体初始状态分量导致失败，不能据此断言两个环境对应跨场景完全相同的物理初始条件，也不能因只涉及两个环境而忽略反复失败。

原因计数与逐环境事件不可混同：nominal 总计 19 次正 roll、3 次 contact、0 次负 roll、0 次 pitch，但没有逐事件完整 signed-state 记录用于把每次原因精确分配到 env 24 或 135。projected-gravity-x RMS 不是 roll RMS，不能用于替代该缺失。
'''
(P/'SEED2_RESIDUAL_FAILURES.md').write_text(seed2+'\n'+md(r)+'\n证据：seed2_all_fall_events.csv、seed2_push_failed_recovery.csv、seed2_config_evidence.json；原源码 reset 方法见 '+str(source)+':335。\n')
# No full-dataset signed gravity first moment exists: E[g_x^2] alone is insufficient.
(P/'GRAVITY_METRIC_AUDIT.md').write_text('公共 per_step_metrics.csv 保存 pitch_square=mean(projected_gravity_x^2)，可复核 RMS；没有全体环境逐步的 signed projected_gravity_x 均值。固定环境 0–15 的间歇 RPY 及 push 时 env0 的单点 gravity 不能补足全体样本的一阶矩。故不补造全体 gravity-x 的均值与围绕均值的标准差，不用 std(RMS_t) 替代 std(g_x)。本轮只报告实际 projected-gravity-x RMS；该量无量纲，不是 roll RMS 或真实 pitch 角 RMS。\n')
# Descriptive gap change from unrounded means.
def mean(group,sc,k):return float(s[(s.group==group)&(s.scenario==sc)].iloc[0][k+'_mean'])
gapL=mean('MASQ-L','nominal','tracking_error')-mean('Ours-L','nominal','tracking_error');gapK=mean('MASQ-K','nominal','tracking_error')-mean('Ours-K','nominal','tracking_error');reduction=(1-gapK/gapL)*100
dump('nominal_gap_change.json',{'legacy_masq_minus_ours':gapL,'analytic_masq_minus_ours':gapK,'descriptive_gap_reduction_percent':reduction,'causal_fraction_explained':None})
boundary=f'''相同 batch 可产生相反调度判断（MASQ-K s1 global minibatch 6）：analytic KL={example['analytic_kl']:.15g}，legacy proxy={example['legacy_abs_logratio']:.15g}；从 LR .001，实际增加至 .0015，proxy 影子判断降低至 .000666666667。新增 run 的实际 LR 轨迹、触底更新比例、首次离底已保存；最终 LR=1e-5 不代表全过程 LR=1e-5。影子决定不是 legacy 的历史或完整反事实轨迹。

MASQ Seed 1 对应正式训练的 nominal tracking .354192→.045169，33996 次负 roll 终止→0，支持调度器统计量是影响本配置训练结果的重要因素。不能认定唯一根因，不能推断任何 seed/初始条件都不再失败，不能分离同步 actor/critic LR 的影响。新组训练仍有 KL 尖峰，解析 KL 调度不是硬 trust region。

Nominal 方法差距从 {gapL:.12f} 缩至 {gapK:.12f}，描述性缩小 {reduction:.6f}%；这不是“{reduction:.2f}% 的方法差异被调度器因果解释”。旧组为核验后复用、初始参数历史缺失、PhysX 不承诺跨运行 bitwise-equivalence。仅三训练 seeds 与一个评估 seed，没有强显著性或普遍失败率结论。

仅在各方法内部替换 adaptive LR 的输入统计量。MASQ 每腿 3D 求和后平均四腿/样本；Ours 每 role 12D 求和后平均两 role/样本；阈值及聚合不重标定，因此未证明整机器人 KL 约束等效。未计算严谨 routed 12D KL。原 timeout V(s_t) 近似保留。该方法对比不独立证明 zero-sum 的因果贡献。
'''
(P/'CAUSAL_CLAIMS_BOUNDARY.md').write_text(boundary)
# Locate and audit existing manuscript fragments; do not replace them or reuse their prose as new results.
OLD=Path('/data1/tmp/masq_style_paper_20260907_031200');AB=Path('/data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633')
locations=[(OLD/'paper_finalization/main_results.tex','Replace main comparison with both analytic groups; retain old table as legacy sensitivity.'),(OLD/'paper_finalization/robustness_results.tex','Replace matched method robustness comparison using analytic event counts and conditional times.'),(OLD/'paper_finalization/results_analysis.md','Replace four-scenario tracking superiority and old numbers; disclose trade-offs.'),(OLD/'paper_finalization/reviewer2_response.md','Replace legacy all-four-scenario tracking claim with the new transparent response.'),(OLD/'paper/main_results.tex','Older duplicate: legacy only; do not present as current analytic main table.'),(OLD/'paper/reviewer2_response.md','Older duplicate: replace if used in submission.'),(Path('/data/xiuze_xia/jingwen/paper_finalization_staging/main_results.tex'),'Staging duplicate: legacy; do not mix with new Ours.'),(AB/'final_analysis_v3/paper_main_table.tex','Keep five-seed allocation data legacy; do not replace Proposed row. Fix pitch-angle / sustained-settling terminology in any future manuscript copy.'),(AB/'final_analysis_v3/paper_primary_comparison_table.tex','Keep Proposed versus Asymmetric five-seed contrast legacy.'),(AB/'final_analysis_v3/paper_results_en.md','Keep scope legacy; no independent strict-zero-sum benefit established. Do not port inference to analytic.'),(AB/'final_analysis_v3/paper_experiment_revision_en.md','Keep six allocation coefficient pairs and five-seed protocol legacy.'),(AB/'additional_baselines_v1/final_analysis/paper_baselines_main_table.tex','Old baseline panel remains legacy, including its matching Ours row.'),(AB/'additional_baselines_v1/final_analysis/reviewer_response_baselines_en.md','Keep legacy scope; update cross-references if combined with analytic main comparison.')]
audit=[]
for path,action in locations:
 if path.exists():
  text=read(path);audit.append({'path':str(path),'sha256':sha(path),'action':action,'numeric_or_claim_lines':' | '.join(f'{i}: {line[:240]}' for i,line in enumerate(text.splitlines(),1) if any(w in line.lower() for w in ['0.0648','0.1999','tracking','pitch rms','settling','zero-sum']))[:2200]})
save('paper_source_audit.csv',pd.DataFrame(audit))
version='''实际找到的是已有论文表格、英文结果片段与 Reviewer 回复；在任务仓库、workspace 的论文相关目录及 /data1/tmp 检索中未定位到本论文完整主稿或摘要源文件。一个无关 IsaacSim 截图目录无读取权限，不影响已定位论文片段；不声称全磁盘不存在主稿。未修改这些原文件。本目录为可直接替换/插入的冻结整合包，不能声称完整主稿已被编辑。

主比较采用 MASQ-K / Ours-K，三训练 seeds。旧 MASQ-L / Ours-L 进入实现敏感性分析。摘要、正文、结论和 Reviewer 中如果使用“四场景 tracking 都领先”、旧 .0648/.1999 nominal 数字、普遍安全或唯一根因表述，需用本包更新；未找到摘要原文，提供新摘要候选，不伪造逐行修改。旧 Ours 五-seed supplement 仍为 legacy，不与新三-seed数值合并。

旧 reward-allocation 的六组五-seed数据继续标记 legacy：Cooperative (0,0)、Same-sign (1,1)、One-sided (2,0)、Asymmetric (4/3,-2/3)、Proposed (1,-1)、Reversed (-1,1)。保留原 Proposed 行及其匹配 comparator，不把新 Ours 填进去。旧结论本来就没有支持 strict zero-sum 的独立普遍收益；控制器对两方法均有明显影响，因此不能假定该消融结论自动推广至 analytic。

若投稿只主张“analytic 协议下与 MASQ-style 的经验比较，并另报 legacy 消融”，现有结果足以支持本文所限定的描述性结论，无必需追加训练。若主张“analytic 下严格 zero-sum cancellation 有独立收益”，必要且最小的新增对照是 Ours Asymmetric (4/3,-2/3) + analytic_kl_v1，匹配现有 Ours-K seeds 1/2/3、预算、最终 checkpoint 与四场景协议；原配置中该对照匹配 |a|+|b|=2 与 a-b=2，只改变 a+b 是否为0。此项尚未执行；当前不能写出该因果结论。

若另主张“加入 q 分配相对完全 cooperative 有收益”，需独立的 Ours Cooperative (0,0) + analytic 对照；它检验有无分配，不能替代 Asymmetric 来隔离严格 cancellation。只有进一步主张符号方向、role 单侧分配等性质，才分别需要 Reversed 或 One-sided；不笼统要求重跑全部六组或其他 baseline。以上均为结论成立的条件说明，本轮不执行任何补充训练/仿真。

表格术语还需纠正：旧片段把 projected-gravity-x RMS 写成 pitch RMS/rad，或把条件首次阈值进入写成 settling；在论文整合副本改名称与单位，原数据值不改。旧 observed length 不作为独立于跌倒计数的另一项安全证据。
'''
(P/'PAPER_VERSION_CONSISTENCY.md').write_text(version+'\n'+md(pd.DataFrame(audit)[['path','action']]))
# English text written from this experiment's data and audit, not copied from old finalization.
baseline='''We compare our proposed zero-sum role-based controller with a MASQ-style four-leg cooperative MARL baseline, rather than claiming a complete reproduction of the original MASQ system. The adapted baseline uses four leg policies with shared feed-forward actor parameters, three outputs per leg, and a centralized scalar team-value critic. Our controller retains two separate role actors, each producing 12 outputs, with the original action routing and role-value formulation. Both use the frozen host locomotion settings. Within each method, the controlled intervention replaces only the statistic driving adaptive learning-rate decisions: the legacy absolute sampled log-ratio proxy is replaced by analytic Gaussian KL from the stored rollout behavior policy to the current policy. Action dimensions are summed before the original batch and leg/role averaging. We retain the initial learning rate of 0.001, desired KL of 0.01, bounds of 1e-5 and 1e-2, adjustment factor of 1.5, update timing, and coupled actor/critic learning rates. No KL penalty or early stopping is introduced.'''
protocol='''Each method is evaluated using training seeds 1, 2, and 3 and the predetermined final checkpoint after 3,000 iterations, with 4,096 training environments and 24 rollout steps per iteration. Evaluation uses deterministic policies, evaluation seed 1, 512 parallel environments, and 1,500 measured control steps (approximately 30 s) in each of four frozen scenarios: nominal, low friction, push disturbance, and command change. Results are means and sample standard deviations across the three training seeds (ddof=1); parallel environments are not independent training replicates. Fall-event frequency is the number of falls divided by 768,000 measured environment-steps per evaluation, and the fraction of environments experiencing a fall uses 512 as its denominator. Projected-gravity-x RMS is a component-based posture proxy, not roll RMS or pitch-angle RMS. Push recovery and command first-threshold-entry times are conditioned on successful events and are reported with complete event counts. The command measure does not require sustained threshold satisfaction. Observed episode-segment length includes right-censored tails and is supplementary because it is related to event counts.'''
main_en='''Under the analytic-KL controller, Ours achieved lower mean tracking error in nominal, low-friction, and command-change evaluation: 0.033814 ± 0.001167, 0.033223 ± 0.001513, and 0.054986 ± 0.001784, compared with 0.045502 ± 0.009388, 0.047095 ± 0.010329, and 0.065712 ± 0.006117 for MASQ-style, respectively. Conversely, MASQ-style had lower push tracking error (0.160382 ± 0.015896 versus 0.185988 ± 0.015316). Ours had lower foot slip in all four scenarios, whereas MASQ-style had lower projected-gravity-x RMS in all four. No falls were observed for Ours within the evaluated windows. MASQ-style retained 22, 97, 22, and 96 falls in nominal, low-friction, push, and command-change evaluation, respectively, all from training seed 2 and the same two environment IDs. These repeated events represent concentrated residual failure trajectories, not independent failed initial conditions. Push recovery succeeded in 21,503/21,504 events for MASQ-style and 21,504/21,504 for Ours, with success-conditioned times of 0.284745 ± 0.010443 s and 0.294020 ± 0.031282 s. The one-event difference does not establish a strong statistical advantage. These results show metric-dependent trade-offs rather than uniform dominance.'''
sensitivity_en=f'''Replacing the scheduler statistic affected both methods. MASQ-style seed 1 improved from nominal tracking error 0.354192 to 0.045169, and its 33,996 negative-roll termination events fell to zero in the corresponding formal evaluation. Ours' push fall counts changed from 377/180/413 to 0/0/0 across seeds 1/2/3. However, MASQ-style seed 2 had more total falls under the analytic controller, and seed 3's conditional command first-threshold-entry time increased from 0.024833 to 0.111218 s. Ours' projected-gravity-x RMS increased in nominal, low-friction, and command-change evaluation. The nominal tracking gap between methods decreased from {gapL:.6f} to {gapK:.6f}, a descriptive reduction of {reduction:.2f}%; this is not an estimate of the proportion of the method difference causally explained by the scheduler. Real minibatch logs demonstrate opposing decisions on the same batch and changed realized learning-rate trajectories. Shadow decisions describe the analytic run's current batch only and do not reconstruct unrecorded legacy training histories.'''
limitations='''The experiment supports scheduler sensitivity in the tested configurations, not a unique explanation for training failure. The correction did not eliminate all residual failures, and the existing detailed state logs do not include the two failing environment IDs, preventing confirmation of their exact initial states or a specific physical cause. Only three training seeds and one evaluation seed were used; zero observed falls is restricted to these observation windows. Equal analytic formulas do not imply equivalent whole-robot KL constraints: MASQ-style retains three-dimensional leg policies, while Ours retains twelve-dimensional role policies, with the original aggregation and thresholds unchanged. Historical initial parameter states and legacy minibatch logs are unavailable, actor and critic learning rates remain coupled, and the original timeout value approximation is retained. The baseline comparison does not isolate the causal contribution of zero-sum allocation. Existing five-seed reward-allocation ablations remain results under the legacy controller and cannot establish allocation effects under the analytic controller.'''
reviewer='''Thank you for requesting a stronger single-robot MARL comparison and a clearer account of implementation details. While adding the MASQ-style baseline and auditing the training implementation, we found that both methods' adaptive learning-rate schedulers used an absolute sampled log-ratio proxy rather than analytic KL divergence. We disclose this issue and evaluated the same type of correction in both methods, retaining each method's original aggregation, thresholds, losses, optimization timing, and training budget. We reused the six auditable legacy runs and completed six full analytic-KL runs, covering all three predetermined training seeds for each method. We did not retrain only the failed seed or select seeds based on performance. Every comparison uses the predetermined 3,000-iteration checkpoint, and both controller versions are retained: analytic-KL results form the main method comparison, and all four groups are reported as implementation-sensitivity evidence.

The revised comparison shows that Ours has lower tracking error in nominal, low-friction, and command-change scenarios and lower foot slip in all four scenarios, while MASQ-style has lower push tracking error and lower projected-gravity-x RMS in all four scenarios. No falls were observed for Ours during these evaluation windows. MASQ-style seed 1 improved substantially after the correction, but seed 2 retained repeated failures in environment IDs 24 and 135. Both first failures preceded the first scheduled disturbance or command change. We retain all startup and post-reset falls in the formal totals and distinguish them from failed push-recovery events. The 21,503/21,504 versus 21,504/21,504 recovery counts are not presented as a strong statistical difference. We also report the increased command conditional time for MASQ-style seed 3 and increased gravity-x RMS for Ours in three scenarios.

Actual minibatch records confirm that the two statistics can yield opposite decisions on the same batch and that the realized learning-rate trajectories differ. These findings support an important implementation sensitivity, but do not identify a unique training root cause. The narrower nominal tracking gap is a descriptive change, not a causal variance decomposition. We explicitly describe this baseline as MASQ-style, not a full reproduction of the original method. Finally, the existing reward-allocation ablations remain labeled as legacy-controller results; new Ours values are not inserted into those tables. This comparison alone does not establish the causal contribution of zero-sum allocation under the analytic controller.'''
for name,text in [('baseline_implementation.md',baseline),('evaluation_protocol.md',protocol),('main_results_analysis.md',main_en),('scheduler_sensitivity.md',sensitivity_en),('limitations.md',limitations),('reviewer2_response.md',reviewer)]: (P/name).write_text(text+'\n')
(P/'main_results_analysis.md').write_text(main_en+'\n\n'+md(main)+'\nAbsolute and relative differences (Ours minus MASQ; percentages use percentage-point differences):\n\n'+md(c[c.comparison=='D']))
(P/'scheduler_sensitivity.md').write_text(sensitivity_en+'\n\n'+md(display_summary(G))+'\nActual analytic-run scheduler evidence; historical missing fields remain missing:\n\n'+md(sched))
(P/'english_paper_sections.md').write_text('\n\n'.join(title+'\n\n'+text for title,text in [('Baseline implementation',baseline),('Evaluation protocol',protocol),('Main comparison results',main_en),('Scheduler sensitivity analysis',sensitivity_en),('Limitations',limitations),('Reviewer 2 response',reviewer)])+'\n')
(P/'abstract_results_candidate.md').write_text('Across three training seeds under an analytic-KL learning-rate controller, the proposed method reduced tracking error in three of four scenarios and foot slip in all four relative to a MASQ-style baseline. The baseline achieved lower push tracking error and projected-gravity-x RMS. A controlled scheduler sensitivity study changed both methods\' outcomes, motivating separate reporting of legacy and analytic protocols and limiting causal interpretation of the observed method differences.\n')
(P/'chinese_notes.md').write_text('本轮仅离线整合；未训练、未仿真、未选 checkpoint。主表为 analytic-KL 三 seed 全四场景；四组完整结果为实现敏感性附表。统计使用未舍入原始结果，SD ddof=1。差值=后者−前者；比例列用百分点，连续指标相对差=100×差值/前者均值。零分母不计算相对差。事件总数汇总三个 seeds 但不是独立训练重复。\n\n'+boundary+'\n'+seed2+'\n'+version)
# Publication figures: every point is a training seed; error bars are sample SD.
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
colors={'MASQ-K':'#cc7a00','Ours-K':'#1766a6','MASQ-L':'#a97948','Ours-L':'#708caa'}
fig,axs=plt.subplots(2,3,figsize=(13,7.5));labels=['Nominal','Low friction','Push','Command']
for ax,k in zip(axs.flat,metrics):
 for group,off in [('MASQ-K',-.16),('Ours-K',.16)]:
  for j,sc in enumerate(SC):
   a=df[(df.group==group)&(df.scenario==sc)].sort_values('training_seed')[k].to_numpy();x=j+off
   ax.errorbar(x,a.mean(),yerr=a.std(ddof=1),fmt='D',color=colors[group],capsize=4,ms=5,label=group if j==0 else None)
   for i,v in enumerate(a):ax.scatter(x+(i-1)*.04,v,marker=['o','s','^'][i],color=colors[group],s=24,zorder=3)
 ax.set_xticks(range(4),labels,rotation=15);ax.set_title(k.replace('_',' '));ax.grid(axis='y',alpha=.2)
axs.flat[-1].axis('off');axs.flat[-1].text(0,.8,'Small symbols: training seeds 1 / 2 / 3\nDiamond: mean; error bar: sample SD\nAll four scenarios; final iteration 3000\nNo significance tests\nZero falls: observed windows only',va='top');axs.flat[0].legend()
fig.tight_layout();
for ext in ['png','pdf']:fig.savefig(P/'figures'/('analytic_main.'+ext),dpi=200)
plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,sc,k in zip(axs,['nominal','push_disturbance','nominal'],['tracking_error','fall_count','projected_gravity_x_rms']):
 for j,g in enumerate(G):
  a=df[(df.group==g)&(df.scenario==sc)].sort_values('training_seed')[k].to_numpy();ax.errorbar(j,a.mean(),yerr=a.std(ddof=1),fmt='D',color=colors[g],capsize=4)
  for i,v in enumerate(a):ax.scatter(j+(i-1)*.07,v,marker=['o','s','^'][i],s=28,color=colors[g])
 ax.set_xticks(range(4),G,rotation=20);ax.set_title(sc+'\n'+k.replace('_',' '));ax.grid(axis='y',alpha=.2)
 if k=='fall_count':
  ticks=[g+'\n'+'/'.join(str(int(v)) for v in df[(df.group==g)&(df.scenario==sc)].sort_values('training_seed')[k]) for g in G]
  ax.set_xticks(range(4),ticks,rotation=15,fontsize=7)
  ax.set_title('Push fall count\nTick labels list seeds 1 / 2 / 3')
fig.suptitle('Controller sensitivity: individual training seeds, means and sample SD');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(P/'figures'/('controller_sensitivity.'+ext),dpi=200)
plt.close(fig)
fig,axs=plt.subplots(4,1,figsize=(11,8),sharex=True)
for ax,sc in zip(axs,SC):
 f=pd.concat(falltables);f=f[f.scenario==sc]
 for i,env in enumerate([24,135]):
  z=f[f.environment_id==env];ax.scatter(z.end_step,[i]*len(z),s=16,label=f'env {env}')
 if sc=='push_disturbance':ax.axvline(101,color='red',ls='--',label='first push (step 101)')
 if sc=='command_change':ax.axvline(51,color='purple',ls='--',label='first switch (step 51)')
 ax.set_title(sc);ax.set_yticks([0,1],['env 24','env 135']);ax.set_ylim(-.5,1.5);ax.grid(axis='x',alpha=.2);ax.legend(loc='upper right',fontsize=8)
axs[-1].set_xlabel('Measured control step (1-based); all fall events retained, full horizon 1500');axs[-1].set_xlim(0,1500)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(P/'figures'/('seed2_failure_timeline.'+ext),dpi=200)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,sc,k in zip(axs,['push_disturbance','command_change'],['recovery_time_success_mean_seconds','conditional_first_threshold_entry_seconds']):
 for j,g in enumerate(G):
  a=df[(df.group==g)&(df.scenario==sc)].sort_values('training_seed')[k].to_numpy();ax.errorbar(j,a.mean(),yerr=a.std(ddof=1),fmt='D',color=colors[g],capsize=4)
  for i,v in enumerate(a):ax.scatter(j+(i-1)*.07,v,marker=['o','s','^'][i],s=28,color=colors[g])
 ax.set_xticks(range(4),G);ax.set_title(sc+'\nsuccess-conditioned time');ax.set_ylabel('seconds');ax.grid(axis='y',alpha=.2)
fig.suptitle('Seed means and sample SD; interpret only with event counts (legacy MASQ s1 command: 1 success)',fontsize=10);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(P/'figures'/('conditional_event_times.'+ext),dpi=200)
plt.close(fig)
(P/'figures/README.md').write_text('All small markers denote training seeds (circle=1, square=2, triangle=3); diamonds are means and error bars sample SD, ddof=1. Error bars may cross zero as descriptive intervals; no negative event counts are implied. Conditional event-time figures must accompany event_results.csv and its success/failure/exclusion/censoring counts. Timeline dots are repeated events within the same two environments, not independent training replicates. All source values are saved without rounding in CSV.\n')
if Path(__file__).resolve()!=(P/'scripts/paper_finalize.py').resolve():shutil.copy2(__file__,P/'scripts/paper_finalize.py')
dump('INPUT_MANIFEST.json',{str(p):sha(p) for p in sorted(readset)})
assert all(sha(R/k)==v for k,v in before.items()),'Original experiment changed'
dump('FREEZE_VERIFICATION.json',{'complete':True,'offline_only':True,'new_training_runs':0,'new_simulation_evaluations':0,'checkpoint_selection_changed':False,'original_files_unchanged':len(before),'original_manifest_entries_verified':len(oldmanifest),'per_seed_rows':len(df),'analytic_main_rows':8,'sensitivity_contrast_rows':len(c),'mean_sd_ddof':1,'full_manuscript_located':False,'existing_paper_fragments_located':len(audit),'unresolved':['failed env24/135 exact initial samples and per-reset states unavailable','full-population signed gravity-x first moment unavailable','analytic allocation causal contrast not performed'],'created_at_unix':time.time()})
(P/'README.md').write_text('Frozen offline paper integration package. Reproduce with cms Python: python scripts/paper_finalize.py '+str(R)+'\nRequires numpy, pandas, matplotlib; never imports torch or Isaac Gym. LaTeX tables require booktabs and graphicx; they use textwidth scaling, and event tables are split by group. No LaTeX compiler is installed in this environment, so compilation was not performed. Main analytic table and all four-group sensitivity values are derived directly from unrounded final scenario/event files. Original experiment and old manuscript fragments are unchanged. Use english_paper_sections.md and reviewer2_response.md; see PAPER_VERSION_CONSISTENCY.md for exact replacement targets and limits.\n')
dump('OUTPUT_MANIFEST.json',{str(p.relative_to(P)):sha(p) for p in P.rglob('*') if p.is_file() and p.name!='OUTPUT_MANIFEST.json'})
print('COMPLETE',P);print('Original files unchanged:',len(before));print('Nominal gap:',gapL,gapK,'reduction%',reduction);print(r.to_string(index=False))
