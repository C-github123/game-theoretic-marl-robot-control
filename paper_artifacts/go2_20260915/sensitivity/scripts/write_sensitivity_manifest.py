import csv, json
from pathlib import Path

ROOT=Path('/data1/tmp/zero_sum_hparam_sensitivity_analytic_kl_20260909_112534')
DEFAULT=(0.0015,0.2,0.03)
rows=[]
spec=[('C0','hparam_default',*DEFAULT,'reused'),
 ('QS_LOW','qscale_0p00075',0.00075,0.2,0.03,'gpu0/1/3'),('QS_HIGH','qscale_0p00300',0.003,0.2,0.03,'gpu4/5/7'),
 ('K_LOW','kappa_0p10',0.0015,0.1,0.03,'gpu0/1/3'),('K_HIGH','kappa_0p40',0.0015,0.4,0.03,'gpu4/5/7'),
 ('QC_LOW','qclip_0p015',0.0015,0.2,0.015,'gpu0/1/3'),('QC_HIGH','qclip_0p060',0.0015,0.2,0.06,'gpu4/5/7')]
for group,label,q,k,c,gpus in spec:
 for seed in (1,2,3):
  run=f'ours_analytic_kl_s{seed}_3000' if group=='C0' else f'{label}_s{seed}_3000'
  if group=='C0': status='REUSED_VALID'; gpu='reused'
  else:
   p=ROOT/'checkpoints'/run
   status='COMPLETE' if (p/'RUN_COMPLETE.json').exists() else ('RUNNING' if (p/'progress.json').exists() else 'PENDING')
   gpu={'gpu0/1/3':str([0,1,3][seed-1]),'gpu4/5/7':str([4,5,7][seed-1])}[gpus]
  rows.append({'group':group,'run_name':run,'seed':seed,'q_scale':q,'kappa':k,'q_clip':c,'gpu':gpu,'status':status})
with (ROOT/'sensitivity_manifest.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
audit={'planned_runs':21,'reused_default_runs':3,'new_training_runs':18,'new_evaluations':72,
 'gpu_pool':[0,1,3,4,5,7],'excluded_gpus':[2,6],'ofat':True,'full_factorial':False,'rows':rows}
(ROOT/'audit'/'sensitivity_manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
print(ROOT/'sensitivity_manifest.csv')
