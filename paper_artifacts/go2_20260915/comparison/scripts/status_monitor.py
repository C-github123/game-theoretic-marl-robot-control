import json,time,os
from pathlib import Path
R=Path('/data1/tmp/masq_ours_kl_controlled_20260907_212446')
while True:
 final=R/'FINAL_STATUS.json'
 if final.exists() and json.loads(final.read_text()).get('complete'):break
 runs={}
 for method in ['masq','ours']:
  for seed in [1,2,3]:
   name=f'{method}_analytic_kl_s{seed}_3000';run=R/'checkpoints'/name;p=run/'training_diagnostics.jsonl';item={'method':method,'seed':seed,'target_iterations':3000,'initial_failed_attempt_before_training':method=='ours'}
   if p.exists():
    with p.open('rb') as f:f.seek(max(0,p.stat().st_size-32768));lines=f.read().splitlines()
    if lines:
     x=json.loads(lines[-1]);item.update(iteration=x['iteration'],episode_length=x['episode_length'],learning_rate=x['lr_after'],last_log_age_seconds=time.time()-p.stat().st_mtime)
   item['training_completed']=(run/'RUN_COMPLETE.json').exists();item['checkpoint_verified']=(run/'checkpoint_verification.json').exists();item['evaluations_completed']=[sc for sc in ['nominal','low_friction','push_disturbance','command_change'] if (R/'eval'/f'{method}_analytic_kl_v1'/f'seed_{seed}'/sc/'validation.json').exists()];runs[name]=item
 tmp=R/'STATUS.monitor.tmp';tmp.write_text(json.dumps({'stage':'training_and_evaluation','complete':False,'legacy_reused':6,'new_runs':6,'updated_at':time.time(),'runs':runs,'launch_history':'STATUS/OURS_STATUS and original logs; Ours pretraining metadata assertion corrected without optimizer updates'},indent=2)+'\n');tmp.replace(R/'STATUS.json');time.sleep(20)
