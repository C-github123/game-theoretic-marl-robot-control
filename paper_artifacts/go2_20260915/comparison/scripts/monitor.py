from pathlib import Path
import json,time,os
R=Path('/data1/tmp/masq_ours_kl_controlled_20260907_212446')
print(time.strftime('%Y-%m-%d %H:%M:%S'))
for run in sorted((R/'checkpoints').iterdir()):
 p=run/'training_diagnostics.jsonl'
 if not p.exists():continue
 with p.open('rb') as f:
  f.seek(max(0,p.stat().st_size-32768));lines=f.read().splitlines();x=json.loads(lines[-1])
 elapsed=time.time()-(run/'initial_state.pt').stat().st_mtime;i=x['iteration'];eta=elapsed/i*(3000-i)/60
 print(run.name,'iteration',i,'L',round(x['episode_length'],1),'lr',format(x['lr_after'],'.3g'),'negative_roll',int(x['termination']['negative_roll_count']),'ETA_minutes',round(eta,1),'complete',(run/'RUN_COMPLETE.json').exists())
