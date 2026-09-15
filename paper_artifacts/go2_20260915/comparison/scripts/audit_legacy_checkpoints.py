from pathlib import Path
import json,hashlib
import torch
R=Path('/data1/tmp/masq_ours_kl_controlled_20260907_212446');rows=[]
for row in json.loads((R/'audit/legacy_runs.json').read_text()):
 p=Path(row['checkpoint']);s=torch.load(p,map_location='cpu');assert s['iter']==3000;assert all(torch.isfinite(v).all() for v in s['model_state_dict'].values())
 counts={};lrs={}
 for k,v in s.items():
  if k.endswith('optimizer_state_dict'):
   counts[k]=sorted(set(int(x['step']) for x in v['state'].values() if 'step' in x));assert counts[k]==[60000]
   lrs[k]=[x['lr'] for x in v['param_groups']];assert lrs[k]==[1e-5]
 rows.append(dict(row,iteration=s['iter'],optimizer_counters=counts,saved_learning_rates=lrs,finite_model_parameters=True))
(R/'audit/legacy_checkpoint_internal.json').write_text(json.dumps(rows,indent=2)+'\n');print('Legacy six final checkpoint internals PASS')
