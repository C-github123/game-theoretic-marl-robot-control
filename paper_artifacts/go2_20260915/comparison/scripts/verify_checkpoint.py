import sys,json
from pathlib import Path
import torch
from kl_control import atomic,sha
root=Path(sys.argv[1]);method=sys.argv[2];seed=int(sys.argv[3]);run=root/'checkpoints'/f'{method}_analytic_kl_s{seed}_3000';cp=run/'model_3000.pt';s=torch.load(cp,map_location='cpu')
assert s['iter']==3000 and s['controller_mode']=='analytic_kl_v1' and s['training_seed']==seed and s['method']==method
assert all(bool(torch.isfinite(t).all()) for t in s['model_state_dict'].values())
counts={}
for k,v in s.items():
 if k.endswith('optimizer_state_dict'):
  counts[k]=sorted(set(int(st['step']) for st in v['state'].values() if 'step' in st));assert counts[k]==[60000]
  assert all(g['lr']==s['learning_rate'] for g in v['param_groups'])
assert len(counts)>=2
with open(run/'scheduler_minibatches.jsonl') as f:
 n=0
 for line in f:
  row=json.loads(line);n+=1;assert row['global_minibatch']==n
assert n==60000
assert sum(1 for _ in open(run/'training_diagnostics.jsonl'))==3000
atomic(run/'checkpoint_verification.json',{'status':'PASS','iteration':3000,'checkpoint_sha256':sha(cp),'optimizer_steps':counts,'scheduler_rows':n,'finite_parameters':True,'strict_model_reload':'performed by all four formal evaluators','no_extra_training':True})
print('CHECKPOINT_PASS',method,seed)
