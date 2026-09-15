"""Evaluate all 18 final sensitivity policies under the frozen four-scenario protocol."""
import os,json,csv,hashlib,subprocess,concurrent.futures,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('SENSITIVITY_SOURCE','/data1/tmp/zero_sum_hparam_sensitivity_analytic_kl_20260909_112534'))
PY=Path('/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python')
SCENARIOS=['nominal','low_friction','push_disturbance','command_change']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 import torch
 rows=list(csv.DictReader((ROOT/'sensitivity_manifest.csv').open())); verified=[]
 for row in rows:
  if row['group']=='C0':continue
  run=SOURCE/'checkpoints'/row['run_name']; checkpoint=run/'model_3000.pt'
  complete=json.loads((run/'RUN_COMPLETE.json').read_text()); cfg=json.loads((run/'controlled_resolved_config.json').read_text())
  state=torch.load(checkpoint,map_location='cpu',weights_only=False)
  assert state['iter']==3000 and complete['iteration']==3000 and complete['complete_budget']
  assert complete['checkpoint_sha256']==sha(checkpoint)
  assert all(torch.isfinite(t).all() for t in state['model_state_dict'].values())
  assert cfg['seed']==int(row['seed']) and cfg['controller_mode']=='analytic_kl_v1'
  for key in ['q_scale','kappa','q_clip']:assert cfg[key]==float(row[key])
  v=dict(row,status='PASS',checkpoint_sha256=sha(checkpoint),checkpoint_iteration=3000)
  (ROOT/'audit'/(run.name+'_verification.json')).write_text(json.dumps(v,indent=2));verified.append(v)
 (ROOT/'audit'/'verified_training_inventory.json').write_text(json.dumps(verified,indent=2));return verified

def worker(gpu,rows):
 for row in rows:
  for scenario in SCENARIOS:
   out=ROOT/'eval'/row['group']/('seed_'+row['seed'])/scenario
   if (out/'validation.json').exists():continue
   env=os.environ.copy();env.update(KL_ROOT=str(ROOT),KL_METHOD='ours',KL_SEED=row['seed'],KL_MODE='analytic_kl_v1',SENS_GROUP=row['group'],SENS_RUN=str(SOURCE/'checkpoints'/row['run_name']),CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=':'.join([str(ROOT/'scripts'),str(ROOT/'source_snapshot'/'ours'),'/data/xiuze_xia/jingwen/isaacgym/isaacgym/python']),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',LD_LIBRARY_PATH=str(PY.parent.parent/'lib'),TORCH_EXTENSIONS_DIR=str(ROOT.parents[1]/'runtime_cache'/'torch_extensions'),MPLCONFIGDIR=str(ROOT.parents[1]/'runtime_cache'/'matplotlib'))
   log=ROOT/'logs'/f"{row['run_name']}_{scenario}.log";log.parent.mkdir(exist_ok=True)
   args=[str(PY),'-u',str(ROOT/'scripts'/'sensitivity_eval.py'),'--root',str(ROOT),'--training-seed',row['seed'],'--scenario',scenario]
   with log.open('w') as f:rc=subprocess.call(args,env=env,cwd=ROOT/'source_snapshot'/'ours',stdout=f,stderr=subprocess.STDOUT)
   print(row['group'],row['seed'],scenario,'PASS' if rc==0 else f'FAILED {rc}',flush=True)
   if rc:raise RuntimeError(str(log))
if __name__=='__main__':
 rows=verify()
 if '--verify-only' not in sys.argv:
  gpus=[4,5,6,7,4,5,6,7]
  if '--remaining' in sys.argv: rows=rows[1:]
  if '--pilot' in sys.argv:worker(4,rows[:1])
  else:
   with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
    list(pool.map(lambda pair:worker(*pair),[(gpu,rows[i::len(gpus)]) for i,gpu in enumerate(gpus)]))
