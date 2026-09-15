import sys,time,json,concurrent.futures,subprocess
from pathlib import Path
import orchestrate as o
R=o.ROOT
orig=o.command
def command(name,stage,args,env):
 args=[x.replace('/controlled_train.py','/controlled_train_audit_v2.py') for x in args]
 return orig(name,stage+'_audit_v2',args,env)
o.command=command
# Preserve main orchestrator status separately to avoid concurrent writers.
def update(name,**kw):
 with o.lock:
  o.states.setdefault(name,{}).update(kw);o.atomic(R/'OURS_STATUS.json',{'runs':o.states,'updated_at':time.time()})
o.update=update
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 for f in [pool.submit(o.pipeline,'ours',s,g) for s,g in [(1,4),(2,5),(3,7)]]:f.result()
if all(v.get('complete') for v in o.states.values()):
 while True:
  ready=all((R/'eval'/f'{m}_analytic_kl_v1'/f'seed_{s}'/sc/'validation.json').exists() for m in ['masq','ours'] for s in [1,2,3] for sc in ['nominal','low_friction','push_disturbance','command_change'])
  if ready and (R/'scripts/analyze.py').exists():break
  time.sleep(20)
 subprocess.check_call([o.CMS,str(R/'scripts/analyze.py'),str(R)])
