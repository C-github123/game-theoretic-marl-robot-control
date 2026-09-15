import os,sys,json,time,subprocess,concurrent.futures,traceback,hashlib,threading
from pathlib import Path
ROOT=Path(sys.argv[1]);PY='/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python';CMS='/data/xiuze_xia/jingwen/anaconda3/envs/cms/bin/python';lock=threading.Lock();states={}
def atomic(p,v):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def update(name,**kw):
 with lock:
  states.setdefault(name,{}).update(kw);atomic(ROOT/'STATUS.json',{'stage':'formal_execution','complete':False,'runs':states,'updated_at':time.time(),'legacy_reused':6,'new_runs':6})
def env_for(method,seed,gpu):
 e=os.environ.copy();e.update(KL_ROOT=str(ROOT),KL_METHOD=method,KL_SEED=str(seed),KL_MODE='analytic_kl_v1',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',LD_LIBRARY_PATH='/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/lib',TORCH_EXTENSIONS_DIR='/data/xiuze_xia/jingwen/masq_comparison_work/torch_extensions')
 e['PYTHONPATH']=':'.join([str(ROOT/'scripts'),str(ROOT/'source_snapshot'/method),'/data/xiuze_xia/jingwen/unitree_rl_gym/deploy_go2','/data/xiuze_xia/jingwen/isaacgym/isaacgym/python']);return e
def command(name,stage,args,env):
 log=ROOT/'logs'/f'{name}_{stage}.log';update(name,stage=stage,command=args,log=str(log),gpu=env['CUDA_VISIBLE_DEVICES'])
 with open(ROOT/'logs/commands.jsonl','a') as f:f.write(json.dumps({'name':name,'stage':stage,'argv':args,'env':{k:env[k] for k in ['KL_ROOT','KL_METHOD','KL_SEED','KL_MODE','CUDA_VISIBLE_DEVICES','PYTHONPATH','LD_LIBRARY_PATH','TORCH_EXTENSIONS_DIR','OMP_NUM_THREADS','MKL_NUM_THREADS']},'time':time.time()})+'\n')
 with open(log,'a') as f:
  p=subprocess.Popen(args,env=env,cwd=ROOT/'source_snapshot'/env['KL_METHOD'],stdout=f,stderr=subprocess.STDOUT);update(name,pid=p.pid);rc=p.wait()
 if rc:raise RuntimeError(f'{stage} exit code {rc}: {log}')
def pipeline(method,seed,gpu):
 name=f'{method}_analytic_kl_s{seed}_3000';env=env_for(method,seed,gpu)
 try:
  run=ROOT/'checkpoints'/name
  if not (run/'RUN_COMPLETE.json').exists():
   # A failed task is retained, not automatically restarted with a new trajectory.
   command(name,'training',[PY,'-u',str(ROOT/'scripts/controlled_train.py'),'--task','go2_masq' if method=='masq' else 'go2_mappo','--headless','--seed',str(seed),'--num_envs','4096','--max_iterations','3000','--sim_device','cuda:0','--rl_device','cuda:0'],env)
  command(name,'checkpoint_validation',[PY,str(ROOT/'scripts/verify_checkpoint.py'),str(ROOT),method,str(seed)],env)
  for scenario in ['nominal','low_friction','push_disturbance','command_change']:
   output=ROOT/'eval'/f'{method}_analytic_kl_v1'/f'seed_{seed}'/scenario
   if not (output/'validation.json').exists():command(name,'eval_'+scenario,[PY,'-u',str(ROOT/'scripts/controlled_eval.py'),'--root',str(ROOT),'--training-seed',str(seed),'--scenario',scenario],env)
  update(name,stage='complete',complete=True)
 except Exception as ex:update(name,stage='failed',complete=False,error=str(ex));print(traceback.format_exc(),flush=True)
if __name__=='__main__':
 result=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 (ROOT/'audit/gpu_before_training.txt').write_text(result)
 gpus=[int(x.split(',')[0]) for x in result.splitlines() if int(x.split(',')[1])<100 and int(x.split(',')[2])==0]
 assert len(gpus)>=6,('Resource check requires six free GPUs for this launch; queue without reducing env count.',gpus)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  futures=[pool.submit(pipeline,m,s,g) for (m,s),g in zip([(m,s) for m in ['masq','ours'] for s in [1,2,3]],gpus)]
  for f in futures:f.result()
 if all(v.get('complete') for v in states.values()):
  while not (ROOT/'scripts/analyze.py').exists():time.sleep(20)
  rc=subprocess.call([CMS,str(ROOT/'scripts/analyze.py'),str(ROOT)])
  if rc:atomic(ROOT/'FINAL_STATUS.json',{'complete':False,'stage':'analysis_failed','runs':states})
 else:atomic(ROOT/'FINAL_STATUS.json',{'complete':False,'stage':'execution_incomplete','runs':states})
