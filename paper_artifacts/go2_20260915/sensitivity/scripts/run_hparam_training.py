import json, os, subprocess, time
from pathlib import Path

ROOT=Path(os.environ['HPARAM_ROOT']); PY='/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python'
GPU_POOL=[0,1,3,4,5,7]
CONFIGS={
 'QS_LOW':(0.00075,0.20,0.030,'qscale_0p00075'),
 'QS_HIGH':(0.00300,0.20,0.030,'qscale_0p00300'),
 'K_LOW':(0.00150,0.10,0.030,'kappa_0p10'),
 'K_HIGH':(0.00150,0.40,0.030,'kappa_0p40'),
 'QC_LOW':(0.00150,0.20,0.015,'qclip_0p015'),
 'QC_HIGH':(0.00150,0.20,0.060,'qclip_0p060'),
}

def one(group, seed, gpu):
    q,k,c,label=CONFIGS[group]; name=f'{label}_s{seed}_3000'; run=ROOT/'checkpoints'/name
    if (run/'RUN_COMPLETE.json').exists(): return {'name':name,'status':'already_complete'}
    env=os.environ.copy(); env.update({'KL_ROOT':str(ROOT),'KL_SEED':str(seed),'KL_RUN_NAME':name,
      'KL_Q_SCALE':str(q),'KL_KAPPA':str(k),'KL_Q_CLIP':str(c),'CUDA_VISIBLE_DEVICES':str(gpu),
      'PYTHONPATH':':'.join([str(ROOT/'scripts'),str(ROOT/'source_snapshot'/'ours'),
        '/data/xiuze_xia/jingwen/isaacgym/isaacgym/python']), 'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
      'LD_LIBRARY_PATH':'/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/lib',
      'TORCH_EXTENSIONS_DIR':'/data/xiuze_xia/jingwen/masq_comparison_work/torch_extensions'})
    log=ROOT/'logs'/f'{name}_training.log'; run.mkdir(parents=True,exist_ok=True)
    argv=[PY,'-u',str(ROOT/'scripts'/'sensitivity_train.py'),'--task','go2_mappo','--headless',
      '--seed',str(seed),'--num_envs','4096','--max_iterations','3000','--sim_device','cuda:0','--rl_device','cuda:0',
      '--adv-q-scale',str(q),'--q-kappa',str(k),'--q-clip',str(c)]
    with log.open('a') as f:
        p=subprocess.Popen(argv,env=env,cwd=ROOT/'source_snapshot'/'ours',stdout=f,stderr=subprocess.STDOUT)
        rc=p.wait()
    return {'name':name,'status':'complete' if rc==0 else 'failed','exit_code':rc,'gpu':gpu,'log':str(log)}

def main():
    jobs=[(g,s,GPU_POOL[i%len(GPU_POOL)]) for i,(g,s) in enumerate(( (g,s) for g in CONFIGS for s in (1,2,3) ))]
    status={'stage':'training','complete':False,'jobs':[],'started_at':time.time()}
    (ROOT/'STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
    for start in range(0,len(jobs),len(GPU_POOL)):
        batch=jobs[start:start+len(GPU_POOL)]
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as ex:
            out=list(ex.map(lambda x:one(*x),batch))
        status['jobs'].extend(out); status['updated_at']=time.time()
        (ROOT/'STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
        if any(x['status']=='failed' for x in out):
            status['stage']='blocked_training_failure'; (ROOT/'FINAL_STATUS.json').write_text(json.dumps(status,indent=2)+'\n'); return 2
    status['stage']='training_complete'; status['complete']=True
    (ROOT/'STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
    (ROOT/'FINAL_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__': raise SystemExit(main())
