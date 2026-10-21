"""Paced full-trace host replay. No real network or control endpoint exists."""
import os,sys,json,time,threading,queue,platform,importlib,types,csv
from pathlib import Path
import numpy as np
from .policy_core import PolicyCore
from .exit_gate import Gate
from deploy_go2.deployment_joint_safety import apply_joint_target_limiter

def run(root,sources_json=None,repeats=1):
 if repeats<1:raise ValueError("repeats must be positive")
 total_cycles=9000*repeats
 package=root/'package';tload=time.monotonic_ns();core=PolicyCore(package);load_ns=time.monotonic_ns()-tload
 # Independent archived implementation, same unmodified model and raw samples.
 mod=types.ModuleType('archived_b750');mod.__path__=[str(package)];sys.modules['archived_b750']=mod
 oldbuilder=importlib.import_module('archived_b750.obs_builder').ObservationBuilder(package/'deploy_config.yaml')
 oldrunner=importlib.import_module('archived_b750.policy_runner').DualPolicyRunner(package)
 network={'socket_creation_attempts':0,'control_writer_constructions':0,'control_user_data_writes':0}
 def audit(event,args):
  if event in ['socket.__new__','socket.connect','socket.sendto']:
   network['socket_creation_attempts']+=1;raise RuntimeError('Replay process has no networking permission')
 sys.addaudithook(audit)
 old=Path('/data1/tmp/go2_b750_flat_start_stop_v3_20260907_082730/evaluations/TEST/B750/D0')
 sources=[Path(x) for x in json.loads(sources_json.read_text())] if sources_json else [old/'constant_60/scene_32100.npz',old/'P0_60/scene_32200.npz',old/'P1_60/scene_32300.npz']
 if len(sources)!=3:raise ValueError('exactly three versioned source traces required')
 timings=[];sessions=[];parity={'swing_observation':0.,'stance_observation':0.,'swing_action':0.,'stance_action':0.,'raw_q_target':0.,'filtered_q_target':0.};candidates=[];inputs=[]
 q=queue.Queue(maxsize=1024);logging_stats={'persisted':0,'dropped':0,'max_depth':0,'max_persistence_lag_ns':0,'error':None}
 def writer():
  try:
   with (root/'timing_samples.jsonl').open('w') as f:
    while True:
     item=q.get()
     if item is None:q.task_done();break
     f.write(json.dumps(item)+'\n');f.flush();logging_stats['persisted']+=1;logging_stats['max_persistence_lag_ns']=max(logging_stats['max_persistence_lag_ns'],time.monotonic_ns()-item['t_record_enqueued']);q.task_done()
  except Exception as e:logging_stats['error']=repr(e)
 thread=threading.Thread(target=writer,daemon=True);thread.start()
 for session,path in enumerate(sources):
  with np.load(path) as z:data={k:z[k] for k in ['q','dq','root','body_vel','body_ang_vel','raw_action','phase','command']}
  assert len(data['q'])==12000
  gate=Gate('B750_FROZEN');gate.shadow();base=time.monotonic_ns()+50_000_000;missed=0;longest=0;streak=0;skipped=0;done=0
  for k in range(3000*repeats):
   release=base+k*20_000_000;delay=release-time.monotonic_ns()
   if delay>0:time.sleep(delay/1e9)
   begin=time.monotonic_ns()
   # Each snapshot is the last physics step of a real logged control interval;
   # its raw_action is the actual preceding combined action for next inference.
   source_step=k%3000;i=4*source_step+3;receive=time.monotonic_ns();phase=(float(data['phase'][i].reshape(-1)[0])+.02/.5)%1
   cmd=float(data['command'][min(i+1,11999)].reshape(-1)[0]);sample=dict(phase=phase,base_lin_vel_body=data['body_vel'][i],base_ang_vel_body=data['body_ang_vel'][i],commands=np.array([cmd,0.,0.]),dof_pos=data['q'][i],dof_vel=data['dq'][i],last_action=data['raw_action'][i],imu_quaternion_xyzw=data['root'][i,3:7])
   req=gate.request(k,None,receive,receive) if gate.state.value=='SHADOW' else None
   result=core.compute(sample,source_step+1);tt=result.pop('times');serialize_start=time.monotonic_ns();payload=json.dumps({'request':req.__dict__ if req else None,'q_target':result['q_target'].tolist(),'SHADOW_REQUEST_ONLY':True});serialize_end=time.monotonic_ns()
   late=tt['t_action_ready']>release+20_000_000;accepted=False
   if req is not None:
    # Absolute scheduled deadline, not merely inference-start-relative budget.
    from dataclasses import replace
    req=replace(req,expiry_ns=release+20_000_000)
    accepted=gate.commit(req,payload,serialize_end)
   if late:missed+=1;streak+=1
   else:streak=0
   longest=max(longest,streak);done+=1
   row=dict(session=session,cycle=k,source=str(path),source_row=i,source_clock='simulation only; not host nanoseconds',source_time_s=(i+1)*.005,history='actual preceding action from logged closed loop',t_receive=receive,t_release_scheduled=release,t_loop_start=begin,**tt,t_serialize_start=serialize_start,t_serialize_end=serialize_end,t_record_enqueued=time.monotonic_ns(),host_receive_age_ns=tt['t_obs_ready']-receive,late=late,accepted_local_record=accepted,gate_state=gate.state.value,log_queue_depth=q.qsize())
   timings.append(row);logging_stats['max_depth']=max(logging_stats['max_depth'],q.qsize())
   try:q.put_nowait(row)
   except queue.Full:logging_stats['dropped']+=1;gate.fault('logger full')
   candidates.append(np.r_[result['swing'],result['stance'],result['routed'],result['q_target']]);inputs.append(np.r_[sample['dof_pos'],sample['dof_vel'],sample['base_lin_vel_body'],sample['base_ang_vel_body'],sample['imu_quaternion_xyzw'],sample['commands'],sample['phase'],sample['last_action']])
   # Compatibility verification occurs after candidate timing, explicitly
   # reported as host diagnostic overhead; never called onboard live path.
   ob={a:oldbuilder.build(role=a,**sample) for a in ['swing','stance']};act=oldrunner.run(ob['swing'],ob['stance'],np.array([phase]));raw=oldrunner.position_targets(act['routed_action']).reshape(12);lim=apply_joint_target_limiter(raw,core.lo,core.hi,mode='smooth_limit',margin_rad=.02,smooth_width_rad=.20);alpha=min(1.,max(0.,(source_step+1-25+1)/25.));target=oldrunner.default_dof_pos+(lim.safe_q_target-oldrunner.default_dof_pos)*alpha
   for a in ['swing','stance']:
    parity[a+'_observation']=max(parity[a+'_observation'],float(abs(ob[a]-result['obs'][a]).max()));parity[a+'_action']=max(parity[a+'_action'],float(abs(act[a+'_action'][0]-result[a]).max()))
   parity['raw_q_target']=max(parity['raw_q_target'],float(abs(raw-result['raw_q_target']).max()));parity['filtered_q_target']=max(parity['filtered_q_target'],float(abs(target-result['q_target']).max()))
   if k%250==0:(root/'CURRENT_STATUS.json').write_text(json.dumps({'status':'HOST_REPLAY_RUNNING','session':session,'completed_cycles':len(timings),'planned_cycles':total_cycles,'TRAINING_UPDATES':0,'REAL_LOW_CMD':'DISABLED'}))
  sessions.append({'session':session,'source':str(path),'source_type':'SIMULATION_CLOSED_LOOP_REPLAY','duration_s':60*repeats,'source_repetitions':repeats,'scheduled_cycles':3000*repeats,'completed_cycles':done,'skipped_cycles':skipped,'deadline_misses':missed,'longest_consecutive_deadline_misses':longest,'real_shadow_duration_s':0,'hypothetical_actions_applied':False})
 q.put(None);thread.join(10)
 np.savez_compressed(root/'shadow_candidates_and_inputs.npz',inputs=np.asarray(inputs),actions=np.asarray(candidates))
 with (root/'shadow_sessions.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(sessions[0]));w.writeheader();w.writerows(sessions)
 def stats(xs):return dict(zip(['p50','p95','p99','max'],[float(x) for x in np.percentile(xs,[50,95,99,100])]))
 metrics={}
 for name,start,end in [('receive_to_candidate_ns','t_receive','t_action_ready'),('release_to_candidate_ns','t_release_scheduled','t_action_ready'),('observation_ns','t_loop_start','t_obs_ready'),('inference_ns','t_infer_start','t_infer_end'),('filter_ns','t_infer_end','t_action_ready'),('serialization_ns','t_serialize_start','t_serialize_end')]:metrics[name]=stats([x[end]-x[start] for x in timings])
 summary={'scope':'HOST_REPLAY_TIMING, not onboard; no hardware I/O','host':platform.node(),'scheduled':total_cycles,'completed':len(timings),'normal_deadline_misses':sum(x['late'] for x in timings),'expired_outputs_accepted':sum(x['accepted_local_record'] and x['t_serialize_end']>x['t_release_scheduled']+20_000_000 for x in timings),'metrics':metrics,'logging':logging_stats,'cold_model_load_ns':load_ns,'first_cycle':timings[0],'parity':parity,'parity_pass':max(parity.values())<=1e-5,'network_audit':network,'onboard_replay':'NOT_RUN_WAITING_HARDWARE','onboard_live':'NOT_RUN_WAITING_HARDWARE','downlink_and_actuator_latency':'UNMEASURED','post_candidate_parity_work':'included in next-cycle scheduling load, excluded from candidate latency; offline compatibility diagnostic only','sessions':sessions}
 (root/'timing_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
 if not summary['parity_pass'] or summary['expired_outputs_accepted']:raise SystemExit(1)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--sources-json',type=Path);ap.add_argument('--session-repeats',type=int,default=1);a=ap.parse_args();run(a.root,a.sources_json,a.session_repeats)
