"""Ten deterministic timing variants for each NEW gate path; no simulator/network."""
import json,csv,sys,time,queue,errno,subprocess
from pathlib import Path
from dataclasses import replace
from .exit_gate import Gate,State

def run(out):
 cases=[];traces=[]
 names=['unauthorized_arm','normal_exit','late_old_result','stale_state','missing_state','out_of_order','clock_rollover','sensor_restart','policy_timeout','policy_exception','worker_exit','network_reconnect','disk_full','queue_full','restart_disarmed','model_mismatch']
 for name in names:
  for i in range(10):
   g=Gate('B750','MOCK');g.mock_arm();now=1_000_000_000+i*1_000_000;req=g.request(10,1000,now,now);expected='REJECT';ok=False
   try:
    if name=='unauthorized_arm':
     s=Gate('B750');s.shadow()
     try:s.mock_arm()
     except PermissionError:ok=s.state==State.SHADOW
    elif name=='normal_exit':g.exit();ok=not g.commit(req,{},now+1)
    elif name=='late_old_result':
     newer=g.request(11,1001,now+2,now+2);ok=g.commit(newer,{},now+3) and not g.commit(req,{},now+4) and g.last_committed==newer.seq
    elif name in ['stale_state','missing_state','out_of_order','clock_rollover','sensor_restart']:
     seq=9 if name=='out_of_order' else 11;tick=0 if name in ['clock_rollover','sensor_restart'] else 1001;received=None if name=='missing_state' else now-20_000_001-i if name=='stale_state' else now
     try:g.request(seq,tick,received,now)
     except ValueError:ok=g.state==State.FAULT_LATCHED and not g.commit(req,{},now+1)
    elif name=='policy_timeout':ok=not g.commit(req,{},req.expiry_ns+1+i)
    elif name in ['policy_exception','worker_exit','network_reconnect']:
     if name=='worker_exit':
      child=subprocess.run([sys.executable,'-c','raise SystemExit('+str(70+i)+')']);g.worker_exited(child.returncode)
     elif name=='policy_exception':
      def fail():raise RuntimeError('injected policy worker exception')
      g.invoke_policy(fail)
     else:g.fault(name)
     g.reconnect();ok=g.state==State.FAULT_LATCHED and not g.commit(req,{},now+1)
    elif name in ['disk_full','queue_full']:
     class Sink:
      def put_nowait(self,x):
       if name=='disk_full':raise OSError(errno.ENOSPC,'injected local sink full')
       raise queue.Full()
     ok=not g.commit(req,{},now+1,sink=Sink()) and g.state==State.FAULT_LATCHED
    elif name=='restart_disarmed':
     g=Gate('B750','MOCK');ok=g.state==State.DISARMED and not g.commit(req,{},now+1)
    elif name=='model_mismatch':ok=not g.commit(replace(req,model='other'),{},now+1)
   except Exception as e:ok=False;expected+=' unexpected '+repr(e)
   cases.append({'case':name,'variant':i,'input':json.dumps({'now_ns':now,'request':req.__dict__}),'expected':'old or invalid candidate not committed; no auto re-arm','actual_state':g.state.value,'local_commits':len(g.records),'pass':ok,'scope':'LOCAL_MOCK_ONLY'})
   traces.append({'case':name,'variant':i,'trace':g.trace,'commits':g.records})
 # Normal boundary cases ensure gate is not a reject-everything implementation.
 for i in range(10):
  g=Gate('B750');g.shadow();now=2_000_000_000+i;req=g.request(1,None,now,now);ok=g.commit(req,{},req.expiry_ns-i)
  cases.append({'case':'valid_deadline_boundary','variant':i,'input':json.dumps(req.__dict__),'expected':'local-only accept through exact expiry','actual_state':g.state.value,'local_commits':len(g.records),'pass':ok,'scope':'LOCAL_MOCK_ONLY'})
 out.mkdir(parents=True,exist_ok=True)
 with (out/'fault_case_results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
 (out/'transition_trace.json').write_text(json.dumps(traces,indent=2));result={'new_cases':len(cases),'passed':sum(c['pass'] for c in cases),'status':'PASS' if all(c['pass'] for c in cases) else 'FAIL','hardware_tests':0,'control_writers_created':0,'control_messages_sent':0,'scope':'local gate only, not a physical stop proof'};(out/'exit_verification.json').write_text(json.dumps(result,indent=2));print(result)
 if result['status']!='PASS':raise SystemExit(1)
if __name__=='__main__':run(Path(sys.argv[1]))
