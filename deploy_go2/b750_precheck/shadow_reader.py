"""Independent state-only subscriber. No actuation mode or command writer path."""
import argparse,json,os,socket,time,threading,queue
from pathlib import Path
REQUIRED=('target_host','interface','dds_domain','robot_identity','identity_field','identity_value','identity_evidence','onsite_operator','authorization_expires_unix','current_mode')
def validate(c):
 missing=[x for x in REQUIRED if x not in c or c[x] in ['',None]]
 if missing:raise ValueError('Missing confirmed target fields: '+','.join(missing))
 if c['target_host']!=socket.gethostname():raise ValueError('Target host identity mismatch')
 if c['authorization_expires_unix']<=time.time():raise PermissionError('Read-only authorization expired')
 if c.get('validated_connection') is not True:raise PermissionError('Connection not confirmed; no discovery started')
 if c['interface'] not in [n for _,n in socket.if_nameindex()]:raise ValueError('Confirmed interface absent')
 if not isinstance(c['dds_domain'],int) or c['dds_domain']<0:raise ValueError('Explicit DDS domain required')
 return c

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--duration',type=float,default=3600);a=ap.parse_args();c=validate(json.loads(a.config.read_text()))
 # Imports occur only after target/authorization checks. No service/RPC calls.
 from unitree_sdk2py.core import channel
 from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
 counters={'control_writer_construction_attempts':0,'control_writers_created':0,'control_user_data_writes':0,'state_messages':0,'queue_drops':0,'identity_mismatch':0}
 def denied(*args,**kwargs):
  counters['control_writer_construction_attempts']+=1;raise PermissionError('This reader cannot create application publishers')
 channel.ChannelPublisher=denied
 stop=threading.Event();records=queue.Queue(maxsize=4096);a.out.mkdir(parents=True,exist_ok=True)
 def callback(m):
  identity=getattr(m,c['identity_field'],None)
  if hasattr(identity,'tolist'):identity=identity.tolist()
  if identity!=c['identity_value']:counters['identity_mismatch']+=1;stop.set();return
  row={'t_receive_ns':time.monotonic_ns(),'received_sequence':counters['state_messages'],'source_identity':identity,'raw_tick':int(m.tick),'tick_unit':'UNVERIFIED','quaternion_raw':list(m.imu_state.quaternion),'gyro_raw':list(m.imu_state.gyroscope),'q':[v.q for v in m.motor_state[:12]],'dq':[v.dq for v in m.motor_state[:12]],'tau_est':[v.tau_est for v in m.motor_state[:12]],'base_velocity':'UNAVAILABLE_IN_THIS_LOWSTATE_READER','policy_candidate_generated':False,'observed_mode':c['current_mode']}
  counters['state_messages']+=1
  try:records.put_nowait(row)
  except queue.Full:counters['queue_drops']+=1;stop.set()
 channel.ChannelFactoryInitialize(c['dds_domain'],c['interface']);sub=channel.ChannelSubscriber('rt/lowstate',LowState_);sub.Init(callback,10)
 start=time.monotonic()
 try:
  with (a.out/'raw_lowstate.jsonl').open('w') as f:
   while time.monotonic()-start<a.duration and not stop.is_set() and time.time()<c['authorization_expires_unix']:
    try:f.write(json.dumps(records.get(timeout=.1))+'\n');f.flush()
    except queue.Empty:pass
 except KeyboardInterrupt:stop.set()
 finally:
  (a.out/'reader_audit.json').write_text(json.dumps({**counters,'duration_s':time.monotonic()-start,'topics_read':['rt/lowstate'],'topics_written':[],'source_identity_evidence':c['identity_evidence'],'endpoint_or_pcap_cross_check':'UNVERIFIED','discovery_traffic_not_counted_as_control':'YES','REAL_LOW_CMD':'DISABLED'},indent=2))
if __name__=='__main__':main()
