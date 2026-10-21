"""Single local-record commit authority. MOCK states never control hardware."""
import threading,time
from dataclasses import dataclass
from enum import Enum
class State(str,Enum):
 DISARMED='DISARMED';SHADOW='SHADOW';ARMED_PENDING='ARMED_PENDING';POLICY_ACTIVE='POLICY_ACTIVE';EXIT_REQUESTED='EXIT_REQUESTED';APPROVED_SAFE_STATE='APPROVED_SAFE_STATE';FAULT_LATCHED='FAULT_LATCHED'
@dataclass(frozen=True)
class Request:
 seq:int;epoch:int;issued_ns:int;expiry_ns:int;model:str
class Gate:
 def __init__(self,model,mode='SHADOW'):
  if mode not in ['SHADOW','MOCK']:raise ValueError('No real control mode exists')
  self.model=model;self.mode=mode;self.state=State.DISARMED;self.epoch=0;self.seq=0;self.last_committed=0;self.sensor_seq=-1;self.sensor_tick=None;self.lock=threading.RLock();self.trace=[];self.records=[]
 def transition(self,state,reason):
  self.trace.append({'before':self.state.value,'after':state.value,'reason':reason,'epoch':self.epoch,'time_ns':time.monotonic_ns()});self.state=state
 def shadow(self):
  with self.lock:
   if self.state!=State.DISARMED:raise RuntimeError('explicit reset required')
   self.transition(State.SHADOW,'local shadow only')
 def mock_arm(self):
  with self.lock:
   if self.mode!='MOCK' or self.state!=State.DISARMED:raise PermissionError('real arming unreachable')
   self.transition(State.ARMED_PENDING,'mock authorization');self.transition(State.POLICY_ACTIVE,'mock protection acknowledged')
 def fault(self,reason):
  with self.lock:self.epoch+=1;self.transition(State.FAULT_LATCHED,reason)
 def exit(self):
  with self.lock:self.epoch+=1;self.transition(State.EXIT_REQUESTED,'operator exit; no physical safe action assumed')
 def invoke_policy(self,call):
  try:return call()
  except Exception as exc:
   self.fault('policy exception: '+type(exc).__name__);return None
 def worker_exited(self,exit_code):
  if exit_code!=0:self.fault('worker exit: '+str(exit_code))
 def reconnect(self):
  with self.lock:self.trace.append({'event':'reconnect','state':self.state.value,'epoch':self.epoch})
 def reset_disarmed(self):
  with self.lock:
   self.epoch+=1;self.sensor_seq=-1;self.sensor_tick=None;self.transition(State.DISARMED,'explicit operator reset; still not active')
 def request(self,seq,tick,received_ns,now_ns=None):
  now=time.monotonic_ns() if now_ns is None else now_ns
  with self.lock:
   if self.state not in [State.SHADOW,State.POLICY_ACTIVE]:raise PermissionError(self.state.value)
   if received_ns is None or not 0<=now-received_ns<=20_000_000:self.fault('missing/stale/future host receive timestamp');raise ValueError('state age')
   if seq<=self.sensor_seq:self.fault('duplicate/out-of-order sample identity');raise ValueError('sequence')
   if tick is not None and self.sensor_tick is not None and tick<self.sensor_tick:self.fault('source tick decreased: rollover/reset unverified; require requalification');raise ValueError('source clock discontinuity')
   self.sensor_seq=seq;self.sensor_tick=tick;self.seq+=1
   return Request(self.seq,self.epoch,now,now+20_000_000,self.model)
 def commit(self,request,payload,now_ns=None,sink=None):
  now=time.monotonic_ns() if now_ns is None else now_ns
  with self.lock:
   accepted=self.state in [State.SHADOW,State.POLICY_ACTIVE] and request.epoch==self.epoch and request.seq==self.seq and request.seq>self.last_committed and request.model==self.model and request.issued_ns<=now<=request.expiry_ns
   if not accepted:
    if request.seq==self.seq and request.epoch==self.epoch and now>request.expiry_ns:self.fault('policy deadline missed; epoch invalidated')
    self.trace.append({'event':'rejected_commit','seq':request.seq,'epoch':request.epoch,'now_ns':now});return False
   try:
    if sink is not None:sink.put_nowait(payload)
   except Exception as exc:self.fault('nonblocking logger failure: '+type(exc).__name__);return False
   self.last_committed=request.seq;self.records.append({'seq':request.seq,'epoch':request.epoch,'model':request.model,'time_ns':now,'destination':'LOCAL_MEMORY_ONLY'})
   return True
