#!/usr/bin/env python3
"""Supervised W8A8 + manual TAKE and measured Pan / positive Elbow correction.
No V26, automatic HOME, torque changes, or stale-chunk replay.
Requires existing lab-supported, powered arm and keyboard08 vision patch.
"""
import argparse, inspect, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

KEYS=('shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos')
TICK=360/4095
PASSIVE=np.array([4*TICK,5*TICK,4*TICK,4*TICK,4*TICK,.35])+1e-8
STEP_MAX=2.0
GOAL_TOL=np.array([.75,1.2,1.0,.75,.5,.75])
STATIONARY_TOL=4*TICK+1e-8
# One-time post-HOLD transient envelope, NOT a stationary tolerance.
HOLD_TRANSIENT=np.array([8*TICK]*5+[.35])+1e-8
AXES=(0,2)
class PilotStop(RuntimeError): pass
class Gate(BaseException): pass

def read(p): return json.loads(Path(p).read_text())
def arr(x,n):
    a=np.asarray(x,float)
    if a.shape!=(n,) or not np.isfinite(a).all(): raise ValueError('Invalid vector')
    return a

def model(data,ref):
    if data['axes']!=[KEYS[i] for i in AXES] or data['elbow_constraint']!='delta_elbow >= 0':
        raise ValueError('Expected signed Pan / positive Elbow model')
    J=np.asarray(data['J'],float)
    if J.shape!=(2,2) or not np.isfinite(J).all() or abs(np.linalg.det(J))<1e-8:
        raise ValueError('Invalid candidate matrix')
    anchor=arr(data['anchor'],2); f=arr(ref['feature_median'],2); q=arr(ref['pose'],6)
    if not ref.get('operator_verified_pregrasp') or not np.allclose(arr(ref['cube_anchor'],2),anchor):
        raise ValueError('Need operator-verified pregrasp reference with same anchor')
    if list(ref['keys'])!=list(KEYS) or (ref['camera'],ref['port'],ref['robot_id'])!=('/dev/video0','/dev/ttyACM0','my_follower'):
        raise ValueError('Reference setup mismatch')
    qs=np.asarray([row[t] for row in data['samples'] for t in ('q_before','q_after')],float)
    if qs.ndim!=2 or qs.shape[1]!=6 or not np.isfinite(qs).all(): raise ValueError('Invalid measurement poses')
    return SimpleNamespace(J=J,anchor=anchor,f=f,q=q,lo=qs.min(axis=0),hi=qs.max(axis=0))

def geometry(m,q):
    # Diagnostic only: no historical pose or measured-range gate.
    return {KEYS[i]:float(q[i]-np.clip(q[i],m.lo[i],m.hi[i])) for i in range(6)}

def proposal(m,f,pan_count=0,elbow_count=0,max_pan=3):
    e=m.f-arr(f,2); p,b=m.J.T; u=p/np.linalg.norm(p)
    v=b-u*(u@b); vn=float(np.linalg.norm(v)); v=v/vn
    ep=float(u@e); ei=float(v@e); raw_pan=float(p@e/(p@p)); raw_elbow=ei/vn
    # Pan first; Elbow earns a move only by reducing its own independent
    # component, not by substituting for Pan when the Pan budget runs out.
    options=[]
    if pan_count<max_pan and abs(ep)>2.0:
        options.append((0,float(np.clip(raw_pan,-STEP_MAX,STEP_MAX))))
    if elbow_count==0 and ei>.5 and raw_elbow>=.5:
        # A positive elbow move also changes the Pan projection. Require
        # the immediately predicted full error to improve as well.
        d=float(np.clip(min(raw_elbow,float(b@e/(b@b))),0,STEP_MAX))
        if d>=.5 and np.linalg.norm(e-b*d)<np.linalg.norm(e): options.append((2,d))
    axis,step=options[0] if options else (None,0.)
    pred=e if axis is None else e-m.J[:,AXES.index(axis)]*step
    return dict(error=e.tolist(),error_px=float(np.linalg.norm(e)),pan_projected_px=ep,
        independent_elbow_px=ei,raw_pan_deg=raw_pan,raw_elbow_deg=raw_elbow,
        axis=axis,step_deg=step,predicted_after_px=float(np.linalg.norm(pred)))


def track(pilot,inner,event,before,target,axis):
    # Quantized encoders: four counts = .351648 deg, not .350000 deg.
    # Allow five counts on lift only; retain bounded drift and settling.
    others=np.array([i for i in range(6) if i!=axis]); amount=target-before[axis]; sign=np.sign(amount)
    stable=[]; deadline=time.monotonic()+4
    while time.monotonic()<deadline:
        pilot.stopcheck(event); q=pilot.readq(inner); d=q-before
        if np.any(abs(d[others])>PASSIVE[others]):
            raise PilotStop(f'Nonselected motion exceeds count-aware bound: {d.tolist()}')
        if sign*d[axis]<-4*TICK or abs(d[axis])>abs(amount)+.5:
            raise PilotStop(f'Unexpected selected motion: {d.tolist()}')
        if sign*d[axis]>=.3 and abs(q[axis]-target)<=.75:
            stable.append(q); stable=stable[-6:]
            if len(stable)==6 and np.max(np.ptp(stable,axis=0))<=.25:
                return q
        else: stable=[]
        time.sleep(.10)
    raise PilotStop('Tracking did not settle; no additional command')

def action_gate(action,obs,m,requested,used):
    if used: return None
    if requested: return 'operator_take'
    if set(KEYS)-set(action): raise PilotStop('Policy did not return all 6 position goals')
    q=arr([obs[k] for k in KEYS],6); g=arr([action[k] for k in KEYS],6)
    # Manual TAKE only. The approach wrapper holds the operator-verified
    # open gripper target; no guessed absolute open/closed threshold.
    return None

class Pilot:
    def __init__(self,a,m,k):
        self.a,self.m,self.k=a,m,k; self.start_pose=None; self.used=False; self.resumed=False; self.first_post=True; self.close_logged=False; self.reason=None; self.corrected_q=None; self.open_goal=None; self.held_count=0
        self.take=a.root/'TAKE'; self.stop=a.root/'STOP'; self.engine=None
    def log(self,status,**kw):
        row=dict(time=time.time(),status=status,**kw)
        with (self.a.root/'trace.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
        print('[PAN+ELBOW]',json.dumps(row,allow_nan=False),flush=True)
    def stopcheck(self,event=None):
        if self.stop.exists() or (event is not None and event.is_set()): raise PilotStop('Stop requested; no additional commands')
    def ask(self,prompt,word,event=None):
        self.stopcheck(event)
        if input(prompt).strip().upper()!=word: raise PilotStop('Operator stopped')
        self.stopcheck(event)
    def readq(self,inner):
        k=self.k; b=inner.bus
        torque=k.vec(b,'Torque_Enable',True); mode=k.vec(b,'Operating_Mode',True)
        if not inner.is_calibrated or not np.all(torque==1) or not np.all(mode==0): raise PilotStop(f'Not ready: calibrated={inner.is_calibrated}, torque={torque.tolist()}, mode={mode.tolist()}')
        raw=k.vec(b,raw=True); lo=k.vec(b,'Min_Position_Limit',True); hi=k.vec(b,'Max_Position_Limit',True)
        if not np.all((0<=lo)&(lo<=raw)&(raw<=hi)&(hi<=4095)): raise PilotStop('Motor position outside calibrated limits')
        return k.vec(b)
    def stable(self,inner,event=None,anchor=None):
        b=inner.bus; hist=[]; deadline=time.monotonic()+5
        # Previously observed stationary lift/elbow offsets are allowed, not a moving handoff.
        toler=GOAL_TOL
        while time.monotonic()<deadline:
            self.stopcheck(event); q=self.readq(inner); g=self.k.vec(b,'Goal_Position')
            if anchor is not None and np.max(np.abs(q-anchor))>STATIONARY_TOL: raise PilotStop('Pose changed while waiting')
            if np.any(np.abs(q-g)>toler): hist=[]
            else:
                hist.append(q.copy()); hist=hist[-6:]
                if len(hist)==6 and np.max(np.ptp(hist,axis=0))<=STATIONARY_TOL: return q
            time.sleep(.12)
        raise PilotStop('Previous goal did not settle; no hold overwrite or new motion')
    def stationary(self,inner,event=None,anchor=None):
        # Position stability is independent of tracking residual. No writes here.
        hist=[]; deadline=time.monotonic()+12; last=None
        while time.monotonic()<deadline:
            self.stopcheck(event); q=self.readq(inner); g=self.k.vec(inner.bus,'Goal_Position')
            if anchor is not None and np.max(abs(q-anchor))>STATIONARY_TOL:
                raise PilotStop('Pose changed while waiting; no new goal')
            t=time.monotonic(); hist.append((t,q.copy())); last=(q,g)
            while len(hist)>1 and t-hist[1][0]>=1.5: hist.pop(0)
            if len(hist)>=8 and t-hist[0][0]>=1.5:
                drift=np.ptp([x[1] for x in hist],axis=0)
                if np.max(drift)<=STATIONARY_TOL:
                    self.log('stationary_observed',pose=q.tolist(),goal=g.tolist(),goal_error=(q-g).tolist(),drift=drift.tolist())
                    return q
            time.sleep(.12)
        if last is not None:
            q,g=last; self.log('stationary_timeout',pose=q.tolist(),goal=g.tolist(),goal_error=(q-g).tolist(),drift=np.ptp([x[1] for x in hist],axis=0).tolist())
        raise PilotStop('Arm still moving or not demonstrably stationary; no hold or new motion')
    def post_hold_settle(self,inner,event,anchor,expected_raw):
        # A current-position write can change servo holding effort. Observe a
        # bounded transient, then establish a fresh stationary baseline.
        # No retries or additional writes. Large excursions stop immediately.
        b=inner.bus; hist=[]; deadline=time.monotonic()+8; peak=np.zeros(6); last=None
        while time.monotonic()<deadline:
            self.stopcheck(event); q=self.readq(inner); g=self.k.vec(b,'Goal_Position')
            d=q-anchor; peak=np.maximum(peak,abs(d)); last=(q,g)
            if np.any(abs(d)>HOLD_TRANSIENT):
                self.log('hold_excursion_exceeded',pose=q.tolist(),delta=d.tolist(),peak=peak.tolist(),limit=HOLD_TRANSIENT.tolist(),goal_error=(q-g).tolist())
                raise PilotStop('Post-HOLD excursion exceeded bounded envelope; no further command')
            if b.sync_read('Goal_Position',normalize=False)!=expected_raw:
                self.log('hold_goal_changed',pose=q.tolist(),delta=d.tolist())
                raise PilotStop('HOLD goal changed unexpectedly; no further command')
            t=time.monotonic(); hist.append((t,q.copy()))
            while len(hist)>1 and t-hist[1][0]>=1.5: hist.pop(0)
            if len(hist)>=8 and t-hist[0][0]>=1.5:
                drift=np.ptp([x[1] for x in hist],axis=0)
                if np.max(drift)<=STATIONARY_TOL and np.all(abs(q-g)<=GOAL_TOL):
                    self.log('hold_transient_settled',pose=q.tolist(),delta=d.tolist(),peak=peak.tolist(),drift=drift.tolist(),goal_error=(q-g).tolist())
                    return q
            time.sleep(.12)
        if last is not None:
            q,g=last; self.log('hold_settle_timeout',pose=q.tolist(),delta=(q-anchor).tolist(),peak=peak.tolist(),goal_error=(q-g).tolist(),drift=np.ptp([x[1] for x in hist],axis=0).tolist())
        raise PilotStop('Post-HOLD did not stabilize; no further command')
    def handoff_hold(self,inner,event):
        b=inner.bus; q=self.stationary(inner,event); g=self.k.vec(b,'Goal_Position')
        if np.all(abs(q-g)<=GOAL_TOL):
            return self.stable(inner,event,anchor=q)
        self.log('stationary_goal_residual',pose=q.tolist(),goal=g.tolist(),goal_error=(q-g).tolist())
        self.ask('Old goal differs from stationary pose. Verify mechanical protection, no contact/obstruction, no abnormal load/heat, independent stop, and clear path. Synchronize ONLY current position? HOLD / STOP: ','HOLD',event)
        q=self.stationary(inner,event,anchor=q)
        # Use exact raw encoder values, not an extrapolated or saved pose.
        raw=b.sync_read('Present_Position',normalize=False)
        old=b.sync_read('Goal_Position',normalize=False)
        lo=b.sync_read('Min_Position_Limit',normalize=False); hi=b.sync_read('Max_Position_Limit',normalize=False)
        if not (set(raw)==set(old)==set(lo)==set(hi)) or len(raw)!=6 or not all(0<=lo[k]<=raw[k]<=hi[k]<=4095 for k in raw):
            raise PilotStop('Current encoder/limit read invalid; no hold write')
        now=self.readq(inner)
        check=b.sync_read('Present_Position',normalize=False)
        if np.max(abs(now-q))>STATIONARY_TOL or max(abs(check[k]-raw[k]) for k in raw)>2 or b.sync_read('Goal_Position',normalize=False)!=old:
            raise PilotStop('Position or goal changed before hold; no write')
        self.stopcheck(event)
        self.log('current_hold_write',raw_pose={k:int(v) for k,v in check.items()},old_goal={k:int(v) for k,v in old.items()})
        b.sync_write('Goal_Position',check,normalize=False)
        if b.sync_read('Goal_Position',normalize=False)!=check:
            raise PilotStop('Current hold readback mismatch; no additional command')
        q2=self.post_hold_settle(inner,event,anchor=q,expected_raw=check)
        self.log('current_hold_verified',pose=q2.tolist(),goal_error=(q2-self.k.vec(b,'Goal_Position')).tolist())
        return q2
    def camera_adapter(self,inner,event):
        import cv2
        pilot=self; cam=inner.cameras['top']
        class Reader:
            def read(self):
                pilot.stopcheck(event); time.sleep(.04)
                frame=np.asarray(cam.read_latest()).copy()
                if frame.shape!=(480,640,3): return False,None
                if getattr(cam,'use_rgb',True): frame=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
                return True,frame
        return Reader()
    def shot(self,inner,event,name,anchor):
        k=self.k; a=SimpleNamespace(root=self.a.root,port='/dev/ttyACM0',id='my_follower',camera='/dev/video0',cube_anchor=anchor,fixed_scene_confirmed=anchor is not None)
        shot=k.snapshot(inner,self.camera_adapter(inner,event),a); k.save(self.a.root,name,shot)
        self.stopcheck(event)
        return shot[0]
    def start_cube(self,inner,event):
        # Folded start may hide the arm markers; only green cube is needed here.
        import cv2
        from topcam_detect import detect
        reader=self.camera_adapter(inner,event); frames=[]; centers=[]; last=None
        for _ in range(20):
            ok,frame=reader.read()
            if not ok: raise PilotStop('Start camera read failed')
            d,over=detect(frame); last=(frame,over)
            if d.get('green') is not None:
                centers.append(d['green']['xy']); frames.append((frame,over))
        dest=self.a.root/'start'; dest.mkdir()
        if centers:
            xy=np.asarray(centers,float); center=np.median(xy,axis=0); idx=int(np.argmin(np.linalg.norm(xy-center,axis=1)))
            pair=frames[idx]; shift=float(np.linalg.norm(center-self.m.anchor)); std=xy.std(axis=0).tolist(); observed=center.tolist()
        else:
            pair=last; shift=None; std=None; observed=None
        if not cv2.imwrite(str(dest/'top.png'),pair[0]) or not cv2.imwrite(str(dest/'overlay.png'),pair[1]): raise PilotStop('Start image write failed')
        result=dict(observed_cube=observed,anchor=self.m.anchor.tolist(),shift_px=shift,green_frames=len(centers),std=std)
        (dest/'sample.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        self.log('start_cube',**result)
        if len(centers)<5 or (std is not None and max(std)>2) or (shift is not None and shift>5):
            self.log('cube_observation_uncertain',note='Use fixed anchor only if operator verifies actual fixed physical scene at APPROACH')
        return result
    def evidence(self,inner,event,q,reasons):
        import cv2
        dest=self.a.root/'out_of_domain'; dest.mkdir()
        (dest/'sample.json').write_text(json.dumps(dict(pose=q.tolist(),reasons=reasons,goal=self.k.vec(inner.bus,'Goal_Position').tolist()),indent=2))
        ok,frame=self.camera_adapter(inner,event).read()
        if ok: cv2.imwrite(str(dest/'top.png'),frame)
    def correction(self,ctx,interpolator):
        self.used=True; self.take.unlink(missing_ok=True)
        wrapper=ctx.hardware.robot_wrapper; inner=wrapper.inner; event=ctx.runtime.shutdown_event; m=self.m
        self.stopcheck(event)
        if callable(getattr(self.engine,'pause',None)): self.engine.pause()
        q=self.handoff_hold(inner,event)
        self.open_goal=float(self.k.vec(inner.bus,'Goal_Position')[5])
        self.log('handoff_settled',reason=self.reason,pose=q.tolist(),geometry_delta=geometry(m,q))
        self.ask('Check actual pre-contact pose, open gripper, same fixed scene and clear height. READY / STOP: ','READY',event)
        self.stable(inner,event,anchor=q)
        shot=self.shot(inner,event,'before',m.anchor.tolist()); q0=arr(shot['pose'],6)
        initial=float(np.linalg.norm(m.f-arr(shot['feature_median'],2)))
        rows=[]; pan_count=0; elbow_count=0
        def report(status):
            err=float(np.linalg.norm(m.f-arr(shot['feature_median'],2)))
            result=dict(status=status,J=m.J.tolist(),anchor=m.anchor.tolist(),before_error_px=initial,after_error_px=err,
                reduction_percent=100*(1-err/initial) if initial else None,actual_joint_delta=(arr(shot['pose'],6)-q0).tolist(),moves=rows,
                warning='Supervised exploratory visual correction; not grasp success or fully autonomous deployment.')
            (self.a.root/'correction.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            self.log('correction_result',**{k:v for k,v in result.items() if k!='status'},result_status=status)
        report('no_motion')
        for n in range(1,self.a.max_pan+2):
            q=arr(shot['pose'],6); p=proposal(m,shot['feature_median'],pan_count,elbow_count,self.a.max_pan)
            self.log('proposal',**p,pose=q.tolist(),geometry_delta=geometry(m,q))
            axis=p['axis']; step=p['step_deg']
            if axis is None:
                self.log('correction_skipped_or_complete',reason='No useful permitted step or budget reached')
                break
            target=float(q[axis]+step)
            self.k.check_margin(inner,axis,abs(step)+.1)
            self.ask(f'{KEYS[axis]} {q[axis]:+.3f} -> {target:+.3f}; check actual path/height/no contact. GO / STOP: ','GO',event)
            now=self.stable(inner,event,anchor=q)
            delta=target-now[axis]
            if abs(now[axis]-q[axis])>.15 or not .3<=np.sign(step)*delta<=abs(step)+.15 or (axis==2 and delta<=0):
                raise PilotStop('Approved motion no longer matches current position')
            self.k.check_margin(inner,axis,abs(delta)+.1)
            old_goal=self.k.vec(inner.bus,'Goal_Position')
            self.stopcheck(event)
            self.log('command_issued',axis=KEYS[axis],target_deg=target,pose=now.tolist())
            sent=inner.send_action({KEYS[axis]:target})
            if set(sent)!={KEYS[axis]} or abs(float(sent[KEYS[axis]])-target)>.1: raise PilotStop('Driver goal mismatch')
            goal=self.k.vec(inner.bus,'Goal_Position'); other=[i for i in range(6) if i!=axis]
            if abs(goal[axis]-target)>.15 or (axis==2 and goal[axis]<=now[axis]) or np.max(abs(goal[other]-old_goal[other]))>1e-6:
                raise PilotStop('Goal readback mismatch')
            try:
                track(self,inner,event,now,float(goal[axis]),axis)
                after=self.shot(inner,event,f'after{n:02d}',m.anchor.tolist())
            except Exception as exc:
                self.log('correction_motion_or_capture_failed',axis=KEYS[axis],reason=str(exc)); raise
            aq=arr(after['pose'],6); dq=aq-q; df=arr(after['feature_median'],2)-arr(shot['feature_median'],2)
            err=float(np.linalg.norm(m.f-arr(after['feature_median'],2)))
            rows.append(dict(axis=KEYS[axis],requested_deg=step,actual_deg=float(dq[axis]),joint_delta=dq.tolist(),df=df.tolist(),
                before_error_px=p['error_px'],after_error_px=err,prediction_error_px=float(np.linalg.norm(df-m.J[:,AXES.index(axis)]*dq[axis]))))
            shot=after; report('measured')
            if np.any(abs((aq-now)[other])>PASSIVE[other]) or np.sign(step)*(aq[axis]-now[axis])<.3:
                report('motion_mismatch'); raise PilotStop('Unexpected final motion; no new command')
            if err>=p['error_px']:
                report('no_improvement'); raise PilotStop('No measured improvement; no new command')
            if axis==0: pan_count+=1
            else: elbow_count+=1
        self.corrected_q=arr(shot['pose'],6)
        report('complete' if rows else 'skipped')
        self.ask('Check physical lateral/longitudinal alignment, height and grasp path. If block would be poked, STOP. RESUME / STOP: ','RESUME',event)
        self.stable(inner,event,anchor=self.corrected_q)
        self.engine.reset(); interpolator.reset(); self.engine.resume()
        self.resumed=True; self.log('fresh_policy_resume',pose=self.corrected_q.tolist())
    def wrap_tick(self,original,obs_processed,obs_raw,ctx,interpolator,*extra,**kwargs):
        event=ctx.runtime.shutdown_event; robot=ctx.hardware.robot_wrapper
        self.stopcheck(event)
        if not self.used and self.take.exists():
            self.reason='operator_take'; self.correction(ctx,interpolator); return None
        send=robot.send_action
        def guarded(action):
            self.stopcheck(event)
            if set(KEYS)-set(action): raise PilotStop('Incomplete policy goal')
            arr([action[k] for k in KEYS],6)
            reason=action_gate(action,obs_raw,self.m,self.take.exists(),self.used)
            if reason: self.reason=reason; raise Gate()
            if not self.used:
                if self.open_goal is None: raise PilotStop('Open gripper not confirmed')
                # Preserve previously verified open goal during approach, rather
                # than commanding a guessed opening or intercepting every close.
                if self.held_count==0:
                    self.log('approach_gripper_held',held_goal=self.open_goal,first_policy_goal=float(action[KEYS[5]]))
                action=dict(action); action[KEYS[5]]=self.open_goal
                self.held_count+=1
            if self.resumed:
                if self.first_post:
                    self.first_post=False; self.log('first_fresh_policy_goal',goal={k:float(action[k]) for k in KEYS})
                if not self.close_logged and float(action[KEYS[5]])<self.open_goal-2:
                    self.close_logged=True; q=self.k.vec(robot.inner.bus)
                    self.log('first_close_after_resume',pose=q.tolist(),pan_change_since_correction=float(q[0]-self.corrected_q[0]),elbow_change_since_correction=float(q[2]-self.corrected_q[2]),joint_change_since_correction=(q-self.corrected_q).tolist())
            return send(action)
        robot.send_action=guarded
        try: result=original(obs_processed,obs_raw,ctx,interpolator,*extra,**kwargs)
        except Gate: result=None
        finally: robot.send_action=send
        if self.reason is not None and not self.used:
            self.correction(ctx,interpolator); return None
        return result

def selftest():
    J=np.array([[.2052762620719933,.8608042342266109],[-5.067966828044841,-.9111123951962998]])
    m=SimpleNamespace(J=J,f=np.zeros(2),lo=np.zeros(6),hi=np.ones(6))
    # Actual recovered validation: large Pan error must not force Elbow.
    e=np.array([-.6481002295412139,-35.4631251914748]); r=proposal(m,-e,1,0)
    assert r['axis']==0 and r['step_deg']==2 and r['raw_elbow_deg']<0
    r=proposal(m,-e,3,0); assert r['axis'] is None
    e=np.array([.3922580135319542,-42.322805309881204]); assert proposal(m,-e)['axis']==0
    u=J[:,0]/np.linalg.norm(J[:,0]); v=J[:,1]-u*(u@J[:,1]);
    r=proposal(m,-v*2); assert r['axis']==2 and 0<r['step_deg']<=2
    assert proposal(m,v*2)['axis'] is None
    assert proposal(m,np.zeros(2))['axis'] is None
    assert proposal(m,-J[:,0]*1.2)['axis']==0 and proposal(m,J[:,0]*1.2)['step_deg']<0
    assert proposal(m,-v*2,0,1)['axis'] is None
    assert .3516483516483504<PASSIVE[1] and .17582418<PASSIVE[3] and .6>PASSIVE[1]
    assert geometry(m,np.array([-.659,22.593,-15.341,87.6,-14.2,42.]))
    obs=dict(zip(KEYS,np.zeros(6))); assert action_gate(obs,obs,m,True,False)=='operator_take'
    print('SELFTEST PASS: recovered log, repeated signed Pan, independent positive Elbow, no-motion, count-aware drift, manual TAKE')
    from unittest.mock import patch
    class FakeBus:
        def __init__(self):
            self.pos={k:2000 for k in KEYS}; self.goal=dict(self.pos); self.goal[KEYS[0]]=2050; self.writes=[]
        def sync_read(self,reg,normalize=False):
            return dict({'Present_Position':self.pos,'Goal_Position':self.goal,'Min_Position_Limit':dict.fromkeys(KEYS,0),'Max_Position_Limit':dict.fromkeys(KEYS,4095)}[reg])
        def sync_write(self,reg,v,normalize=False):
            assert reg=='Goal_Position' and not normalize and v==self.pos
            self.writes.append(dict(v)); self.goal=dict(v)
    def fake_test(moving=False,approve=True,matching=False,post_ticks=0):
        b=FakeBus(); robot=SimpleNamespace(bus=b); elapsed=[0.]; prompts=[]
        if matching: b.goal=dict(b.pos)
        write=b.sync_write
        def write_with_transient(reg,v,normalize=False):
            write(reg,v,normalize)
            b.pos[KEYS[1]]+=post_ticks
        b.sync_write=write_with_transient
        k=SimpleNamespace(vec=lambda bus,reg='Present_Position':np.array(list(bus.sync_read(reg).values()))*TICK)
        pilot=Pilot(SimpleNamespace(root=Path('.')),m,k); pilot.stopcheck=lambda event=None:None; pilot.log=lambda *a,**kw:None
        pilot.readq=lambda inner:k.vec(b)+(np.array([elapsed[0],0,0,0,0,0]) if moving else 0)
        def ask(prompt,word,event):
            prompts.append(word)
            if not approve: raise PilotStop('Operator stopped')
        pilot.ask=ask
        with patch.object(time,'monotonic',lambda:elapsed[0]),patch.object(time,'sleep',lambda seconds:elapsed.__setitem__(0,elapsed[0]+seconds)):
            try: pilot.handoff_hold(robot,None)
            except PilotStop:
                assert moving or not approve or abs(post_ticks)>8
            else: assert not moving and approve and abs(post_ticks)<=8
        assert len(b.writes)==int(not moving and approve and not matching)
        assert prompts==([] if moving or matching else ['HOLD'])
    fake_test(); fake_test(moving=True); fake_test(approve=False); fake_test(matching=True)
    fake_test(post_ticks=6); fake_test(post_ticks=12)
    # Recovery TAKE must preempt the original policy tick.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        pilot=Pilot(SimpleNamespace(root=Path(tmp)),m,None); pilot.take.touch(); calls=[]
        pilot.correction=lambda *a: calls.append('correction')
        ctx=SimpleNamespace(runtime=SimpleNamespace(shutdown_event=None),hardware=SimpleNamespace(robot_wrapper=None))
        pilot.wrap_tick(lambda *a: calls.append('policy'),None,None,ctx,None)
        assert calls==['correction']
    print('HANDOFF SELFTEST PASS: stationary residual sync, moving rejection, operator stop, matched goal, bounded post-HOLD transient, large post-HOLD excursion rejection, TAKE before policy')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--preflight',action='store_true')
    p.add_argument('--root',type=Path,default=Path('pan_runs/pan_elbow_integrated01'))
    p.add_argument('--model',type=Path,default=Path('jacobian_runs/elbow_positive01/positive_result.json'))
    p.add_argument('--reference',type=Path,default=Path('jacobian_runs/pan_elbow_target01/target/sample.json'))
    p.add_argument('--take-at-start',action='store_true',help='Skip approach; operator-verified stationary pre-contact pose only')
    p.add_argument('--max-pan',type=int,choices=(1,2,3),default=3)
    p.add_argument('--threads',type=int,default=4); p.add_argument('--duration',type=int,default=180)
    a=p.parse_args()
    if a.self_test: selftest(); return
    if a.threads<1 or a.duration<1: p.error('Positive threads/duration required')
    m=model(read(a.model),read(a.reference))
    import jacobian_keyboard_session as k
    from lerobot.robots.so_follower import SO101Follower
    from lerobot.rollout.strategies import base,core
    import quant_compat, rollout_quant
    if 'fixed_scene_confirmed' not in inspect.getsource(k.snapshot): raise RuntimeError('Expected keyboard08 vision code')
    if 'send_next_action' not in inspect.getsource(base.BaseStrategy.run) or not callable(getattr(base,'send_next_action',None)) or not hasattr(SO101Follower,'connect'): raise RuntimeError('Unsupported local rollout API; no robot connection')
    recipe=Path.home()/'vla-linux/w8a8_uniform'; ckpt=Path.home()/'vla-correction/w8a8_compat'
    if not recipe.is_dir() or not ckpt.is_dir(): raise FileNotFoundError('W8A8 paths missing')
    print('PAN+ELBOW J:',m.J.tolist(),'reference:',m.q.tolist(),'anchor:',m.anchor.tolist(),flush=True)
    if a.preflight: print('PREFLIGHT PASS (no hardware connection)'); return
    if a.root.exists(): raise FileExistsError(a.root)
    a.root.mkdir(parents=True); pilot=Pilot(a,m,k)
    print('TAKE:',(a.root/'TAKE').resolve(),'STOP:',(a.root/'STOP').resolve(),flush=True)
    pilot.ask('Arm mechanically protected, already powered/stable at operator-verified safe start (pre-contact if recovery), cube/camera fixed, independent stop available. START / STOP: ','START')
    old_connect=SO101Follower.connect; old_run=base.BaseStrategy.run; old_tick=base.send_next_action; old_core=core.send_next_action
    # Attach only to an already configured/energized arm; stock connect invokes
    # configure() with torque cycling. No calibration/configuration writes here.
    def attach(inner,calibrate=True):
        if not inner.config.use_degrees or inner.config.disable_torque_on_disconnect or not inner.calibration: raise PilotStop('Unexpected robot config')
        inner.bus.connect()
        try:
            q=pilot.stationary(inner) if a.take_at_start else pilot.stable(inner)
            pilot.start_pose=q.copy()
            pilot.log('start_pose_recorded',pose=q.tolist())
            for cam in inner.cameras.values(): cam.connect()
        except BaseException:
            for cam in inner.cameras.values():
                if cam.is_connected: cam.disconnect()
            inner.bus.disconnect(False); raise
    def run(self,ctx):
        cfg=ctx.runtime.cfg; cfg.return_to_initial_position=False
        pilot.engine=self._engine
        if not all(callable(getattr(pilot.engine,n,None)) for n in ('reset','resume')) or not callable(getattr(self._interpolator,'reset',None)): raise PilotStop('Unsupported inference reset API')
        robot=ctx.hardware.robot_wrapper; inner=robot.inner; event=ctx.runtime.shutdown_event
        try:
            q=pilot.stationary(inner,event) if a.take_at_start else pilot.stable(inner,event)
            if pilot.start_pose is None or np.max(np.abs(q-pilot.start_pose))>STATIONARY_TOL: raise PilotStop('Pose moved since connection; no motion')
            start=pilot.start_cube(inner,event)
            pilot.log('start_verified',pose=q.tolist(),cube=start['observed_cube'])
            if a.take_at_start:
                pilot.ask('Already at safe pre-contact pose? Verify same cube/cameras, open gripper, clearance and mechanical protection. RECOVER / STOP: ','RECOVER',event)
                pilot.stationary(inner,event,anchor=q)
                pilot.take.touch()
                pilot.log('recovery_take_queued',pose=q.tolist(),note='No approach policy action permitted before handoff')
                old_run(self,ctx)
                return
            pilot.ask('Verify start/overlay.png, SAME physical cube/camera, gripper ALREADY open enough, clear approach. APPROACH / STOP: ','APPROACH',event)
            pilot.stable(inner,event,anchor=q)
            pilot.open_goal=float(pilot.k.vec(inner.bus,'Goal_Position')[5])
            pilot.log('open_goal_verified',goal=pilot.open_goal,present=float(pilot.k.vec(inner.bus)[5]))
            print('MANUAL TAKE ONLY: request TAKE before contact; STOP if approach unsafe. Gripper goal held until TAKE.',flush=True)
            old_run(self,ctx)
        except PilotStop as exc:
            pilot.log('stopped',reason=str(exc)); event.set()
        except BaseException as exc:
            pilot.log('fault',reason=f'{type(exc).__name__}: {exc}'); event.set(); raise
        finally:
            pilot.log('run_end',correction_considered=pilot.used,policy_resumed=pilot.resumed)
    def tick(*args,**kw): return pilot.wrap_tick(old_tick,*args,**kw)
    SO101Follower.connect=attach; base.BaseStrategy.run=run; base.send_next_action=tick
    if old_core is old_tick: core.send_next_action=tick
    cams='{"top":{"type":"opencv","index_or_path":0,"width":640,"height":480,"fps":30,"fourcc":"MJPG"},"wrist":{"type":"opencv","index_or_path":2,"width":640,"height":480,"fps":30,"fourcc":"MJPG"}}'
    rename='{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}'
    sys.argv=[str(Path(rollout_quant.__file__)), '--recipe',str(recipe),'--threads',str(a.threads),'--latency-log',str(a.root/'latency.csv'),'--strategy.type=base','--inference.type=sync',f'--policy.path={ckpt}','--policy.n_action_steps=50',f'--rename_map={rename}','--robot.type=so101_follower','--robot.port=/dev/ttyACM0','--robot.id=my_follower','--robot.use_degrees=true','--robot.disable_torque_on_disconnect=false',f'--robot.cameras={cams}','--task=Pick up the cube',f'--duration={a.duration}','--fps=30','--return_to_initial_position=false']
    try: rollout_quant.main()
    finally:
        SO101Follower.connect=old_connect; base.BaseStrategy.run=old_run; base.send_next_action=old_tick; core.send_next_action=old_core
        print('No automatic HOME/torque release requested. Follow supported lab parking procedure.',flush=True)

if __name__=='__main__': main()
