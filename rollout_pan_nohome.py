#!/usr/bin/env python3
"""Supervised W8A8 + one local Pan correction, green centre Pick pilot.
No V26, automatic HOME, torque changes, or stale-chunk replay.
Requires existing lab-supported, powered arm and keyboard08 vision patch.
"""
import argparse, inspect, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

KEYS=('shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos')
LOCAL_TOL=np.array([0,1.5,1.5,2.0,1.5,5.0],float)
class PilotStop(RuntimeError): pass
class Gate(BaseException): pass

def read(p): return json.loads(Path(p).read_text())
def arr(x,n):
    a=np.asarray(x,float)
    if a.shape!=(n,) or not np.isfinite(a).all(): raise ValueError('Invalid vector')
    return a

def model(data,ref,validation):
    rows=[s for s in data['samples'] if abs(s['dq'][0])>=.3 and abs(s['dq'][1])<.01]
    x=np.array([s['dq'][0] for s in rows]); y=np.array([s['df'] for s in rows])
    if min(sum(x>0),sum(x<0))<2: raise ValueError('Missing signed Pan samples')
    j=arr(x@y/(x@x),2)
    if np.linalg.norm(j)<1: raise ValueError('Weak Pan signal')
    qs=np.array([s[t] for s in rows for t in ('q_before','q_after')],float)
    anchor=arr(rows[0]['before']['cube'],2)
    if any(not np.allclose(s[t]['cube'],anchor) for s in rows for t in ('before','after')): raise ValueError('Mixed anchor')
    if not validation.get('pass_visual_pilot') or not np.allclose(validation['J'],j) or not np.allclose(validation['anchor'],anchor): raise ValueError('Independent validation not matched')
    f=arr(validation['reference_feature'],2); q=arr(ref['pose'],6)
    if list(ref['keys'])!=list(KEYS) or np.linalg.norm(f-arr(ref['feature_median'],2))>2: raise ValueError('Reference mismatch')
    if (ref['camera'],ref['port'],ref['robot_id'])!=('/dev/video0','/dev/ttyACM0','my_follower'): raise ValueError('Reference hardware mismatch')
    if np.linalg.norm(arr(ref.get('observed_cube') or ref['feature']['cube'],2)-anchor)>2: raise ValueError('Reference anchor mismatch')
    return SimpleNamespace(j=j,anchor=anchor,f=f,q=q,lo=float(qs[:,0].min()),hi=float(qs[:,0].max()))

def local_reasons(m,q):
    q=arr(q,6); out=[]
    if not m.lo<=q[0]<=m.hi: out.append('Pan outside measured interval')
    for i in range(1,6):
        if abs(q[i]-m.q[i])>LOCAL_TOL[i]: out.append(f'{KEYS[i]} differs by {q[i]-m.q[i]:+.3f}')
    if q[5]<30: out.append('gripper not open')
    return out

def proposal(m,q,f):
    e=m.f-arr(f,2); j=m.j; dq=float(j@e/(j@j)); residual=float(np.linalg.norm(e-j*dq))
    goal=float(np.clip(q[0]+np.clip(dq,-2,2),m.lo,m.hi)); step=goal-q[0]
    return dict(error_px=float(np.linalg.norm(e)),projected_px=abs(dq)*float(np.linalg.norm(j)),uncontrollable_px=residual,proposal_deg=dq,target_deg=goal,step_deg=float(step),predicted_after_px=float(np.linalg.norm(e-j*step)))

def action_gate(action,obs,m,requested,used):
    if used: return None
    if requested: return 'operator_take'
    if set(KEYS)-set(action): raise PilotStop('Policy did not return all 6 position goals')
    q=arr([obs[k] for k in KEYS],6); g=arr([action[k] for k in KEYS],6)
    # Intercept before closing command is dispatched. Crossing 30 is a fallback,
    # not a guarantee that every possible grasp trajectory is detected.
    closing = g[5]<30 or g[5]<q[5]-2
    if closing:
        if not local_reasons(m,q):
            return 'preclose_guard'
        return 'early_close_hold'
    return None

class Pilot:
    def __init__(self,a,m,k):
        self.a,self.m,self.k=a,m,k; self.start_pose=None; self.used=False; self.resumed=False; self.first_post=True; self.close_logged=False; self.reason=None; self.corrected_q=None
        self.take=a.root/'TAKE'; self.stop=a.root/'STOP'; self.engine=None
    def log(self,status,**kw):
        row=dict(time=time.time(),status=status,**kw)
        with (self.a.root/'trace.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
        print('[PAN]',json.dumps(row,allow_nan=False),flush=True)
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
        toler=np.array([.75,1.2,1.0,.75,.5,.75])
        while time.monotonic()<deadline:
            self.stopcheck(event); q=self.readq(inner); g=self.k.vec(b,'Goal_Position')
            if anchor is not None and np.max(np.abs(q-anchor))>.35: raise PilotStop('Pose changed while waiting')
            if np.any(np.abs(q-g)>toler): hist=[]
            else:
                hist.append(q.copy()); hist=hist[-6:]
                if len(hist)==6 and np.max(np.ptp(hist,axis=0))<=.35: return q
            time.sleep(.12)
        raise PilotStop('Previous goal did not settle; no hold overwrite or new motion')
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
        reader=self.camera_adapter(inner,event); frames=[]; centers=[]
        for _ in range(20):
            ok,frame=reader.read()
            if not ok: raise PilotStop('Start camera read failed')
            d,over=detect(frame)
            if d.get('green') is not None:
                centers.append(d['green']['xy']); frames.append((frame,over))
        dest=self.a.root/'start'; dest.mkdir()
        if len(centers)<5: raise PilotStop('Need visible green cube before approach; no motion')
        xy=np.asarray(centers,float); center=np.median(xy,axis=0); idx=int(np.argmin(np.linalg.norm(xy-center,axis=1)))
        if not cv2.imwrite(str(dest/'top.png'),frames[idx][0]) or not cv2.imwrite(str(dest/'overlay.png'),frames[idx][1]): raise PilotStop('Start image write failed')
        shift=float(np.linalg.norm(center-self.m.anchor)); result=dict(observed_cube=center.tolist(),anchor=self.m.anchor.tolist(),shift_px=shift,green_frames=len(centers),std=xy.std(axis=0).tolist())
        (dest/'sample.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        self.log('start_cube',**result)
        if max(result['std'])>2:
            raise PilotStop('Start cube detection unstable; no motion')

        if shift>5:
            self.log('cube_anchor_mismatch', shift_px=shift)
            print('Verify same physical cube and camera position.')
            self.ask(
                'Same physical scene verified? SAME / STOP: ',
                'SAME', event
            )
        return result
    def evidence(self,inner,event,q,reasons):
        import cv2
        dest=self.a.root/'out_of_domain'; dest.mkdir()
        (dest/'sample.json').write_text(json.dumps(dict(pose=q.tolist(),reasons=reasons,goal=self.k.vec(inner.bus,'Goal_Position').tolist()),indent=2))
        ok,frame=self.camera_adapter(inner,event).read()
        if ok: cv2.imwrite(str(dest/'top.png'),frame)
    def correction(self,ctx,interpolator):
        self.used=True; self.take.unlink(missing_ok=True)
        robot=ctx.hardware.robot_wrapper; inner=robot.inner; event=ctx.runtime.shutdown_event; m=self.m
        self.stopcheck(event)
        # Synchronous policy: no new dispatch until this function returns.
        # Pause engine if implemented; no write of all-joint hold target.
        if callable(getattr(self.engine,'pause',None)): self.engine.pause()
        q=self.stable(inner,event); self.log('handoff_settled',reason=self.reason,pose=q.tolist(),local_rejections=local_reasons(m,q))
        # Out-of-domain is an informative integration outcome, not a reason
        # to force the robot into a different pose or repeatedly recapture.
        reasons=local_reasons(m,q)
        if reasons:
            self.evidence(inner,event,q,reasons)
            raise PilotStop('Outside local model: '+'; '.join(reasons))
        try: before=self.shot(inner,event,'before',m.anchor.tolist())
        except Exception as exc:
            self.log('vision_failed',reason=str(exc)); raise
        q=arr(before['pose'],6); reasons=local_reasons(m,q)
        if reasons: raise PilotStop('Outside local model: '+'; '.join(reasons))
        p=proposal(m,q,before['feature_median']); self.log('proposal',**p,pose=q.tolist())
        if p['uncontrollable_px']>3: raise PilotStop('Large error outside Pan direction; no correction')
        if p['projected_px']<=2 or abs(p['step_deg'])<.3:
            self.log('correction_skipped',reason='small observable error or insufficient in-range motion')
            self.corrected_q=q.copy()
        else:
            if p['predicted_after_px']>=p['error_px']: raise PilotStop('No predicted benefit')
            self.k.check_margin(inner,0,abs(p['step_deg'])+.1)
            self.ask('Verify before/overlay.png, fixed cube and camera, open gripper and clear Pan path. GO / STOP: ','GO',event)
            now=self.stable(inner,event,anchor=q)
            if abs(now[0]-q[0])>.15 or not .3<=np.sign(p['step_deg'])*(p['target_deg']-now[0])<=abs(p['step_deg'])+.15: raise PilotStop('Pan changed since proposal')
            self.k.check_margin(inner,0,abs(p['target_deg']-now[0])+.1)
            self.stopcheck(event)
            sent=robot.send_action({KEYS[0]:p['target_deg']})
            if set(sent)!={KEYS[0]} or abs(float(sent[KEYS[0]])-p['target_deg'])>.1: raise PilotStop('Driver return differs')
            goal=self.k.vec(inner.bus,'Goal_Position')
            if abs(goal[0]-p['target_deg'])>.15: raise PilotStop('Goal readback differs')
            self.k.track(inner,now,float(goal[0]),0)
            after=self.shot(inner,event,'after',m.anchor.tolist()); aq=arr(after['pose'],6)
            if np.max(np.abs(aq[1:]-q[1:]))>.35 or np.sign(p['step_deg'])*(aq[0]-q[0])<.3 or not m.lo-.1<=aq[0]<=m.hi+.1: raise PilotStop('Unexpected correction motion')
            err=float(np.linalg.norm(m.f-arr(after['feature_median'],2))); reduction=100*(1-err/p['error_px'])
            self.log('correction_result',before_error_px=p['error_px'],after_error_px=err,reduction_percent=reduction,actual_deg=float(aq[0]-q[0]),pose=aq.tolist())
            self.corrected_q=aq.copy()
            if err>=p['error_px']: raise PilotStop('No measured improvement; do not resume')
        self.ask('Verify actual pregrasp alignment/height and safe policy continuation. RESUME / STOP: ','RESUME',event)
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
            if reason == 'early_close_hold':
                inner=robot.inner
                q=self.k.vec(inner.bus)
                g=self.k.vec(inner.bus,'Goal_Position')

                if q[5]<30 or g[5]<30:
                    raise PilotStop('Gripper is not already open; no new motion')

                count=getattr(self,'early_hold_count',0)

                if count==0:
                    self.log(
                        'early_close_held',
                        pose=q.tolist(),
                        policy_goal={
                            k:float(action[k]) for k in KEYS
                        },
                        held_gripper=float(g[5])
                    )
                    self.ask(
                        'Early close blocked. Verify proposed ARM path. CONTINUE / STOP: ',
                        'CONTINUE',event
                    )
                    self.stable(inner,event,anchor=q)

                self.stopcheck(event)

                if self.take.exists():
                    self.reason='operator_take'
                    raise Gate()

                action=dict(action)
                action[KEYS[5]]=float(g[5])
                self.early_hold_count=count+1

            elif reason:
                self.reason=reason
                raise Gate()

            if self.resumed:
                if self.first_post:
                    self.first_post=False; self.log('first_fresh_policy_goal',goal={k:float(action[k]) for k in KEYS})
                if not self.close_logged and float(action[KEYS[5]])<30:
                    self.close_logged=True; q=self.k.vec(robot.inner.bus)
                    self.log('first_close_after_resume',pose=q.tolist(),pan_change_since_correction=float(q[0]-self.corrected_q[0]))
            return send(action)
        robot.send_action=guarded
        try: result=original(obs_processed,obs_raw,ctx,interpolator,*extra,**kwargs)
        except Gate: result=None
        finally: robot.send_action=send
        if self.reason is not None and not self.used:
            self.correction(ctx,interpolator); return None
        return result

def selftest():
    m=SimpleNamespace(j=np.array([.50128242294,-5.05419871792]),anchor=np.array([237.915,211.26]),f=np.array([21.6374371446,92.6149986352]),q=np.array([5.934,23.736,-10.242,77.846,5.407,44.674]),lo=4.2637,hi=7.6044)
    q=m.q.copy(); q[0]-=1.14
    p=proposal(m,q,m.f-m.j*1.14); assert abs(p['proposal_deg']-1.14)<1e-9 and p['predicted_after_px']<1e-8
    assert not local_reasons(m,q); q2=q.copy(); q2[1]+=10; assert local_reasons(m,q2)
    obs=dict(zip(KEYS,q)); goal=dict(obs); goal[KEYS[5]]=25
    assert action_gate(goal,obs,m,False,False)=='preclose_guard'
    assert action_gate(goal,obs,m,False,True) is None
    assert action_gate(obs,obs,m,True,False)=='operator_take'
    p2=proposal(m,q,m.f+m.j*100); assert p2['target_deg']<=m.hi and abs(p2['step_deg'])<=2.0001
    print('SELFTEST PASS: projection, local domain, clipping, pre-close gate, one-shot gate')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--preflight',action='store_true')
    p.add_argument('--root',type=Path,default=Path('pan_runs/integrated01'))
    p.add_argument('--model',type=Path,default=Path('jacobian_runs/keyboard08/jacobian.json'))
    p.add_argument('--reference',type=Path,default=Path('jacobian_runs/pan_target01/sample.json'))
    p.add_argument('--validation',type=Path,default=Path('jacobian_runs/pan_validate01/validation.json'))
    p.add_argument('--threads',type=int,default=4); p.add_argument('--duration',type=int,default=180)
    a=p.parse_args()
    if a.self_test: selftest(); return
    if a.threads<1 or a.duration<1: p.error('Positive threads/duration required')
    m=model(read(a.model),read(a.reference),read(a.validation))
    import jacobian_keyboard_session as k
    from lerobot.robots.so_follower import SO101Follower
    from lerobot.rollout.strategies import base,core
    import quant_compat, rollout_quant
    if 'fixed_scene_confirmed' not in inspect.getsource(k.snapshot): raise RuntimeError('Expected keyboard08 vision code')
    if 'send_next_action' not in inspect.getsource(base.BaseStrategy.run) or not callable(getattr(base,'send_next_action',None)) or not hasattr(SO101Follower,'connect'): raise RuntimeError('Unsupported local rollout API; no robot connection')
    recipe=Path.home()/'vla-linux/w8a8_uniform'; ckpt=Path.home()/'vla-correction/w8a8_compat'
    if not recipe.is_dir() or not ckpt.is_dir(): raise FileNotFoundError('W8A8 paths missing')
    print('PAN J:',m.j.tolist(),'validated Pan range:',[m.lo,m.hi],'reference:',m.q.tolist(),flush=True)
    if a.preflight: print('PREFLIGHT PASS (no hardware connection)'); return
    if a.root.exists(): raise FileExistsError(a.root)
    a.root.mkdir(parents=True); pilot=Pilot(a,m,k)
    print('TAKE:',(a.root/'TAKE').resolve(),'STOP:',(a.root/'STOP').resolve(),flush=True)
    pilot.ask('Arm mechanically protected, already powered/stable at operator-verified safe approach start, green cube at reference position, independent stop available. START / STOP: ','START')
    old_connect=SO101Follower.connect; old_run=base.BaseStrategy.run; old_tick=base.send_next_action; old_core=core.send_next_action
    # Attach only to an already configured/energized arm; stock connect invokes
    # configure() with torque cycling. No calibration/configuration writes here.
    def attach(inner,calibrate=True):
        if not inner.config.use_degrees or inner.config.disable_torque_on_disconnect or not inner.calibration: raise PilotStop('Unexpected robot config')
        inner.bus.connect()
        try:
            q=pilot.stable(inner)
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
            q=pilot.stable(inner,event)
            if pilot.start_pose is None or np.max(np.abs(q-pilot.start_pose))>.35: raise PilotStop('Pose moved since connection; no motion')
            start=pilot.start_cube(inner,event)
            pilot.log('start_verified',pose=q.tolist(),cube=start['observed_cube'])
            pilot.ask('Verify start/overlay.png and clear approach. APPROACH / STOP: ','APPROACH',event)
            pilot.stable(inner,event,anchor=q)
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
