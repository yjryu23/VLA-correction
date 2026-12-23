"""Supervised one-step top-view Pan correction; prototype, sync rollout only."""
import os
import sys
import time
import json
import select
from pathlib import Path
import cv2
import numpy as np
import lerobot.rollout.strategies.core as core
from top_pan_detector import detect_top

original = core.send_next_action
request = Path('.pan_request').resolve()
request.unlink(missing_ok=True)
color = os.environ.get('PAN_COLOR', 'green')
mode = os.environ.get('PAN_MODE', 'preview')
if color not in ('green', 'yellow', 'red') or mode not in ('preview','apply','sham'):
    raise ValueError('Invalid PAN_COLOR or PAN_MODE')
folder = Path('pan_runs') / f"{os.environ.get('PAN_TRIAL','pilot')}_{time.time_ns()}"
folder.mkdir(parents=True)
J = np.array([4.65, 2.03])  # local approximation, px/degree
u = J / np.linalg.norm(J)
keys = ['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos']
# Only the neighbourhood of the previously tested successful pose is enabled.
qref = np.array([2.857,-6.857,30.110,79.165,-1.538])
qtol = np.array([5.,3.,3.,3.,3.])
used = False

def log(status, **kw):
    row = dict(time=time.time(), status=status, mode=mode, color=color, **kw)
    with (folder/'trace.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print('[PAN]', json.dumps(row), flush=True)

def sample(robot, event, name):
    poses, samples, frames, indices = [], [], [], []
    for i in range(60):
        if event.is_set():
            raise RuntimeError('Shutdown requested')
        obs = robot.get_observation()
        q = np.array([float(obs[k]) for k in keys])
        if not np.isfinite(q).all():
            raise RuntimeError('Invalid joint position')
        poses.append(q)
        frame = np.asarray(obs['top'])
        if frame.shape != (480,640,3) or frame.dtype != np.uint8:
            raise RuntimeError(f'Unexpected top frame: {frame.shape}, {frame.dtype}')
        if os.environ.get('TOP_COLOR_ORDER','RGB') == 'RGB':
            frame = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
        r = detect_top(frame,color)
        if r is not None and np.isfinite(r).all():
            samples.append(np.asarray(r)); frames.append(frame.copy()); indices.append(i)
        time.sleep(0.035)
    q = np.asarray(poses)
    if np.max(np.ptp(q,axis=0)) > 0.35:
        raise RuntimeError('Robot not settled')
    if np.min(q[:,-1]) < 30:
        raise RuntimeError('Gripper not open')
    log('detection', name=name, valid=len(samples))
    if len(samples)<48:
        raise RuntimeError('Too few valid frames')
    s = np.asarray(samples); idx = np.asarray(indices)
    med = np.median(s,axis=0)
    dev = np.max(np.abs(s-med),axis=(1,2)); good = dev<=2.5
    if good.sum()<42:
        raise RuntimeError('Too few stable frames')
    blocks=[]
    for k in range(3):
        g=good & (idx>=20*k) & (idx<20*(k+1))
        if g.sum()<12:
            raise RuntimeError('Unstable time block')
        blocks.append(np.median(s[g],axis=0))
    drift=float(np.max(np.ptp(np.asarray(blocks),axis=0)))
    if drift>2:
        raise RuntimeError('Position drifting')
    t,c,a,b=np.median(s[good],axis=0)
    frame=frames[int(np.argmin(dev))]
    def pt(v): return tuple(np.round(v).astype(int))
    cv2.circle(frame,pt(t),8,(0,0,255),2)
    cv2.circle(frame,pt(c),5,(0,255,0),-1)
    cv2.circle(frame,pt(a),5,(255,0,0),-1)
    cv2.circle(frame,pt(b),5,(180,100,255),-1)
    cv2.imwrite(str(folder/f'{name}.jpg'),frame)
    log('sample',name=name,stable=int(good.sum()),drift=drift,pose=q[-1].tolist(),image=str(folder/f'{name}.jpg'))
    return q[-1],t,c

def ask(prompt, expected, timeout=12):
    print('[PAN]',prompt,flush=True)
    ready,_,_=select.select([sys.stdin],[],[],timeout)
    return bool(ready) and sys.stdin.readline().strip()==expected

def live(obs_processed,obs_raw,ctx,interpolator):
    global used
    if used or not request.exists():
        return original(obs_processed,obs_raw,ctx,interpolator)
    request.unlink(missing_ok=True)
    used=True
    event=ctx.runtime.shutdown_event
    robot=ctx.hardware.robot_wrapper
    started=time.monotonic()
    try:
        cfg=ctx.runtime.cfg
        robot_cfg=getattr(cfg,'robot',None)
        if getattr(robot_cfg,'use_degrees',None) is not True:
            raise RuntimeError('Degree units not confirmed in runtime robot config')
        if not callable(getattr(ctx.policy.inference,'reset',None)) or not callable(getattr(interpolator,'reset',None)):
            raise RuntimeError('Reset not supported')
        q,t,c=sample(robot,event,'before')
        e=c-t
        dq=float(np.clip(0.7*(J@e)/(J@J),-1.2,1.2))
        lateral=float(e@u)
        in_range=bool(np.all(np.abs(q[:5]-qref)<=qtol))
        eligible=(in_range and 3<=abs(lateral)<=25 and np.linalg.norm(e)<=35 and np.isfinite(dq))
        log('proposal',error=e.tolist(),pan_error=lateral,dq=dq,eligible=bool(eligible),in_local_pose=in_range)
        if mode=='apply' and eligible:
            if not ask('Verify before.jpg, clearance and pre-grasp pose. Type YES to apply once (12s):','YES'):
                raise RuntimeError('Correction not approved')
            if event.is_set():
                raise RuntimeError('Shutdown requested')
            obs=robot.get_observation()
            now=np.array([float(obs[k]) for k in keys])
            if not np.isfinite(now).all() or np.max(np.abs(now-q))>0.3:
                raise RuntimeError('Pose changed before correction')
            sent=robot.send_action({'shoulder_pan.pos':float(now[0]+dq)})
            log('sent',action=str(sent))
            time.sleep(1)
            q1,t1,c1=sample(robot,event,'after')
            shift=float(np.linalg.norm(c1-c)); other=float(np.max(np.abs(q1[1:]-q[1:])))
            actual=float(q1[0]-q[0]); e1=c-t1
            log('result',before=float(np.linalg.norm(e)),after=float(np.linalg.norm(e1)),pan_before=abs(lateral),pan_after=abs(float(e1@u)),actual_pan=actual,cube_shift=shift,other_joint_drift=other)
            if shift>3 or other>0.5 or abs(actual)>2 or actual*dq<0:
                raise RuntimeError('Post-move safety/measurement check failed')
        else:
            log('no_move',reason=('preview_or_sham' if mode!='apply' else 'outside_validated_range'))
        if event.is_set():
            return None
        if not ask('Confirm safe resume. Type RESUME (12s):','RESUME'):
            raise RuntimeError('Resume not approved')
        ctx.policy.inference.reset()
        interpolator.reset()
        log('resumed',intervention_seconds=time.monotonic()-started)
    except Exception as exc:
        log('aborted',reason=str(exc))
        event.set()
    return None

for name,module in list(sys.modules.items()):
    if name.startswith('lerobot.rollout.') and module and getattr(module,'send_next_action',None) is original:
        module.send_next_action=live
core.send_next_action=live

if __name__=='__main__':
    import quant_compat
    import rollout_quant
    log('ready',request=str(request),folder=str(folder))
    rollout_quant.main()
