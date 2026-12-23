#!/usr/bin/env python3
"""One supervised independent Pan validation using the already-tested keyboard driver.
No HOME, torque changes, VLA, grasp, automatic retry or extrapolation.
Requires the keyboard08 occlusion-patched session beside this file.
"""
import argparse
import inspect
import json
from pathlib import Path
import cv2
import numpy as np
import jacobian_keyboard_session as k


def read(path):
    return json.loads(path.read_text())


def vec(x, shape):
    a=np.asarray(x,float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError('Invalid data shape/value')
    return a


def pan_model(data):
    rows=[s for s in data['samples'] if abs(s['dq'][0])>=.3 and abs(s['dq'][1])<.01]
    x=np.array([s['dq'][0] for s in rows]); y=np.array([s['df'] for s in rows])
    if len(x)<4 or min(sum(x>0),sum(x<0))<2: raise ValueError('Need four signed Pan samples')
    j=x@y/(x@x)
    if not np.isfinite(j).all() or np.linalg.norm(j)<1: raise ValueError('Weak Pan signal')
    qs=np.array([s[t] for s in rows for t in ('q_before','q_after')])
    anchor=vec(rows[0]['before']['cube'],(2,))
    if any(not np.allclose(s[t]['cube'],anchor) for s in rows for t in ('before','after')):
        raise ValueError('Inconsistent fit anchor')
    return j,qs[:,0].min(),qs[:,0].max(),anchor


def feature(shot): return vec(shot[0]['feature_median'],(2,))
def pose(shot): return vec(shot[0]['pose'],(6,))


def projection(j,e): return float(j@e/(j@j))


def move(robot,cap,args,shot,target,lo,hi,label):
    q=pose(shot); target=float(target); step=target-q[0]
    if not lo-1e-8<=target<=hi+1e-8 or not .3<=abs(step)<=2:
        raise RuntimeError('Outside observed Pan interval or permitted step; no command')
    if np.max(np.abs(k.ready(robot)-q))>.35:
        raise RuntimeError('Pose changed before preview')
    k.check_margin(robot,0,abs(step)+.1)
    print(f'{label}: Pan {q[0]:.3f} -> {target:.3f} (delta {step:+.3f} deg)',flush=True)
    if input('GO only for physically verified safe path / STOP: ').strip().upper()!='GO':
        raise SystemExit('Stopped; no additional movement')
    before=k.ready(robot)
    if np.max(np.abs(before-q))>.15 or not .3<=np.sign(step)*(target-before[0])<=abs(step)+.10:
        raise RuntimeError('Pose changed after preview')
    k.check_margin(robot,0,abs(step)+.1)
    sent=robot.send_action({k.KEYS[0]:target})
    if set(sent)!={k.KEYS[0]} or abs(float(sent[k.KEYS[0]])-target)>.1:
        raise RuntimeError('Unexpected driver return')
    goal=k.vec(robot.bus,'Goal_Position')
    if abs(goal[0]-target)>.15: raise RuntimeError('Goal readback mismatch')
    k.track(robot,before,float(goal[0]),0)
    after=k.snapshot(robot,cap,args)
    k.save(args.root,label,after)
    dq=pose(after)-q
    if np.max(np.abs(dq[1:]))>.35 or np.sign(step)*dq[0]<.3:
        raise RuntimeError('Not an isolated measured Pan motion; no additional movement')
    return after


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('jacobian_runs/keyboard08/jacobian.json'))
    p.add_argument('--reference',type=Path,default=Path('jacobian_runs/pan_target01/sample.json'))
    p.add_argument('--root',type=Path,default=Path('jacobian_runs/pan_validate01'))
    p.add_argument('--port',default='/dev/ttyACM0'); p.add_argument('--id',default='my_follower'); p.add_argument('--camera',default='/dev/video0')
    args=p.parse_args()
    j,lo,hi,anchor=pan_model(read(args.model)); ref=read(args.reference)
    qref=vec(ref['pose'],(6,)); fref=vec(ref['feature_median'],(2,))
    if (ref['camera'],ref['port'],ref['robot_id'])!=(args.camera,args.port,args.id): raise ValueError('Reference setup mismatch')
    if list(ref['keys'])!=list(k.KEYS): raise ValueError('Reference joint order mismatch')
    if np.linalg.norm(vec(ref.get('observed_cube') or ref['feature']['cube'],(2,))-anchor)>2:
        raise ValueError('Reference cube differs from model; no motor command')
    src=inspect.getsource(k.snapshot)
    if 'fixed_scene_confirmed' not in src or 'cube_anchor' not in src:
        raise RuntimeError('Expected keyboard08 occlusion patch')
    if args.root.exists(): raise FileExistsError(args.root)
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=args.port,id=args.id,use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    if not robot.calibration: raise RuntimeError('Existing calibration required')
    print('PAN J:',j.tolist(),'observed interval:',[float(lo),float(hi)],'anchor:',anchor.tolist())
    cap=None; robot.bus.connect()
    try:
        q=k.ready(robot)
        if np.max(np.abs(q-qref))>.35: raise RuntimeError('Not at reference pose; no movement issued')
        if input('Verify target pose, fixed cube/camera, mechanical protection and safe local motion. READY / STOP: ').strip()!='READY': return
        args.cube_anchor=anchor.tolist(); args.fixed_scene_confirmed=True
        args.root.mkdir(parents=True)
        cap=cv2.VideoCapture(args.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError('Camera open failed')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        for _ in range(30):
            if not cap.read()[0]: raise RuntimeError('Camera warmup failed')
        base=k.snapshot(robot,cap,args); k.save(args.root,'baseline',base)
        if np.max(np.abs(pose(base)-qref))>.35 or np.linalg.norm(feature(base)-fref)>2:
            raise RuntimeError('Current baseline differs from saved reference; no movement issued')
        # Re-measure target with same anchor and exact same feature pipeline as runtime.
        fstar=feature(base); q0=pose(base)[0]
        direction=1 if hi-q0>=q0-lo else -1
        available=hi-q0 if direction==1 else q0-lo
        step=min(1.6,float(available))
        if step<1: raise RuntimeError('Insufficient observed range for independent test')
        pert=move(robot,cap,args,base,q0+direction*step,lo,hi,'perturbed')
        e0=fstar-feature(pert); dq=float(pose(pert)[0]-q0)
        prediction_error=float(np.linalg.norm(feature(pert)-fstar-j*dq))
        proposal=projection(j,e0)
        goal=float(np.clip(pose(pert)[0]+np.clip(proposal,-2,2),lo,hi))
        print('ERROR BEFORE:',float(np.linalg.norm(e0)),'px; MODEL RESIDUAL:',prediction_error,'px; VISION PROPOSAL:',proposal,'deg',flush=True)
        if abs(proposal)<.3 or abs(goal-pose(pert)[0])<.3:
            raise RuntimeError('Insufficient observable error for independent test; no correction commanded')
        corr=move(robot,cap,args,pert,goal,lo,hi,'corrected')
        e1=fstar-feature(corr); n0=float(np.linalg.norm(e0)); n1=float(np.linalg.norm(e1))
        result=dict(J=j.tolist(),anchor=anchor.tolist(),reference_feature=fstar.tolist(),saved_reference_difference_px=float(np.linalg.norm(fstar-fref)),perturbation_actual_deg=dq,prediction_error_px=prediction_error,correction_proposal_deg=proposal,correction_actual_deg=float(pose(corr)[0]-pose(pert)[0]),before_error_px=n0,after_error_px=n1,before_pan_projected_error_px=abs(projection(j,e0))*float(np.linalg.norm(j)),after_pan_projected_error_px=abs(projection(j,e1))*float(np.linalg.norm(j)),reduction_percent=100*(1-n1/n0) if n0 else None,pass_visual_pilot=bool(n0>=3 and n1<=.5*n0),warning='Single local vision pilot only; not a grasp or W8A8 success test.')
        with (args.root/'validation.json').open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
        print(json.dumps(result,indent=2,allow_nan=False))
    finally:
        if cap is not None: cap.release()
        robot.bus.disconnect(False)
        print('Port closed; torque may remain active. Use lab safe parking.')

if __name__=='__main__': main()
