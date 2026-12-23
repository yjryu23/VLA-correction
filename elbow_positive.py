#!/usr/bin/env python3
"""Supervised local positive-Elbow and Pan probe. No homing, torque writes,
automatic retry, or grasp. Requires the installed keyboard08 occlusion patch.
Each move requires separate clearance approval. Never commands negative Elbow.
"""
import argparse
import inspect
import json
from pathlib import Path
import numpy as np
import cv2
import jacobian_keyboard_session as k
from elbow_pilot import ready


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def result(rows, anchor, initial):
    out = dict(axes=['shoulder_pan.pos','elbow_flex.pos'],
               elbow_constraint='delta_elbow >= 0', anchor=anchor,
               initial_pose=initial, samples=rows, n=len(rows),
               status='partial',
               warning='Local finite differences at adjacent poses; physical clearance, height, and independent validation required. Not a motion command.')
    cols = {r['axis']:np.asarray(r['df'],float)/r['dq_deg'] for r in rows}
    if 'elbow_flex.pos' in cols:
        out['elbow_column'] = cols['elbow_flex.pos'].tolist()
    if 'shoulder_pan.pos' in cols:
        out['pan_column'] = cols['shoulder_pan.pos'].tolist()
    if len(cols)==2:
        p,e=cols['shoulder_pan.pos'],cols['elbow_flex.pos']
        J=np.column_stack((p,e)); sv=np.linalg.svd(J,compute_uv=False)
        u=p/np.linalg.norm(p) if np.linalg.norm(p)>1e-10 else None
        perp=float(np.array([-u[1],u[0]])@e) if u is not None else None
        out.update(J=J.tolist(),singular_values=sv.tolist(),
                   condition=float(sv[0]/sv[1]) if sv[1]>1e-10 else None,
                   elbow_perp_px_per_deg=perp,
                   elbow_perp_observed_px=abs(perp*next(r['dq_deg'] for r in rows if r['axis']=='elbow_flex.pos')) if perp is not None else None,
                   status='candidate_only')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('jacobian_runs/elbow_positive01'))
    p.add_argument('--step',type=float,default=2.)
    p.add_argument('--pan-sign',type=int,choices=[-1,1],default=1)
    p.add_argument('--port',default='/dev/ttyACM0')
    p.add_argument('--id',default='my_follower')
    p.add_argument('--camera',default='/dev/video0')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        rows=[dict(axis='elbow_flex.pos',dq_deg=2.,df=[2.,-2.]),dict(axis='shoulder_pan.pos',dq_deg=-2.,df=[0.,10.])]
        z=result(rows,[0,0],[0]*6)
        assert np.allclose(z['J'],[[0,1],[-5,-1]])
        assert np.isclose(z['elbow_perp_observed_px'],2.)
        assert result(rows[:1],[0,0],[0]*6)['status']=='partial'
        assert z['elbow_constraint']=='delta_elbow >= 0'
        print('SELFTEST PASS: signed Pan, positive Elbow, partial result, conditioning'); return
    if not .5<=a.step<=2.: p.error('Use a verified step between 0.5 and 2 degrees')
    if a.root.exists(): raise FileExistsError(a.root)
    if 'fixed_scene_confirmed' not in inspect.getsource(k.snapshot):
        raise RuntimeError('Expected installed keyboard08 occlusion patch')
    a.cube_anchor=None; a.fixed_scene_confirmed=False
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    cap=None; robot.bus.connect()
    try:
        q=ready(robot)
        print('POSE:',q.tolist(),flush=True)
        if input('Arm inspected after prior tracking failure, stable, mechanically supported, open gripper, both proposed paths clear including height, independent stop available. READY / STOP: ').strip().upper()!='READY': return
        a.root.mkdir(parents=True)
        cap=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        for _ in range(30):
            if not cap.read()[0]: raise RuntimeError('Camera warmup failed')
        shot=k.snapshot(robot,cap,a); k.save(a.root,'initial',shot)
        a.cube_anchor=shot[0]['cube_anchor']; base=shot[0]['pose']
        print('NEW CUBE ANCHOR:',a.cube_anchor, 'overlay:',a.root/'initial'/'overlay.png',flush=True)
        if input('Verify actual cube center and fixed scene. FIXED / STOP: ').strip().upper()!='FIXED': return
        a.fixed_scene_confirmed=True
        rows=[]
        for n,(axis,sign) in enumerate([(2,1),(0,a.pan_sign)],1):
            before=shot; q=np.asarray(before[0]['pose'],float)
            target=float(q[axis]+sign*a.step)
            k.check_margin(robot,axis,a.step+.5)
            print(f'PAIR {n}: {k.KEYS[axis]} {q[axis]:.3f} -> {target:.3f}; verify no contact and height clearance',flush=True)
            if input('GO / STOP: ').strip().upper()!='GO': return
            now=ready(robot)
            if np.max(abs(now-q))>.35 or not .3<=sign*(target-now[axis])<=a.step+.1:
                raise RuntimeError('Pose changed after preview; no motion')
            k.check_margin(robot,axis,abs(target-now[axis])+.5)
            k.save(a.root,f'a{n:02d}',before)
            try:
                sent=robot.send_action({k.KEYS[axis]:target})
                if set(sent)!={k.KEYS[axis]} or abs(float(sent[k.KEYS[axis]])-target)>.1:
                    raise RuntimeError('Driver goal mismatch')
                goal=k.vec(robot.bus,'Goal_Position')
                if abs(goal[axis]-target)>.15: raise RuntimeError('Goal readback mismatch')
                k.track(robot,now,float(goal[axis]),axis)
                shot=k.snapshot(robot,cap,a); k.save(a.root,f'b{n:02d}',shot)
                dq=np.asarray(shot[0]['pose'])-q; df=np.asarray(shot[0]['feature_median'])-np.asarray(before[0]['feature_median'])
                if sign*dq[axis]<.3 or np.max(abs(np.delete(dq,axis)))>.35:
                    raise RuntimeError('Not an isolated actual move')
                rows.append(dict(pair=f'a{n:02d}:b{n:02d}',axis=k.KEYS[axis],dq_deg=float(dq[axis]),df=df.tolist(),q_before=q.tolist(),q_after=shot[0]['pose']))
                out=result(rows,a.cube_anchor,base); write(a.root/'positive_result.json',out)
                print('PAIR SAVED',n,'dq=',dq[axis],'df=',df.tolist(),flush=True)
            except Exception as exc:
                diag=dict(pair=n,axis=k.KEYS[axis],reason=str(exc),before=now.tolist(),target=target)
                try:
                    diag.update(present=k.vec(robot.bus).tolist(),goal=k.vec(robot.bus,'Goal_Position').tolist())
                except Exception as err: diag['read_error']=str(err)
                write(a.root/f'failed_{n:02d}.json',diag)
                raise
        print(json.dumps({key:value for key,value in out.items() if key!='samples'},indent=2),flush=True)
        print('DONE:',a.root/'positive_result.json')
    finally:
        if cap is not None: cap.release()
        robot.bus.disconnect(False)
        print('Port closed; torque may remain active. Follow lab safe parking.')

if __name__=='__main__': main()
