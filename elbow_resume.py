#!/usr/bin/env python3
"""Supervised elbow-only local identification; existing keyboard08 vision/track.
No HOME, torque changes, VLA or automatic grasp. One approved joint step at a time.
"""
import argparse, inspect, json, time
from pathlib import Path
import numpy as np
import cv2
import jacobian_keyboard_session as k

AXIS=2

def read(p): return json.loads(Path(p).read_text())
def write(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def fit(rows,j):
    x=np.array([r['dq_elbow'] for r in rows]); y=np.array([r['df'] for r in rows]); c=x@y/(x@x)
    u=j/np.linalg.norm(j); perp=np.array([-u[1],u[0]])
    J=np.column_stack((j,c)); sv=np.linalg.svd(J,compute_uv=False)
    noise=np.sqrt(np.mean((y-x[:,None]*c)**2))
    return dict(J=J.tolist(),axes=['shoulder_pan.pos','elbow_flex.pos'],elbow_column=c.tolist(),elbow_perp_px_per_deg=float(perp@c),per_pair_perp_px=(y@perp).tolist(),fit_rmse_px=float(noise),condition=float(sv[0]/sv[1]) if sv[1]>1e-10 else None,n=len(rows),samples=rows)

def ready(robot):
    b=robot.bus
    if not robot.is_calibrated or not np.all(k.vec(b,'Torque_Enable',True)==1) or not np.all(k.vec(b,'Operating_Mode',True)==0): raise RuntimeError('Calibration/torque/mode not ready')
    raw=k.vec(b,raw=True); lo=k.vec(b,'Min_Position_Limit',True); hi=k.vec(b,'Max_Position_Limit',True)
    if not np.all((0<=lo)&(lo<=raw)&(raw<=hi)&(hi<=4095)): raise RuntimeError('Position outside motor limits')
    # Reuse the observed stationarity criterion, not exact old goal equality.
    hist=[]
    for _ in range(6):
        if not np.all(k.vec(b,'Torque_Enable',True)==1): raise RuntimeError('Torque changed')
        q=k.vec(b); g=k.vec(b,'Goal_Position'); hist.append(q)
        if np.any(abs(q-g)>[.75,1.2,.75,.75,.5,.75]): raise RuntimeError(f'Goal tracking error: {(q-g).tolist()}')
        time.sleep(.1)
    if np.max(np.ptp(hist,axis=0))>.35: raise RuntimeError('Not stationary')
    return q

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('jacobian_runs/elbow01')); p.add_argument('--step',type=float,default=2.)
    p.add_argument('--model',type=Path,default=Path('jacobian_runs/keyboard08/jacobian.json'))
    p.add_argument('--reference',type=Path,default=Path('jacobian_runs/pan_target01/sample.json'))
    p.add_argument('--port',default='/dev/ttyACM0'); p.add_argument('--id',default='my_follower'); p.add_argument('--camera',default='/dev/video0'); p.add_argument('--self-test',action='store_true')
    p.add_argument('--resume',action='store_true',help='Continue saved pairs after supervised recovery; never overwrite data')
    a=p.parse_args()
    if a.self_test:
        z=fit([dict(dq_elbow=2.,df=[4.,0.]),dict(dq_elbow=-2.,df=[-4.,0.])],np.array([0.,-5.]))
        assert np.allclose(z['J'],[[0,2],[-5,0]]) and abs(z['condition']-2.5)<1e-9
        print('SELFTEST PASS'); return
    if not .5<=a.step<=2.: p.error('Use an individually verified local step of 0.5 to 2 degrees')
    if a.resume:
        if not (a.root/'elbow_result.json').is_file(): raise RuntimeError('No saved elbow pairs to resume')
    elif a.root.exists(): raise FileExistsError(a.root)
    if 'fixed_scene_confirmed' not in inspect.getsource(k.snapshot): raise RuntimeError('Expected keyboard08 occlusion patch')
    m=read(a.model); ref=read(a.reference); j=np.asarray(m['J'],float)[:,0]; qref=np.asarray(ref['pose'],float)
    anchor=np.asarray(m['samples'][0]['before']['cube'],float)
    if (ref['camera'],ref['port'],ref['robot_id'])!=(a.camera,a.port,a.id): raise RuntimeError('Reference setup differs')
    previous=read(a.root/'elbow_result.json') if a.resume else None
    if previous is not None:
        if not np.allclose(previous['anchor'],anchor) or not np.allclose(previous['reference_pose'],qref): raise RuntimeError('Resume reference mismatch')
        rows=previous['samples']
        if not 1<=len(rows)<4: raise RuntimeError('Expected 1 to 3 completed pairs')
        for i,r in enumerate(rows):
            if [1,-1,-1,1][i]*r['dq_elbow']<.3: raise RuntimeError('Invalid saved sequence')
    else: rows=[]
    a.cube_anchor=anchor.tolist(); a.fixed_scene_confirmed=True
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    cap=None; robot.bus.connect()
    try:
        q=ready(robot); print('POSE:',q.tolist(),'REFERENCE:',qref.tolist(),'DIFFERENCE:',(q-qref).tolist(),flush=True)
        # Combining columns needs the same local geometry; do not force the arm to a reference.
        compatible=bool(np.all(abs(q[:5]-qref[:5])<=2.))
        if not compatible:
            print('NOTE: different local geometry. Elbow probe can be recorded, but do not deploy combined J without Pan measurement at this pose.',flush=True)
        print('Old anchor:',anchor.tolist())
        if input('Verify same cube/camera/mount, open gripper, mechanical support and BOTH elbow paths clear including height. READY / STOP: ').strip().upper()!='READY': return
        a.root.mkdir(parents=True,exist_ok=a.resume)
        cap=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        for _ in range(30):
            if not cap.read()[0]: raise RuntimeError('Camera warmup failed')
        shot=k.snapshot(robot,cap,a)
        if previous is not None:
            base=np.asarray(previous['initial_pose']); compatible=bool(previous['near_original_geometry'])
            last=np.asarray(rows[-1]['q_after']); actual=np.asarray(shot[0]['pose'])
            if np.max(abs(actual-last))>.35: raise RuntimeError('Resume pose differs from last accepted pose; use a new run instead')
            stamp=str(time.time_ns()); k.save(a.root,'resume_'+stamp,shot)
            print('RESUME:',len(rows),'saved pairs; next pair',len(rows)+1,flush=True)
        else:
            k.save(a.root,'initial',shot); base=np.asarray(shot[0]['pose'])
        if a.resume and len(rows)==2:
            vals=np.array(previous['per_pair_perp_px']); slopes=vals/np.array([r['dq_elbow'] for r in rows])
            if np.max(abs(vals))<1 or slopes[0]*slopes[1]<=0:
                print('Weak/inconsistent independent signal: no further motion.'); return
            if input('If height/path remained safe and cube fixed, collect two more? MORE / STOP: ').strip().upper()!='MORE': return
        # Relative +/- sequence stays near the initial geometry; one approval per command.
        for n,sign in list(enumerate([1,-1,-1,1],1))[len(rows):]:
            before=shot; q=np.asarray(before[0]['pose']); target=float(q[AXIS]+sign*a.step)
            if abs(target-base[AXIS])>a.step+.5: raise RuntimeError('Elbow path drifts outside local experiment')
            k.check_margin(robot,AXIS,a.step+.5)
            print(f'PAIR {n}: elbow {q[AXIS]:.3f} -> {target:.3f}; inspect wrist/height clearance, not just top view',flush=True)
            if input('GO / STOP: ').strip().upper()!='GO': return
            now=ready(robot)
            if np.max(abs(now-q))>.35 or abs(target-now[AXIS])>a.step+.1: raise RuntimeError('Pose changed since capture')
            k.check_margin(robot,AXIS,abs(target-now[AXIS])+.5)
            tag=f'{n:02d}'
            if (a.root/f'a{tag}').exists() or (a.root/f'b{tag}').exists(): tag+=f'_retry_{time.time_ns()}'
            k.save(a.root,f'a{tag}',before)
            sent=robot.send_action({k.KEYS[AXIS]:target})
            if set(sent)!={k.KEYS[AXIS]} or abs(float(sent[k.KEYS[AXIS]])-target)>.1: raise RuntimeError('Driver goal mismatch')
            goal=k.vec(robot.bus,'Goal_Position')
            if abs(goal[AXIS]-target)>.15: raise RuntimeError('Goal readback mismatch')
            try:
                k.track(robot,now,float(goal[AXIS]),AXIS)
            except RuntimeError as exc:
                diag={'pair':tag,'reason':str(exc),'before':now.tolist(),'target':float(goal[AXIS])}
                try:
                    diag['present']=k.vec(robot.bus).tolist(); diag['goal']=k.vec(robot.bus,'Goal_Position').tolist()
                    diag['torque']=k.vec(robot.bus,'Torque_Enable',True).tolist()
                except Exception as err: diag['read_error']=str(err)
                write(a.root/f'failed_{tag}.json',diag)
                raise
            shot=k.snapshot(robot,cap,a); k.save(a.root,f'b{tag}',shot)
            dq=np.asarray(shot[0]['pose'])-q; df=np.asarray(shot[0]['feature_median'])-np.asarray(before[0]['feature_median'])
            if sign*dq[AXIS]<.3 or np.max(abs(np.delete(dq,AXIS)))>.35: raise RuntimeError('Not an isolated actual elbow move')
            rows.append(dict(pair=f'a{tag}:b{tag}',dq_elbow=float(dq[AXIS]),df=df.tolist(),q_before=q.tolist(),q_after=shot[0]['pose']))
            out=fit(rows,j); out.update(anchor=anchor.tolist(),reference_pose=qref.tolist(),initial_pose=base.tolist(),near_original_geometry=compatible,warning='Local candidate only; height and independent validation required; not a motion command')
            write(a.root/'elbow_result.json',out)
            print('PAIR SAVED',n,'dq=',dq[AXIS],'df=',df.tolist(),'perpendicular px=',out['per_pair_perp_px'][-1],flush=True)
            if n==2:
                vals=np.array(out['per_pair_perp_px']); slopes=vals/np.array([r['dq_elbow'] for r in rows]); print('PILOT:',json.dumps({k:v for k,v in out.items() if k!='samples'}),flush=True)
                if np.max(abs(vals))<1 or slopes[0]*slopes[1]<=0:
                    print('Weak/inconsistent independent signal: stop after two pairs; no extra motion.'); return
                if input('If height/path remained safe and cube fixed, collect two more? MORE / STOP: ').strip().upper()!='MORE': return
        print('DONE:',a.root/'elbow_result.json')
    finally:
        if cap is not None: cap.release()
        robot.bus.disconnect(False)
        print('Port closed; torque may remain active. Follow lab parking.')
if __name__=='__main__': main()
