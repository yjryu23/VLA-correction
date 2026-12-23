#!/usr/bin/env python3
"""Supervised two-axis candidate validation with measured feedback. No HOME, torque writes, negative elbow, or grasp. Outside training geometry is an exploratory test, not a validated deployment."""
import argparse, json, inspect
from pathlib import Path
import numpy as np

AXES=(0,2)

def solve(J,e,lo,hi):
    # Exact two-dimensional box-constrained least squares, including edges.
    J=np.asarray(J,float); e=np.asarray(e,float); lo=np.asarray(lo,float); hi=np.asarray(hi,float)
    if np.any(lo>hi): raise ValueError('Empty correction interval')
    candidates=[np.clip(np.linalg.lstsq(J,e,rcond=None)[0],lo,hi),np.clip(np.zeros(2),lo,hi)]
    for i in range(2):
        j=1-i
        for v in (lo[i],hi[i]):
            x=np.zeros(2); x[i]=v
            x[j]=np.clip(J[:,j]@(e-J[:,i]*v)/(J[:,j]@J[:,j]),lo[j],hi[j]); candidates.append(x)
    return min(candidates,key=lambda x: np.linalg.norm(e-J@x))

def geometry_warnings(q,qlo,qhi):
    q=np.asarray(q,float); qlo=np.asarray(qlo,float); qhi=np.asarray(qhi,float)
    if q.shape!=(6,) or not np.isfinite(q).all(): raise ValueError('Invalid pose')
    tol=np.array([.5,2,.5,2,2,2])
    return np.flatnonzero((q<qlo-tol)|(q>qhi+tol)).tolist()

def trial_bounds(used):
    # Relative probe limits, independent of the old identification posture.
    lo=np.array([-2.,0.]); hi=np.array([2.,2.])
    for i in used: lo[i]=hi[i]=0.
    return lo,hi

def read(p): return json.loads(Path(p).read_text())
def write(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def feature(s): return np.asarray(s[0]['feature_median'],float)
def pose(s): return np.asarray(s[0]['pose'],float)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',nargs='?',choices=['target','run']); p.add_argument('--self-test',action='store_true')
    p.add_argument('--model',type=Path,default=Path('jacobian_runs/elbow_positive01/positive_result.json'))
    p.add_argument('--reference',type=Path,default=Path('jacobian_runs/pan_elbow_target01/target/sample.json'))
    p.add_argument('--root',type=Path); p.add_argument('--port',default='/dev/ttyACM0'); p.add_argument('--id',default='my_follower'); p.add_argument('--camera',default='/dev/video0')
    a=p.parse_args()
    if a.self_test:
        J=np.array([[.205,.861],[-5.068,-.911]])
        x=solve(J,J@np.array([1.,1.]),[-2,0],[2,2]); assert np.allclose(x,[1,1])
        x=solve(J,J@np.array([.5,-1.]),[-2,0],[2,2]); assert x[1]==0
        x=solve(J,J@np.array([4.,4.]),[-1,0],[1,2]); assert np.all(x<=[1,2]) and x[1]>=0
        qlo=np.array([5.055,27.604,-18.066,87.341,-14.198,41.944]); qhi=np.array([6.637,27.692,-16.044,87.429,-14.198,42.011])
        q=np.array([-.659,22.593,-15.341,87.4,-14.198,42.])
        assert geometry_warnings(q,qlo,qhi)==[0,1,2]
        lo,hi=trial_bounds(set()); assert np.allclose(lo,[-2,0]) and np.allclose(hi,[2,2])
        x=solve(J,J@np.array([1.5,1.5]),lo,hi); assert np.allclose(x,[1.5,1.5])
        lo,hi=trial_bounds({0}); assert lo[0]==hi[0]==0 and lo[1]==0
        print('SELFTEST PASS: geometry warnings, relative bounds, positive elbow, signed Pan, constrained least squares'); return
    if a.mode is None or a.root is None: p.error('mode and --root required')
    if a.root.exists(): raise FileExistsError(a.root)
    import cv2
    import jacobian_keyboard_session as k
    from elbow_pilot import ready
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    m=read(a.model); J=np.asarray(m['J'],float); anchor=np.asarray(m['anchor'],float)
    if m['axes']!=[k.KEYS[i] for i in AXES] or J.shape!=(2,2) or not np.isfinite(J).all() or abs(np.linalg.det(J))<1e-8: raise ValueError('Invalid candidate model')
    qs=np.asarray([s[t] for s in m['samples'] for t in ('q_before','q_after')],float)
    qlo=qs.min(axis=0); qhi=qs.max(axis=0)
    geometry_log=[]
    def geometry(q):
        idx=geometry_warnings(q,qlo,qhi)
        if idx:
            details={k.KEYS[i]:{'current':float(q[i]),'measured_min':float(qlo[i]),'measured_max':float(qhi[i])} for i in idx}
            if not geometry_log or geometry_log[-1]!=details:
                geometry_log.append(details)
                print('GEOMETRY WARNING (not a stop):',json.dumps(details),flush=True)
                print('Exploratory estimate only. Verify actual wrist/height/contact clearance before each GO.',flush=True)
        return idx
    if 'fixed_scene_confirmed' not in inspect.getsource(k.snapshot): raise RuntimeError('Expected occlusion patch')
    a.cube_anchor=anchor.tolist(); a.fixed_scene_confirmed=True
    ref=None
    if a.mode=='run':
        ref=read(a.reference)
        if not ref.get('operator_verified_pregrasp') or not np.allclose(ref['cube_anchor'],anchor): raise ValueError('Need verified target from same anchor')
        if (ref['camera'],ref['port'],ref['robot_id'])!=(a.camera,a.port,a.id): raise ValueError('Reference setup mismatch')
        geometry(np.asarray(ref['pose']))
    robot=SO101Follower(SO101FollowerConfig(port=a.port,id=a.id,use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    cap=None; robot.bus.connect()
    try:
        q=ready(robot); geometry(q)
        print('POSE:',q.tolist(),'MEASURED ACTIVE RANGE:',[(float(qlo[i]),float(qhi[i])) for i in AXES], 'ANCHOR:',anchor.tolist(),flush=True)
        if input('Verify same physical cube/camera, arm protected, open gripper, no contact. READY / STOP: ').strip()!='READY': return
        a.root.mkdir(parents=True)
        cap=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError('Camera unavailable')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        for _ in range(30):
            if not cap.read()[0]: raise RuntimeError('Camera warmup failed')
        shot=k.snapshot(robot,cap,a); geometry(pose(shot))
        if a.mode=='target':
            k.save(a.root,'target',shot)
            print('Inspect target/top.png and overlay.png; verify physical pregrasp with correct height and unchanged cube. No grasp command issued.',flush=True)
            if input('Physical pregrasp and cube anchor verified? TARGET / STOP: ').strip()=='TARGET':
                shot[0]['operator_verified_pregrasp']=True; write(a.root/'target'/'sample.json',shot[0]); print('TARGET SAVED (operator verified; not grasp tested)')
            return
        k.save(a.root,'before',shot); fstar=np.asarray(ref['feature_median'],float); q0=pose(shot); e0=fstar-feature(shot)
        rows=[]; used=set(); status='no_motion'
        def report(status):
            err=fstar-feature(shot); n0=float(np.linalg.norm(e0)); n1=float(np.linalg.norm(err))
            out=dict(status=status,J=J.tolist(),anchor=anchor.tolist(),before_error_px=n0,after_error_px=n1,reduction_percent=100*(1-n1/n0) if n0 else None,actual_joint_delta=(pose(shot)-q0).tolist(),moves=rows,geometry_warnings=geometry_log,experimental_outside_measured_geometry=bool(geometry_log),warning='Supervised exploratory vision validation; not a grasp or W8A8 success test.')
            write(a.root/'validation.json',out); print(json.dumps(out,indent=2),flush=True)
        report(status)
        for n in range(2):
            q=pose(shot); geometry(q); e=fstar-feature(shot)
            if np.linalg.norm(e)<=1.0: status='small_error'; break
            lo,hi=trial_bounds(used)
            d=solve(J,e,lo,hi); print('ERROR:',e.tolist(),'CONSTRAINED PROPOSAL:',d.tolist(),'PREDICTED REMAINING:',float(np.linalg.norm(e-J@d)),flush=True)
            choices=[i for i in range(2) if i not in used and abs(d[i])>=.5 and np.linalg.norm(e-J[:,i]*d[i])<np.linalg.norm(e)]
            if not choices: status='no_useful_local_step'; break
            i=min(choices,key=lambda i:np.linalg.norm(e-J[:,i]*d[i])); axis=AXES[i]; target=float(q[axis]+d[i]); step=float(d[i]);
            if i==1 and step<=0: raise RuntimeError('Negative elbow forbidden')
            k.check_margin(robot,axis,abs(step)+.5)
            print(f'{k.KEYS[axis]} {q[axis]:.3f} -> {target:.3f}; check physical height and collision clearance',flush=True)
            if input('GO / STOP: ').strip()!='GO': status='operator_stop'; break
            now=ready(robot)
            if np.max(abs(now-q))>.35 or not .3<=np.sign(step)*(target-now[axis])<=abs(step)+.1: raise RuntimeError('Pose changed after preview')
            if i==1 and target<=now[axis]: raise RuntimeError('Negative elbow forbidden')
            k.check_margin(robot,axis,abs(target-now[axis])+.5)
            sent=robot.send_action({k.KEYS[axis]:target})
            if set(sent)!={k.KEYS[axis]} or abs(float(sent[k.KEYS[axis]])-target)>.1: raise RuntimeError('Driver goal mismatch')
            goal=k.vec(robot.bus,'Goal_Position')
            if abs(goal[axis]-target)>.15 or (i==1 and goal[axis]<=now[axis]): raise RuntimeError('Goal readback mismatch')
            k.track(robot,now,float(goal[axis]),axis)
            after=k.snapshot(robot,cap,a); k.save(a.root,f'after{n+1:02d}',after)
            dq=pose(after)-q; df=feature(after)-feature(shot)
            rows.append(dict(axis=k.KEYS[axis],requested_deg=step,actual_deg=float(dq[axis]),df=df.tolist(),prediction_error_px=float(np.linalg.norm(df-J[:,i]*dq[axis])),before_error_px=float(np.linalg.norm(e)),after_error_px=float(np.linalg.norm(fstar-feature(after)))))
            shot=after; geometry(pose(shot)); used.add(i); status='measured'; report(status)
            if np.sign(step)*dq[axis]<.3 or np.max(abs(np.delete(dq,axis)))>.35 or np.linalg.norm(fstar-feature(shot))>=np.linalg.norm(e): status='no_improvement_or_motion_mismatch'; break
            # The top camera does not establish height or absence of physical contact.
            if n==0 and input('Confirm cube still fixed and safe height before any second move. NEXT / STOP: ').strip()!='NEXT': status='operator_stop'; break
        report(status)
    finally:
        if cap is not None: cap.release()
        robot.bus.disconnect(False)
        print('Port closed; torque may remain active. Follow lab safe parking.')

if __name__=='__main__': main()
