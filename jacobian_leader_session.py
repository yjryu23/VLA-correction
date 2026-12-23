#!/usr/bin/env python3
"""Supervised one-axis SO101 leader sampling, without HOME or torque writes.
Use only with mechanically protected, inspected arms and a lab-verified local
movement procedure. No automatic startup/torque enabling, no auto-return.
--check is read-only; --run uses explicitly approved small relative steps.
"""
import argparse, json, time, os
from pathlib import Path
import cv2
import numpy as np
from jacobian_independent import KEYS, summarize, pair, fit_pairs
from topcam_detect import detect

NAMES = tuple(k.removesuffix('.pos') for k in KEYS)
PLAN = [(0, 1), (0,-1), (0,-1), (0,1), (3,1), (3,-1), (3,-1), (3,1)]

def vec(bus, register='Present_Position'):
    v=bus.sync_read(register)
    q=np.array([float(v[k]) for k in NAMES])
    if not np.isfinite(q).all(): raise RuntimeError('Nonfinite '+register)
    return q

def snapshot(robot, cap, args):
    qs=[]; ds=[]; frames=[]; overlays=[]
    # Discard old buffered frames after operator input / motor settling.
    for _ in range(8):
        ok,_=cap.read()
        if not ok: raise RuntimeError('Camera read failed')
    for _ in range(15):
        qa=vec(robot.bus); ok,img=cap.read(); qb=vec(robot.bus)
        if not ok or img.shape[:2]!=(480,640): raise RuntimeError('Expected 640x480 frame')
        d,over=detect(img); qs.extend([qa,qb]); ds.append(d); frames.append(img.copy()); overlays.append(over)
    r=summarize(qs,ds)
    r.update(time=time.time(),keys=list(KEYS),camera=args.camera,port=args.follower_port,robot_id=args.follower_id)
    i=r['representative_frame']; return r,frames[i],overlays[i]

def save(root,name,shot):
    r,img,over=shot; dest=root/name; dest.mkdir(parents=True,exist_ok=False)
    for file,frame in [('top.png',img),('overlay.png',over)]:
        if not cv2.imwrite(str(dest/file),frame): raise RuntimeError('Image write failed: '+file)
    (dest/'sample.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')

def check_ready(robot,leader):
    if not robot.is_calibrated or not leader.is_calibrated: raise RuntimeError('Calibration mismatch; no motion')
    if not np.all(vec(robot.bus,'Torque_Enable')==1): raise RuntimeError('Follower torque not all enabled; no motion. Use established lab startup procedure.')
    if not np.all(vec(leader.bus,'Torque_Enable')==0): raise RuntimeError('Leader torque not all disabled; no motion. Use established lab leader setup.')
    q=vec(robot.bus); g=vec(robot.bus,'Goal_Position')
    if np.max(abs(q-g))>.5: raise RuntimeError('Follower measured pose differs from existing goal; no motion')
    return q

def track(robot, before, target, axis):
    # Diagnostic tests, not a certified motion envelope. Do not chase or re-send.
    others=[i for i in range(6) if i!=axis]
    amount=target-before[axis]; sign=np.sign(amount)
    deadline=time.monotonic()+3; stable=[]
    while time.monotonic()<deadline:
        q=vec(robot.bus); d=q-before
        if not np.all(vec(robot.bus,'Torque_Enable')==1): raise RuntimeError('Torque state changed')
        if np.max(abs(d[others]))>.35: raise RuntimeError(f'Nonselected joint moved: {d.tolist()}')
        if d[axis]*sign<-.35 or abs(d[axis])>abs(amount)+.5: raise RuntimeError(f'Unexpected selected joint movement: {d.tolist()}')
        if abs(q[axis]-target)<=.35:
            stable.append(q)
            if len(stable)>=6 and np.max(np.ptp(stable[-6:],axis=0))<=.25: return
        else: stable.clear()
        time.sleep(.1)
    raise RuntimeError('Tracking/settling failed; no additional motion')

def accepted_delta(delta, direction, limit):
    return np.isfinite(delta) and .5<=delta*direction<=limit

def collect(robot,leader,cap,args):
    root=args.root
    if any((root/f'{s}{n:02d}').exists() for n in range(1,9) for s in 'ab'):
        raise RuntimeError('Existing pair data found; select new root (no overwrite)')
    print('Local step mode: one axis only, relative leader displacement, no continuous mirroring.')
    print('Keep cube fixed, keep all fingers clear of follower, use physical fall protection.')
    print('At each preview, GO is a single approved movement; STOP ends all new commands.')
    for n,(axis,direction) in enumerate(PLAN,1):
        print(f'\nPAIR {n:02d}: {KEYS[axis]} {"+" if direction>0 else "-"}')
        if input('Confirm stationary, safe clearance for this local move: ENTER / STOP: ').strip().upper()=='STOP': return
        a=snapshot(robot,cap,args); before=np.array(a[0]['pose'])
        if np.max(abs(check_ready(robot,leader)-before))>.35: raise RuntimeError('Pose changed before leader preview')
        l0=vec(leader.bus); print(f'Leader baseline {l0[axis]:.3f} deg; follower {before[axis]:.3f} deg')
        while True:
            cmd=input('Move ONLY leader axis a little; ENTER reads delta (STOP cancels): ').strip().upper()
            if cmd=='STOP': return
            delta=float(vec(leader.bus)[axis]-l0[axis])
            print(f'Leader delta: {delta:+.3f} deg; wanted {"+" if direction>0 else "-"} 0.5..{args.max_step:.2f} deg')
            if not accepted_delta(delta,direction,args.max_step): continue
            target=float(before[axis]+delta)
            print(f'Preview follower {KEYS[axis]} {before[axis]:.3f} -> {target:.3f}; no other target writes.')
            cmd=input('GO only if this actual movement/path is verified safe; ENTER re-preview; STOP ends: ').strip().upper()
            if cmd=='STOP': return
            if cmd=='GO': break
        q=check_ready(robot,leader)
        if np.max(abs(q-before))>.35: raise RuntimeError('Follower changed since before capture')
        if not accepted_delta(target-q[axis],direction,args.max_step): raise RuntimeError('Target no longer matches approved local step')
        save(root,f'a{n:02d}',a)
        sent=robot.send_action({KEYS[axis]:target})
        print('Driver returned:',sent)
        actual_target=float(sent[KEYS[axis]])
        if not np.isfinite(actual_target) or abs(actual_target-target)>.1: raise RuntimeError('Driver target differs from approved target')
        track(robot,q,actual_target,axis)
        b=snapshot(robot,cap,args); save(root,f'b{n:02d}',b)
        r=pair(a[0],b[0]); print('PAIR SAVED',n,'dq=',r['dq'],'df=',r['df'])
    pairs=[f'a{i:02d}:b{i:02d}' for i in range(1,9)]
    r=fit_pairs(root,pairs)
    with (root/'jacobian.json').open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in r.items() if k!='samples'},indent=2,allow_nan=False))
    print('All eight pairs saved. No return or torque change will be commanded.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','run']); p.add_argument('--follower-port',default='/dev/ttyACM0'); p.add_argument('--leader-port',required=True)
    p.add_argument('--follower-id',default='my_follower'); p.add_argument('--leader-id',required=True)
    p.add_argument('--camera',default='/dev/video0'); p.add_argument('--root',type=Path,default=Path('jacobian_runs/leader01'))
    p.add_argument('--max-step',type=float,default=None,help='Operator-verified local step upper bound, degrees; run only')
    a=p.parse_args()
    if os.path.realpath(a.follower_port)==os.path.realpath(a.leader_port): p.error('Ports must be different')
    if a.mode=='run' and (a.max_step is None or not .5<=a.max_step<=1.5): p.error('Supply an operator-verified --max-step between 0.5 and 1.5 deg')
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader,SO101LeaderConfig
    robot=SO101Follower(SO101FollowerConfig(port=a.follower_port,id=a.follower_id,use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    leader=SO101Leader(SO101LeaderConfig(port=a.leader_port,id=a.leader_id,use_degrees=True))
    print('Follower calibration:',getattr(robot,'calibration_fpath','unknown'))
    print('Leader calibration:',getattr(leader,'calibration_fpath','unknown'))
    if not robot.calibration or not leader.calibration: raise RuntimeError('Existing calibration required; no auto-calibration or motion')
    cap=None; opened=[]
    try:
        for arm in (robot,leader): arm.bus.connect(); opened.append(arm)
        for name,arm in [('follower',robot),('leader',leader)]:
            print(name,'calibrated=',arm.is_calibrated,'pose=',vec(arm.bus).tolist(),'torque=',vec(arm.bus,'Torque_Enable').tolist())
        print('Follower goal:',vec(robot.bus,'Goal_Position').tolist())
        if a.mode=='check': return
        check_ready(robot,leader)
        if input('Only after lab operator inspected tracking, verified local clearances, mechanical fall protection and emergency stop: type READY: ').strip()!='READY': return
        cap=cv2.VideoCapture(a.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError('Camera open failed')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        for _ in range(30):
            if not cap.read()[0]: raise RuntimeError('Camera warmup failed')
        collect(robot,leader,cap,a)
    finally:
        if cap is not None: cap.release()
        for arm in reversed(opened):
            # Explicitly no torque-disable request; hardware state is not guaranteed on disconnect.
            arm.bus.disconnect(False)
        print('Session closed without requested torque change or homing. Existing motor targets may remain active.')

if __name__=='__main__': main()
