#!/usr/bin/env python3
"""Supervised local SO-101 Jacobian measurements, no leader, HOME or VLA.
No torque enable/disable, auto-homing, calibration writes or automatic retry.
Use only on an inspected, mechanically protected, already stable powered arm,
with lab-verified local motion clearance and an independent emergency stop.
The checks are diagnostics, not certified collision or fall protection.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from jacobian_independent import KEYS, summarize, pair, fit_pairs
from topcam_detect import detect

NAMES = tuple(k.removesuffix('.pos') for k in KEYS)
PLAN = [(0,1),(0,-1),(0,-1),(0,1),(3,1),(3,-1),(3,-1),(3,1)]


def vec(bus, reg='Present_Position', raw=False):
    data = bus.sync_read(reg, normalize=not raw)
    q = np.asarray([float(data[k]) for k in NAMES])
    if not np.isfinite(q).all():
        raise RuntimeError('Invalid register: '+reg)
    return q


def ready(robot):
    bus = robot.bus
    if not robot.is_calibrated:
        raise RuntimeError('Calibration mismatch')
    if not np.all(vec(bus,'Torque_Enable',True)==1):
        raise RuntimeError('Follower torque not all ON; use verified lab startup procedure')
    if not np.all(vec(bus,'Operating_Mode',True)==0):
        raise RuntimeError('Not in position mode')
    raw = vec(bus,raw=True)
    lo = vec(bus,'Min_Position_Limit',True)
    hi = vec(bus,'Max_Position_Limit',True)
    if not np.all((0<=lo)&(lo<=raw)&(raw<=hi)&(hi<=4095)):
        raise RuntimeError('Position outside calibrated motor limits')
    q = vec(bus)
    g = vec(bus,'Goal_Position')
    passive = [1, 2]
    active = [0, 3, 4, 5]
    expected = np.array([.879, .527])

    def check_error(error):
        if (np.max(np.abs(error[[0,3]])) > .75 or np.max(np.abs(error[[4,5]])) > .5):
            raise RuntimeError('Active/other joint tracking error')

        e = error[passive]
        if np.any((np.abs(e) > .5) &
                  (np.abs(e-expected) > .25)):
            raise RuntimeError('Passive joint offset changed')

    check_error(q-g)

    baseline = getattr(ready, 'static_baseline', None)

    if baseline is None:
        samples = [q]
        errors = [q-g]

        for _ in range(10):
            time.sleep(.1)

            if not np.all(vec(bus,'Torque_Enable',True)==1):
                raise RuntimeError('Torque state changed')

            q = vec(bus)
            g = vec(bus,'Goal_Position')
            check_error(q-g)
            samples.append(q)
            errors.append(q-g)

        if np.max(np.ptp(samples,axis=0)) > .35:
            raise RuntimeError('Initial posture not stationary')

        ready.static_baseline = np.median(
            errors,axis=0
        )[passive]

        print('Static lift/elbow offset:',
              ready.static_baseline.tolist())

    elif np.max(np.abs((q-g)[passive]-baseline)) > .35:
        raise RuntimeError('Passive joint offset changed')

    return q


def snapshot(robot,cap,args):
    from jacobian_independent import feature_from_detection
    anchor = getattr(args, 'cube_anchor', None)
    first_pose = vec(robot.bus)
    colors = ('pink','blue','green')
    total = 30
    min_valid = 8

    def debug(frames, overlays, detections, reason):
        dest = args.root / '_vision_debug' / str(time.time_ns())
        dest.mkdir(parents=True, exist_ok=False)
        tiles = []
        for i, (img, over, d) in enumerate(zip(frames, overlays, detections)):
            cv2.imwrite(str(dest / f'raw_{i:02d}.png'), img)
            tile = cv2.resize(over, (320,240))
            missing = ','.join(k for k in colors if d.get(k) is None) or 'none'
            cv2.putText(tile, f'{i:02d} missing: {missing}', (4,19),
                        cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,255),1)
            tiles.append(tile)
        rows = [np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]
        cv2.imwrite(str(dest/'contact.png'), np.vstack(rows))
        (dest/'detections.json').write_text(json.dumps({'reason':reason,'detections':detections},indent=2))
        print('VISION DEBUG:', dest.resolve(), flush=True)

    while True:
        if not np.all(vec(robot.bus,'Torque_Enable',True)==1):
            raise RuntimeError('Torque state changed during vision capture')
        if np.max(abs(vec(robot.bus)-first_pose))>.35:
            raise RuntimeError('Pose changed while waiting for vision')
        qs=[]; detections=[]; frames=[]; overlays=[]
        for _ in range(12):
            if not cap.read()[0]: raise RuntimeError('Camera read failed')
        for _ in range(total):
            qa=vec(robot.bus); ok,img=cap.read(); qb=vec(robot.bus)
            if not ok or img.shape[:2]!=(480,640):
                raise RuntimeError('Expected 640x480 image')
            d,over=detect(img)
            qs.extend([qa,qb]); detections.append(d); frames.append(img.copy()); overlays.append(over)
        q=np.asarray(qs,float); drift=np.ptp(q,axis=0)
        if np.max(drift)>.35 or np.max(abs(q-first_pose))>.35:
            raise RuntimeError(f'Pose not stationary during vision: {drift.tolist()}')
        counts={k:sum(d.get(k) is not None for d in detections) for k in colors}
        print('VISION:', ', '.join(f'{k}={v}/{total}' for k,v in counts.items()), flush=True)
        green = np.asarray([d['green']['xy'] for d in detections if d.get('green') is not None],float)
        observed = np.median(green,axis=0).tolist() if len(green) else None
        green_std = green.std(axis=0).tolist() if len(green) else None
        # Only initial capture needs a real cube observation. All following
        # features use the same fixed anchor even if the cube is occluded.
        if anchor is None:
            if len(green)<5 or max(green_std)>2:
                reason=f'Initial cube needs >=5 stable detections; green={len(green)}/{total}, std={green_std}'
                debug(frames,overlays,detections,reason)
                print(reason)
                if input('Expose cube using lab-safe procedure outside this session; R = same-pose recapture / STOP: ').strip().upper()!='R':
                    raise RuntimeError('No initial cube reference; no additional motor command')
                continue
            candidate=observed
        else:
            candidate=anchor
        valid=[]; features=[]
        for i,d in enumerate(detections):
            if d.get('pink') is None or d.get('blue') is None:
                continue
            use = dict(d,green={'xy':list(candidate)})
            try: f=feature_from_detection(use)
            except ValueError: continue
            valid.append(i); features.append(f)
        shift = float(np.linalg.norm(np.asarray(observed)-candidate)) if observed is not None else None
        std={k:np.asarray([detections[i][k]['xy'] for i in valid],float).std(axis=0).tolist()
             for k in ('pink','blue')} if valid else {}
        std['green']=green_std
        reason=None
        if len(valid)<min_valid:
            reason=f'Only {len(valid)}/{total} usable frames; need {min_valid}'
        elif max(max(std[k]) for k in ('pink','blue'))>2:
            reason=f'Unstable arm markers: {std}'
        if reason:
            debug(frames,overlays,detections,reason)
            print(reason)
            if input('No motor command. Inspect markers; R recaptures at SAME pose / STOP: ').strip().upper()!='R':
                raise RuntimeError('Vision capture stopped; no additional motor command')
            continue
        reviewed=bool(getattr(args,'fixed_scene_confirmed',False))
        if anchor is not None:
            if not reviewed:
                raise RuntimeError('Fixed scene has not been confirmed')
            if len(green)<5:
                print('CUBE OCCLUDED: using fixed anchor; no recapture needed',flush=True)
            elif shift>5 or max(green_std)>2:
                print(f'WARNING: green observation differs from fixed anchor ({shift:.2f}px); inspect scene; STOP if cube/camera moved',flush=True)
                debug(frames,overlays,detections,'Green differs; using operator-confirmed fixed scene')
        if not np.all(vec(robot.bus,'Torque_Enable',True)==1) or np.max(abs(vec(robot.bus)-first_pose))>.35:
            raise RuntimeError('Pose or torque changed during vision review')
        fs=np.asarray([f['f'] for f in features]); median=np.median(fs,axis=0)
        j=int(np.argmin(np.linalg.norm(fs-median,axis=1))); idx=valid[j]
        over=overlays[idx].copy()
        if candidate is not None:
            x,y=map(lambda v:int(round(v)),candidate)
            cv2.drawMarker(over,(x,y),(255,255,255),cv2.MARKER_CROSS,18,2)
            cv2.putText(over,'fixed cube',(x+9,y+15),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        r=dict(pose=np.median(q,axis=0).tolist(),joint_drift=drift.tolist(),
               feature=features[j],feature_median=median.tolist(),feature_std=fs.std(axis=0).tolist(),
               xy_std=std,representative_frame=idx,frames=len(valid),frames_total=total,
               detection_counts=counts,observed_cube=observed,cube_anchor=list(candidate),
               cube_shift_px=shift,cube_reviewed=reviewed,
               time=time.time(),keys=list(KEYS),camera=args.camera,port=args.port,robot_id=args.id)
        print(f'VISION OK: {len(valid)}/{total} frames; cube shift={shift}',flush=True)
        return r,frames[idx],over




def save(root,name,shot):
    r,img,over=shot; dest=root/name; dest.mkdir(parents=True,exist_ok=False)
    for fn,frame in [('top.png',img),('overlay.png',over)]:
        if not cv2.imwrite(str(dest/fn),frame): raise RuntimeError('Image write failed: '+fn)
    (dest/'sample.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')


def track(robot,before,target,axis):
    others=[i for i in range(6) if i!=axis]
    amount=target-before[axis]
    sign=np.sign(amount)
    deadline=time.monotonic()+5
    stable=[]
    q=before.copy()

    while time.monotonic()<deadline:
        if not np.all(vec(robot.bus,'Torque_Enable',True)==1):
            raise RuntimeError('Torque state changed')

        q=vec(robot.bus)
        d=q-before

        if np.max(abs(d[others]))>.35:
            raise RuntimeError(
                f'Nonselected joint moved: {d.tolist()}'
            )

        if d[axis]*sign<-.35 or abs(d[axis])>abs(amount)+.5:
            raise RuntimeError(
                f'Unexpected selected joint movement: {d.tolist()}'
            )

        if d[axis]*sign>=.30 and abs(q[axis]-target)<=.75:
            stable.append(q.copy())

            if len(stable)>=6 and np.max(
                np.ptp(stable[-6:],axis=0)
            )<=.25:
                print(
                    f'SETTLED: requested={amount:+.3f}, '
                    f'actual={d[axis]:+.3f}, '
                    f'residual={target-q[axis]:+.3f}'
                )
                return
        else:
            stable.clear()

        time.sleep(.1)

    raise RuntimeError(
        f'Tracking/settling failed: '
        f'requested={amount:+.3f}, '
        f'actual={q[axis]-before[axis]:+.3f}, '
        f'residual={target-q[axis]:+.3f}, '
        f'dq={(q-before).tolist()}; '
        'no additional movement commands'
    )


def check_margin(robot,axis,step):
    # Conservative encoder margin for the proposed small angle command. Not a workspace check.
    raw=vec(robot.bus,raw=True)
    lo=vec(robot.bus,'Min_Position_Limit',True); hi=vec(robot.bus,'Max_Position_Limit',True)
    margin=int(np.ceil(abs(step)*4096/360))+4
    if min(raw[axis]-lo[axis],hi[axis]-raw[axis])<margin:
        raise RuntimeError('Selected joint too close to calibrated motor limit')


def collect(robot,cap,args):
    root=args.root
    if root.exists(): raise RuntimeError('Choose a new root; no overwrite: '+str(root))
    root.mkdir(parents=True)
    args.fixed_scene_confirmed=False
    if getattr(args,'cube_anchor',None) is not None:
        raise RuntimeError('Use a fresh run without --cube-reference for this patch')
    initial=snapshot(robot,cap,args)
    save(root,'initial',initial)
    args.cube_anchor=initial[0]['cube_anchor']
    print('FIXED CUBE:',args.cube_anchor,flush=True)
    print('Initial image:',(root/'initial'/'overlay.png').resolve(),flush=True)
    if input('Verify cube center and fixed camera/cube for all 8 pairs. FIXED / STOP: ').strip().upper()!='FIXED':
        return
    args.fixed_scene_confirmed=True
    print('FIXED CUBE:', args.cube_anchor)
    base=np.array(initial[0]['pose'])
    if np.max(abs(ready(robot)-base))>.35: raise RuntimeError('Initial pose changed')
    for n,(axis,direction) in enumerate(PLAN,1):
        print(f'\nPAIR {n:02d}: {KEYS[axis]} {direction*args.step:+.3f} deg')
        if input('Confirm clearance and stationary pose. ENTER to capture / STOP: ').strip().upper()=='STOP': return
        a=snapshot(robot,cap,args); before=np.asarray(a[0]['pose'])
        q=ready(robot)
        if np.max(abs(q-before))>.35: raise RuntimeError('Pose changed during capture')
        target=float(before[axis]+direction*args.step)
        if abs(target-base[axis])>args.step+.35 or np.max(abs(before-base))>args.step+.5:
            raise RuntimeError('Local sequence drifted away from initial posture')
        check_margin(robot,axis,args.step)
        print(f'Preview {KEYS[axis]}: {before[axis]:.3f} -> {target:.3f}; one joint only')
        if input('GO only for physically verified safe step; anything else stops: ').strip().upper()!='GO': return
        q=ready(robot)
        if np.max(abs(q-before))>.15: raise RuntimeError('Pose changed after preview')
        # Never issue a larger step than the approved value plus encoder quantization tolerance.
        if not (direction*(target-q[axis])>=.3 and abs(target-q[axis])<=args.step+.10):
            raise RuntimeError('Approved step no longer matches measured position')
        check_margin(robot,axis,args.step+.1)
        save(root,f'a{n:02d}',a)
        sent=robot.send_action({KEYS[axis]:target})
        if set(sent)!={KEYS[axis]} or abs(float(sent[KEYS[axis]])-target)>.1:
            raise RuntimeError('Unexpected driver return')
        actual_goal=vec(robot.bus,'Goal_Position')
        if abs(actual_goal[axis]-target)>.15: raise RuntimeError('Goal readback mismatch')
        track(robot,q,float(actual_goal[axis]),axis)
        b=snapshot(robot,cap,args)
        save(root,f'b{n:02d}',b)
        r=pair(a[0],b[0]); print('PAIR SAVED',n,'dq=',r['dq'],'df=',r['df'])
    result=fit_pairs(root,[f'a{i:02d}:b{i:02d}' for i in range(1,9)])
    with (root/'jacobian.json').open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2,allow_nan=False))
    print('All eight pairs recorded; no homing or torque change requested.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','run'])
    p.add_argument('--port',default='/dev/ttyACM0'); p.add_argument('--id',default='my_follower')
    p.add_argument('--camera',default='/dev/video0'); p.add_argument('--root',type=Path,default=Path('jacobian_runs/keyboard01'))
    p.add_argument('--step',type=float,help='Physically verified local step in degrees (0.5 to 2.0)')
    args=p.parse_args()
    if args.mode=='run' and (args.step is None or not .5<=args.step<=2.): p.error('Specify a verified --step of 0.5 to 2.0 degrees')
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=args.port,id=args.id,use_degrees=True,cameras={},disable_torque_on_disconnect=False))
    if not robot.calibration: raise RuntimeError('Existing calibration required')
    cap=None; robot.bus.connect()
    try:
        print('Calibrated:',robot.is_calibrated)
        print('POSE:',vec(robot.bus).tolist())
        print('GOAL:',vec(robot.bus,'Goal_Position').tolist())
        print('TORQUE:',vec(robot.bus,'Torque_Enable',True).tolist())
        ready(robot)
        print('PASS: ready checks (not physical safety verification)')
        if args.mode=='check': return
        if input('Lab-inspected arm, verified local movement paths, independent emergency stop and fall protection; near cube, clear of surfaces. Type READY: ').strip()!='READY': return
        cap=cv2.VideoCapture(args.camera,cv2.CAP_V4L2)
        if not cap.isOpened(): raise RuntimeError('Camera open failed')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv2.CAP_PROP_FPS,30)
        for _ in range(30):
            if not cap.read()[0]: raise RuntimeError('Camera warmup failed')
        collect(robot,cap,args)
    finally:
        if cap is not None: cap.release()
        robot.bus.disconnect(False)
        print('Port closed without requesting torque disable. Existing motor goals may remain active; follow lab safe parking procedure.')


if __name__=='__main__': main()
