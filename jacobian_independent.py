#!/usr/bin/env python3
"""Read-only local image-Jacobian experiments. No motor goal, torque, calibration,
HOME, or VLA commands. Requires topcam_detect.py and jacobian_pilot.py beside it.
Only connect to an already safe, stationary, supported robot with exclusive ports.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import cv2
from topcam_detect import detect
from jacobian_pilot import fit, report, AXES

KEYS = ('shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos',
        'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos')


def feature_from_detection(d):
    if any(d.get(k) is None for k in ('pink','blue','green')):
        raise ValueError('Missing or ambiguous pink/blue/green detection')
    p,b,c = (np.array(d[k]['xy'],float) for k in ('pink','blue','green'))
    length = np.linalg.norm(p-b)
    if length < 1: raise ValueError('Coincident markers')
    u = (p-b)/length
    v = np.array([-u[1],u[0]])
    return dict(f=[float(u@(c-b)),float(v@(c-b))],length=float(length),
                angle=float(np.degrees(np.arctan2(u[1],u[0]))),cube=c.tolist())


def summarize(q, detections, cube_anchor=None):
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[1]!=6 or not np.isfinite(q).all() or len(q)<15:
        raise ValueError('Invalid joint samples')
    # Diagnostic stationarity criterion, NOT a safety envelope.
    drift=np.ptp(q,axis=0)
    if np.max(drift)>.35: raise ValueError(f'Pose not stationary: {drift.tolist()}')
    ff=[feature_from_detection(d) for d in detections]
    xy={k:np.array([d[k]['xy'] for d in detections]) for k in ('pink','blue','green')}
    std={k:v.std(axis=0).tolist() for k,v in xy.items()}
    if max(max(v) for v in std.values())>2: raise ValueError(f'Unstable detection: {std}')
    observed_cube = np.median(xy['green'], axis=0)

    if cube_anchor is not None:
        anchor = np.asarray(cube_anchor, float)
        shift = float(np.linalg.norm(observed_cube-anchor))
        print(f'CUBE vs anchor: {shift:.2f}px')

        if shift > 5:
            raise ValueError(
                f'Cube/vision shift {shift:.2f}px > 5px'
            )

        ff = [
            feature_from_detection(
                dict(d, green=dict(
                    d['green'], xy=anchor.tolist()
                ))
            )
            for d in detections
        ]

    features=np.array([f['f'] for f in ff]); median=np.median(features,axis=0)
    idx=int(np.argmin(np.linalg.norm(features-median,axis=1)))
    return dict(pose=np.median(q,axis=0).tolist(),joint_drift=drift.tolist(),
                feature=ff[idx],feature_median=median.tolist(),feature_std=features.std(axis=0).tolist(),
                xy_std=std,representative_frame=idx,frames=len(ff),
                observed_cube=observed_cube.tolist(),
                cube_anchor=None if cube_anchor is None else anchor.tolist())


def capture(dest,port,camera):
    if dest.exists(): raise ValueError(f'Already exists: {dest}')
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=port,id='my_follower',use_degrees=True,cameras={}))
    if not robot.calibration: raise RuntimeError('No existing calibration; do not recalibrate as part of this experiment')
    cap=cv2.VideoCapture(camera,cv2.CAP_V4L2)
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open camera; check exclusive access')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_FPS,30)
        robot.bus.connect()
        try:
            def read():
                raw=robot.bus.sync_read('Present_Position')
                return [float(raw[k.removesuffix('.pos')]) for k in KEYS]
            for _ in range(30):
                ok,_=cap.read()
                if not ok: raise RuntimeError('Camera warmup failed')
            qs=[]; ds=[]; frames=[]; overlays=[]
            for _ in range(15):
                qa=read(); ok,img=cap.read(); qb=read()
                if not ok or img.shape[:2]!=(480,640): raise RuntimeError('Expected 640x480 camera frame')
                d,over=detect(img)
                qs.extend([qa,qb]); ds.append(d); frames.append(img.copy()); overlays.append(over)
            result=summarize(qs,ds)
        finally:
            robot.bus.disconnect(False)
    finally:
        cap.release()
    result.update(time=time.time(),keys=list(KEYS),camera=camera,port=port,robot_id='my_follower')
    dest.mkdir(parents=True,exist_ok=False)
    idx=result['representative_frame']
    for name,img in [('top.png',frames[idx]),('overlay.png',overlays[idx])]:
        if not cv2.imwrite(str(dest/name),img): raise RuntimeError('Image write failed')
    (dest/'sample.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


def load(root,name):
    d=json.loads((root/name/'sample.json').read_text())
    if d['keys']!=list(KEYS): raise ValueError('Unexpected joint ordering')
    return d


def pair(a,b):
    if (a['camera'],a['port'],a['robot_id'])!=(b['camera'],b['port'],b['robot_id']): raise ValueError('Capture setup mismatch')
    dq=np.array(b['pose'])-a['pose']; active=dq[list(AXES)]
    if np.count_nonzero(abs(active)>=.3)!=1 or np.max(abs(dq[[1,2,4,5]]))>.35 or np.min(abs(active))>.35:
        raise ValueError(f'Not an isolated pan/flex measurement: {dq.tolist()}')
    aa=a.get('cube_anchor'); ab=b.get('cube_anchor')
    if aa is not None and ab is not None:
        if not np.allclose(aa,ab): raise ValueError('Cube anchors differ')
        for z in (a,b):
            if not np.allclose(z['feature']['cube'],aa): raise ValueError('Feature not calculated using anchor')
            observed=z.get('observed_cube')
            uncertain=(observed is None or np.linalg.norm(np.asarray(observed)-aa)>5
                       or z.get('detection_counts',{}).get('green',30)<5
                       or (z.get('xy_std',{}).get('green') is not None and max(z['xy_std']['green'])>2))
            if uncertain and not z.get('cube_reviewed',False): raise ValueError('Unverified fixed cube observation')
    elif aa is None and ab is None:
        if np.linalg.norm(np.array(b['feature']['cube'])-a['feature']['cube'])>2:
            raise ValueError('Cube moved or detection changed during pair')
    else: raise ValueError('Mixed anchored and unanchored captures')
    df=np.array(b['feature_median'])-a['feature_median']
    return {'dq':active.tolist(),'df':df.tolist(),'q_before':a['pose'],'q_after':b['pose'],
            'before':a['feature'],'after':b['feature']}



def fit_pairs(root,pairs):
    samples=[]; used=set()
    for text in pairs:
        a,b=text.split(':')
        if a==b or a in used or b in used: raise ValueError('Use separate captures for every pair')
        used.update((a,b)); r=pair(load(root,a),load(root,b)); r['pair']=text; samples.append(r)
    J=fit(samples); result=report(samples,J)
    result['samples']=samples
    result['pass_initial_fit']=bool(result['n']>=8 and result['loo_count']==result['n'] and
        all(min(c.values())>=2 for c in result['counts'].values()) and
        result['condition'] is not None and result['condition']<=10 and
        result['loo_rmse_px'] is not None and result['loo_rmse_px']<=3)
    result['warning']='Local image model only; fit pass is not independent validation or motion approval.'
    return result


def suggest(m,ref,cur):
    if not m['pass_initial_fit']: raise ValueError('Initial fit criteria not met')
    J=np.asarray(m['J']); e=np.asarray(ref['feature_median'])-cur['feature_median']
    lam=(.15*np.linalg.norm(J,2))**2
    dq=np.linalg.solve(J.T@J+lam*np.eye(2),J.T@e)
    return dict(error=e.tolist(),error_norm_px=float(np.linalg.norm(e)),
                unconstrained_dls_deg=dq.tolist(),axes=[KEYS[i] for i in AXES],
                warning='Offline estimate only, not a motor command. Locality, height, orientation, clearance and tracking must be validated.')


def main():
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('capture'); a.add_argument('dest',type=Path); a.add_argument('--port',default='/dev/ttyACM0'); a.add_argument('--camera',default='/dev/video0')
    a=s.add_parser('fit'); a.add_argument('root',type=Path); a.add_argument('--pairs',nargs='+',required=True); a.add_argument('--out',type=Path,required=True)
    a=s.add_parser('validate'); a.add_argument('root',type=Path); a.add_argument('--model',type=Path,required=True); a.add_argument('--pairs',nargs='+',required=True)
    a=s.add_parser('suggest'); a.add_argument('root',type=Path); a.add_argument('--model',type=Path,required=True); a.add_argument('--reference',required=True); a.add_argument('--current',required=True)
    x=p.parse_args()
    if x.cmd=='capture': r=capture(x.dest,x.port,x.camera)
    elif x.cmd=='fit':
        r=fit_pairs(x.root,x.pairs)
        with x.out.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
        r={k:v for k,v in r.items() if k!='samples'}
    elif x.cmd=='validate':
        m=json.loads(x.model.read_text()); J=np.asarray(m['J']); trained={n for t in m['samples'] for n in t['pair'].split(':')}; seen=set(); errors=[]
        for t in x.pairs:
            a,b=t.split(':')
            if a==b or {a,b} & (trained|seen): raise ValueError('Validation captures must be separate from fit and each other')
            seen.update((a,b)); z=pair(load(x.root,a),load(x.root,b)); errors.append(float(np.linalg.norm(np.asarray(z['df'])-J@np.asarray(z['dq']))))
        r=dict(n=len(errors),errors_px=errors,rmse_px=float(np.sqrt(np.mean(np.square(errors)))))
    else: r=suggest(json.loads(x.model.read_text()),load(x.root,x.reference),load(x.root,x.current))
    print(json.dumps(r,indent=2,allow_nan=False))

if __name__=='__main__': main()
