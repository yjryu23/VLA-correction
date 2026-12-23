#!/usr/bin/env python3
"""Patch vision only; does not import hardware modules or issue motor commands."""
import ast
from pathlib import Path
from datetime import datetime
import shutil

SNAPSHOT = '''def snapshot(robot,cap,args):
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
        valid=[]; features=[]
        for i,d in enumerate(detections):
            if d.get('pink') is None or d.get('blue') is None:
                continue
            if anchor is None and d.get('green') is None:
                continue
            use = d if anchor is None else dict(d,green={'xy':list(anchor)})
            try: f=feature_from_detection(use)
            except ValueError: continue
            valid.append(i); features.append(f)
        green = np.asarray([d['green']['xy'] for d in detections if d.get('green') is not None],float)
        observed = np.median(green,axis=0).tolist() if len(green) else None
        green_std = green.std(axis=0).tolist() if len(green) else None
        shift = float(np.linalg.norm(np.asarray(observed)-anchor)) if anchor is not None and observed is not None else None
        std={k:np.asarray([detections[i][k]['xy'] for i in valid],float).std(axis=0).tolist()
             for k in ('pink','blue')} if valid else {}
        std['green']=green_std
        reason=None
        if len(valid)<min_valid:
            reason=f'Only {len(valid)}/{total} usable frames; need {min_valid}'
        elif max(max(std[k]) for k in ('pink','blue'))>2:
            reason=f'Unstable arm markers: {std}'
        elif anchor is None and (green_std is None or max(green_std)>2):
            reason=f'Unstable initial cube detection: {green_std}'
        if reason:
            debug(frames,overlays,detections,reason)
            print(reason)
            if input('No motor command. Inspect markers; R recaptures at SAME pose / STOP: ').strip().upper()!='R':
                raise RuntimeError('Vision capture stopped; no additional motor command')
            continue
        reviewed=False
        if anchor is not None and (len(green)<5 or shift is None or shift>5 or max(green_std)>2):
            reason=f'Cube uncertain: visible={len(green)}/{total}, shift={shift}, std={green_std}'
            debug(frames,overlays,detections,reason)
            print(reason)
            print('Only use fixed anchor if camera and cube are physically unchanged and arm markers are correct.')
            answer=input('FIXED = visually verified unchanged cube/camera; R = recapture; STOP: ').strip().upper()
            if answer=='R': continue
            if answer!='FIXED': raise RuntimeError('Cube reference not verified')
            reviewed=True
        if not np.all(vec(robot.bus,'Torque_Enable',True)==1) or np.max(abs(vec(robot.bus)-first_pose))>.35:
            raise RuntimeError('Pose or torque changed during vision review')
        fs=np.asarray([f['f'] for f in features]); median=np.median(fs,axis=0)
        j=int(np.argmin(np.linalg.norm(fs-median,axis=1))); idx=valid[j]
        over=overlays[idx].copy()
        if anchor is not None:
            x,y=map(lambda v:int(round(v)),anchor)
            cv2.drawMarker(over,(x,y),(255,255,255),cv2.MARKER_CROSS,18,2)
            cv2.putText(over,'fixed cube',(x+9,y+15),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        r=dict(pose=np.median(q,axis=0).tolist(),joint_drift=drift.tolist(),
               feature=features[j],feature_median=median.tolist(),feature_std=fs.std(axis=0).tolist(),
               xy_std=std,representative_frame=idx,frames=len(valid),frames_total=total,
               detection_counts=counts,observed_cube=observed,cube_anchor=None if anchor is None else list(anchor),
               cube_shift_px=shift,cube_reviewed=reviewed,
               time=time.time(),keys=list(KEYS),camera=args.camera,port=args.port,robot_id=args.id)
        print(f'VISION OK: {len(valid)}/{total} frames; cube shift={shift}',flush=True)
        return r,frames[idx],over
'''

PAIR = '''def pair(a,b):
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
'''

def replace_function(source,name,code):
    lines=source.splitlines(keepends=True)
    nodes=[x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name]
    if len(nodes)!=1: raise ValueError(f'Expected one {name} function')
    node=nodes[0]
    return ''.join(lines[:node.lineno-1])+code+'\n'+''.join(lines[node.end_lineno:])

def main():
    p=Path('jacobian_keyboard_session.py'); q=Path('jacobian_independent.py')
    s=p.read_text(); t=q.read_text()
    if 'args.cube_anchor=initial[0]' not in s.replace(' ',''):
        raise SystemExit('Expected previous cube anchor patch. No files changed.')
    s2=replace_function(s,'snapshot',SNAPSHOT)
    t2=replace_function(t,'pair',PAIR)
    compile(s2,str(p),'exec'); compile(t2,str(q),'exec')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for path in (p,q): shutil.copy2(path,path.with_name(path.name+'.vision_'+stamp+'.bak'))
    p.write_text(s2); q.write_text(t2)
    print('VISION PATCH SUCCESS; motor code unchanged')
if __name__=='__main__': main()
