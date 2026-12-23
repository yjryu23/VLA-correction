#!/usr/bin/env python3
"""Offline two-axis local visual-servo pilot. Never connects to hardware.
Requires topcam_detect.py beside this file, numpy and OpenCV.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import cv2
from topcam_detect import detect

AXES = (0, 3)
COMMANDS = {'6': (1.,0.), '7':(-1.,0.), '41':(0.,1.), '51':(0.,-1.)}

def feature(path):
    frame = cv2.imread(str(path))
    if frame is None or frame.shape[:2] != (480,640):
        raise ValueError(f'Expected 640x480 image: {path}')
    d,_ = detect(frame)
    if any(d.get(k) is None for k in ('pink','blue','green')):
        raise ValueError(f'Missing or ambiguous marker/cube: {path}')
    p,b,c = (np.asarray(d[k]['xy'],float) for k in ('pink','blue','green'))
    length = np.linalg.norm(p-b)
    if length < 1: raise ValueError('Coincident markers')
    u=(p-b)/length; v=np.array([-u[1],u[0]])
    f=np.array([u@(c-b), v@(c-b)])
    return {'f':f.tolist(), 'length':float(length), 'angle':float(np.degrees(np.arctan2(u[1],u[0]))), 'cube':c.tolist(), 'areas':{k:d[k]['area'] for k in d}}

def rows(run):
    events=[json.loads(s) for s in (run/'trace.jsonl').read_text().splitlines() if s.strip()]
    pending=None; completed=[]
    for e in events:
        if e['status']=='correction_command': pending=None
        elif e['status']=='correction_result': pending=e
        elif e['status']=='correction_step_complete' and pending:
            completed.append(pending); pending=None
    out=[]
    for e in completed:
        n=e['number']; q=np.asarray(e['actual'],float)
        if q.shape!=(6,) or not np.isfinite(q).all(): continue
        # Use isolated movements of the two candidate axes only.
        a=q[list(AXES)]; other=q[[1,2,4,5]]
        if np.count_nonzero(abs(a)>=.3)!=1 or np.max(abs(other))>.5: continue
        try:
            b=feature(run/f'correction_{n:02d}_before_top.jpg'); c=feature(run/f'correction_{n:02d}_after_top.jpg')
        except ValueError as exc:
            print(f'SKIP {run.name}/{n}: {exc}'); continue
        df=np.asarray(c['f'])-b['f']
        out.append({'run':run.name,'number':n,'dq':a.tolist(),'df':df.tolist(),'before':b,'after':c,'q_before':e['pose_before'],'q_after':e['pose_after']})
    return out

def fit(samples):
    x=np.array([r['dq'] for r in samples]); y=np.array([r['df'] for r in samples]);
    if len(samples)<4 or np.linalg.matrix_rank(x)<2: raise ValueError('Need >=4 completed samples spanning both axes')
    return np.linalg.lstsq(x,y,rcond=None)[0].T

def report(samples,J):
    x=np.array([r['dq'] for r in samples]); y=np.array([r['df'] for r in samples]); s=np.linalg.svd(J,compute_uv=False)
    errors=np.linalg.norm(y-x@J.T,axis=1)
    loo=[]
    for i in range(len(samples)):
        try: m=fit(samples[:i]+samples[i+1:]); loo.append(float(np.linalg.norm(y[i]-m@x[i])))
        except ValueError: pass
    counts={str(j):{'positive':int(np.sum(x[:,i]>=.3)), 'negative':int(np.sum(x[:,i]<=-.3))} for i,j in enumerate(AXES)}
    return {'J':J.tolist(),'singular_values':s.tolist(),'condition':float(s[0]/s[1]) if s[1]>1e-12 else None,'fit_rmse_px':float(np.sqrt(np.mean(errors**2))), 'loo_rmse_px':float(np.sqrt(np.mean(np.square(loo)))) if loo else None,'loo_count':len(loo),'counts':counts,'n':len(samples)}

def main():
    p=argparse.ArgumentParser(description=__doc__); sp=p.add_subparsers(dest='cmd',required=True)
    a=sp.add_parser('feature'); a.add_argument('image',type=Path)
    a=sp.add_parser('fit'); a.add_argument('run',type=Path); a.add_argument('--out',type=Path,required=True)
    a=sp.add_parser('validate'); a.add_argument('run',type=Path); a.add_argument('--model',type=Path,required=True)
    a=sp.add_parser('suggest'); a.add_argument('--model',type=Path,required=True); a.add_argument('--reference',type=Path,required=True); a.add_argument('--current',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='feature': result=feature(args.image)
    elif args.cmd=='fit':
        samples=rows(args.run); J=fit(samples); result=report(samples,J); result['samples']=samples; result['source_run']=str(args.run.resolve());
        with args.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
        result={k:v for k,v in result.items() if k!='samples'}
    elif args.cmd=='validate':
        model=json.loads(args.model.read_text()); J=np.asarray(model['J']); samples=rows(args.run)
        if not samples or str(args.run.resolve())==model['source_run']: raise ValueError('Need independent nonempty run')
        e=[float(np.linalg.norm(np.asarray(r['df'])-J@np.asarray(r['dq']))) for r in samples]
        result={'n':len(e),'rmse_px':float(np.sqrt(np.mean(np.square(e)))),'errors_px':e}
    else:
        m=json.loads(args.model.read_text()); J=np.array(m['J']); ref=feature(args.reference); cur=feature(args.current); e=np.asarray(ref['f'])-cur['f']; norm=float(np.linalg.norm(e));
        lam=(.15*np.linalg.norm(J,2))**2; dq=np.linalg.solve(J.T@J+lam*np.eye(2),J.T@e) if lam>0 else np.zeros(2)
        scores={k:float(np.linalg.norm(e-J@np.array(v))) for k,v in COMMANDS.items()}; k=min(scores,key=scores.get)
        result={'error_px':norm,'continuous_dq_degrees':dq.tolist(),'predicted_error_for_menu_commands_px':scores,'candidate_menu_command':k if scores[k]<norm else None,'reference':ref,'current':cur,'model_condition':m['condition'],'warning':'Offline prediction only. Not motion authorization. Check actual pose, clearance, height, orientation, tracking and independent validation.'}
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__': main()
