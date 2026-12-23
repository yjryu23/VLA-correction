#!/usr/bin/env python3
"""Patch existing keyboard06 vision code, without changing motor commands."""
import ast
from pathlib import Path
from datetime import datetime
import shutil


def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('Unexpected source: '+old[:130])
    return s.replace(old,new,1)


def patch(s,t):
    # Use current snapshot function, retaining debug, stationarity and marker checks.
    node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot')
    lines=s.splitlines(keepends=True)
    snap=''.join(lines[node.lineno-1:node.end_lineno])
    snap=replace_once(snap, '        valid=[]; features=[]', '''        green = np.asarray([d['green']['xy'] for d in detections if d.get('green') is not None],float)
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
        valid=[]; features=[]''')
    snap=replace_once(snap, '''            if anchor is None and d.get('green') is None:
                continue
            use = d if anchor is None else dict(d,green={'xy':list(anchor)})''', '''            use = dict(d,green={'xy':list(candidate)})''')
    snap=replace_once(snap, '''        green = np.asarray([d['green']['xy'] for d in detections if d.get('green') is not None],float)
        observed = np.median(green,axis=0).tolist() if len(green) else None
        green_std = green.std(axis=0).tolist() if len(green) else None
        shift = float(np.linalg.norm(np.asarray(observed)-anchor)) if anchor is not None and observed is not None else None''', '''        shift = float(np.linalg.norm(np.asarray(observed)-candidate)) if observed is not None else None''')
    snap=replace_once(snap, '''        elif anchor is None and (green_std is None or max(green_std)>2):
            reason=f'Unstable initial cube detection: {green_std}'
''','')
    start=snap.index('        reviewed=False\n')
    end=snap.index("        if not np.all(vec(robot.bus,'Torque_Enable',True)==1) or",start)
    snap=snap[:start]+'''        reviewed=bool(getattr(args,'fixed_scene_confirmed',False))
        if anchor is not None:
            if not reviewed:
                raise RuntimeError('Fixed scene has not been confirmed')
            if len(green)<5:
                print('CUBE OCCLUDED: using fixed anchor; no recapture needed',flush=True)
            elif shift>5 or max(green_std)>2:
                print(f'WARNING: green observation differs from fixed anchor ({shift:.2f}px); inspect scene; STOP if cube/camera moved',flush=True)
                debug(frames,overlays,detections,'Green differs; using operator-confirmed fixed scene')
'''+snap[end:]
    snap=replace_once(snap, '''        if anchor is not None:
            x,y=map(lambda v:int(round(v)),anchor)''','''        if candidate is not None:
            x,y=map(lambda v:int(round(v)),candidate)''')
    snap=replace_once(snap, '''cube_anchor=None if anchor is None else list(anchor),''','''cube_anchor=list(candidate),''')
    s=''.join(lines[:node.lineno-1])+snap+'\n'+''.join(lines[node.end_lineno:])
    # Retain compatibility with optional --cube-reference patch, but start fresh
    # by not passing it. Before any pair, confirm the fixed scene once.
    # Initial snapshot with external anchor would need explicit confirmation;
    # this patch's intended run starts from a fresh observed anchor.
    s=replace_once(s,"    initial=snapshot(robot,cap,args)","""    args.fixed_scene_confirmed=False
    if getattr(args,'cube_anchor',None) is not None:
        raise RuntimeError('Use a fresh run without --cube-reference for this patch')
    initial=snapshot(robot,cap,args)""")
    # Replace whichever previous assignment form exists; do not alter motor logic.
    old="    if getattr(args,'cube_anchor',None) is None:\n        args.cube_anchor=initial[0]['observed_cube']"
    if old not in s: old="    args.cube_anchor=initial[0]['observed_cube']"
    s=replace_once(s,old,"""    args.cube_anchor=initial[0]['cube_anchor']
    print('FIXED CUBE:',args.cube_anchor,flush=True)
    print('Initial image:',(root/'initial'/'overlay.png').resolve(),flush=True)
    if input('Verify cube center and fixed camera/cube for all 8 pairs. FIXED / STOP: ').strip().upper()!='FIXED':
        return
    args.fixed_scene_confirmed=True""")
    # Pair checks in existing vision patch already accept a verified fixed anchor
    # and reject missing approval when the green observation is uncertain.
    if "Unverified fixed cube observation" not in t or "Feature not calculated using anchor" not in t:
        raise ValueError('Expected keyboard06 pair implementation; no changes made')
    compile(s,'jacobian_keyboard_session.py','exec')
    return s


def main():
    p=Path('jacobian_keyboard_session.py'); q=Path('jacobian_independent.py')
    s=p.read_text(); t=q.read_text()
    try: updated=patch(s,t)
    except (ValueError,StopIteration) as e: raise SystemExit(str(e)+'; no files changed')
    backup=p.with_name(p.name+'.occlusion_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.bak')
    shutil.copy2(p,backup); p.write_text(updated)
    print('OCCLUSION PATCH SUCCESS; motor code unchanged')
    print('Backup:',backup)

if __name__=='__main__': main()
