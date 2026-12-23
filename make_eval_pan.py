"""Create supervised 18-trial evaluator from existing eval_trials.py, no hardware access."""
from pathlib import Path
s=Path('eval_trials.py').read_text()
def replace(old,new):
    global s
    if s.count(old)!=1:
        raise RuntimeError(f'Expected one source block: {old!r}; no output written')
    s=s.replace(old,new,1)
replace('    plan = make_plan(a.seed)\n    if a.redo:', '    plan = [t for t in make_plan(a.seed) if t["kind"] == "single"]\n    if a.redo:')
replace('stdin=subprocess.DEVNULL, text=True', 'stdin=None, text=True')
replace('or "[quant]" in line:', 'or "[quant]" in line or "[PAN]" in line:')
replace('        elapsed, n_chunks, lat_med = run_robot(rollout_cmd(a, t["task"], dur, lat_log))', '        os.environ["PAN_COLOR"] = {"빨":"red","노":"yellow","초":"green"}[t["color"]]\n        os.environ["PAN_TRIAL"] = f"{a.label}_{t[\'trial_id\']}"\n        elapsed, n_chunks, lat_med = run_robot(rollout_cmd(a, t["task"], dur, lat_log))')
compile(s,'eval_pan.py','exec')
p=Path('eval_pan.py')
if p.exists():
    raise FileExistsError('eval_pan.py already exists; no overwrite')
p.write_text(s)
print('eval_pan.py READY')
