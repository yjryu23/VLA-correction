"""시각 보정 준비용 복사본 (baseline/shadow 기록만 지원; active correction 없음).

SO-101 정책 정량 평가: 시험을 순서대로 안내하고, 로봇을 돌리고, 결과를 CSV 로 남긴다.

시험 구성 (모든 모델에 같은 순서로)
  단일 시험 18회 : {Pick, Give} × {왼, 중, 오} × {빨, 노, 초}
  연속 시험  3회 : "Give me the cube" 한 번으로 오 -> 중 -> 왼 세 번 건네기, 색마다 1회

사용법
  python eval_trials.py run --label fp32 --recipe none --ckpt $CKPT        # 시험 진행 (이어하기 지원)
  python eval_trials.py run --label fp32 ... --redo S07                    # 특정 시험만 다시
  python eval_trials.py plan                                               # 시험 순서만 보기
  python eval_trials.py summary results/*.csv                              # 결과 요약·비교

시험 중 Ctrl+C: 그 시험의 로봇 실행만 끝내고 결과 입력으로 넘어간다 (성공 판정이 나면 눌러도 됨).
하드웨어 실행 전 종료·토크 해제 시의 동작과 안전한 정지 절차를 현장에서 검증할 것.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

TASKS = {"pick": "Pick up the cube", "give": "Give me the cube"}
POS = ["왼", "중", "오"]
COLORS = ["빨", "노", "초"]
# 단계: 가장 멀리 간 단계 번호를 입력. 마지막 단계 = 성공
STAGES = {
    "pick": ["실패(접근 못함)", "접근", "파지", "들기(성공)"],
    "give": ["실패(접근 못함)", "접근", "파지", "들기", "건넴(성공)"],
}
FIELDS = ["trial_id", "kind", "task", "color", "position", "stage", "max_stage", "success",
          "anomaly", "note", "elapsed_s", "n_chunks", "lat_med_ms", "label", "recipe", "inference", "ckpt", "timestamp", "visual_mode", "shadow_log"]


def make_plan(seed: int = 0) -> list[dict]:
    single = [dict(kind="single", task=t, color=c, position=p)
              for t in TASKS for p in POS for c in COLORS]
    random.Random(seed).shuffle(single)  # 모델마다 같은 순서 (seed 고정)
    plan = [dict(trial_id=f"S{i + 1:02d}", **s) for i, s in enumerate(single)]
    plan += [dict(trial_id=f"C{i + 1}", kind="cont", task="give", color=c, position="오>중>왼")
             for i, c in enumerate(COLORS)]
    return plan


def shadow_log_path(lat_log: Path) -> Path:
    return lat_log.parent.parent / "shadow" / f"{lat_log.stem}.csv"


def rollout_cmd(a, task: str, duration: int, lat_log: Path, color: str) -> list[str]:
    rename = '{"observation.images.top":"observation.images.camera1","observation.images.wrist":"observation.images.camera2"}'
    strategy = ["--strategy.type=base"]
    if a.visual_mode == "shadow":
        target = {"빨": "red", "노": "yellow", "초": "green"}[color]
        strategy = ["--strategy.type=visual_observer",
                    f"--strategy.target_color={target}", f"--strategy.camera_key={a.camera_key}",
                    f"--strategy.color_order={a.camera_order}",
                    f"--strategy.sample_interval_s={a.shadow_interval}",
                    f"--strategy.shadow_log={shadow_log_path(lat_log)}"]
    return ([sys.executable, a.rollout, "--recipe", a.recipe, "--threads", str(a.threads),
             "--latency-log", str(lat_log)] + strategy
            + [f"--policy.path={a.ckpt}", f"--policy.n_action_steps={a.n_action_steps}",
               f"--rename_map={rename}", "--robot.type=so101_follower",
               f"--robot.port={a.follower}", f"--robot.id={a.follower_id}",
               f"--robot.cameras={a.cams}", f"--task={TASKS[task]}",
               f"--duration={duration}", "--fps=30"]
            + (["--inference.type=rtc", f"--inference.rtc.execution_horizon={a.execution_horizon}",
                f"--inference.rtc.max_guidance_weight={a.max_guidance_weight}"] if a.rtc else [])
            + a.extra)


def run_robot(cmd: list[str]) -> tuple[float | None, int, float | None]:
    """로봇 실행. 첫 행동 덩어리부터 끝날 때까지의 시간, 덩어리 수, 덩어리 계산 시간 중앙값을 돌려준다."""
    chunk_re = re.compile(r"\[chunk (\d+)\] (\d+) ms")
    t_first, lats = None, []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, bufsize=1,
                         start_new_session=True)  # Ctrl+C 는 이 스크립트가 받아서 자식에게 전달
    try:
        for line in p.stdout:
            m = chunk_re.search(line)
            if m:
                t_first = t_first or time.time()
                lats.append(int(m.group(2)))
            if m or "Error" in line or "error" in line or "[quant]" in line or "[visual-shadow]" in line:
                print("   " + line.rstrip(), flush=True)
        p.wait()
    except KeyboardInterrupt:
        print("\n   (Ctrl+C) 로봇 실행 종료 중...", flush=True)
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    t_end = time.time()
    elapsed = round(t_end - t_first, 1) if t_first else None
    lat_med = sorted(lats)[len(lats) // 2] if lats else None
    if p.returncode not in (0, None, -2, 130) and not lats:
        print(f"   !! 로봇 실행이 비정상 종료 (code {p.returncode}). 위 에러를 확인하세요.")
    return elapsed, len(lats), lat_med


def ask_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        s = input(prompt).strip()
        if s.isdigit() and lo <= int(s) <= hi:
            return int(s)
        print(f"   {lo}~{hi} 사이 숫자로 입력")


def ask_result(kind: str, task: str) -> dict:
    names = STAGES[task]
    menu = "  ".join(f"{i}={n}" for i, n in enumerate(names))
    if kind == "single":
        st = ask_int(f"   도달 단계 [{menu}]: ", 0, len(names) - 1)
        stage, success = str(st), int(st == len(names) - 1)
    else:  # 연속: 위치마다 단계
        sts = [ask_int(f"   {p} 위치 도달 단계 [{menu}]: ", 0, len(names) - 1) for p in ("오", "중", "왼")]
        stage = "/".join(map(str, sts))
        success = sum(s == len(names) - 1 for s in sts)  # 성공한 건네기 수 (0~3)
    anomaly = input("   이상 동작? (튐·허공 맴돌기·충돌 등, y/N): ").strip().lower() == "y"
    note = input("   메모 (없으면 Enter): ").strip()
    return dict(stage=stage, max_stage=len(names) - 1, success=success, anomaly=int(anomaly), note=note)


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def cmd_plan(a) -> None:
    for t in make_plan(a.seed):
        extra = "  (한 명령으로 오→중→왼)" if t["kind"] == "cont" else ""
        print(f"{t['trial_id']}  {TASKS[t['task']]:<18} {t['color']} / {t['position']}{extra}")


def cmd_run(a) -> None:
    if not a.ckpt:
        sys.exit("--ckpt 필요 (또는 환경변수 CKPT)")
    out = Path(a.out_dir) / f"{a.label}.csv"
    rows = load_rows(out)
    if rows and any(r.get("visual_mode") != a.visual_mode for r in rows):
        sys.exit("Result file contains a different visual mode; choose a new label")
    done = {r["trial_id"] for r in rows}
    plan = make_plan(a.seed)
    if a.redo:
        redo = set(a.redo)
        rows = [r for r in rows if r["trial_id"] not in redo]
        done -= redo
        plan = [t for t in plan if t["trial_id"] in redo]
    todo = [t for t in plan if t["trial_id"] not in done]
    print(f"[{a.label}] recipe={a.recipe}  inference={'rtc' if a.rtc else 'sync'}  결과: {out}  남은 시험 {len(todo)}/{len(plan)}")
    if a.dry_run and todo:
        t = todo[0]
        lat_log = Path(a.out_dir) / "latency" / f"{a.label}_{t['trial_id']}.csv"
        print(shlex.join(rollout_cmd(a, t["task"], a.cont_s if t["kind"] == "cont" else a.single_s, lat_log, t["color"])))
        return
    for k, t in enumerate(todo, 1):
        cont = t["kind"] == "cont"
        print("\n" + "=" * 64)
        print(f"[{k}/{len(todo)}] {t['trial_id']}  명령: \"{TASKS[t['task']]}\"")
        if cont:
            print(f"  {t['color']} 큐브를 '오' 위치에 놓기. 건네받으면 '중', 그다음 '왼'에 다시 놓아 주기.")
            print("  명령은 한 번만 — 중간에 다시 실행하지 않음")
        else:
            print(f"  {t['color']} 큐브를 '{t['position']}' 위치에 놓기. 로봇은 시작 자세.")
        key = input("  준비되면 Enter (이 시험 건너뛰기 s, 평가 중단 q): ").strip().lower()
        if key == "q":
            break
        if key == "s":
            continue
        lat_log = Path(a.out_dir) / "latency" / f"{a.label}_{t['trial_id']}.csv"
        dur = a.cont_s if cont else a.single_s
        if a.visual_mode == "shadow" and shadow_log_path(lat_log).exists():
            sys.exit(f"Prior shadow log exists: {shadow_log_path(lat_log)}; use a new label")
        elapsed, n_chunks, lat_med = run_robot(rollout_cmd(a, t["task"], dur, lat_log, t["color"]))
        print(f"  실행 시간 {elapsed}s, 행동 덩어리 {n_chunks}개, 덩어리 계산 중앙값 {lat_med}ms")
        res = ask_result(t["kind"], t["task"])
        rows.append(dict(**t, **res, elapsed_s=elapsed, n_chunks=n_chunks, lat_med_ms=lat_med,
                         label=a.label, recipe=a.recipe, inference="rtc" if a.rtc else "sync", ckpt=a.ckpt,
                         timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), visual_mode=a.visual_mode,
                         shadow_log=str(shadow_log_path(lat_log)) if a.visual_mode == "shadow" else ""))
        rows.sort(key=lambda r: (r["trial_id"][0] != "S", r["trial_id"]))
        save_rows(out, rows)
        print(f"  저장됨 ({len(rows)}개)")
    print("\n요약:")
    summarize([out])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, 95%CI {100 * lo:.0f}~{100 * hi:.0f}%)"


def summarize(paths: list[Path]) -> None:
    for path in paths:
        rows = load_rows(Path(path))
        if not rows:
            print(f"{path}: 결과 없음")
            continue
        single = [r for r in rows if r["kind"] == "single"]
        cont = [r for r in rows if r["kind"] == "cont"]
        print(f"\n### {rows[0]['label']}  (recipe={rows[0]['recipe']}, inference={rows[0].get('inference') or 'sync'}, {path})")
        ok = sum(int(r["success"]) for r in single)
        print(f"단일 시험 성공: {rate(ok, len(single))}")
        for key, vals in (("task", list(TASKS)), ("position", POS), ("color", COLORS)):
            parts = []
            for v in vals:
                sub = [r for r in single if r[key] == v]
                parts.append(f"{v} {sum(int(r['success']) for r in sub)}/{len(sub)}")
            print(f"  {key:<8}: " + "   ".join(parts))
        for task in TASKS:
            sub = [r for r in single if r["task"] == task]
            if sub:
                names = STAGES[task]
                funnel = [sum(int(r["stage"]) >= i for r in sub) for i in range(1, len(names))]
                print(f"  {task} 단계별 도달: " + " → ".join(f"{names[i]} {f}/{len(sub)}" for i, f in zip(range(1, len(names)), funnel)))
        if cont:
            gives = sum(int(r["success"]) for r in cont)
            full = sum(int(r["success"]) == 3 for r in cont)
            print(f"연속 시험: 건네기 {rate(gives, 3 * len(cont))}, 3번 모두 성공 {full}/{len(cont)}회  "
                  f"[{', '.join(r['color'] + ':' + r['stage'] for r in cont)}]")
        anom = sum(int(r["anomaly"]) for r in rows)
        print(f"이상 동작: {anom}/{len(rows)}회")
        el = sorted(float(r["elapsed_s"]) for r in single if r["success"] == "1" and r["elapsed_s"])
        if el:
            print(f"성공 시 실행 시간 중앙값: {el[len(el) // 2]:.1f}s  (Ctrl+C 로 성공 시점에 끊은 경우에만 의미)")
        lat = sorted(float(r["lat_med_ms"]) for r in rows if r["lat_med_ms"])
        if lat:
            print(f"덩어리 계산 시간 중앙값: {lat[len(lat) // 2]:.0f}ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("plan")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_plan)

    sp = sub.add_parser("run")
    sp.add_argument("--label", required=True, help="결과 파일 이름 (예: fp32, speed, accuracy)")
    sp.add_argument("--recipe", default="none", help="none(FP32) 또는 recipe JSON 경로")
    sp.add_argument("--ckpt", default=os.environ.get("CKPT"))
    sp.add_argument("--follower", default=os.environ.get("FOLLOWER", "/dev/so101_follower"))
    sp.add_argument("--follower-id", default=os.environ.get("FOLLOWER_ID", "my_follower"))
    sp.add_argument("--cams", default=os.environ.get("CAMS"))
    sp.add_argument("--rollout", default=str(Path(__file__).with_name("rollout_quant_visual.py")))
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--n-action-steps", type=int, default=50)
    sp.add_argument("--single-s", type=int, default=60, help="단일 시험 최대 시간(초)")
    sp.add_argument("--cont-s", type=int, default=180, help="연속 시험 최대 시간(초)")
    sp.add_argument("--rtc", action="store_true", help="RTC 비동기 추론 (A의 GPU 실행과 같은 방식)")
    sp.add_argument("--execution-horizon", type=int, default=25)
    sp.add_argument("--max-guidance-weight", type=float, default=10.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out-dir", default="correction_outputs/visual_eval")
    sp.add_argument("--visual-mode", choices=["baseline", "shadow"], default="baseline")
    sp.add_argument("--camera-key", default="")
    sp.add_argument("--camera-order", choices=["RGB", "BGR"])
    sp.add_argument("--shadow-interval", type=float, default=0.25)
    sp.add_argument("--redo", nargs="*", default=[], help="다시 할 시험 번호 (예: S03 C2)")
    sp.add_argument("--dry-run", action="store_true", help="첫 시험의 로봇 명령만 출력")
    sp.add_argument("--allow-hardware-rollout", action="store_true", help="장비 검증 후에만 실제 실행을 허용")
    sp.add_argument("extra", nargs="*", help="-- 뒤에 lerobot-rollout 추가 인자")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("summary")
    sp.add_argument("files", nargs="+")
    sp.set_defaults(fn=lambda a: summarize([Path(f) for f in a.files]))

    a = ap.parse_args()
    if a.cmd == "run" and not a.cams:
        sys.exit("카메라 설정이 없습니다: export CAMS='...' 후 실행하거나 --cams 지정")
    if a.cmd == "run" and not a.dry_run and not a.allow_hardware_rollout:
        sys.exit("Offline default: use --dry-run. Hardware rollout requires explicit authorization after validation.")
    if a.cmd == "run" and a.visual_mode == "shadow":
        if a.rtc or any(x.startswith(("--strategy.", "--inference.")) for x in a.extra):
            sys.exit("Initial shadow evaluation supports synchronous inference only")
        if not a.camera_key or not a.camera_order:
            sys.exit("Specify the real raw camera key and color order (RGB/BGR)")
        if not math.isfinite(a.shadow_interval) or a.shadow_interval <= 0:
            sys.exit("--shadow-interval must be positive and finite")
    a.fn(a)


if __name__ == "__main__":
    main()
