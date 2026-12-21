"""양자화한 SmolVLA 로 로봇을 돌린다: lerobot-rollout 과 같은 인자 + 아래 3개.

  --recipe PATH|none   quantize_smolvla.py 가 만든 recipe JSON. none 이면 FP (float32).
                       export 로 저장한 폴더(또는 model_quant.pt)를 주면 양자화 없이 그 파일을 바로 불러옴
  --threads N          CPU 스레드 수 (기본 4)
  --latency-log PATH   행동 덩어리(chunk) 하나 만들 때마다 걸린 시간을 기록 (기본 latency_<recipe>.csv)

FP 도 이 스크립트로 돌려야 공정하다. 그냥 lerobot-rollout 은 CPU 에서 bfloat16 으로 돌아
약 6배 느리고, 양자화 모델과 조건이 달라진다.

예)
  python rollout_quant.py --recipe recipes/<이름>.json --threads 4 \
    --robot.type=so101_follower ... --policy.path=$CKPT ...   (나머지는 lerobot-rollout 과 동일)
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import torch
from quantize_smolvla import X86Int8Linear, Int8Embedding

def _pop_arg(name: str, default: str | None) -> str | None:
    """lerobot 파서가 모르는 인자를 sys.argv 에서 빼낸다 (--name X / --name=X 둘 다)."""
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            val = argv[i + 1]
            del argv[i : i + 2]
            return val
        if a.startswith(name + "="):
            del argv[i]
            return a.split("=", 1)[1]
    return default


def _time_chunks(policy, log_path: Path) -> None:
    """행동 덩어리 계산마다 걸린 시간(ms)을 CSV 에 남기고 화면에 찍는다.

    동기 rollout 은 select_action -> _get_action_chunk 로, RTC 는 predict_action_chunk 로 들어온다.
    _get_action_chunk 를 감싸면 두 경로 모두 잡힌다 (predict_action_chunk 도 내부에서 이걸 부름).
    """
    name = "_get_action_chunk" if hasattr(policy, "_get_action_chunk") else "predict_action_chunk"
    orig = getattr(policy, name)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("w", newline="")
    w = csv.writer(f)
    w.writerow(["call", "wall_time", "latency_ms"])
    state = {"n": 0}

    def timed(*a, **k):
        t0 = time.perf_counter()
        out = orig(*a, **k)
        ms = (time.perf_counter() - t0) * 1000
        state["n"] += 1
        w.writerow([state["n"], f"{time.time():.3f}", f"{ms:.1f}"])
        f.flush()
        print(f"[chunk {state['n']}] {ms:.0f} ms", flush=True)
        return out

    setattr(policy, name, timed)


def main() -> None:
    recipe_arg = _pop_arg("--recipe", None)
    threads = int(_pop_arg("--threads", "4"))
    log_arg = _pop_arg("--latency-log", None)
    if recipe_arg is None:
        sys.exit("--recipe 가 필요합니다 (FP 는 --recipe none)")
    torch.set_num_threads(threads)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import quantize_smolvla as Q
    import lerobot.rollout.context as ctx_mod
    from lerobot.scripts.lerobot_rollout import main as rollout_main

    rp = Path(recipe_arg)
    quant_file = rp if rp.suffix == ".pt" else (rp / Q.QUANT_FILE if rp.is_dir() else None)
    if quant_file is not None:
        recipe = Q.Recipe.load(quant_file.parent / "recipe.json")
    else:
        recipe = None if recipe_arg.lower() == "none" else Q.Recipe.load(recipe_arg)
    tag = "fp32" if recipe is None else recipe.name
    log_path = Path(log_arg or f"latency_{tag}.csv")
    orig_load = ctx_mod._load_pretrained_policy

    def load_and_quantize(policy_config):
        if quant_file is not None:  # 저장해 둔 양자화 모델을 그대로 사용
            policy = Q.load_quantized_file(quant_file)
            mb = Q.size_report(policy, recipe)["TOTAL"]["stored_mb"]
            print(f"[quant] 파일에서 불러옴: {quant_file} ({recipe.name}, 가중치 {mb:.0f} MB)", flush=True)
            _time_chunks(policy, log_path)
            return policy
        policy = orig_load(policy_config).to("cpu").eval()
        policy.float()  # CPU 에서 bfloat16 은 매우 느림. FP 기준도 float32 로 맞춘다
        if recipe is not None:
            n = len(Q.quantize_policy(policy, recipe))
            mb = Q.size_report(policy, recipe)["TOTAL"]["stored_mb"]
            print(f"[quant] {recipe.name}: Linear {n}개 양자화, 가중치 {mb:.0f} MB", flush=True)
        else:
            print(f"[quant] FP32, 가중치 {Q.size_report(policy)['TOTAL']['stored_mb']:.0f} MB", flush=True)
        _time_chunks(policy, log_path)
        return policy

    ctx_mod._load_pretrained_policy = load_and_quantize
    print(f"[quant] recipe={tag} threads={threads} latency_log={log_path}", flush=True)
    rollout_main()


if __name__ == "__main__":
    main()
