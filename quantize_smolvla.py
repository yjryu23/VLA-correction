"""SmolVLA post-training quantization (weight-only) — B 파트.

사전학습 체크포인트(lerobot/smolvla_base)로 먼저 돌려 보고, A의 FP 체크포인트가 오면
--ckpt 경로만 바꿔서 그대로 재사용한다.

  python quantize_smolvla.py inspect --ckpt lerobot/smolvla_base
  python quantize_smolvla.py bench   --ckpt lerobot/smolvla_base --bits 8 --targets vision text expert
  python quantize_smolvla.py bench   --ckpt lerobot/smolvla_base --bits 8 --act-bits 8 --backend x86
  python quantize_smolvla.py sweep   --ckpt lerobot/smolvla_base --out results.csv
  python quantize_smolvla.py calib   --dataset user/so101_cubes --n 64 --exclude-episodes 45 46 47 48 49

C, D에게 넘길 때는 가중치 파일이 아니라 "FP 체크포인트 + recipe(JSON)"를 넘긴다.
    policy = load_quantized("outputs/fp_ckpt", "recipes/w4_expert.json", device="cuda")

lerobot 0.7.0 / torchao 0.18 기준으로 작성.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

# ----------------------------------------------------------------------------
# 1. 양자화 대상 그룹 (SmolVLAPolicy 기준 모듈 경로)
# ----------------------------------------------------------------------------
_VLM = "model.vlm_with_expert.vlm.model"
COMPONENTS: dict[str, tuple[str, ...]] = {
    "vision": (f"{_VLM}.vision_model",),  # SigLIP 비전 인코더
    "connector": (f"{_VLM}.connector",),  # 비전 토큰 -> 언어 임베딩 projection
    "text": (f"{_VLM}.text_model",),  # SmolLM2 언어 백본 (앞 16개 층만 사용)
    "expert": ("model.vlm_with_expert.lm_expert",),  # action expert (flow matching)
    "heads": (  # state/action 입출력 projection. 작고 민감해서 기본 제외
        "model.state_proj",
        "model.action_in_proj",
        "model.action_out_proj",
        "model.action_time_mlp_in",
        "model.action_time_mlp_out",
    ),
}
DEFAULT_TARGETS = ("vision", "text", "expert")
LM_HEAD_PATH = "model.vlm_with_expert.vlm.lm_head"  # 텍스트 생성용 출력층. SmolVLA 추론에는 쓰이지 않음
EMBED_PATH = f"{_VLM}.text_model.embed_tokens"  # 언어 토큰 임베딩


@dataclass
class Recipe:
    bits: int = 8  # 8 | 4 | 0(=FP, 양자화 안 함)
    targets: tuple[str, ...] = DEFAULT_TARGETS
    act_bits: int = 0  # 0 = weight-only | 8 = activation도 8bit (dynamic, calibration 불필요)
    # "torchao": 실제 정수 저장 | "fake": quant-dequant, 정확도 실험용
    # "x86": PyTorch 내장 int8 커널(CPU 전용, W8A8 전용) — CPU에서 실제로 빨라지는 경로
    backend: str = "torchao"
    group_size: int = 32  # 4bit에서 scale을 공유하는 입력 채널 수
    skip: tuple[str, ...] = field(default_factory=tuple)  # 이 문자열이 이름에 있으면 제외
    # 혼합 구성: targets와 별도로 weight-only 8bit(torchao)를 추가 적용할 그룹
    w8_targets: tuple[str, ...] = field(default_factory=tuple)
    # float32 로 남은 부분 줄이기
    drop_lm_head: bool = False  # 추론에 안 쓰는 lm_head 삭제
    embed_bits: int = 0  # 8 이면 토큰 임베딩을 int8 로 저장

    @property
    def name(self) -> str:
        if self.bits == 0:
            return "fp"
        tag = f"w{self.bits}" + (f"a{self.act_bits}" if self.act_bits else "")
        tag += "-x86" if self.backend == "x86" else ""
        tag += "_" + "+".join(self.targets)
        tag += "__w8_" + "+".join(self.w8_targets) if self.w8_targets else ""
        tag += "__nolmhead" if self.drop_lm_head else ""
        tag += f"__emb{self.embed_bits}" if self.embed_bits else ""
        return tag

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Recipe":
        d = json.loads(Path(path).read_text())
        tup = {k: tuple(d.get(k, ())) for k in ("targets", "skip", "w8_targets")}
        return cls(**{**d, **tup})


def component_of(fqn: str) -> str | None:
    for comp, prefixes in COMPONENTS.items():
        if any(fqn == p or fqn.startswith(p + ".") for p in prefixes):
            return comp
    return None


def target_linears(policy: nn.Module, recipe: Recipe) -> dict[str, nn.Linear]:
    """recipe가 지정한 그룹에 속하는 nn.Linear만 고른다."""
    out = {}
    for fqn, mod in policy.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if component_of(fqn) in recipe.targets and not any(s in fqn for s in recipe.skip):
            out[fqn] = mod
    return out


# ----------------------------------------------------------------------------
# 2. 양자화
# ----------------------------------------------------------------------------
@torch.no_grad()
def _fake_quant_(linear: nn.Linear, bits: int, group_size: int) -> None:
    """대칭 RTN quantize->dequantize를 제자리에서 적용한다.

    8bit: 출력 채널별 scale / 4bit: (출력 채널, 입력 group_size)별 scale.
    dtype과 크기는 그대로라 메모리·속도 이득은 없고, 정확도 영향만 재현한다.
    """
    w = linear.weight
    wf = w.detach().float()
    qmax = 2 ** (bits - 1) - 1
    out_f, in_f = wf.shape
    grouped = bits <= 4 and in_f % group_size == 0
    v = wf.reshape(out_f, in_f // group_size, group_size) if grouped else wf.unsqueeze(1)
    scale = (v.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-8)
    q = (v / scale).round().clamp_(-qmax - 1, qmax)
    w.copy_((q * scale).reshape(out_f, in_f).to(w.dtype))


class X86Int8Linear(nn.Module):
    """PyTorch 내장 dynamic int8 Linear(VNNI 등 실제 int8 커널 사용)를 감싼 모듈.

    SmolVLA forward가 `q_proj.weight.dtype`을 읽기 때문에, 원래 dtype을 가진
    빈 `weight` 버퍼를 달아 둔다. weight는 출력 채널별 int8, activation은
    입력마다 범위를 구해 uint8로 양자화한다.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

        dtype = linear.weight.dtype
        wrapped = nn.Sequential(linear.float())
        self.q = quantize_dynamic(wrapped, qconfig_spec={nn.Linear: per_channel_dynamic_qconfig})[0]
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(x.float()).to(x.dtype)

    def stored_bytes(self) -> tuple[int, int]:
        """(파라미터 수, 저장 바이트): int8 weight + 채널별 scale(float32 가정) + bias."""
        w, b = self.q.weight(), self.q.bias()
        n_bias = 0 if b is None else b.numel()
        return w.numel() + n_bias, w.numel() + self.out_features * 4 + n_bias * 4


class Int8Embedding(nn.Module):
    """토큰 임베딩을 행(토큰)별 scale 의 int8 로 저장하고, 찾을 때만 원래 dtype 으로 복원한다."""

    def __init__(self, emb: nn.Embedding):
        super().__init__()
        w = emb.weight.detach().float()
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
        self.register_buffer("qweight", torch.round(w / scale).clamp_(-128, 127).to(torch.int8))
        self.register_buffer("scale", scale.to(torch.float16))
        self.dtype = emb.weight.dtype
        self.num_embeddings, self.embedding_dim = emb.num_embeddings, emb.embedding_dim
        self.padding_idx = emb.padding_idx
        # 다른 코드가 embed_tokens.weight.dtype 을 읽어도 깨지지 않게 빈 버퍼를 둔다 (X86Int8Linear 와 같은 방식)
        self.register_buffer("weight", torch.empty(0, dtype=emb.weight.dtype), persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return (self.qweight[idx].to(torch.float32) * self.scale[idx].to(torch.float32)).to(self.dtype)

    def stored_bytes(self) -> tuple[int, int]:
        return self.qweight.numel(), self.qweight.numel() + self.scale.numel() * 2


def _set_module(root: nn.Module, fqn: str, new: nn.Module) -> None:
    parent_name, _, child = fqn.rpartition(".")
    setattr(root.get_submodule(parent_name) if parent_name else root, child, new)


def quantize_policy(policy: nn.Module, recipe: Recipe) -> dict[str, nn.Linear]:
    """policy를 제자리에서 양자화한다. device로 옮긴 뒤(.to(device)) 호출할 것."""
    if recipe.bits == 0:
        return {}
    if recipe.bits not in (4, 8):
        raise ValueError("bits는 0, 4, 8 중 하나")
    if set(recipe.targets) & set(recipe.w8_targets):
        raise ValueError("targets와 w8_targets가 겹침")
    unknown = (set(recipe.targets) | set(recipe.w8_targets)) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"알 수 없는 target: {unknown} (가능: {list(COMPONENTS)})")

    if recipe.act_bits not in (0, 8) or (recipe.act_bits and recipe.bits != 8):
        raise ValueError("activation 양자화는 W8A8(bits=8, act_bits=8)만 지원")
    if recipe.act_bits and recipe.backend == "fake":
        raise ValueError("fake backend는 weight-only만 지원")
    if recipe.backend == "x86" and not recipe.act_bits:
        raise ValueError("x86 backend는 W8A8 전용 (--act-bits 8)")

    targets = target_linears(policy, recipe)
    if not targets:
        raise RuntimeError("양자화 대상 Linear가 없음 — inspect로 모듈 경로를 확인할 것")

    if recipe.backend == "x86":
        if next(policy.parameters()).device.type != "cpu":
            raise ValueError("x86 backend는 CPU 전용")
        import warnings

        with warnings.catch_warnings():  # torch.ao.quantization deprecation 안내 숨김
            warnings.simplefilter("ignore")
            for fqn, lin in targets.items():
                _set_module(policy, fqn, X86Int8Linear(lin))
    elif recipe.backend == "fake":
        for lin in targets.values():
            _fake_quant_(lin, recipe.bits, recipe.group_size)
    elif recipe.backend == "torchao":
        from torchao.quantization import (
            Int8DynamicActivationInt8WeightConfig,
            Int8WeightOnlyConfig,
            IntxWeightOnlyConfig,
            quantize_,
        )
        from torchao.quantization.granularity import PerAxis, PerGroup

        ids = {id(m) for m in targets.values()}
        if recipe.act_bits:
            cfg = Int8DynamicActivationInt8WeightConfig()
            quantize_(policy, cfg, filter_fn=lambda m, *_: id(m) in ids)
        elif recipe.bits == 8:
            quantize_(policy, Int8WeightOnlyConfig(), filter_fn=lambda m, *_: id(m) in ids)
        else:
            # in_features가 group_size로 안 나눠지는 층은 채널별 scale로 처리
            ok = {id(m) for m in targets.values() if m.in_features % recipe.group_size == 0}
            for id_set, gran in ((ok, PerGroup(recipe.group_size)), (ids - ok, PerAxis(0))):
                if id_set:
                    cfg = IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=gran)
                    quantize_(policy, cfg, filter_fn=lambda m, *_, s=id_set: id(m) in s)
    else:
        raise ValueError(f"backend: {recipe.backend}")

    if recipe.w8_targets:  # 혼합 구성: 나머지 그룹에 weight-only 8bit 추가
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        extra = target_linears(policy, Recipe(8, recipe.w8_targets, skip=recipe.skip))
        extra_ids = {id(m) for m in extra.values()}
        quantize_(policy, Int8WeightOnlyConfig(), filter_fn=lambda m, *_: id(m) in extra_ids)
        targets = {**targets, **extra}

    if recipe.drop_lm_head:
        try:
            head = policy.get_submodule(LM_HEAD_PATH)
            emb_w = getattr(policy.get_submodule(EMBED_PATH), "weight", None)
            if isinstance(head, nn.Linear) and emb_w is not None and head.weight is emb_w:
                print("lm_head 가 토큰 임베딩과 weight 를 공유함 — 삭제해도 임베딩 크기만큼은 남음")
            _set_module(policy, LM_HEAD_PATH, nn.Identity())
        except AttributeError:
            print("lm_head 없음 (이미 없거나 경로가 다름) — 건너뜀")
    if recipe.embed_bits == 8:
        emb = policy.get_submodule(EMBED_PATH)
        if isinstance(emb, nn.Embedding):
            _set_module(policy, EMBED_PATH, Int8Embedding(emb))
    elif recipe.embed_bits:
        raise ValueError("embed_bits 는 0 또는 8")
    return targets


def load_policy(ckpt: str, device: str):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()
    if device == "cpu":
        # bfloat16 연산은 AVX512-BF16/AMX가 없는 CPU에서 매우 느리다 (실측 약 6배).
        policy.float()
    return policy


def load_quantized(ckpt: str, recipe: Recipe | str | Path, device: str = "cuda"):
    """C, D가 쓰는 진입점: FP 체크포인트를 읽고 recipe대로 양자화해서 돌려준다."""
    if not isinstance(recipe, Recipe):
        recipe = Recipe.load(recipe)
    policy = load_policy(ckpt, device)
    quantize_policy(policy, recipe)
    return policy


QUANT_FILE = "model_quant.pt"


def export_quantized(policy: nn.Module, recipe: Recipe, ckpt: str, out: str | Path) -> Path:
    """양자화를 마친 정책을 파일로 저장한다. 설정·전처리 파일도 같이 복사해 이 폴더 하나로 실행할 수 있게 한다.

    model_quant.pt 는 모듈 전체(torch.save(policy))라서, 불러올 때 이 스크립트(quantize_smolvla.py)가
    import 가능해야 한다 (X86Int8Linear, Int8Embedding 클래스 정의 때문).
    """
    import json
    import shutil

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(ckpt)
    for f in src.iterdir():  # config.json, train_config.json, 전처리/후처리 파일 등. FP 가중치는 제외
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, out / f.name)
    policy.eval()
    policy.reset()
    try:
        torch.save(policy, out / QUANT_FILE)
    except Exception as e:  # torchao weight-only 텐서는 모듈 통째 저장이 안 됨
        (out / QUANT_FILE).unlink(missing_ok=True)
        raise RuntimeError(
            f"이 recipe({recipe.name})는 모듈 파일로 저장할 수 없습니다 ({type(e).__name__}). "
            "x86 백엔드(W8A8) recipe 는 저장 가능. torchao weight-only 는 원본 체크포인트 + recipe 로 실행하세요."
        ) from e
    recipe.save(out / "recipe.json")
    rep = size_report(policy, recipe)
    info = {
        "source_ckpt": str(src.resolve()),
        "recipe": recipe.name,
        "weights_stored_mb": round(rep["TOTAL"]["stored_mb"], 1),
        "file_mb": round((out / QUANT_FILE).stat().st_size / 2**20, 1),
        "torch": torch.__version__,
        "load": "import quantize_smolvla as Q; policy = Q.load_quantized_file('<이 폴더>')",
    }
    (out / "quant_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return out / QUANT_FILE


def load_quantized_file(path: str | Path, device: str = "cpu"):
    """export 로 저장한 양자화 정책을 불러온다 (폴더 또는 model_quant.pt 경로). 양자화 과정 없이 바로 사용."""
    p = Path(path)
    if p.is_dir():
        p = p / QUANT_FILE
    policy = torch.load(p, map_location=device, weights_only=False)
    return policy.eval()


# ----------------------------------------------------------------------------
# 3. 크기 리포트
# ----------------------------------------------------------------------------
def _stored_bytes(t: torch.Tensor) -> int:
    """torchao 양자화 텐서면 내부 텐서(qdata, scale, ...) 합, 아니면 그대로."""
    names = getattr(t, "tensor_data_names", None)
    if names:
        extra = getattr(t, "optional_tensor_data_names", [])
        parts = [getattr(t, n, None) for n in [*names, *extra]]
        return sum(p.numel() * p.element_size() for p in parts if isinstance(p, torch.Tensor))
    return t.numel() * t.element_size()


def size_report(policy: nn.Module, recipe: Recipe | None = None) -> dict[str, dict[str, float]]:
    """그룹별 파라미터 수, 실제 저장 크기(MB), 이상적 크기(MB).

    ideal_mb: 양자화된 Linear weight를 정확히 bits 비트로 pack했다고 가정한 값
    (scale은 16bit로 계산). torchao의 int4는 int8 한 칸에 저장되므로
    stored_mb는 8bit와 같게 나오고, 4bit의 실질 크기는 ideal_mb로 본다.
    """
    recipe = recipe or Recipe(bits=0)
    q_ids = {id(m.weight) for m in target_linears(policy, recipe).values()} if recipe.bits else set()
    rep: dict[str, dict[str, float]] = {}
    seen: set[int] = set()
    for fqn, p in policy.named_parameters():
        if id(p) in seen:  # weight tying 중복 방지
            continue
        seen.add(id(p))
        comp = component_of(fqn) or "other"
        r = rep.setdefault(comp, {"params_m": 0.0, "stored_mb": 0.0, "ideal_mb": 0.0})
        stored = _stored_bytes(p)
        ideal = stored
        if id(p) in q_ids:
            out_f, in_f = p.shape
            grouped = recipe.bits <= 4 and in_f % recipe.group_size == 0
            n_scale = out_f * (in_f // recipe.group_size if grouped else 1)
            ideal = p.numel() * recipe.bits / 8 + n_scale * 2
        r["params_m"] += p.numel() / 1e6
        r["stored_mb"] += stored / 2**20
        r["ideal_mb"] += ideal / 2**20
    for fqn, mod in policy.named_modules():  # x86 backend: packed weight는 parameter로 안 잡힘
        if hasattr(mod, "stored_bytes") and isinstance(mod, (X86Int8Linear, Int8Embedding)):
            n, nbytes = mod.stored_bytes()
            r = rep.setdefault(component_of(fqn) or "other", {"params_m": 0.0, "stored_mb": 0.0, "ideal_mb": 0.0})
            r["params_m"] += n / 1e6
            r["stored_mb"] += nbytes / 2**20
            r["ideal_mb"] += nbytes / 2**20
    rep["TOTAL"] = {k: sum(v[k] for v in rep.values()) for k in ("params_m", "stored_mb", "ideal_mb")}
    return rep


def print_size(rep: dict[str, dict[str, float]]) -> None:
    print(f"{'component':<10}{'params(M)':>11}{'stored(MB)':>12}{'ideal(MB)':>11}")
    for k, v in rep.items():
        print(f"{k:<10}{v['params_m']:>11.1f}{v['stored_mb']:>12.1f}{v['ideal_mb']:>11.1f}")


# ----------------------------------------------------------------------------
# 4. 입력 배치: 더미(지연시간용) / 실제 데이터(행동 오차용)
# ----------------------------------------------------------------------------
def dummy_batch(policy, device: str, seed: int = 0, n_tokens: int = 48) -> dict[str, torch.Tensor]:
    """policy.config의 입력 정의에 맞춘 난수 배치. 지연시간·메모리 측정 전용."""
    g = torch.Generator().manual_seed(seed)
    cfg = policy.config
    batch = {}
    for key, ft in cfg.image_features.items():
        batch[key] = torch.rand(1, *ft.shape, generator=g)
    batch["observation.state"] = torch.randn(1, cfg.robot_state_feature.shape[0], generator=g)
    vocab = policy.model.vlm_with_expert.config.text_config.vocab_size
    batch["observation.language.tokens"] = torch.randint(0, vocab, (1, n_tokens), generator=g)
    batch["observation.language.attention_mask"] = torch.ones(1, n_tokens, dtype=torch.bool)
    return {k: v.to(device) for k, v in batch.items()}


def select_calib_indices(
    ds, n: int, episodes: list[int] | None = None, exclude: list[int] | None = None, seed: int = 0
) -> dict:
    """에피소드·task에 고르게 퍼지도록 프레임 인덱스 n개를 고른다.

    - task(색깔 지시문)별로 프레임 수를 균등 배분하고, task 안에서는 에피소드에 균등 배분
    - 에피소드 안에서는 처음부터 끝까지 같은 간격으로 뽑아 접근·집기·이동·놓기 구간이 모두 포함되게 함
    """
    import random

    rng = random.Random(seed)
    eps = [e for e in ds.meta.episodes if (episodes is None or e["episode_index"] in episodes)]
    eps = [e for e in eps if e["episode_index"] not in (exclude or [])]
    if not eps:
        raise ValueError("조건에 맞는 에피소드가 없음")
    by_task: dict[str, list[dict]] = {}
    for e in eps:
        by_task.setdefault(" | ".join(e["tasks"]), []).append(e)

    def split(total: int, k: int) -> list[int]:  # total을 k개로 최대한 균등하게
        return [total // k + (i < total % k) for i in range(k)]

    indices, per_task = [], {}
    for (task, task_eps), n_task in zip(sorted(by_task.items()), split(n, len(by_task))):
        rng.shuffle(task_eps)
        picked = 0
        for e, k in zip(task_eps, split(n_task, len(task_eps))):
            k = min(k, e["length"])
            if k == 0:
                continue
            step = e["length"] / k
            off = rng.random() * step
            frames = sorted({min(int(off + j * step), e["length"] - 1) for j in range(k)})
            indices += [e["dataset_from_index"] + f for f in frames]
            picked += len(frames)
        per_task[task] = picked
    return {
        "n": len(indices),
        "seed": seed,
        "episodes": sorted(e["episode_index"] for e in eps),
        "per_task": per_task,
        "indices": sorted(indices),
    }


def resolve_rename_map(ckpt: str, arg: str | None) -> dict:
    """카메라 이름 연결. 'auto'면 체크포인트의 train_config.json 에서 학습 때 쓴 값을 읽는다.

    예) {"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}
    """
    if arg and arg != "auto":
        return json.loads(arg)
    p = Path(ckpt).expanduser() / "train_config.json"
    if p.exists():
        return json.loads(p.read_text()).get("rename_map") or {}
    return {}


def dataset_batches(
    ckpt: str, policy, repo_id: str, root: str | None, n: int, seed: int = 0, calib: str | None = None,
    rename_map: dict | None = None, device: str = "cpu",
):
    """수집 데이터 프레임을 전처리한 배치 리스트. calib(JSON)가 있으면 그 인덱스를 쓴다.

    주의: 전처리(make_pre_post_processors) 호출은 실제 체크포인트 없이 작성되어 미검증.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    ds = LeRobotDataset(repo_id, root=root)
    # 학습 때와 같은 카메라 이름 연결 + 지금 장치(CPU)로 옮기기. lerobot-rollout 과 같은 방식.
    pre, _ = make_pre_post_processors(
        policy.config, pretrained_path=ckpt,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": rename_map or {}},
        },
    )
    if calib:
        idx = json.loads(Path(calib).read_text())["indices"]
    else:
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return [pre(ds[i]) for i in idx]


def fixed_noise(policy, device: str, seed: int = 0) -> torch.Tensor:
    """flow matching 초기 noise를 고정해야 FP와 양자화 모델의 출력 차이만 남는다."""
    cfg = policy.config
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g).to(device)


# ----------------------------------------------------------------------------
# 5. 측정
# ----------------------------------------------------------------------------
def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def predict(policy, batches, noise) -> torch.Tensor:
    outs = []
    for b in batches:
        policy.reset()
        outs.append(policy.predict_action_chunk(dict(b), noise=noise.clone()).float().cpu())
    return torch.cat(outs)


@torch.no_grad()
def measure_latency(policy, batch, noise, device: str, warmup: int = 3, iters: int = 20) -> dict[str, float]:
    """action chunk 1회 생성(= denoising num_steps회 포함) 시간과 최대 GPU 메모리."""
    for _ in range(warmup):
        policy.reset()
        policy.predict_action_chunk(dict(batch), noise=noise.clone())
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        policy.reset()
        _sync(device)
        t0 = time.perf_counter()
        policy.predict_action_chunk(dict(batch), noise=noise.clone())
        _sync(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    out = {"lat_ms_median": ts[len(ts) // 2], "lat_ms_p90": ts[int(len(ts) * 0.9) - 1]}
    if device.startswith("cuda"):
        out["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return out


def action_error(ref: torch.Tensor, out: torch.Tensor) -> dict[str, float]:
    """FP 대비 action chunk 오차(정규화된 action 공간). 로봇 평가 전 선별용 지표."""
    d = out - ref
    return {
        "act_rmse": d.pow(2).mean().sqrt().item(),
        "act_max_abs": d.abs().max().item(),
        "act_rel_l2": (d.norm() / ref.norm().clamp_min(1e-8)).item(),
    }


def run_variant(args, recipe: Recipe, ref: torch.Tensor | None):
    if args.dataset and not getattr(args, "_rename_shown", False):
        args._rename_shown = True
        print("카메라 이름 연결:", resolve_rename_map(args.ckpt, args.rename_map) or "없음", flush=True)
    policy = load_policy(args.ckpt, args.device)
    n_quant = len(quantize_policy(policy, recipe))
    noise = fixed_noise(policy, args.device)
    lat_batch = dummy_batch(policy, args.device)
    eval_batches = (
        dataset_batches(args.ckpt, policy, args.dataset, args.root, args.n_samples, calib=args.calib,
                        rename_map=resolve_rename_map(args.ckpt, args.rename_map), device=args.device)
        if args.dataset
        else [dummy_batch(policy, args.device, seed=s) for s in range(args.n_samples)]
    )
    out = predict(policy, eval_batches, noise)
    noise_ref = None
    if recipe.bits == 0 and ref is None:
        # 기준점: 같은 FP 모델에 잡음만 바꿨을 때의 차이. 양자화 오차가 이보다 작으면 사실상 영향 없음.
        out2 = predict(policy, eval_batches, fixed_noise(policy, args.device, seed=1))
        noise_ref = action_error(out, out2)
    size = size_report(policy, recipe)["TOTAL"]
    row = {
        "name": recipe.name,
        "bits": recipe.bits,
        "act_bits": recipe.act_bits,
        "backend": recipe.backend if recipe.bits else "-",
        "targets": "+".join(recipe.targets) if recipe.bits else "-",
        "w8_targets": "+".join(recipe.w8_targets) or "-",
        "n_quant_linear": n_quant,
        "stored_mb": size["stored_mb"],
        "ideal_mb": size["ideal_mb"],
        **measure_latency(policy, lat_batch, noise, args.device, iters=args.iters),
        **(action_error(ref, out) if ref is not None else {}),
    }
    if noise_ref:
        row.update({f"noise_{k}": v for k, v in noise_ref.items()})
        print(f"기준점 (FP, 잡음만 바꿈): act_rel_l2={noise_ref['act_rel_l2']:.4f}", flush=True)
    del policy
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return row, out


# ----------------------------------------------------------------------------
# 6. CLI
# ----------------------------------------------------------------------------
def cmd_inspect(args) -> None:
    policy = load_policy(args.ckpt, args.device)
    print_size(size_report(policy))
    counts: dict[str, int] = {}
    dtypes: dict[str, set] = {}
    for fqn, m in policy.named_modules():
        if isinstance(m, nn.Linear):
            c = component_of(fqn) or "other"
            counts[c] = counts.get(c, 0) + 1
            dtypes.setdefault(c, set()).add(str(m.weight.dtype).replace("torch.", ""))
    print("\nnn.Linear 개수 / dtype:")
    for c, n in counts.items():
        print(f"  {c:<10}{n:>5}  {sorted(dtypes[c])}")
    if "other" in counts:
        print("\n'other'에 속한 Linear (COMPONENTS 경로가 맞는지 확인):")
        for fqn, m in policy.named_modules():
            if isinstance(m, nn.Linear) and component_of(fqn) is None:
                print("  ", fqn, tuple(m.weight.shape))


def cmd_calib(args) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.dataset, root=args.root)
    sel = select_calib_indices(ds, args.n, args.episodes, args.exclude_episodes, args.seed)
    sel = {"dataset": args.dataset, **sel}
    Path(args.out).write_text(json.dumps(sel, indent=2, ensure_ascii=False))
    print(f"전체 {ds.num_episodes} 에피소드 / {ds.num_frames} 프레임 중 "
          f"{len(sel['episodes'])} 에피소드에서 {sel['n']} 프레임 선택")
    for task, k in sel["per_task"].items():
        print(f"  {k:>4}  {task}")
    print(f"저장: {args.out}")


def _print_rows(rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print("\n" + " | ".join(keys))
    for r in rows:
        print(" | ".join(f"{r[k]:.4g}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys))


def cmd_bench(args) -> None:
    fp_row, ref = run_variant(args, Recipe(bits=0), None)
    recipe = Recipe(
        args.bits, tuple(args.targets), args.act_bits, args.backend, args.group_size, tuple(args.skip),
        tuple(args.w8_targets), args.drop_lm_head, args.embed_bits,
    )
    row, _ = run_variant(args, recipe, ref)
    _print_rows([fp_row, row])
    if args.save_recipe:
        recipe.save(args.save_recipe)
        print(f"recipe 저장: {args.save_recipe}")


def cmd_sweep(args) -> None:
    """FP + weight-only (8bit, 4bit) x (vision만, text만, expert만, 전부) + W8A8(전부)."""
    fp_row, ref = run_variant(args, Recipe(bits=0), None)
    rows = [fp_row]
    skip = tuple(args.skip)
    recipes = [
        Recipe(bits, targets, 0, args.backend, args.group_size, skip)
        for bits in (8, 4)
        for targets in (("vision",), ("text",), ("expert",), DEFAULT_TARGETS)
    ]
    recipes.append(Recipe(8, DEFAULT_TARGETS, 8, "torchao", skip=skip))
    if args.device == "cpu":
        recipes.append(Recipe(8, DEFAULT_TARGETS, 8, "x86", skip=skip))
    out = Path(args.out)
    if out.exists():  # 이어서 실행: 이미 끝난 변형은 CSV에서 읽고 건너뜀
        with open(out, newline="") as f:
            done = [r for r in csv.DictReader(f) if r["name"] != "fp"]
        rows += done
        print("건너뜀(이미 완료):", [r["name"] for r in done], flush=True)
    finished = {r["name"] for r in rows}
    for recipe in recipes:
        if recipe.name in finished or any(x in recipe.name for x in args.exclude):
            continue
        row, _ = run_variant(args, recipe, ref)
        rows.append(row)
        recipe.save(Path(args.recipe_dir) / f"{recipe.name}.json")
        _write_csv(out, rows)  # 변형 하나 끝날 때마다 저장
        print("done:", recipe.name, {k: v for k, v in row.items() if k.startswith(("lat_ms_med", "act_rel"))}, flush=True)
    _print_rows(rows)
    print(f"\n저장: {out}, recipe: {args.recipe_dir}/")


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_compress(args) -> None:
    """원래 양자화(혼합: vision+expert W8A8, text w8)에서 시작해 float32 로 남은 부분을 단계별로 줄인다.

    text 는 W8A8 로 해도 빨라지는 게 거의 없고 오차만 커서(12K: +0.14, -100ms) weight-only 로 둔다.
    FP 와 기준점은 한 번만 잰다.
    """
    base = dict(bits=8, act_bits=8, backend="x86", skip=tuple(args.skip))
    va, vca = ("vision", "expert"), ("vision", "connector", "expert")
    stages = [
        ("1. 혼합 (vision+expert W8A8, text w8)", Recipe(targets=va, w8_targets=("text",), **base)),
        ("2. + connector W8A8", Recipe(targets=vca, w8_targets=("text",), **base)),
        ("3. + lm_head 삭제", Recipe(targets=vca, w8_targets=("text",), drop_lm_head=True, **base)),
        ("4. + 토큰 임베딩 int8", Recipe(targets=vca, w8_targets=("text",), drop_lm_head=True, embed_bits=8, **base)),
        ("5. + 입출력 projection w8", Recipe(targets=vca, w8_targets=("text", "heads"),
                                         drop_lm_head=True, embed_bits=8, **base)),
    ]
    fp_row, ref = run_variant(args, Recipe(bits=0), None)
    fp_row["stage"] = "0. FP"
    rows = [fp_row]
    for label, r in stages:
        row, _ = run_variant(args, r, ref)
        row["stage"] = label
        rows.append(row)
        r.save(Path(args.recipe_dir) / f"{r.name}.json")
        _write_csv(Path(args.out), rows)
        print(f"done: {label}  {row['stored_mb']:.0f}MB  {row['lat_ms_median']:.0f}ms  rel_l2={row.get('act_rel_l2', 0):.4f}", flush=True)
    _print_rows(rows)
    print(f"\n기준점 (FP, 잡음만 바꿈): {fp_row.get('noise_act_rel_l2', float('nan')):.4f}  저장: {args.out}")


def cmd_export(args) -> None:
    recipe = Recipe.load(args.recipe)
    policy = load_policy(args.ckpt, "cpu")
    n = len(quantize_policy(policy, recipe))
    print(f"양자화: {recipe.name}  (Linear {n}개)")
    noise = fixed_noise(policy, "cpu", seed=0)
    batch = dummy_batch(policy, "cpu", seed=0)
    ref = predict(policy, [batch], noise)
    path = export_quantized(policy, recipe, args.ckpt, args.out)
    del policy
    loaded = load_quantized_file(path)
    diff = (predict(loaded, [batch], noise) - ref).abs().max().item()
    print((Path(args.out) / "quant_info.json").read_text())
    print(f"저장: {path}")
    print(f"검증: 저장 전후 출력 최대 차이 = {diff:.2e}  ->  {'OK (동일)' if diff < 1e-5 else '!! 다름 — 확인 필요'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--ckpt", default="lerobot/smolvla_base")
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sp.add_argument("--threads", type=int, default=0, help="CPU 스레드 수 고정 (0 = 기본값)")

    def quant(sp):
        sp.add_argument("--backend", choices=["torchao", "fake", "x86"], default="torchao")
        sp.add_argument("--group-size", type=int, default=32)
        sp.add_argument("--skip", nargs="*", default=[])
        sp.add_argument("--dataset", default=None, help="repo_id. 없으면 난수 입력으로 오차 계산")
        sp.add_argument("--root", default=None, help="로컬 데이터셋 경로")
        sp.add_argument("--calib", default=None, help="calib 명령이 만든 JSON (있으면 그 프레임만 사용)")
        sp.add_argument("--rename-map", default="auto",
                        help="카메라 이름 연결 JSON. auto면 체크포인트의 train_config.json 에서 읽음")
        sp.add_argument("--n-samples", type=int, default=16)
        sp.add_argument("--iters", type=int, default=20)

    sp = sub.add_parser("inspect")
    common(sp)
    sp.set_defaults(fn=cmd_inspect)

    sp = sub.add_parser("compress", help="W8A8 전체에서 float32 로 남은 부분을 단계별로 줄여 비교")
    common(sp)
    quant(sp)
    sp.add_argument("--out", default="compress.csv")
    sp.add_argument("--recipe-dir", default="recipes")
    sp.set_defaults(fn=cmd_compress)

    sp = sub.add_parser("export", help="양자화한 모델을 파일(model_quant.pt)로 저장")
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--recipe", required=True)
    sp.add_argument("--out", required=True, help="저장 폴더")
    sp.add_argument("--threads", type=int, default=4)
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("calib", help="수집 데이터에서 calibration/오차 측정용 프레임 선택")
    sp.add_argument("--dataset", required=True, help="repo_id (예: user/so101_cubes)")
    sp.add_argument("--root", default=None, help="로컬 데이터셋 경로")
    sp.add_argument("--n", type=int, default=64)
    sp.add_argument("--episodes", type=int, nargs="*", default=None, help="이 에피소드에서만 선택")
    sp.add_argument("--exclude-episodes", type=int, nargs="*", default=None, help="제외할 에피소드 (예: val)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="calib.json")
    sp.add_argument("--threads", type=int, default=0)
    sp.set_defaults(fn=cmd_calib)

    sp = sub.add_parser("bench")
    common(sp)
    quant(sp)
    sp.add_argument("--bits", type=int, choices=[4, 8], default=8)
    sp.add_argument("--act-bits", type=int, choices=[0, 8], default=0, help="8이면 W8A8 (dynamic)")
    sp.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS), choices=list(COMPONENTS))
    sp.add_argument("--drop-lm-head", action="store_true", help="추론에 안 쓰는 lm_head 삭제")
    sp.add_argument("--embed-bits", type=int, choices=[0, 8], default=0, help="8 이면 토큰 임베딩 int8")
    sp.add_argument("--w8-targets", nargs="*", default=[], choices=list(COMPONENTS),
                    help="혼합 구성: 추가로 weight-only 8bit를 적용할 그룹")
    sp.add_argument("--save-recipe", default=None)
    sp.set_defaults(fn=cmd_bench)

    sp = sub.add_parser("sweep")
    common(sp)
    quant(sp)
    sp.add_argument("--out", default="quant_sweep.csv")
    sp.add_argument("--recipe-dir", default="recipes")
    sp.add_argument("--exclude", nargs="*", default=[], help="이름에 이 문자열이 있는 변형은 건너뜀")
    sp.set_defaults(fn=cmd_sweep)

    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.fn(args)


if __name__ == "__main__":
    main()
