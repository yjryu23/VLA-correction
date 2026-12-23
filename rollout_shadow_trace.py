import os
import sys
import time
import json
import cv2
import numpy as np
from pathlib import Path

from wrist_visual_correction import WristVisualCorrection

import lerobot.rollout.strategies.core as core

corrector = WristVisualCorrection()

original = core.send_next_action

camera_key = os.environ.get("WRIST_KEY", "wrist")
color_order = os.environ.get("WRIST_COLOR_ORDER", "RGB")

trace_dir = Path.cwd() / f"wrist_trace_{time.time_ns()}"
trace_dir.mkdir(exist_ok=True)
log_path = trace_dir / "trace.jsonl"
print("[Shadow] Trace directory:", trace_dir, flush=True)

state = {
    "count": 0,
    "printed_keys": False
}


def shadow_send_next_action(
    obs_processed,
    obs_raw,
    ctx,
    interpolator
):
    # 기존 모델 행동은 변경하지 않음
    action = original(
        obs_processed,
        obs_raw,
        ctx,
        interpolator
    )

    if action is None:
        return action

    state["count"] += 1

    if not state["printed_keys"]:
        print("[Shadow] Observation keys:",
              list(obs_raw.keys()))
        print("[Shadow] Action keys:",
              list(action.keys()))

        state["printed_keys"] = True

    record = {
        "tick": state["count"],
        "time": time.time(),
        "gripper_current": (
            float(obs_raw["gripper.pos"])
            if "gripper.pos" in obs_raw else None
        ),
        "gripper_policy_target": (
            float(action["gripper.pos"])
            if "gripper.pos" in action else None
        )
    }

    try:
        if camera_key not in obs_raw:
            record["status"] = "camera_key_missing"

        else:
            result = corrector.observe(
                obs_raw[camera_key],
                color_order=color_order
            )

            record.update(result)

    except Exception as exc:
        record["status"] = "shadow_error"
        record["message"] = str(exc)


    record["joint_pose"] = {
        k: float(v)
        for k, v in obs_raw.items()
        if k.endswith(".pos")
    }

    record["policy_action"] = {
        k: float(v)
        for k, v in action.items()
        if k.endswith(".pos")
    }

    # 2 tick마다 실제 Wrist 영상 저장
    if camera_key in obs_raw and (
        state["count"] % 2 == 0
        or state["count"] == 1
    ):
        frame = np.asarray(obs_raw[camera_key])

        if frame.shape == (480, 640, 3):
            if color_order == "RGB":
                frame = cv2.cvtColor(
                    frame, cv2.COLOR_RGB2BGR
                )

            filename = f"tick_{state['count']:04d}.jpg"

            if cv2.imwrite(
                str(trace_dir / filename), frame
            ):
                record["image"] = filename

    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")

    if state["count"] % 10 == 0:
        print(
            "[Shadow]",
            record.get("status"),
            "error:", record.get("distance"),
            "dq:", record.get("dq"),
            flush=True
        )

    return action


# 이미 import된 제어 전략의 참조도 변경
for name, module in list(sys.modules.items()):
    if name.startswith("lerobot.rollout.") and module:
        if getattr(module, "send_next_action", None) is original:
            module.send_next_action = shadow_send_next_action

core.send_next_action = shadow_send_next_action

if __name__ == "__main__":
    import rollout_quant

    print("[Shadow] Logging only")
    print("[Shadow] Camera key:", camera_key)
    print("[Shadow] No additional correction commands")

    rollout_quant.main()
