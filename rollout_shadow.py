import os
import sys
import time
import json

from wrist_visual_correction import WristVisualCorrection

import lerobot.rollout.strategies.core as core

corrector = WristVisualCorrection()

original = core.send_next_action

camera_key = os.environ.get("WRIST_KEY", "wrist")
color_order = os.environ.get("WRIST_COLOR_ORDER", "RGB")

log_path = "wrist_shadow.jsonl"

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
