import os
import sys
import time
import json
import cv2
import numpy as np

from pathlib import Path
from wrist_trigger_approach import WristTrigger
from wrist_live_probe import run_live_probe
from wrist_visual_correction import WristVisualCorrection

import lerobot.rollout.strategies.core as core

corrector = WristVisualCorrection()
trigger = WristTrigger()

original = core.send_next_action

camera_key = os.environ.get("WRIST_KEY", "wrist")
color_order = os.environ.get("WRIST_COLOR_ORDER", "RGB")

folder = Path.cwd() / f"wrist_pause_{time.time_ns()}"
folder.mkdir(exist_ok=True)

state = {
    "tick": 0,
    "stopped": False
}


def save_observation(obs, name):
    record = {
        k: float(v)
        for k, v in obs.items()
        if k.endswith(".pos")
    }

    if camera_key in obs:
        frame = np.asarray(obs[camera_key])

        if color_order == "RGB":
            frame = cv2.cvtColor(
                frame, cv2.COLOR_RGB2BGR
            )

        cv2.imwrite(
            str(folder / f"{name}.jpg"),
            frame
        )

    (folder / f"{name}.json").write_text(
        json.dumps(record, indent=2)
    )


def pause_send_next_action(
    obs_processed,
    obs_raw,
    ctx,
    interpolator
):
    if state["stopped"]:
        return None

    if getattr(
        ctx.runtime.cfg,
        "return_to_initial_position",
        None
    ) is not True:
        raise RuntimeError(
            "Automatic return must be enabled"
        )

    state["tick"] += 1

    record = {
        "tick": state["tick"],
        "time": time.time(),
        "gripper_current": float(
            obs_raw.get("gripper.pos", 0)
        )
    }

    if camera_key in obs_raw:
        record.update(
            corrector.observe(
                obs_raw[camera_key],
                color_order=color_order
            )
        )

    with (folder / "trace.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")

    # 새로운 모델 행동을 전송하기 전에 검사
    error = record.get("error")

    approach_ready = (
        error is not None
        and -10 <= error[1] <= 30
    )

    if trigger.update(
        record if approach_ready else {}
    ):

        state["stopped"] = True

        print(
            "\n[Pause] Alignment error detected",
            flush=True
        )
        print("[Pause] Tick:", state["tick"],
              flush=True)
        print("[Pause] error:", record,
              flush=True)

        save_observation(
            obs_raw,
            "trigger_pose"
        )

        # 이전에 전송된 목표 위치로 움직임이
        # 계속될 수 있으므로 실제 상태를 재측정
        try:
            run_live_probe(
                ctx.hardware.robot_wrapper,
                corrector,
                camera_key,
                color_order,
                folder,
                save_observation,
                ctx.runtime.shutdown_event
            )
        finally:
            ctx.runtime.shutdown_event.set()

        print(
            "[Pause] error check complete:",
            folder,
            flush=True
        )

        ctx.runtime.shutdown_event.set()

        return None

    return original(
        obs_processed,
        obs_raw,
        ctx,
        interpolator
    )


for name, module in list(sys.modules.items()):
    if name.startswith("lerobot.rollout.") and module:
        if getattr(
            module, "send_next_action", None
        ) is original:
            module.send_next_action = (
                pause_send_next_action
            )

core.send_next_action = pause_send_next_action


if __name__ == "__main__":
    import rollout_quant

    print("[Pause] Automatic intervention enabled")
    print("[Live] Supervised correction enabled")
    print("[Pause] Save directory:", folder)

    rollout_quant.main()
