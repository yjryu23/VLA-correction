import os
import time
import numpy as np

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)

config = SO101FollowerConfig(
    port=os.environ.get("FOLLOWER", "/dev/ttyACM0"),
    id=os.environ.get("FOLLOWER_ID", "my_follower"),
    use_degrees=True,
    max_relative_target=2.0,
    cameras={}
)

robot = SO101Follower(config)

JOINT = "shoulder_pan"
KEY = JOINT + ".pos"
STEP = 2.0

try:
    if not robot.calibration:
        raise RuntimeError("Calibration missing")

    input("안전한 정지 자세 및 낙하 방지 확인 후 Enter: ")

    robot.connect(calibrate=False)

    if not robot.is_calibrated:
        raise RuntimeError("Calibration mismatch")

    q0 = float(robot.get_observation()[KEY])
    goal = q0 + STEP

    print("\n===== 이동 전 =====")
    print("현재 각도:", q0)
    print("목표 각도:", goal)

    print("기존 Goal raw:",
          robot.bus.read("Goal_Position", JOINT,
                         normalize=False))

    print("기존 Present raw:",
          robot.bus.read("Present_Position", JOINT,
                         normalize=False))

    if input("충돌 여유 확인 후 MOVE 입력: ") != "MOVE":
        raise SystemExit("Cancelled")

    if abs(robot.get_observation()[KEY] - q0) > 0.3:
        raise RuntimeError("Joint pose changed")

    sent = robot.send_action({KEY: goal})
    sent_goal = float(sent[KEY])

    print("실제 전송 명령:", sent)

    start = time.monotonic()
    records = []

    times = [0, 0.1, 0.2, 0.5, 1, 2, 3, 5, 8, 10]

    print("\n===== 시간별 관절 위치 =====")

    for t in times:
        delay = t - (time.monotonic() - start)
        if delay > 0:
            time.sleep(delay)

        q = float(robot.get_observation()[KEY])

        raw_goal = robot.bus.read(
            "Goal_Position", JOINT, normalize=False
        )

        raw_present = robot.bus.read(
            "Present_Position", JOINT, normalize=False
        )

        elapsed = time.monotonic() - start
        moved = q - q0
        remaining = sent_goal - q

        print(
            f"{elapsed:.2f}s | "
            f"각도={q:.4f} | "
            f"이동={moved:.4f} | "
            f"잔여오차={remaining:.4f} | "
            f"raw goal={raw_goal} | "
            f"raw present={raw_present}"
        )

        records.append([
            elapsed, q, moved, remaining,
            raw_goal, raw_present
        ])

    np.savez(
        f"motor_tracking_{time.time_ns()}.npz",
        records=np.array(records),
        q0=q0,
        goal=sent_goal
    )

    print("\n===== 최종 결과 =====")
    print("명령 이동량:", sent_goal - q0)
    print("실제 이동량:", q - q0)
    print("최종 잔여오차:", sent_goal - q)

finally:
    if robot.is_connected:
        try:
            input("팔의 낙하 방지 조치 후 Enter: ")
        finally:
            robot.disconnect()
