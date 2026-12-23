import os
import sys
import cv2
import time
import numpy as np

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)
from correction.detection import detect_color, DEFAULT_HSV

JOINT = sys.argv[1]
STEP = float(sys.argv[2])

if JOINT not in ["shoulder_pan", "shoulder_lift"]:
    raise ValueError("Invalid joint")

if not 0 < abs(STEP) <= 2.0:
    raise ValueError("Step must be within 2 degrees")

KEY = JOINT + ".pos"

ref = np.load("wrist_reference.npz")
ref_center = ref["center"]
ref_area = float(ref["area"])

hsv = DEFAULT_HSV.copy()
hsv["green"] = [((40, 80, 70), (85, 255, 255))]

config = SO101FollowerConfig(
    port=os.environ.get("FOLLOWER", "/dev/ttyACM0"),
    id=os.environ.get("FOLLOWER_ID", "my_follower"),
    use_degrees=True,
    max_relative_target=2.0,
    cameras={}
)

robot = SO101Follower(config)

cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)


def measure():
    points = []
    areas = []

    for i in range(240):
        ok, frame = cap.read()

        if not ok or frame is None or i < 120:
            continue

        if frame.shape[:2] != (480, 640):
            raise RuntimeError("Resolution changed")

        target = detect_color(
            frame,
            "green",
            hsv_ranges=hsv,
            min_area=1000,
            max_area=frame.shape[0]*frame.shape[1]*0.7
        )

        if target is not None:
            points.append(target.center_px)
            areas.append(target.area_px)

    if len(points) < 90:
        raise RuntimeError("Detection unstable")

    points = np.array(points)
    std = points.std(axis=0)

    if np.max(std) > 1:
        raise RuntimeError("Position unstable")

    return np.median(points, axis=0), float(np.median(areas))


try:
    if not cap.isOpened():
        raise RuntimeError("Wrist camera failed")

    if not robot.calibration:
        raise RuntimeError("Motor calibration missing")

    input("충돌 및 낙하 방지 확인 후 Enter: ")

    robot.connect(calibrate=False)

    if not robot.is_calibrated:
        raise RuntimeError("Calibration mismatch")

    p0, a0 = measure()

    if np.linalg.norm(p0-ref_center) > 5:
        raise RuntimeError("Reference pose changed")

    if abs(a0/ref_area-1) > 0.05:
        raise RuntimeError("Reference area changed")

    obs0 = robot.get_observation()
    q0 = float(obs0[KEY])

    print("\n===== 이동 전 =====")
    print("측정 관절:", JOINT)
    print("현재 각도:", q0)
    print("현재 픽셀:", p0)
    print("현재 면적:", a0)
    print("목표 각도:", q0+STEP)

    if input("이동 공간 확인 후 MOVE 입력: ") != "MOVE":
        raise SystemExit("Cancelled")

    current = robot.get_observation()

    if any(abs(current[k]-v) > 0.3
           for k, v in obs0.items()
           if k.endswith(".pos")):
        raise RuntimeError("Joint pose changed")

    p_check, a_check = measure()

    if (np.linalg.norm(p_check-p0) > 1 or
            abs(a_check/a0-1) > 0.02):
        raise RuntimeError("Scene changed")

    robot.send_action({KEY: q0+STEP})

    time.sleep(2)

    p1, a1 = measure()
    obs1 = robot.get_observation()
    q1 = float(obs1[KEY])

    dq = q1-q0
    dp = p1-p0

    print("\n===== Wrist Jacobian 측정 결과 =====")
    print("실제 관절 변화:", dq)
    print("이동 전 픽셀:", p0)
    print("이동 후 픽셀:", p1)
    print("X 픽셀 이동량:", dp[0])
    print("Y 픽셀 이동량:", dp[1])
    print("이동 전 면적:", a0)
    print("이동 후 면적:", a1)
    print("면적 변화율(%):", (a1/a0-1)*100)

    if abs(dq) < 0.2:
        raise RuntimeError("Joint movement insufficient")

    if any(abs(obs1[k]-v) > 0.3
           for k, v in obs0.items()
           if k.endswith(".pos") and k != KEY):
        raise RuntimeError("Other joint moved")

    column = dp/dq
    area_column = np.log(a1/a0)/dq

    print("Jacobian column:", column)
    print("Log-area coefficient:", area_column)

    direction = "plus" if STEP > 0 else "minus"
    filename = f"wrist_{JOINT}_{direction}_{time.time_ns()}.npz"

    keys = [k for k in obs0 if k.endswith(".pos")]

    np.savez(
        filename,
        dq=dq,
        dp=dp,
        p0=p0,
        p1=p1,
        a0=a0,
        a1=a1,
        jacobian_column=column,
        area_column=area_column,
        joint_names=keys,
        joints_before=[obs0[k] for k in keys],
        joints_after=[obs1[k] for k in keys]
    )

    print("저장 완료:", filename)

finally:
    cap.release()

    if robot.is_connected:
        try:
            input("팔의 낙하 방지 조치 후 Enter: ")
        finally:
            robot.disconnect()
