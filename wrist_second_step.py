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

JOINT = "shoulder_pan"
STEP = 2.0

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

    print("유효 검출 횟수:", len(points), "/ 120")

    if len(points) < 90:
        if frame is not None:
            cv2.imwrite("wrist_failed.jpg", frame)
            print("실패 사진 저장: wrist_failed.jpg")
        raise RuntimeError("Detection unstable")

    points = np.array(points)
    std = points.std(axis=0)

    if np.max(std) > 1:
        raise RuntimeError("Position unstable")

    return np.median(points, axis=0), float(np.median(areas))


from correction.jacobian import correction_step
from pathlib import Path

J = np.load("wrist_jacobian_candidate.npy")

keys = ["shoulder_pan.pos", "shoulder_lift.pos"]

try:
    if not cap.isOpened():
        raise RuntimeError("Camera failed")

    if np.linalg.matrix_rank(J) != 2:
        raise RuntimeError("Invalid Jacobian")

    # 마지막 독립 검증 자세 확인
    files = sorted(
        Path(".").glob("wrist_shoulder_lift_plus_*.npz")
    )

    if not files:
        raise RuntimeError("Validation data missing")

    validation = np.load(files[-1])

    if abs(float(validation["dq"]) - 1.4065934066) > 0.02:
        raise RuntimeError("Latest validation file mismatch")

    saved_pose = dict(zip(
        validation["joint_names"],
        validation["joints_after"]
    ))


    initial_pose = saved_pose.copy()

    saved_pose.update({
        "shoulder_pan.pos": 2.50549450,
        "shoulder_lift.pos": 9.05494506
    })

    input("충돌 및 낙하 방지 확인 후 Enter: ")


    robot.connect(calibrate=False)

    if not robot.is_calibrated:
        raise RuntimeError("Calibration mismatch")

    p0, a0 = measure()

    e0 = ref_center - p0
    d0 = np.linalg.norm(e0)

    if not 4 <= d0 <= 9:
        raise RuntimeError(
            f"Expected error 4~9px, got {d0:.3f}px"
        )

    if abs(a0/ref_area-1) > 0.05:
        raise RuntimeError("Area mismatch")

    obs0 = robot.get_observation()

    if any(abs(obs0[k]-v) > 0.3
           for k,v in saved_pose.items()):
        raise RuntimeError("Validation pose changed")

    q0 = np.array([obs0[k] for k in keys])

    dq = correction_step(
        e0, J,
        gain=0.5,
        damping=0.5,
        max_step_deg=1.5
    )


    goal = q0 + dq

    origin = np.array([initial_pose[k] for k in keys])

    if np.linalg.norm(goal-origin) > 3.0:
        raise RuntimeError("Cumulative movement limit")


    predicted = J @ dq

    print("\n===== 보정 전 =====")
    print("기준 위치:", ref_center)
    print("현재 위치:", p0)
    print("픽셀 오차:", e0)
    print("전체 오차:", d0)
    print("현재 관절:", q0)
    print("보정 각도:", dq)
    print("예상 픽셀 이동:", predicted)
    print("예상 잔여 오차:",
          np.linalg.norm(e0-predicted))

    if input("이동 공간 확인 후 MOVE 입력: ") != "MOVE":
        raise SystemExit("Cancelled")

    p_check, a_check = measure()
    obs_check = robot.get_observation()

    if np.linalg.norm(p_check-p0) > 0.5:
        raise RuntimeError("Scene changed")

    if abs(a_check/a0-1) > 0.02:
        raise RuntimeError("Area changed")

    if any(abs(obs_check[k]-v) > 0.3
           for k,v in obs0.items()
           if k.endswith(".pos")):
        raise RuntimeError("Joint pose changed")

    action = dict(zip(keys, map(float, goal)))

    print("전송 명령:", robot.send_action(action))

    time.sleep(2)

    p1, a1 = measure()

    obs1 = robot.get_observation()
    q1 = np.array([obs1[k] for k in keys])

    actual_dq = q1-q0
    actual_dp = p1-p0

    e1 = ref_center-p1
    d1 = np.linalg.norm(e1)

    print("\n===== 실제 Wrist 보정 결과 =====")
    print("실제 관절 변화:", actual_dq)
    print("실제 픽셀 이동:", actual_dp)
    print("실제 각도 기반 예측 이동:", J @ actual_dq)
    print("보정 전 오차(px):", d0)
    print("보정 후 오차(px):", d1)
    print("오차 감소량(px):", d0-d1)
    print("오차 감소율(%):", (d0-d1)/d0*100)
    print("보정 후 면적 비율:", a1/ref_area)

    filename = f"wrist_second_step_{time.time_ns()}.npz"

    np.savez(
        filename,
        error_before=e0,
        error_after=e1,
        commanded_dq=dq,
        actual_dq=actual_dq,
        actual_dp=actual_dp,
        area_before=a0,
        area_after=a1,
        J=J
    )

    print("저장 완료:", filename)

    other_moved = any(
        abs(obs1[k]-v) > 0.3
        for k,v in obs0.items()
        if k.endswith(".pos") and k not in keys
    )

    if other_moved or abs(a1/ref_area-1) > 0.05:
        print("판정 보류: 자세 또는 면적 변화")
    elif d0-d1 >= 1.0:
        print("영상 좌표 오차 감소 확인!")
    else:
        print("보정 효과 추가 검증 필요")

finally:
    cap.release()

    if robot.is_connected:
        try:
            input("팔의 낙하 방지 조치 후 Enter: ")
        finally:
            robot.disconnect()
