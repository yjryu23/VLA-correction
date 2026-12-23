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
        raise RuntimeError("Camera open failed")

    input("충돌 및 낙하 방지 확인 후 Enter: ")
    robot.connect(calibrate=False)

    valid = 0
    detected = 0
    failed = 0
    last_frame = None

    for i in range(240):
        ok, frame = cap.read()

        if not ok or frame is None:
            failed += 1
            continue

        last_frame = frame.copy()
        valid += 1

        if i < 120:
            continue

        target = detect_color(
            frame,
            "green",
            hsv_ranges=hsv,
            min_area=1000,
            max_area=frame.shape[0]*frame.shape[1]*0.7
        )

        if target is not None:
            detected += 1

    print("===== 카메라 진단 결과 =====")
    print("정상 프레임:", valid, "/ 240")
    print("수신 실패:", failed)
    print("큐브 검출:", detected, "/ 120")

    if last_frame is not None:
        path = os.path.abspath("wrist_debug.jpg")
        saved = cv2.imwrite(path, last_frame)
        print("사진 저장 성공:", saved)
        print("사진 경로:", path)
    else:
        print("카메라 영상 수신 자체가 실패했습니다.")

finally:
    cap.release()

    if robot.is_connected:
        try:
            input("팔의 낙하 방지 조치 후 Enter: ")
        finally:
            robot.disconnect()
