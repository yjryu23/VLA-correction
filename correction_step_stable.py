import os
import cv2
import time
import numpy as np

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)

from correction.detection import detect_pair, annotate
from correction.calibration import pixel_to_mm
from correction.jacobian import correction_step

data = np.load("offset_validated_v2.npz")

H = data["H"]
J = data["J"]
offset = data["offset"]

joints = ["shoulder_pan.pos", "shoulder_lift.pos"]

boundary = np.load(
    "calibration_data.npz"
)["px"][:4].astype(np.float32)

config = SO101FollowerConfig(
    port=os.environ.get("FOLLOWER", "/dev/ttyACM0"),
    id=os.environ.get("FOLLOWER_ID", "my_follower"),
    use_degrees=True,
    max_relative_target=2.0,
    cameras={}
)

robot = SO101Follower(config)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)


def measure(filename):
    targets, markers = [], []

    for i in range(120):
        ok, frame = cap.read()

        if not ok or i < 60:
            continue

        t, m = detect_pair(frame, "green", "blue")

        if t is not None and m is not None:
            targets.append(t.center_px)
            markers.append(m.center_px)
            preview = annotate(frame, t, m)

    if len(targets) < 45:
        raise RuntimeError("Detection unstable")

    tp = np.median(targets, axis=0)
    mp = np.median(markers, axis=0)

    for p in [tp, mp]:
        if cv2.pointPolygonTest(
            boundary, tuple(p), False
        ) < 0:
            raise RuntimeError("Outside calibration area")

    if np.max(np.std(markers, axis=0)) > 0.5:
        raise RuntimeError("Marker unstable")

    cv2.imwrite(filename, preview)

    return pixel_to_mm(tp, H), pixel_to_mm(mp, H)


try:
    if not cap.isOpened():
        raise RuntimeError("Camera failed")

    if not robot.calibration:
        raise RuntimeError("Calibration missing")

    input("충돌 및 낙하 방지 확인 후 Enter: ")

    robot.connect(calibrate=False)

    if not robot.is_calibrated:
        raise RuntimeError("Calibration mismatch")

    t0, m0 = measure("correction_before.jpg")

    # 직전 Offset 측정 자세와 비교
    reference_marker = np.array([
        87.94506709, 45.74171923
    ])

    if np.linalg.norm(m0-reference_marker) > 2:
        raise RuntimeError("Offset reference pose changed")

    e0 = t0 - (m0 + offset)
    distance = np.linalg.norm(e0)

    if np.linalg.norm(e0-data["error"]) > 2:
        raise RuntimeError("Target or pose changed")

    if not 15 < distance <= 40:
        raise RuntimeError("Outside correction interval")

    dq = correction_step(
        e0, J,
        gain=0.5,
        damping=0.5,
        max_step_deg=2.0
    )

    obs0 = robot.get_observation()
    q0 = np.array([obs0[j] for j in joints])

    print("\n===== 보정 전 =====")
    print("오차:", e0)
    print("전체 오차:", distance)
    print("현재 관절:", q0)
    print("보정 각도:", dq)
    print("목표 관절:", q0+dq)

    if input("이동 공간 확인 후 MOVE 입력: ") != "MOVE":
        raise SystemExit("취소")

    current = robot.get_observation()

    if any(abs(current[k]-v) > 0.3
           for k, v in obs0.items()
           if k.endswith(".pos")):
        raise RuntimeError("Robot pose changed")

    t_check, m_check = measure("correction_check.jpg")

    if (np.linalg.norm(t_check-t0) > 1 or
            np.linalg.norm(m_check-m0) > 1):
        print("큐브 위치 변화(mm):",
              np.linalg.norm(t_check-t0))
        print("마커 위치 변화(mm):",
              np.linalg.norm(m_check-m0))
        raise RuntimeError("Scene changed")

    action = {
        j: float(q0[i]+dq[i])
        for i, j in enumerate(joints)
    }

    # 실제 로봇팔에 한 번만 명령 전송
    sent = robot.send_action(action)
    print("전송 명령:", sent)

    end = time.monotonic() + 4

    while time.monotonic() < end:
        ok, _ = cap.read()
        if not ok:
            raise RuntimeError("Camera failed")

    t1, m1 = measure("correction_after.jpg")

    obs1 = robot.get_observation()
    q1 = np.array([obs1[j] for j in joints])

    e1 = t1 - (m1 + offset)

    before = np.linalg.norm(e0)
    after = np.linalg.norm(e1)

    print("\n===== 실제 보정 결과 =====")
    print("실제 관절 변화:", q1-q0)
    print("예측 마커 이동:", J @ (q1-q0))
    print("실제 마커 이동:", m1-m0)
    print("큐브 위치 변화:", t1-t0)
    print("보정 전 추정 오차:", before)
    print("보정 후 추정 오차:", after)
    print("오차 감소량:", before-after)

    np.savez(
        f"single_step_stable_{time.time_ns()}.npz",
        error_before=e0,
        error_after=e1,
        commanded_dq=dq,
        actual_dq=q1-q0,
        marker_move=m1-m0,
        target_move=t1-t0
    )

    if np.linalg.norm(t1-t0) > 1:
        print("판정 보류: 큐브 위치 변화")
    elif before-after > 0.5:
        print("추정 오차 감소 확인!")
    else:
        print("보정 효과 추가 검증 필요")

finally:
    cap.release()

    if robot.is_connected:
        try:
            input("팔의 낙하 방지 조치 후 Enter: ")
        finally:
            robot.disconnect()
