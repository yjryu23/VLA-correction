import os
import cv2
import time
import numpy as np

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)

from correction.detection import detect_color
from correction.calibration import pixel_to_mm

H = np.load("homography_candidate.npy")

JOINT = "shoulder_lift.pos"
STEP = -2.0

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


def measure_position():
    points = []

    for _ in range(20):
        ok, frame = cap.read()
        if not ok:
            continue

        marker = detect_color(frame, "blue")

        if marker is not None:
            points.append(marker.center_px)

    if len(points) < 10:
        raise RuntimeError("마커 검출 불안정")

    points = np.array(points)
    center = np.median(points, axis=0)

    print("픽셀 좌표 표준편차:",
          points.std(axis=0))

    return pixel_to_mm(center, H)


try:
    if not cap.isOpened():
        raise RuntimeError("카메라 연결 실패")

    if not robot.calibration:
        raise RuntimeError("기존 모터 캘리브레이션 파일 없음")

    input("팔이 안전한 자세인지 확인 후 Enter: ")

    robot.connect(calibrate=False)

    if not robot.is_calibrated:
        raise RuntimeError("모터 캘리브레이션 불일치")

    obs = robot.get_observation()

    q0 = float(obs[JOINT])
    p0 = measure_position()

    print("\n현재 각도:", q0)
    print("현재 위치(mm):", p0)
    print("목표 각도:", q0 + STEP)

    confirm = input(
        "이동 방향과 여유 공간 확인 후 MOVE 입력: "
    )

    if confirm != "MOVE":
        raise SystemExit("이동 취소")

    current = float(robot.get_observation()[JOINT])
    if abs(current - q0) > 0.3:
        raise RuntimeError("기준 관절 위치가 변했습니다")

    sent = robot.send_action({
        JOINT: q0 + STEP
    })

    print("전송한 명령:", sent)

    end = time.monotonic() + 4
    while time.monotonic() < end:
        ok, _ = cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")

    q1 = float(robot.get_observation()[JOINT])
    p1 = measure_position()

    dq = q1 - q0
    dp = p1 - p0

    print("\n===== 측정 결과 =====")
    print("이동 전 각도:", q0)
    print("이동 후 각도:", q1)
    print("실제 각도 변화:", dq)
    print("X 이동량(mm):", dp[0])
    print("Y 이동량(mm):", dp[1])

    if abs(dq) < 0.3:
        raise RuntimeError("실제 관절 이동량 부족")

    column = dp / dq

    print("Jacobian 첫 번째 열:")
    print(column)

    np.savez(
        "jacobian_v2_lift_minus2.npz",
        q0=q0, q1=q1,
        p0=p0, p1=p1,
        dq=dq, dp=dp,
        jacobian_column=column
    )

    print("측정 데이터 저장 완료!")

finally:
    cap.release()

    if robot.is_connected:
        try:
            input("팔의 낙하 방지 조치 후 Enter: ")
        finally:
            robot.disconnect()
