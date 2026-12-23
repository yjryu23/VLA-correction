import cv2
import numpy as np
import sys

from correction.detection import (
    detect_color, DEFAULT_HSV, annotate
)

hsv = DEFAULT_HSV.copy()
hsv["green"] = [
    ((40, 80, 70), (85, 255, 255))
]

cap = cv2.VideoCapture(2, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

points = []
areas = []

try:
    if not cap.isOpened():
        raise RuntimeError("Camera open failed")

    for i in range(240):
        ok, frame = cap.read()

        if not ok or i < 120:
            continue

        target = detect_color(
            frame,
            "green",
            hsv_ranges=hsv,
            min_area=1000,
            max_area=frame.shape[0]*frame.shape[1]*0.7
        )

        if target is None:
            continue

        points.append(target.center_px)
        areas.append(target.area_px)

        preview = annotate(frame, target, None)

    cv2.imwrite("wrist_latest.jpg", frame)
    print("유효 검출 횟수:", len(points), "/ 120")

    if len(points) < 90:
        raise RuntimeError("Wrist detection unstable")

    points = np.array(points)

    center = np.median(points, axis=0)
    area = np.median(areas)
    std = points.std(axis=0)

    print("===== Wrist 검출 결과 =====")
    print("검출 성공:", len(points), "/ 120")
    print("큐브 중심(px):", center)
    print("큐브 면적(px²):", area)
    print("좌표 표준편차:", std)

    cv2.imwrite("wrist_detected.jpg", preview)

    if "--reference" in sys.argv:
        if np.max(std) > 1.0:
            raise RuntimeError("Reference unstable")

        np.savez(
            "wrist_reference.npz",
            center=center,
            area=area
        )

        cv2.imwrite("wrist_reference.jpg", preview)
        print("Wrist 기준 좌표 저장 완료!")

finally:
    cap.release()
