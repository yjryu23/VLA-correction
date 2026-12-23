import cv2
import numpy as np
from correction.detection import detect_color, DEFAULT_HSV

ref = np.load("wrist_reference.npz")
ref_center = ref["center"]
ref_area = float(ref["area"])

hsv = DEFAULT_HSV.copy()
hsv["green"] = [((40, 80, 70), (85, 255, 255))]

cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

points = []
areas = []
preview = None

try:
    if not cap.isOpened():
        raise RuntimeError("Wrist camera open failed")

    for i in range(240):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if i < 120:
            continue

        target = detect_color(
            frame,
            "green",
            hsv_ranges=hsv,
            min_area=1000,
            max_area=frame.shape[0] * frame.shape[1] * 0.7
        )

        if target is None:
            continue

        points.append(target.center_px)
        areas.append(target.area_px)

        preview = frame.copy()
        x, y = map(round, target.center_px)
        cv2.drawMarker(preview, (x, y), (0, 255, 255),
                       cv2.MARKER_CROSS, 20, 2)
        cv2.putText(preview, f"current ({x},{y})", (x+10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        rx, ry = map(round, ref_center)
        cv2.drawMarker(preview, (rx, ry), (255, 0, 0),
                       cv2.MARKER_CROSS, 20, 2)
        cv2.putText(preview, f"ref ({rx},{ry})", (rx+10, ry-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    print("유효 검출 횟수:", len(points), "/ 120")

    if len(points) < 90:
        raise RuntimeError("Wrist detection unstable")

    points = np.array(points, dtype=float)
    areas = np.array(areas, dtype=float)

    center = np.median(points, axis=0)
    area = float(np.median(areas))
    std = points.std(axis=0)

    error = ref_center - center
    dist = float(np.linalg.norm(error))
    area_ratio = area / ref_area

    print("\n===== Wrist 현재 오차 =====")
    print("기준 중심(px):", ref_center)
    print("현재 중심(px):", center)
    print("픽셀 오차 [du, dv]:", error)
    print("전체 오차(px):", dist)
    print("기준 면적(px^2):", ref_area)
    print("현재 면적(px^2):", area)
    print("면적 비율(current/ref):", area_ratio)
    print("좌표 표준편차:", std)

    np.savez(
        "wrist_error_result.npz",
        ref_center=ref_center,
        current_center=center,
        error=error,
        ref_area=ref_area,
        current_area=area,
        area_ratio=area_ratio,
        std=std
    )

    if preview is not None:
        cv2.imwrite("wrist_error_preview.jpg", preview)
        print("미리보기 저장 완료: wrist_error_preview.jpg")

finally:
    cap.release()
