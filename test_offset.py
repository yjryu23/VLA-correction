import cv2
import numpy as np

from correction.detection import detect_pair, annotate
from correction.calibration import pixel_to_mm
from correction.jacobian import correction_step
from correction.controller import Settings

H = np.load("homography_candidate.npy")
J = np.load("jacobian_candidate.npy")
offset = np.load("grasp_offset_candidate.npy")
ref = np.load("grasp_offset_measurement.npz")
boundary = np.load("calibration_data.npz")["px"][:4].astype(np.float32)
s = Settings()

if not np.allclose(H, ref["H"]):
    raise RuntimeError("Homography changed")

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

targets = []
markers = []

try:
    for i in range(40):
        ok, frame = cap.read()

        if not ok:
            continue

        if i < 10:
            continue

        target, marker = detect_pair(
            frame, "green", "blue"
        )

        if target and marker:
            targets.append(target.center_px)
            markers.append(marker.center_px)
            preview = annotate(frame, target, marker)

    if len(targets) < 20:
        raise RuntimeError("Detection unstable")

    tp = np.median(targets, axis=0)
    mp = np.median(markers, axis=0)

    target_mm = pixel_to_mm(tp, H)
    marker_mm = pixel_to_mm(mp, H)

    grasp_mm = marker_mm + offset
    error = target_mm - grasp_mm
    distance = np.linalg.norm(error)

    drift = np.linalg.norm(mp - ref["marker_px"])
    cube_move = target_mm - ref["target_mm"]

    print("===== 검증 결과 =====")
    print("기존 큐브 픽셀:", ref["target_px"])
    print("현재 큐브 픽셀:", tp)
    print("큐브 이동량(mm):", cube_move)
    print("마커 변화(px):", drift)
    print("X 오차(mm):", error[0])
    print("Y 오차(mm):", error[1])
    print("전체 오차(mm):", distance)
    print("기대값과의 차이(mm):",
          np.linalg.norm(error - [20, 15]))

    cv2.imwrite("offset_test.jpg", preview)

    if drift > 2:
        raise RuntimeError("Robot pose changed")

    for point in [tp, mp]:
        if cv2.pointPolygonTest(
            boundary, tuple(point), False
        ) < 0:
            raise RuntimeError("Outside calibration area")

    if s.tolerance_mm < distance <= s.max_initial_error_mm:
        dq = correction_step(
            error, J,
            gain=s.gain,
            damping=s.damping,
            max_step_deg=s.max_step_deg
        )

        print("\n===== 보정량 후보 =====")
        print("shoulder_pan:", dq[0], "deg")
        print("shoulder_lift:", dq[1], "deg")
        print("예상 이동량:", J @ dq)
        print("예상 보정 후 오차:",
              np.linalg.norm(error - J @ dq))
    else:
        print("보정 범위 밖")

    print("Dry-run 완료")

finally:
    cap.release()
