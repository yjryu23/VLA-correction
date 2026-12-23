import cv2
import numpy as np

from correction.detection import detect_pair, annotate
from correction.calibration import pixel_to_mm
from correction.jacobian import correction_step
from correction.controller import Settings

H = np.load("homography_candidate.npy")
J = np.load("jacobian_candidate.npy")
s = Settings()
boundary = np.load("calibration_data.npz")["px"][:4].astype(np.float32)

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

def measure(filename):
    targets, markers = [], []

    for i in range(60):
        ok, frame = cap.read()
        if not ok or i < 30:
            continue

        t, m = detect_pair(frame, "green", "blue")

        if t is not None and m is not None:
            targets.append(t.center_px)
            markers.append(m.center_px)
            preview = annotate(frame, t, m)

    if len(targets) < 20:
        raise RuntimeError("Detection unstable")

    tp = np.median(targets, axis=0)
    mp = np.median(markers, axis=0)

    for p in [tp, mp]:
        if cv2.pointPolygonTest(
            boundary, tuple(p), False
        ) < 0:
            raise RuntimeError("Outside calibration area")

    cv2.imwrite(filename, preview)

    return tp, mp, pixel_to_mm(tp, H), pixel_to_mm(mp, H)

try:
    input("블록을 정확한 파지 위치에 놓고 Enter: ")

    tp0, mp0, t0, m0 = measure("offset_ref_v2.jpg")
    offset = t0 - m0

    print("기준 블록 위치:", t0)
    print("Offset:", offset)

    input("로봇팔은 그대로, 블록만 이동한 후 Enter: ")

    dx = float(input("실제 X 이동량(mm): "))
    dy = float(input("실제 Y 이동량(mm): "))

    tp1, mp1, t1, m1 = measure("offset_test_v2.jpg")

    drift = np.linalg.norm(mp1 - mp0)
    error = t1 - (m1 + offset)
    distance = np.linalg.norm(error)

    expected = np.array([dx, dy])
    validation_error = np.linalg.norm(error - expected)

    print("\n===== 검증 결과 =====")
    print("마커 변화(px):", drift)
    print("큐브 이동량(mm):", t1 - t0)
    print("보정 대상 오차(mm):", error)
    print("전체 오차(mm):", distance)
    print("측정 검증 오차(mm):", validation_error)

    if drift > 2:
        raise RuntimeError("Robot pose changed")

    if validation_error > 5:
        raise RuntimeError("추가 위치 검증 필요")

    if s.tolerance_mm < distance <= s.max_initial_error_mm:
        dq = correction_step(
            error, J,
            gain=s.gain,
            damping=s.damping,
            max_step_deg=s.max_step_deg
        )

        print("\n===== 보정량 후보 =====")
        print("shoulder_pan:", dq[0])
        print("shoulder_lift:", dq[1])
        print("예상 이동량:", J @ dq)
        print("예상 보정 후 오차:",
              np.linalg.norm(error - J @ dq))

        np.savez(
            "offset_validated_v2.npz",
            offset=offset,
            error=error,
            dq=dq,
            H=H,
            J=J
        )

        print("예비 검증 결과 저장 완료!")
    else:
        print("보정 대상 범위 밖")

finally:
    cap.release()
