import cv2
import numpy as np
import time

from wrist_visual_correction import WristVisualCorrection

corrector = WristVisualCorrection()

# 실제 좌표(mm): 오른쪽 +X, 전방 +Z
points = np.array([
    [-25, 20],
    [ 25, 20],
    [ 25, 60],
    [-10, 50],
    [  0, 40],
    [ 10, 50]
], dtype=np.float32)

cap = cv2.VideoCapture(2, cv2.CAP_V4L2)

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Camera open failed")

pixels = []

for i in range(3):
    raw = input(f"기존 Point {i+1} 픽셀 좌표: ")
    p = np.fromstring(
        raw.replace("[", "").replace("]", "").replace(",", " "),
        sep=" "
    )
    assert p.size == 2 and np.isfinite(p).all()
    pixels.append(p)

try:
    for i, (x, z) in enumerate(points[3:], start=3):

        while True:
            print(f"\n===== Point {i+1}/6 =====")
            print(f"X={x:+.0f} mm, Z={z:.0f} mm")

            answer = input(
                "큐브 배치 후 Enter / q: 종료: "
            ).strip()

            if answer == "q":
                raise SystemExit

            samples = []

            for j in range(50):
                ok, frame = cap.read()

                if not ok or j < 20:
                    continue

                r = corrector.observe(
                    frame, color_order="BGR"
                )

                if (
                    r.get("error") is not None
                    and r.get("margin", 0) >= 10
                ):
                    center = (
                        corrector.ref_center
                        - np.array(r["error"])
                    )
                    samples.append(center)

            if len(samples) < 15:
                print("검출 부족. 배치 상태 확인.")
                continue

            samples = np.asarray(samples)

            if np.max(np.std(samples, axis=0)) > 2:
                print("영상 불안정. 다시 측정.")
                continue

            center = np.median(samples, axis=0)
            pixels.append(center)

            print("Measured pixel:", center)
            break

finally:
    cap.release()

pixels = np.asarray(pixels, dtype=np.float32)

H, _ = cv2.findHomography(
    pixels[:4], points[:4], method=0
)

if H is None:
    raise RuntimeError("Homography failed")

predicted = cv2.perspectiveTransform(
    pixels[4:].reshape(-1, 1, 2), H
).reshape(-1, 2)

errors = np.linalg.norm(
    predicted - points[4:], axis=1
)

print("\n===== Validation =====")

for i in range(2):
    print("Actual mm:", points[i+4])
    print("Predicted mm:", predicted[i])
    print("Error mm:", errors[i])

print("Mean error:", errors.mean())
print("Max error:", errors.max())

np.savez(
    "side_camera_plane_candidate.npz",
    H=H,
    pixels=pixels,
    points=points,
    validation_errors=errors
)

print("Calibration candidate saved")

if errors.max() <= 5:
    print("Geometry validation: PASS")
else:
    print("Geometry validation: FAIL")
