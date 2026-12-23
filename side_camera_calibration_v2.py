import cv2
import numpy as np
import json
from pathlib import Path
from wrist_visual_correction import WristVisualCorrection

corrector = WristVisualCorrection()

path = Path("side_camera_points_v2.json")

points = [
    [-25, 20],
    [25, 20],
    [25, 60],
    [-10, 50],
    [0, 40],
    [10, 50]
]

records = []

if path.exists():
    records = json.loads(path.read_text())
    print("기존 측정값:", len(records))

    if input("이어서 측정(y) / 새로 측정(n): ").strip() != "y":
        records = []
        path.write_text("[]")

cap = cv2.VideoCapture(2, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Camera open failed")

try:
    for i in range(len(records), 6):

        x, z = points[i]

        while True:
            print(f"\n===== Point {i+1}/6 =====")
            print(f"좌우: {x:+.1f} mm")
            print(f"전방: {z:.1f} mm")

            answer = input(
                "배치 후 Enter / c: 좌표 변경 / q: 종료: "
            ).strip()

            if answer == "q":
                raise SystemExit

            if answer == "c":
                x = float(input("실제 좌우 거리(mm): "))
                z = float(input("실제 전방 거리(mm): "))
                continue

            samples = []
            last_frame = None

            for j in range(60):
                ok, frame = cap.read()

                if not ok:
                    continue

                last_frame = frame

                if j < 20:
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

            if last_frame is not None:
                cv2.imwrite(
                    f"calibration_point_{i+1}.jpg",
                    last_frame
                )

            print("검출 성공:", len(samples), "/ 40")

            if len(samples) < 15:
                print("검출 부족. 큐브 위치 확인.")
                print("위치를 바꾸려면 c를 입력하세요.")
                continue

            samples = np.asarray(samples)

            if np.max(np.std(samples, axis=0)) > 2:
                print("영상 불안정. 다시 측정.")
                continue

            center = np.median(samples, axis=0)

            records.append({
                "world": [x, z],
                "pixel": center.tolist()
            })

            path.write_text(
                json.dumps(records, indent=2)
            )

            print("Measured pixel:", center)
            print("자동 저장 완료")
            break

finally:
    cap.release()

world = np.array(
    [r["world"] for r in records],
    dtype=np.float32
)

pixels = np.array(
    [r["pixel"] for r in records],
    dtype=np.float32
)

H, _ = cv2.findHomography(
    pixels[:4], world[:4], method=0
)

if H is None or not np.isfinite(H).all():
    raise RuntimeError("Homography failed")

predicted = cv2.perspectiveTransform(
    pixels[4:].reshape(-1, 1, 2), H
).reshape(-1, 2)

errors = np.linalg.norm(
    predicted - world[4:], axis=1
)

print("\n===== Validation =====")

for i in range(2):
    print("Actual mm:", world[i+4])
    print("Predicted mm:", predicted[i])
    print("Error mm:", errors[i])

print("Mean error:", errors.mean())
print("Max error:", errors.max())

np.savez(
    "side_camera_plane_v2_candidate.npz",
    H=H,
    pixels=pixels,
    points=world,
    validation_errors=errors
)

if errors.max() <= 5:
    print("Geometry validation: PASS")
else:
    print("Geometry validation: FAIL")
