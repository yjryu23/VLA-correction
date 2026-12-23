import cv2
import time
import numpy as np
from collections import Counter
import top_alignment as m

def capture():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    samples = []
    stats = {name: Counter() for name in m.RANGES}
    last = None

    try:
        if not cap.isOpened():
            raise RuntimeError("Camera open failed")

        print("Camera warming up...", flush=True)

        start = time.monotonic()

        while time.monotonic() - start < 4:
            cap.read()

        for i in range(100):
            ok, frame = cap.read()

            if not ok:
                continue

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            last = frame.copy()

            points = m.detect(frame)

            if points is not None:
                samples.append(points)

            for name, ranges in m.RANGES.items():
                mask = np.zeros(hsv.shape[:2], np.uint8)

                for lo, hi in ranges:
                    mask |= cv2.inRange(
                        hsv, np.array(lo), np.array(hi)
                    )

                kernel = np.ones((3,3), np.uint8)

                mask = cv2.morphologyEx(
                    mask, cv2.MORPH_OPEN, kernel
                )
                mask = cv2.morphologyEx(
                    mask, cv2.MORPH_CLOSE, kernel
                )

                cs, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                cs = [c for c in cs
                      if 60 <= cv2.contourArea(c) <= 20000]

                stats[name][len(cs)] += 1

                for c in cs:
                    x,y,w,h = cv2.boundingRect(c)

                    cv2.rectangle(
                        last, (x,y), (x+w,y+h),
                        (0,255,255), 2
                    )

                    cv2.putText(
                        last, name, (x,max(15,y-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0,255,255), 2
                    )
    finally:
        cap.release()

    if last is not None:
        cv2.imwrite("top_body_debug.jpg", last)

    print("\n===== Detection result =====")

    for name, counts in stats.items():
        print(name, dict(counts))

    rate = len(samples)/100
    print("Detection rate:", rate)

    if rate < 0.95:
        raise RuntimeError("Detection rate too low")

    samples = np.asarray(samples)

    if np.max(np.std(samples, axis=0)) > 1.5:
        raise RuntimeError("Detection unstable")

    return np.median(samples, axis=0), last

m.capture = capture

if __name__ == "__main__":
    m.main()
