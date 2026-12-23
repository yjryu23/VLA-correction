import cv2
import numpy as np
from top_alignment import marker_basis, RANGES

ref = np.load("top_alignment_ref.npz")
offset = ref["offset"]
ref_length = float(ref["length"])
ref_vector = ref["markers"][1] - ref["markers"][0]

CUBE_RANGES = {
    "green": RANGES["GREEN"],
    "yellow": [
        ((15,80,70),(39,255,255))
    ],
    "red": [
        ((0,80,70),(12,255,255)),
        ((170,80,70),(179,255,255))
    ]
}

def candidates(hsv, ranges):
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

    out = []

    for c in cs:
        area = cv2.contourArea(c)

        if not 60 <= area <= 20000:
            continue

        x,y,w,h = cv2.boundingRect(c)
        H,W = hsv.shape[:2]

        if x < 3 or y < 3 or x+w > W-3 or y+h > H-3:
            continue

        m = cv2.moments(c)

        if m["m00"] == 0:
            continue

        center = np.array([
            m["m10"]/m["m00"],
            m["m01"]/m["m00"]
        ])

        out.append((center, area, c))

    return out


def detect_top(frame, color):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    blue = candidates(hsv, RANGES["BLUE"])
    pink = candidates(hsv, RANGES["PINK"])

    if len(blue) != 1 or not pink:
        return None

    a = blue[0][0]
    expected = a + ref_vector

    pink.sort(
        key=lambda v: np.linalg.norm(v[0]-expected)
    )

    b = pink[0][0]
    d = np.linalg.norm(b-expected)

    if d > 15:
        return None

    if len(pink) > 1:
        d2 = np.linalg.norm(pink[1][0]-expected)
        if d2 <= 15 and d2-d < 3:
            return None

    basis, length = marker_basis(a,b)

    if not 0.85 <= length/ref_length <= 1.15:
        return None

    target = b + length*(basis @ offset)

    cubes = candidates(hsv, CUBE_RANGES[color])

    # 마커와 겹치는 후보 제외
    cubes = [
        v for v in cubes
        if all(
            cv2.pointPolygonTest(
                v[2], tuple(map(float,p)), False
            ) < 0
            and np.linalg.norm(v[0]-p) > 12
            for p in (a,b)
        )
    ]

    if not cubes:
        return None

    cubes.sort(key=lambda v:v[1], reverse=True)

    if len(cubes) > 1:
        if cubes[0][1] < 1.5*cubes[1][1]:
            return None

    c = cubes[0][0]

    return target, c, a, b


if __name__ == "__main__":
    import sys

    color = sys.argv[1]

    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_FPS,30)

    samples = []
    last = None

    try:
        for _ in range(90):
            cap.read()

        for _ in range(60):
            ok, frame = cap.read()

            if not ok:
                continue

            result = detect_top(frame,color)

            if result is not None:
                samples.append(np.array(result))
                last = frame.copy(), result

        print("Color:",color)
        print("Valid frames:",len(samples),"/60")

        if samples:
            s = np.array(samples)
            median = np.median(s,axis=0)
            deviation = np.max(
                np.abs(s-median),axis=(1,2)
            )

            print("Stable frames:",
                  int((deviation <= 2.5).sum()),"/60")

            frame, (t,c,a,b) = last

            def pt(p):
                return tuple(np.round(p).astype(int))

            cv2.circle(frame,pt(t),8,(0,0,255),2)
            cv2.circle(frame,pt(c),5,(0,255,0),-1)
            cv2.circle(frame,pt(a),5,(255,0,0),-1)
            cv2.circle(frame,pt(b),5,(180,100,255),-1)

            cv2.imwrite(
                f"top_test_{color}.jpg",frame
            )

            print("Error:",median[1]-median[0])

    finally:
        cap.release()
