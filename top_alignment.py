import cv2
import numpy as np
import sys
from pathlib import Path

RANGES = {
    "BLUE": [
        ((90,70,55),(135,255,255))
    ],
    "PINK": [
        ((0,35,100),(12,255,255)),
        ((155,35,100),(179,255,255))
    ],
    "GREEN": [
        ((40,80,50),(85,255,255))
    ]
}

def detect(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = {}

    for name, ranges in RANGES.items():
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

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cs = [
            c for c in contours
            if 60 <= cv2.contourArea(c) <= 20000
        ]

        if len(cs) != 1:
            return None

        x,y,w,h = cv2.boundingRect(cs[0])

        if x < 3 or y < 3 or x+w > 637 or y+h > 477:
            return None

        m = cv2.moments(cs[0])

        if m["m00"] == 0:
            return None

        result[name] = np.array([
            m["m10"]/m["m00"],
            m["m01"]/m["m00"]
        ])

    return np.array([
        result["BLUE"],
        result["PINK"],
        result["GREEN"]
    ])

def marker_basis(a,b):
    d = b-a
    length = np.linalg.norm(d)

    if length < 15:
        raise RuntimeError("Markers too close")

    forward = d/length
    lateral = np.array([-forward[1],forward[0]])

    return np.column_stack([
        forward,lateral
    ]), length

def capture():
    cap = cv2.VideoCapture(0,cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_FPS,30)

    samples = []
    last = None

    try:
        if not cap.isOpened():
            raise RuntimeError("Camera open failed")

        for i in range(80):
            ok,frame = cap.read()

            if not ok or i < 20:
                continue

            points = detect(frame)

            if points is not None:
                samples.append(points)
                last = frame.copy()
    finally:
        cap.release()

    rate = len(samples)/60

    print("Detection rate:",rate)

    if rate < 0.95:
        raise RuntimeError("Detection rate too low")

    samples = np.array(samples)

    if np.max(np.std(samples,axis=0)) > 1.5:
        raise RuntimeError("Detection unstable")

    return np.median(samples,axis=0),last

def main():
    mode = sys.argv[1]

    points,frame = capture()
    a,b,c = points

    basis,length = marker_basis(a,b)

    if mode == "ref":
        offset = basis.T @ (c-b)/length

        np.savez(
            "top_alignment_ref.npz",
            offset=offset,
            length=length,
            markers=points
        )

        target = c.copy()

        print("Reference saved")
        print("Local offset:",offset)

    elif mode == "check":
        ref = np.load("top_alignment_ref.npz")

        offset = ref["offset"]
        ratio = length/float(ref["length"])

        print("Marker scale ratio:",ratio)

        if not 0.85 <= ratio <= 1.15:
            raise RuntimeError("Pose scale mismatch")

        target = b + length*(basis @ offset)

    else:
        raise RuntimeError("Use ref or check")

    error = c-target

    print("BLUE:",a)
    print("PINK:",b)
    print("CUBE:",c)
    print("TARGET:",target)
    print("ERROR:",error)
    print("Distance:",np.linalg.norm(error))

    def pt(p):
        return tuple(np.round(p).astype(int))

    cv2.circle(frame,pt(a),5,(255,0,0),-1)
    cv2.circle(frame,pt(b),5,(180,100,255),-1)
    cv2.circle(frame,pt(c),6,(0,255,0),-1)
    cv2.circle(frame,pt(target),9,(0,0,255),2)

    cv2.arrowedLine(
        frame,pt(target),pt(c),(0,255,255),2
    )

    cv2.imwrite("top_alignment_preview.jpg",frame)

if __name__ == "__main__":
    main()
