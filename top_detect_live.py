import cv2
import numpy as np
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Top camera open failed")

ranges = {
    "BLUE": [
        ((90, 70, 55), (135, 255, 255))
    ],
    "PINK": [
        ((0, 35, 100), (12, 255, 255)),
        ((155, 35, 100), (179, 255, 255))
    ],
    "GREEN": [
        ((40, 80, 50), (85, 255, 255))
    ]
}

colors = {
    "BLUE": (255, 120, 0),
    "PINK": (180, 100, 255),
    "GREEN": (0, 255, 0)
}

history = deque(maxlen=60)
kernel = np.ones((3, 3), np.uint8)

def detect(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    centers = {}

    for name, intervals in ranges.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)

        for lower, upper in intervals:
            mask |= cv2.inRange(
                hsv, np.array(lower), np.array(upper)
            )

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

        candidates = [
            c for c in contours
            if 60 <= cv2.contourArea(c) <= 20000
        ]

        for c in candidates:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(
                frame, (x, y), (x+w, y+h),
                colors[name], 2
            )

        if len(candidates) != 1:
            continue

        c = candidates[0]
        x, y, w, h = cv2.boundingRect(c)

        if x < 3 or y < 3 or x+w > 637 or y+h > 477:
            continue

        m = cv2.moments(c)

        if m["m00"] == 0:
            continue

        cx = int(m["m10"] / m["m00"])
        cy = int(m["m01"] / m["m00"])

        centers[name] = (cx, cy)

        cv2.circle(frame, (cx, cy), 5, colors[name], -1)

        cv2.putText(
            frame, f"{name} ({cx},{cy})",
            (x, max(18, y-8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, colors[name], 2
        )

    if "BLUE" in centers and "PINK" in centers:
        cv2.arrowedLine(
            frame,
            centers["BLUE"],
            centers["PINK"],
            (0, 255, 255), 2
        )

    history.append(len(centers) == 3)
    rate = 100 * sum(history) / len(history)

    cv2.putText(
        frame,
        f"Detected: {len(centers)}/3 | Rate: {rate:.1f}%",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    return frame

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )
        self.end_headers()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue

                frame = detect(frame)
                ok, jpg = cv2.imencode(".jpg", frame)

                if ok:
                    self.wfile.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + jpg.tobytes() + b"\r\n"
                    )

        except (BrokenPipeError, ConnectionResetError):
            pass

try:
    print("Open http://localhost:8765", flush=True)
    HTTPServer(
        ("127.0.0.1", 8765), Handler
    ).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    cap.release()
