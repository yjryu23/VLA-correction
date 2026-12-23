import cv2
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Camera open failed")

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
                    time.sleep(0.05)
                    continue

                ok, jpg = cv2.imencode(".jpg", frame)
                if not ok:
                    continue

                data = jpg.tobytes()

                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + data + b"\r\n"
                )
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass

try:
    server = HTTPServer(("127.0.0.1", 8765), Handler)
    print("Open http://localhost:8765", flush=True)
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    cap.release()
