import cv2
import numpy as np
import top_alignment as m
from top_alignment_v2 import capture

def detect(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = {}
    kernel = np.ones((3,3), np.uint8)

    for name in ["BLUE", "PINK", "GREEN"]:
        mask = np.zeros(hsv.shape[:2], np.uint8)

        for lo, hi in m.RANGES[name]:
            mask |= cv2.inRange(
                hsv, np.array(lo), np.array(hi)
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

        candidates = []

        for c in contours:
            area = cv2.contourArea(c)

            if not 60 <= area <= 20000:
                continue

            x,y,w,h = cv2.boundingRect(c)
            if x < 3 or y < 3 or x+w > 637 or y+h > 477:
                continue

            mm = cv2.moments(c)

            if mm["m00"] == 0:
                continue

            center = np.array([
                mm["m10"]/mm["m00"],
                mm["m01"]/mm["m00"]
            ])

            if name == "PINK":
                distance = np.linalg.norm(
                    center-result["BLUE"]
                )

                if not 15 <= distance <= 150:
                    continue

            candidates.append((area, center))

        if not candidates:
            return None

        result[name] = max(
            candidates, key=lambda x: x[0]
        )[1]

    return np.array([
        result["BLUE"],
        result["PINK"],
        result["GREEN"]
    ])

m.detect = detect
m.capture = capture

if __name__ == "__main__":
    m.main()
