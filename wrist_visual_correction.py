from pathlib import Path

import cv2
import numpy as np

from correction.detection import detect_color, DEFAULT_HSV
from correction.jacobian import correction_step

BASE = Path(__file__).resolve().parent


class WristVisualCorrection:

    def __init__(self):
        ref = np.load(BASE / "wrist_reference.npz")

        self.ref_center = ref["center"]
        self.ref_area = float(ref["area"])

        self.J = np.load(
            BASE / "wrist_jacobian_candidate.npy"
        )

        if np.linalg.matrix_rank(self.J) != 2:
            raise RuntimeError("Invalid Jacobian")

        self.hsv = DEFAULT_HSV.copy()
        self.hsv["green"] = [
            ((40, 80, 70), (85, 255, 255))
        ]

        self.tolerance = 3.0
        self.max_error = 9.0

        print("[Wrist] Correction module loaded")
        print("[Wrist] Reference:", self.ref_center)
        print("[Wrist] Jacobian:\n", self.J)

    def evaluate(self, center, area):
        error = self.ref_center - center
        distance = float(np.linalg.norm(error))
        ratio = float(area / self.ref_area)

        result = {
            "error": error.tolist(),
            "distance": distance,
            "area_ratio": ratio,
            "dq": None
        }

        if not 0.95 <= ratio <= 1.05:
            result["status"] = "area_mismatch"
            return result

        if distance <= self.tolerance:
            result["status"] = "within_tolerance"
            return result

        if distance > self.max_error:
            result["status"] = "out_of_range"
            return result

        dq = correction_step(
            error,
            self.J,
            gain=0.5,
            damping=0.5,
            max_step_deg=1.5
        )

        result["status"] = "candidate"
        result["dq"] = dq.tolist()

        return result

    def observe(self, image, color_order="RGB"):
        frame = np.asarray(image)

        if frame.shape != (480, 640, 3):
            return {"status": "resolution_mismatch"}

        if frame.dtype != np.uint8:
            return {"status": "dtype_mismatch"}

        if color_order == "RGB":
            frame = cv2.cvtColor(
                frame, cv2.COLOR_RGB2BGR
            )
        elif color_order != "BGR":
            return {"status": "invalid_color_order"}

        target = detect_color(
            frame,
            "green",
            hsv_ranges=self.hsv,
            min_area=1000,
            max_area=frame.shape[0]*frame.shape[1]*0.7
        )

        if target is None:
            return {"status": "detection_failed"}

        x, y, w, h = target.bbox

        margin = min(
            x, y,
            frame.shape[1] - x - w,
            frame.shape[0] - y - h
        )

        if margin < 10:
            return {"status": "near_image_boundary"}

        result = self.evaluate(
            np.array(target.center_px),
            target.area_px
        )

        result["margin"] = int(margin)
        return result


if __name__ == "__main__":
    module = WristVisualCorrection()

    data = np.load(
        BASE / "wrist_error_result.npz"
    )

    result = module.evaluate(
        data["current_center"],
        float(data["current_area"])
    )

    print("\n===== Offline correction test =====")

    for key, value in result.items():
        print(key, ":", value)
