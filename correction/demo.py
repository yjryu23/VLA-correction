"""Offline demonstration: generates BGR images and simulates XY movement.
No camera, robot, serial port, or model is opened.
"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from .detection import detect_pair, annotate
from .calibration import fit_homography, pixel_to_mm
from .jacobian import fit_jacobian
from .controller import run_closed_loop

PIX_PER_MM = 2.
TRUE_J = np.array([[3., 0.5], [-0.4, 3.2]])
MOCK_MARKER_OFFSET_MM = np.array([20., 0.])  # marker minus grasp point
TARGET_BGR = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 255, 0)}


def draw_scene(target_xy, marker_xy, target_color):
    frame = np.full((480, 640, 3), 45, dtype=np.uint8)
    target = tuple(np.round(np.asarray(target_xy)*PIX_PER_MM).astype(int))
    marker = tuple(np.round(np.asarray(marker_xy)*PIX_PER_MM).astype(int))
    cv2.circle(frame, target, 12, TARGET_BGR[target_color], -1)
    cv2.circle(frame, marker, 8, (255, 0, 0), -1)
    return frame


def demo(output, color="red"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pixels = np.array([[0,0], [600,0], [600,440], [0,440]], dtype=float)
    H = fit_homography(pixels, pixels / PIX_PER_MM)
    perturbations = np.array([[1,0],[-1,0],[0,1],[0,-1]], dtype=float)
    J = fit_jacobian(perturbations, perturbations @ TRUE_J.T)
    target, grip = np.array([150., 100.]), np.array([126., 116.])
    latest = [None]

    def observe():
        frame = draw_scene(target, grip + MOCK_MARKER_OFFSET_MM, color)
        t, g = detect_pair(frame, color)
        latest[0] = annotate(frame, t, g)
        if t is None or g is None:
            return None
        grip_xy = pixel_to_mm(g.center_px, H) - MOCK_MARKER_OFFSET_MM
        grip_px = tuple(np.round(grip_xy * PIX_PER_MM).astype(int))
        cv2.drawMarker(latest[0], grip_px, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        cv2.putText(latest[0], "grasp reference", (grip_px[0]+5, grip_px[1]+16),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1)
        return pixel_to_mm(t.center_px, H), grip_xy

    def apply_delta(dq):
        grip[:] += TRUE_J @ dq
        return True

    for name, frame in [("sample.png", draw_scene(target, grip + MOCK_MARKER_OFFSET_MM, color))]:
        if not cv2.imwrite(str(output / name), frame):
            raise OSError(f"Could not write {name}")
    observe()
    cv2.imwrite(str(output / "before.png"), latest[0])
    status, history = run_closed_loop(observe, apply_delta, J)
    cv2.imwrite(str(output / "after.png"), latest[0])
    if history:
        with (output / "correction_log.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(f"MOCK ONLY: {status}, {history[0]['error_mm']:.2f} -> "
              f"{history[-1]['error_mm']:.2f} mm, {len(history)-1} moves")
    return status, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="correction_outputs")
    parser.add_argument("--color", choices=list(TARGET_BGR), default="red")
    args = parser.parse_args()
    status, _ = demo(args.output, args.color)
    raise SystemExit(0 if status == "converged" else 1)
