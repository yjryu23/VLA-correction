"""Conservative HSV-based detection of target and gripper reference."""
from dataclasses import dataclass
import cv2
import numpy as np

# Example ranges ONLY; tune on photos from the actual camera and lighting.
# OpenCV uint8 HSV: H=0..179, S/V=0..255. Red wraps around zero.
DEFAULT_HSV = {
    "red": [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    "yellow": [((20, 100, 70), (35, 255, 255))],
    "green": [((40, 100, 70), (85, 255, 255))],
    "blue": [((95, 100, 70), (135, 255, 255))],
}


@dataclass(frozen=True)
class Detection:
    center_px: tuple[float, float]
    area_px: float
    bbox: tuple[int, int, int, int]


def detect_color(frame: np.ndarray, color: str, *, hsv_ranges=None,
                 min_area: float = 80, max_area: float = 20000) -> Detection | None:
    """Return unique valid contour, else None (absent or ambiguous)."""
    ranges = DEFAULT_HSV if hsv_ranges is None else hsv_ranges
    if color not in ranges:
        raise ValueError(f"No HSV range for {color}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image")
    if not 0 < min_area < max_area:
        raise ValueError("Require 0 < min_area < max_area")
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for lower, upper in ranges[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(
            hsv, np.asarray(lower, dtype=np.uint8), np.asarray(upper, dtype=np.uint8)))
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        if area > max_area:
            return None
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == frame.shape[1] or y + h == frame.shape[0]:
            return None  # clipped object
        center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        candidates.append(Detection(center, area, (x, y, w, h)))
    return candidates[0] if len(candidates) == 1 else None


def detect_pair(frame: np.ndarray, target_color: str, marker_color: str = "blue",
                *, hsv_ranges=None, target_min_area=80, marker_min_area=80):
    if target_color == marker_color:
        raise ValueError("Target and gripper marker must have distinct colors")
    target = detect_color(frame, target_color, hsv_ranges=hsv_ranges, min_area=target_min_area)
    marker = detect_color(frame, marker_color, hsv_ranges=hsv_ranges, min_area=marker_min_area)
    return target, marker


def annotate(frame, target, marker):
    out = frame.copy()
    for label, detection, color in (("target", target, (0, 255, 255)),
                                     ("marker", marker, (255, 180, 0))):
        if detection is None:
            continue
        x, y, w, h = detection.bbox
        p = tuple(round(v) for v in detection.center_px)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 1)
        cv2.drawMarker(out, p, color, cv2.MARKER_CROSS, 12, 2)
        cv2.putText(out, f"{label} {p}", (x, max(14, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    if target and marker:
        cv2.arrowedLine(out, tuple(round(v) for v in marker.center_px),
                        tuple(round(v) for v in target.center_px), (255, 255, 255), 1)
    return out
