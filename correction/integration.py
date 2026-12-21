"""Read-only bridge from LeRobot raw observations to the correction detector.

No policy modification, motor command, camera connection or calibration assumption.
The pixel vector is target minus MARKER, not target minus actual grasp point.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import time
from typing import Any, Mapping

import cv2
import numpy as np

from .detection import detect_pair


TARGET_COLORS = {"red", "yellow", "green"}
FIELDS = [
    "sample", "observed_monotonic_s", "logged_monotonic_s", "camera_key",
    "target_color", "status", "target_x_px", "target_y_px",
    "marker_x_px", "marker_y_px", "marker_error_x_px", "marker_error_y_px",
    "marker_error_norm_px", "measured_positions_json",
]


@dataclass(frozen=True)
class ShadowSettings:
    target_color: str
    camera_key: str
    color_order: str
    sample_interval_s: float = 0.25

    def __post_init__(self):
        if self.target_color not in TARGET_COLORS:
            raise ValueError("Specify target color: red, yellow or green")
        if not self.camera_key:
            raise ValueError("Specify the actual key in the RAW observation")
        if self.color_order not in {"RGB", "BGR"}:
            raise ValueError("Explicitly specify RGB or BGR from the camera configuration")
        if not math.isfinite(self.sample_interval_s) or self.sample_interval_s <= 0:
            raise ValueError("sample_interval_s must be finite and positive")


def inspect_observation(obs: Mapping[str, Any], settings: ShadowSettings) -> dict:
    """Return detection fields and measured joint positions without issuing commands."""
    if not isinstance(obs, Mapping):
        raise TypeError("Expected LeRobot raw observation mapping")
    positions = {}
    for key, value in obs.items():
        if isinstance(key, str) and key.endswith(".pos"):
            try:
                scalar = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(scalar):
                positions[key] = scalar
    row = {"camera_key": settings.camera_key, "target_color": settings.target_color,
           "measured_positions_json": json.dumps(positions, sort_keys=True)}
    frame = obs.get(settings.camera_key)
    if frame is None:
        return dict(row, status="camera_key_missing")
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3
            or frame.shape[0] == 0 or frame.shape[1] == 0):
        return dict(row, status="unsupported_frame_format")
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if settings.color_order == "RGB" else frame
    target, marker = detect_pair(bgr, settings.target_color)
    if target is not None:
        row.update(target_x_px=target.center_px[0], target_y_px=target.center_px[1])
    if marker is not None:
        row.update(marker_x_px=marker.center_px[0], marker_y_px=marker.center_px[1])
    if target is None or marker is None:
        return dict(row, status="missing_or_ambiguous_detection")
    dx, dy = np.asarray(target.center_px) - np.asarray(marker.center_px)
    return dict(row, status="both_detected", marker_error_x_px=float(dx),
                marker_error_y_px=float(dy), marker_error_norm_px=float(np.hypot(dx, dy)))


class ShadowObserver:
    """Sample and log a raw observation; never calls a robot or policy."""
    def __init__(self, settings: ShadowSettings, log_path: str | Path):
        self.settings = settings
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents silently replacing a previous trial.
        self.file = self.path.open("x", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=FIELDS)
        self.writer.writeheader()
        self.file.flush()
        self.last_logged = None
        self.n = 0

    def sample(self, obs: Mapping[str, Any], *, observed_at=None, now=None):
        now = time.monotonic() if now is None else float(now)
        if not math.isfinite(now):
            raise ValueError("Invalid sample timestamp")
        if self.last_logged is not None and now - self.last_logged < self.settings.sample_interval_s:
            return None
        row = inspect_observation(obs, self.settings)
        self.n += 1
        row.update(sample=self.n, observed_monotonic_s=observed_at,
                   logged_monotonic_s=now)
        self.writer.writerow(row)
        self.file.flush()
        self.last_logged = now
        return row

    def close(self):
        self.file.close()
