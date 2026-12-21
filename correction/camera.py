"""Capture BGR frames using OpenCV or read an image without hardware."""
from pathlib import Path
import cv2
import numpy as np


class Camera:
    """Only an image source: this class never sends robot commands."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index, self.width, self.height = index, width, height
        self._cap = None

    def __enter__(self):
        self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            self.close()
            raise RuntimeError(f"Cannot open camera index {self.index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return self

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError("Camera is not open; use 'with Camera(...)'.")
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError("Could not read a valid camera frame")
        return frame

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def read_image(path: str | Path) -> np.ndarray:
    """Return a BGR image, or raise an informative error."""
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return frame
