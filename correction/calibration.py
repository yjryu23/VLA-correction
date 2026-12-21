"""Planar pixel-to-millimetre transform. Use actual measured points later."""
import cv2
import numpy as np


def fit_homography(pixel_points, xy_mm_points):
    """Fit from >=4 paired noncollinear points on the same plane."""
    src = np.asarray(pixel_points, dtype=np.float64)
    dst = np.asarray(xy_mm_points, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("At least four paired 2-D points are required")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Calibration points must be finite")
    if (np.linalg.matrix_rank(src - src.mean(axis=0)) < 2 or
            np.linalg.matrix_rank(dst - dst.mean(axis=0)) < 2):
        raise ValueError("Calibration points cannot be collinear")
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError("Invalid homography")
    return H


def pixel_to_mm(point_px, H):
    point = np.asarray(point_px, dtype=float)
    H = np.asarray(H, dtype=float)
    if point.shape != (2,) or H.shape != (3, 3) or not np.isfinite(point).all() or not np.isfinite(H).all():
        raise ValueError("Expected finite XY point and 3x3 matrix")
    p = H @ np.r_[point, 1.]
    if abs(p[2]) < 1e-10:
        raise ValueError("Point projects to infinity")
    xy = p[:2] / p[2]
    if not np.isfinite(xy).all():
        raise ValueError("Invalid projected coordinates")
    return xy


def calibration_rmse(pixel_points, xy_mm_points, H):
    predicted = np.array([pixel_to_mm(p, H) for p in pixel_points])
    residual = predicted - np.asarray(xy_mm_points, dtype=float)
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
