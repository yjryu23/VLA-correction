"""Local empirical Jacobian: displacement mm per joint unit (here degree)."""
import numpy as np


def validate_jacobian(J, max_condition=100.):
    J = np.asarray(J, dtype=float)
    if J.ndim != 2 or J.shape[0] != 2 or J.shape[1] < 2 or not np.isfinite(J).all():
        raise ValueError("Expected finite matrix of shape (2, n>=2)")
    if np.linalg.matrix_rank(J) < 2 or np.linalg.cond(J) > max_condition:
        raise ValueError("Jacobian rank/condition unsafe; stop")
    return J


def fit_jacobian(delta_q_deg, delta_xy_mm):
    """Rows of both arrays represent matched measured perturbations.
    Fit delta_xy = J @ delta_q via least squares near a fixed pregrasp pose.
    """
    dq = np.asarray(delta_q_deg, dtype=float)
    dx = np.asarray(delta_xy_mm, dtype=float)
    if dq.ndim != 2 or dq.shape[1] < 2 or dx.shape != (len(dq), 2):
        raise ValueError("Expected matched (samples, joints) and (samples, 2)")
    if not np.isfinite(dq).all() or not np.isfinite(dx).all():
        raise ValueError("Measurements must be finite")
    if np.linalg.matrix_rank(dq) < dq.shape[1]:
        raise ValueError("Perturbations must identify all selected joints")
    coeff, *_ = np.linalg.lstsq(dq, dx, rcond=None)
    return validate_jacobian(coeff.T)


def correction_step(error_xy_mm, J, gain=0.5, damping=0.5, max_step_deg=1.0):
    """Damped least-squares proposal, bounded by joint-vector norm.
    No hardware action occurs here.
    """
    J = validate_jacobian(J)
    e = np.asarray(error_xy_mm, dtype=float)
    if e.shape != (2,) or not np.isfinite(e).all():
        raise ValueError("Expected finite XY error")
    if not (0 < gain <= 1 and damping > 0 and max_step_deg > 0):
        raise ValueError("Invalid gain, damping, or step limit")
    dq = gain * J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(2), e)
    norm = np.linalg.norm(dq)
    if norm > max_step_deg:
        dq *= max_step_deg / norm
    return dq
