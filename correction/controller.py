"""Hardware-independent closed-loop logic: callbacks must be supplied.
Only mock callbacks are included in this starter.
"""
from dataclasses import dataclass
import numpy as np
from .jacobian import validate_jacobian, correction_step


@dataclass(frozen=True)
class Settings:
    # MOCK settings, not validated on SO-101.
    tolerance_mm: float = 15.0
    max_initial_error_mm: float = 40.
    max_iterations: int = 30
    max_step_deg: float = 1.
    max_total_deg: float = 15.
    min_improvement_mm: float = 0.05
    max_stalled_steps: int = 3
    gain: float = .5
    damping: float = .5


def run_closed_loop(observe, apply_delta, J, settings=Settings()):
    """observe() -> (target_xy_mm, gripper_xy_mm) or None.
    apply_delta(dq_deg) -> bool, only True if movement completed.
    Return (status, history). No real robot adapter is provided.
    """
    J = validate_jacobian(J)
    s = settings
    if not (0 < s.tolerance_mm < s.max_initial_error_mm and s.max_iterations > 0
            and s.max_total_deg > 0 and s.max_stalled_steps > 0
            and s.min_improvement_mm >= 0 and s.max_step_deg > 0
            and 0 < s.gain <= 1 and s.damping > 0):
        raise ValueError("Invalid controller settings")
    history, traveled, previous_norm, stalled = [], 0., None, 0
    reference_target = None
    for i in range(s.max_iterations + 1):
        observation = observe()
        if observation is None:
            return "missing_or_ambiguous_detection", history
        target, grip = map(lambda a: np.asarray(a, dtype=float), observation)
        if any(p.shape != (2,) or not np.isfinite(p).all() for p in (target, grip)):
            return "invalid_observation", history
        if reference_target is None:
            reference_target = target.copy()
        if np.linalg.norm(target - reference_target) > s.tolerance_mm:
            return "target_moved", history
        e = target - grip
        distance = float(np.linalg.norm(e))
        history.append(dict(iteration=i, target_x_mm=target[0], target_y_mm=target[1],
                            gripper_x_mm=grip[0], gripper_y_mm=grip[1],
                            error_x_mm=e[0], error_y_mm=e[1], error_mm=distance,
                            commanded_deg=0.))
        if distance <= s.tolerance_mm:
            return "converged", history
        if distance > s.max_initial_error_mm:
            return "error_out_of_range", history
        if i == s.max_iterations:
            return "iteration_limit", history
        if previous_norm is not None:
            stalled = stalled + 1 if previous_norm-distance < s.min_improvement_mm else 0
            if stalled >= s.max_stalled_steps:
                return "not_improving", history
        dq = correction_step(e, J, s.gain, s.damping, s.max_step_deg)
        magnitude = float(np.linalg.norm(dq))
        if traveled + magnitude > s.max_total_deg:
            return "total_motion_limit", history
        if not apply_delta(dq):
            return "motion_rejected", history
        traveled += magnitude
        history[-1]["commanded_deg"] = magnitude
        previous_norm = distance
    raise AssertionError("Unreachable")
