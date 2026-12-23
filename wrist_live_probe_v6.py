import time
import json
import numpy as np

from correction.jacobian import correction_step

KEYS = ["shoulder_pan.pos", "shoulder_lift.pos"]


def run_live_probe(robot, corrector, camera_key,
                   color_order, folder, save_observation,
                   shutdown_event, progress):

    def observe():
        if shutdown_event.is_set():
            raise RuntimeError("Shutdown requested")

        obs = robot.get_observation()

        result = corrector.observe(
            obs[camera_key],
            color_order=color_order
        )

        if result.get("error") is None:
            print(
                "[SideCam] Visibility:",
                result.get("status"),
                flush=True
            )

            save_observation(
                obs, f"occluded_{time.time_ns()}"
            )

            raise RuntimeError("Cube detection failed")

        if result.get("margin", 0) < 20:
            raise RuntimeError("Near image boundary")

        if obs["gripper.pos"] < 30:
            raise RuntimeError("Gripper not open")

        p = corrector.ref_center - np.array(result["error"])

        return obs, p

    def measure():
        for attempt in range(4):
            samples = []

            for _ in range(6):
                samples.append(observe())
                time.sleep(0.12)

            positions = np.array([p for _, p in samples])

            names = [
                k for k in samples[0][0]
                if k.endswith(".pos")
            ]

            angles = np.array([
                [obs[k] for k in names]
                for obs, _ in samples
            ])

            if (
                np.max(np.ptp(angles, axis=0)) <= 0.35
                and np.max(np.ptp(positions, axis=0)) <= 2
            ):
                return (
                    samples[-1][0],
                    np.median(positions, axis=0)
                )

        raise RuntimeError("Robot or image not settled")

    def joint_vector(obs):
        return np.array([obs[k] for k in KEYS])

    print("\n[Live] Holding current position", flush=True)

    obs = robot.get_observation()

    hold = {
        k: float(v)
        for k, v in obs.items()
        if k.endswith(".pos")
    }

    robot.send_action(hold)
    time.sleep(1)

    obs = None

    for attempt in range(3):
        try:
            obs, p0 = measure()
            break

        except RuntimeError as exc:
            if str(exc) not in (
                "Cube detection failed",
                "Near image boundary",
                "Robot or image not settled"
            ):
                raise

            print(
                f"[SideCam] Observation retry {attempt+1}/3:",
                exc, flush=True
            )
            time.sleep(0.2)

    if obs is None:
        print(
            "[SideCam] Object may be occluded. "
            "Skip visual correction.",
            flush=True
        )
        return "skip"

    save_observation(obs, "held_pose")

    result = corrector.observe(
        obs[camera_key],
        color_order=color_order
    )

    print("[SideCam] Area ratio:",
          result.get("area_ratio"), flush=True)

    print(
        "[SideCam] Reference target is provisional",
        flush=True
    )

    origin = joint_vector(obs)

    # 좌우 정렬을 우선 개선하면서
    # 현재 영상의 세로 위치를 유지
    target = np.asarray(
        corrector.ref_center,
        dtype=float
    ).copy()

    print("[Live] Current center:", p0)
    print("[Live] Provisional target:", target)

    initial_error = float(
        np.linalg.norm(target - p0)
    )

    print("[Live] Initial 2D error:",
          initial_error, flush=True)

    if initial_error < 10:
        print("[Live] Within 2D tolerance")
        return "skip"

    columns = []

    for key in KEYS:

        before, pb = measure()

        print("\n[Probe]", key)
        print("Current angle:", before[key])
        print("Current center:", pb)

        direction = input(
            "방향 선택 (1: +2도 / 2: -2도 / 0: 취소): "
        ).strip()

        print("[Input] Received:", repr(direction),
              flush=True)

        direction = {
            "1": "+",
            "2": "-",
            "＋": "+",
            "－": "-",
            "−": "-"
        }.get(direction, direction)

        if direction not in ("+", "-"):
            print("[Live] Cancelled")
            return

        step = 2.0 if direction == "+" else -2.0

        current, pc = measure()

        if any(
            abs(current[k] - before[k]) > 0.3
            for k in before
            if k.endswith(".pos")
        ):
            raise RuntimeError("Pose changed")

        drift = float(np.linalg.norm(pc - pb))

        print("[Probe] Image drift:", drift, flush=True)

        if drift > 3.0:
            raise RuntimeError("Large scene change")

        latest, latest_p = measure()

        fresh_drift = float(
            np.linalg.norm(latest_p - pc)
        )

        print("[Probe] Latest image drift:",
              fresh_drift, flush=True)

        if fresh_drift > 1.0:
            raise RuntimeError("Image still unstable")

        if np.linalg.norm(latest_p - pb) > 3.0:
            raise RuntimeError("Cumulative scene change")

        if any(
            abs(latest[k] - before[k]) > 0.3
            for k in before
            if k.endswith(".pos")
        ):
            raise RuntimeError("Joint pose changed")

        current = latest
        pc = latest_p

        print("[Probe] Stable baseline:", pc,
              flush=True)

        goal = float(current[key] + step)

        progress["probe_sent"] = True
        robot.send_action({key: goal})
        time.sleep(1)

        after, pa = measure()

        dq = after[key] - current[key]
        dp = pa - pc

        print("[Probe] Actual angle:", dq)
        print("[Probe] Pixel movement:", dp)

        if abs(dq) < 0.3:
            raise RuntimeError("Insufficient motor movement")

        if np.linalg.norm(dp) < 1:
            raise RuntimeError("Insufficient visual movement")

        if any(
            abs(after[k] - current[k]) > 0.3
            for k in current
            if k.endswith(".pos") and k != key
        ):
            raise RuntimeError("Other joint moved")

        columns.append(dp / dq)

    J = np.column_stack(columns)

    print("\n[Live] Local Jacobian:\n", J)
    print("[Live] Condition:", np.linalg.cond(J))

    np.save(folder / "local_jacobian.npy", J)

    if (
        np.linalg.matrix_rank(J) != 2
        or np.linalg.cond(J) > 20
    ):
        raise RuntimeError("Local Jacobian unreliable")

    obs, p = measure()

    e = target - p
    d0 = np.linalg.norm(e)

    dq = correction_step(
        e, J,
        gain=0.5,
        damping=0.5,
        max_step_deg=1.5
    )

    goal = joint_vector(obs) + dq

    if np.linalg.norm(goal - origin) > 4:
        raise RuntimeError("Cumulative movement limit")

    print("\n===== 실제 보정 후보 =====")
    print("Before error:", d0)
    print("Correction angles:", dq)
    print("Expected movement:", J @ dq)

    if np.linalg.norm(e - J @ dq) >= d0:
        raise RuntimeError("No predicted improvement")

    if input(
        "충돌 여유 확인 후 MOVE 입력: "
    ).strip() != "MOVE":
        return

    check, check_p = measure()

    if any(
        abs(check[k] - obs[k]) > 0.3
        for k in obs
        if k.endswith(".pos")
    ):
        raise RuntimeError("Pose changed")

    if np.linalg.norm(check_p - p) > 1:
        raise RuntimeError("Scene changed")

    robot.send_action(dict(zip(KEYS, map(float, goal))))

    time.sleep(1)

    after, p1 = measure()

    d1 = np.linalg.norm(target - p1)

    print("\n===== 실제 보정 결과 =====")
    print("Before:", d0)
    print("After:", d1)
    print("Improvement:", d0 - d1)
    print("Actual pixel movement:", p1 - p)

    np.savez(
        folder / "live_result.npz",
        J=J,
        target=target,
        before=p,
        after=p1,
        error_before=d0,
        error_after=d1,
        commanded_dq=dq,
        actual_dq=joint_vector(after)-joint_vector(obs)
    )

    save_observation(after, "corrected_pose")

    net = np.linalg.norm(target - p0) - d1
    print("[Live] Net improvement:", net)
    if d1 < d0 and net > 0:
        print("[Live] 2D correction improved")
        return "completed"

    print("[Live] No net improvement")
    return "not_improved"
