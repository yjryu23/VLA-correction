import cv2
import time
import numpy as np
import os

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig
)

from top_alignment_v3 import detect
from top_alignment import marker_basis

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos"]
STEP = 1.5
MAX_CORRECTION = 1.5

ref = np.load("top_alignment_ref.npz")
offset = ref["offset"]
ref_length = float(ref["length"])

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
cap.set(cv2.CAP_PROP_FPS,30)

if not cap.isOpened():
    raise RuntimeError("Camera open failed")

robot = SO101Follower(
    SO101FollowerConfig(
        port=os.environ.get("FOLLOWER", "/dev/ttyACM0"),
        id="my_follower",
        use_degrees=True,
        max_relative_target=2.0,
        cameras={}
    )
)

def pose():
    return {
        k: float(v)
        for k,v in robot.get_observation().items()
        if k.endswith(".pos")
    }

def angles(p):
    return np.array([p[k] for k in JOINTS])

def settle():
    time.sleep(1.0)
    for _ in range(5):
        ps = []
        for i in range(5):
            ps.append(pose())
            time.sleep(0.15)

        values = np.array([
            list(p.values()) for p in ps
        ])

        if np.max(np.ptp(values,axis=0)) <= 0.35:
            return ps[-1]

    raise RuntimeError("Robot not settled")

def observe():
    samples = []
    frames = []
    last = None
    failures = {
        "camera": 0,
        "detection": 0,
        "scale": 0
    }

    # Discard buffered frames
    start = time.monotonic()
    while time.monotonic()-start < 1.0:
        cap.read()

    for _ in range(60):
        ok, frame = cap.read()

        if not ok:
            failures["camera"] += 1
            continue

        last = frame.copy()
        points = detect(frame)

        if points is None:
            failures["detection"] += 1
            continue

        a,b,c = points
        basis,length = marker_basis(a,b)

        if not 0.85 <= length/ref_length <= 1.15:
            failures["scale"] += 1
            continue

        target = b + length*(basis @ offset)
        samples.append(np.stack([target,c,a,b]))
        frames.append(frame.copy())

    print("Valid frames:",len(samples),"/60",flush=True)
    print("Rejected:",failures,flush=True)

    if last is not None:
        cv2.imwrite("top_probe_debug.jpg",last)

    if len(samples) < 48:
        raise RuntimeError("Insufficient valid frames")

    samples = np.asarray(samples)
    median = np.median(samples,axis=0)

    deviation = np.max(
        np.abs(samples-median),axis=(1,2)
    )

    good = deviation <= 2.5
    print("Stable frames:",int(good.sum()),"/60")

    if good.sum() < 48:
        raise RuntimeError("Marker position unstable")

    stable = samples[good]
    target,c,a,b = np.median(stable,axis=0)

    idx = int(np.argmin(deviation))
    frame = frames[idx]

    def pt(v):
        return tuple(np.round(v).astype(int))

    cv2.circle(frame,pt(a),5,(255,0,0),-1)
    cv2.circle(frame,pt(b),5,(180,100,255),-1)

    return target,c,frame

def move(p):
    robot.send_action(p)
    return settle()

def measure():
    p = settle()
    target,c,frame = observe()
    return p,target,c,frame

def preview(name,target,c,frame):
    def pt(p):
        return tuple(np.round(p).astype(int))

    cv2.circle(frame,pt(target),8,(0,0,255),2)
    cv2.circle(frame,pt(c),5,(0,255,0),-1)
    cv2.arrowedLine(
        frame,pt(target),pt(c),(0,255,255),2
    )
    cv2.imwrite(name,frame)

try:
    print("Camera warming up...")
    start = time.monotonic()

    while time.monotonic()-start < 4:
        cap.read()

    if input("Clear workspace? Type YES: ") != "YES":
        raise RuntimeError("Cancelled")

    robot.connect(calibrate=False)

    p0,t0,c0,f0 = measure()
    e0 = c0-t0

    print("Initial pose:",p0)
    print("Initial error:",e0)
    print("Initial distance:",np.linalg.norm(e0))

    preview("top_before.jpg",t0,c0,f0)

    if np.linalg.norm(e0) < 12:
        raise RuntimeError(
            "Error too small for meaningful test"
        )

    dq_list = []
    dp_list = []

    for joint in JOINTS:
        print("\nPROBE:",joint)

        sign = input(
            "Safe direction: 1=+1.5deg, "
            "2=-1.5deg, 0=cancel: "
        ).strip()

        if sign not in ("1","2"):
            raise RuntimeError("Cancelled")

        pb,tb,cb,_ = measure()

        goal = pb.copy()
        goal[joint] += STEP if sign == "1" else -STEP

        move(goal)
        pm,tm,cm,_ = measure()

        if np.linalg.norm(cm-cb) > 3:
            raise RuntimeError("Cube moved during probe")

        dq = angles(pm)-angles(pb)
        dp = tm-tb

        print("Actual joint change:",dq)
        print("Pixel change:",dp)

        if np.linalg.norm(dq) < 0.5:
            raise RuntimeError("Joint did not move enough")

        dq_list.append(dq)
        dp_list.append(dp)

        move(pb)

        if np.linalg.norm(angles(pose())-angles(pb)) > 0.8:
            raise RuntimeError("Return pose mismatch")

    Q = np.column_stack(dq_list)
    P = np.column_stack(dp_list)

    if np.linalg.cond(Q) > 10:
        raise RuntimeError("Invalid joint measurements")

    J = P @ np.linalg.inv(Q)

    print("\nJacobian:\n",J)
    print("Condition:",np.linalg.cond(J))

    if np.linalg.cond(J) > 15:
        raise RuntimeError("Two-axis control unreliable")

    p,t,c,frame = measure()
    e = c-t

    if np.linalg.norm(c-c0) > 3:
        raise RuntimeError("Cube position changed")

    np.savez(
        "top_jacobian_local.npz",
        J=J,
        q=angles(p),
        target=t,
        offset=offset
    )

    dq = 0.7 * J.T @ np.linalg.solve(
        J @ J.T + 0.25*np.eye(2),e
    )

    n = np.linalg.norm(dq)

    if n > MAX_CORRECTION:
        dq *= MAX_CORRECTION/n

    predicted = np.linalg.norm(e-J@dq)

    print("\nCurrent error:",e)
    print("Current distance:",np.linalg.norm(e))
    print("Correction degrees:",dq)
    print("Predicted distance:",predicted)

    if np.linalg.norm(e)-predicted < 2:
        raise RuntimeError("Predicted improvement too small")

    if input("Apply correction? Type YES: ") != "YES":
        raise RuntimeError("Cancelled")

    goal = p.copy()

    for joint,delta in zip(JOINTS,dq):
        goal[joint] += float(delta)

    move(goal)

    p1,t1,c1,f1 = measure()
    e1 = c1-t1

    preview("top_after.jpg",t1,c1,f1)

    before = np.linalg.norm(e)
    after = np.linalg.norm(e1)

    print("\n===== FINAL RESULT =====")
    print("Actual correction:",angles(p1)-angles(p))
    print("Before:",before)
    print("After:",after)
    print("Improvement:",100*(before-after)/before,"%")

    if np.linalg.norm(c1-c) > 3:
        print("INVALID: cube moved")
    elif after < before-2:
        print("PASS: visual error reduced")
    else:
        print("FAIL: insufficient improvement")

finally:
    cap.release()

    if robot.is_connected:
        try:
            robot.send_action(pose())
        finally:
            input(
                "Support arm safely before torque off. "
                "Press Enter to disconnect: "
            )
            robot.disconnect()
