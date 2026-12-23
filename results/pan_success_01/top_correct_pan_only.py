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

JOINTS = ["shoulder_pan.pos", "elbow_flex.pos"]
STEP = 2.0
MAX_CORRECTION = 2.0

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

from top_alignment import RANGES

ref_markers = ref["markers"]
ref_vector = ref_markers[1] - ref_markers[0]

def detect_anchored(frame):
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    result = {}
    kernel = np.ones((3,3),np.uint8)

    for name in ["BLUE","PINK","GREEN"]:
        mask = np.zeros(hsv.shape[:2],np.uint8)

        for lo,hi in RANGES[name]:
            mask |= cv2.inRange(
                hsv,np.array(lo),np.array(hi)
            )

        mask = cv2.morphologyEx(
            mask,cv2.MORPH_OPEN,kernel
        )
        mask = cv2.morphologyEx(
            mask,cv2.MORPH_CLOSE,kernel
        )

        cs,_ = cv2.findContours(
            mask,cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []
        areas = []

        for c in cs:
            if not 60 <= cv2.contourArea(c) <= 20000:
                continue

            x,y,w,h = cv2.boundingRect(c)
            if x < 3 or y < 3 or x+w > 637 or y+h > 477:
                continue

            mm = cv2.moments(c)

            if mm["m00"] == 0:
                continue

            center = np.array([
                mm["m10"]/mm["m00"],
                mm["m01"]/mm["m00"]
            ])

            candidates.append(center)
            areas.append(cv2.contourArea(c))

        if not candidates:
            return None

        if name == "PINK":
            expected = result["BLUE"] + ref_vector

            ranked = sorted(
                candidates,
                key=lambda c: np.linalg.norm(c-expected)
            )

            d = np.linalg.norm(ranked[0]-expected)

            if d > 15:
                return None

            if len(ranked) > 1:
                d2 = np.linalg.norm(ranked[1]-expected)
                if d2 <= 15 and d2-d < 3:
                    return None

            result[name] = ranked[0]
        elif name == "GREEN":
            order = np.argsort(areas)[::-1]

            if len(order) > 1:
                if areas[order[0]] < 1.5 * areas[order[1]]:
                    return None

            result[name] = candidates[order[0]]
        else:
            if len(candidates) != 1:
                return None
            result[name] = candidates[0]

    return np.array([
        result["BLUE"],
        result["PINK"],
        result["GREEN"]
    ])

def _observe_once():
    samples = []
    frames = []
    indices = []

    start = time.monotonic()

    while time.monotonic()-start < 1:
        cap.read()

    for i in range(60):
        ok,frame = cap.read()

        if not ok:
            continue

        points = detect_anchored(frame)

        if points is None:
            continue

        a,b,c = points
        basis,length = marker_basis(a,b)

        if not 0.85 <= length/ref_length <= 1.15:
            continue

        target = b + length*(basis @ offset)

        samples.append(np.stack([target,c,a,b]))
        frames.append(frame.copy())
        indices.append(i)

    print("Valid frames:",len(samples),"/60")

    if len(samples) < 48:
        raise RuntimeError("Anchored detection failed")

    samples = np.asarray(samples)
    indices = np.asarray(indices)
    median = np.median(samples,axis=0)

    deviation = np.max(
        np.abs(samples-median),axis=(1,2)
    )

    good = deviation <= 2.5

    print("Stable frames:",int(good.sum()),"/60")

    idx = int(np.argmin(deviation))
    frame = frames[idx]

    target,c,a,b = np.median(
        samples[good],axis=0
    ) if good.any() else median

    def pt(v):
        return tuple(np.round(v).astype(int))

    cv2.circle(frame,pt(a),5,(255,0,0),-1)
    cv2.circle(frame,pt(b),5,(180,100,255),-1)
    cv2.circle(frame,pt(c),5,(0,255,0),-1)
    cv2.circle(frame,pt(target),8,(0,0,255),2)

    cv2.imwrite("top_probe_debug.jpg",frame)

    if good.sum() < 42:
        raise RuntimeError("Too many outliers")

    blocks = []

    for k in range(3):
        group = (
            good &
            (indices >= k*20) &
            (indices < (k+1)*20)
        )

        if group.sum() < 12:
            raise RuntimeError("Unstable time block")

        blocks.append(
            np.median(samples[group],axis=0)
        )

    drift = np.max(
        np.ptp(np.asarray(blocks),axis=0)
    )

    print("Temporal drift:",round(float(drift),3),"px")

    if drift > 2:
        raise RuntimeError("Position drifting")

    return target,c,frame

def observe():
    for attempt in range(3):
        try:
            return _observe_once()
        except RuntimeError as e:
            if str(e) != "Anchored detection failed":
                raise
            print(f"Detection retry {attempt+1}/3", flush=True)
            if attempt == 2:
                raise
            time.sleep(0.5)


def move(p):
    print("Requested elbow:", p["elbow_flex.pos"])

    sent = robot.send_action(p)
    print("Sent elbow:", sent["elbow_flex.pos"])

    goal = robot.bus.sync_read("Goal_Position")
    print("Motor goal elbow:", goal["elbow_flex"])

    for i in range(6):
        time.sleep(0.5)
        current = pose()
        print("Actual elbow:", current["elbow_flex.pos"])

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

    # PAN ONLY CORRECTION
    p = pose()

    # Previously measured local pixel Jacobian
    J = np.array([4.65, 2.03])
    u = J / np.linalg.norm(J)

    e = c0 - t0

    lateral = float(e @ u)

    dq = float(np.clip(
        0.7 * (J @ e) / (J @ J),
        -2.0, 2.0
    ))

    print("Initial error:", e)
    print("Pan-axis error:", lateral, "px")
    print("Pan correction:", dq, "deg")
    print("Predicted error:", e - J * dq)

    if not np.isfinite(dq):
        raise RuntimeError("Invalid correction")

    if abs(lateral) < 3:
        print("Already aligned along Pan axis")
        raise SystemExit(0)

    if input("Apply PAN ONLY? Type YES: ") != "YES":
        raise SystemExit(0)

    sent = robot.send_action({
        "shoulder_pan.pos":
            p["shoulder_pan.pos"] + dq
    })

    print("Sent:", sent)

    p1, t1, c1, f1 = measure()

    preview("pan_after.jpg", t1, c1, f1)

    drift = max(
        abs(p1[k] - p[k])
        for k in p
        if k != "shoulder_pan.pos"
    )

    print("Other joint drift:", drift)

    if drift > 0.5:
        raise RuntimeError("Other joint moved")

    shift = np.linalg.norm(c1 - c0)
    print("Cube shift:", shift)

    if shift > 3:
        raise RuntimeError("Cube detection changed")

    e1 = c0 - t1

    print("Before:", np.linalg.norm(e))
    print("After:", np.linalg.norm(e1))
    print("Pan error before:", abs(e @ u))
    print("Pan error after:", abs(e1 @ u))
    print("Actual Pan movement:",
          p1["shoulder_pan.pos"]
          - p["shoulder_pan.pos"])

    raise SystemExit(0)

    if np.linalg.norm(e0) < 8:
        raise RuntimeError(
            "Error too small for meaningful test"
        )

    dq_list = []
    dp_list = []

    for joint in JOINTS:
        print("\nPROBE:",joint)

        sign = input(
            "Safe direction: 1=+2deg, "
            "2=-2deg, 0=cancel: "
        ).strip()

        if sign not in ("1","2"):
            raise RuntimeError("Cancelled")

        pb,tb,cb,fb = measure()

        goal = pb.copy()
        goal[joint] += STEP if sign == "1" else -STEP

        move(goal)
        pm,tm,cm,fm = measure()

        shift = np.linalg.norm(cm-cb)
        print("Detected cube shift:", shift)

        preview("probe_before.jpg",tb,cb,fb)
        preview("probe_after.jpg",tm,cm,fm)

        if shift > 3:
            print("Possible cube occlusion")
            if input("Cube physically unchanged and no contact? Type YES: ") != "YES":
                raise RuntimeError("Cube position not confirmed")

        dq = angles(pm)-angles(pb)
        dp = tm-tb

        print("Actual joint change:",dq)
        print("Pixel change:",dp)

        if np.linalg.norm(dq) < 0.5:
            raise RuntimeError("Joint did not move enough")

        dq_list.append(dq)
        dp_list.append(dp)

        returned = move(pb)
        err = np.linalg.norm(angles(returned)-angles(pb))

        print("Return target:", angles(pb))
        print("Return actual:", angles(returned))
        print("Return error:", err)

        if err > 0.8:
            if not np.isfinite(err) or err > 2.0:
                raise RuntimeError("Unsafe return error")

            if input("Safe to retry return? Type YES: ") != "YES":
                raise RuntimeError("Return cancelled")

            current = pose()
            if np.linalg.norm(angles(current)-angles(pb)) > 2.0:
                raise RuntimeError("Unsafe return error")

            returned = move(pb)
            err = np.linalg.norm(angles(returned)-angles(pb))
            print("Retry return error:", err)

        if not np.isfinite(err) or err > 0.8:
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
        if input("Cube still physically unchanged? Type YES: ") != "YES":
            raise RuntimeError("Cube position not confirmed")

    e = c0-t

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

    if np.linalg.norm(e)-predicted < 1.2:
        raise RuntimeError("Predicted improvement too small")

    if input("Apply correction? Type YES: ") != "YES":
        raise RuntimeError("Cancelled")

    goal = p.copy()

    for joint,delta in zip(JOINTS,dq):
        goal[joint] += float(delta)

    move(goal)

    p1,t1,c1,f1 = measure()
    e1 = c0-t1

    preview("top_after.jpg",t1,c0,f1)

    before = np.linalg.norm(e)
    after = np.linalg.norm(e1)

    print("\n===== FINAL RESULT =====")
    print("Actual correction:",angles(p1)-angles(p))
    print("Before:",before)
    print("After:",after)
    print("Improvement:",100*(before-after)/before,"%")

    if input("Cube physically unchanged after correction? Type YES: ") != "YES":
        print("INVALID: cube moved")
    elif after < before-1.2:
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
