import numpy as np

# 좌표계: 오른쪽 X, 아래쪽 Y, 전방 Z
# 거리 단위: mm

CAMERA_OFFSET = np.array([
    65.0,
    0.0,
    -103.0
])

CAMERA_YAW_DEG = -45.0
CUBE_SIZE_MM = 35.0

theta = np.deg2rad(CAMERA_YAW_DEG)

R_GC = np.array([
    [np.cos(theta), 0, np.sin(theta)],
    [0,             1, 0],
    [-np.sin(theta), 0, np.cos(theta)]
])

def camera_to_gripper(point_camera):
    p = np.asarray(point_camera, dtype=float)
    return R_GC @ p + CAMERA_OFFSET

def gripper_to_camera(point_gripper):
    p = np.asarray(point_gripper, dtype=float)
    return R_GC.T @ (p - CAMERA_OFFSET)

if __name__ == "__main__":
    print("Camera offset:", CAMERA_OFFSET)
    print("Camera yaw:", CAMERA_YAW_DEG)
    print("Cube size:", CUBE_SIZE_MM)
    print("Rotation matrix:\n", R_GC)

    p = gripper_to_camera([0, 0, 0])
    print("Gripper origin in camera frame:", p)
    print("Inverse check:", camera_to_gripper(p))

    print("Geometry loaded successfully")
