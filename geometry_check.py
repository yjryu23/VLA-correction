import numpy as np

from side_camera_geometry import (
    gripper_to_camera,
    camera_to_gripper
)

reference = np.array([276.23626603, 296.75289141])

print("===== Camera geometry =====")

for distance in [0, 20, 40, 60, 80, 100]:

    point = gripper_to_camera(
        [0, 0, distance]
    )

    normalized = point[:2] / point[2]

    print(
        f"Forward={distance:3d}mm",
        "Camera XYZ=", np.round(point, 2),
        "Normalized=", np.round(normalized, 4)
    )

print("\n===== Projection consistency =====")

p = gripper_to_camera([0, 0, 0])

for focal in [350, 450, 550, 650]:

    predicted = (
        np.array([320., 240.])
        + focal * p[:2] / p[2]
    )

    print(
        "Assumed focal:", focal,
        "Predicted pixel:", np.round(predicted, 2),
        "Reference difference:",
        np.round(reference - predicted, 2)
    )

print("\nMeasured reference:", reference)
print("Geometry check complete")
