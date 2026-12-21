"""Inspect one image or camera frame. No robot actions."""
import argparse
from pathlib import Path
import cv2
from .camera import Camera, read_image
from .detection import detect_pair, annotate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image")
    inputs.add_argument("--camera", type=int)
    parser.add_argument("--color", choices=["red", "yellow", "green"], required=True)
    parser.add_argument("--output", default="correction_outputs/inspection.png")
    args = parser.parse_args()
    if args.image is not None:
        frame = read_image(args.image)
    else:
        with Camera(args.camera) as camera:
            frame = camera.read()
    target, marker = detect_pair(frame, args.color)
    print("Target:", target, "\nGripper marker:", marker)
    if target is not None and marker is not None:
        print("Pixel error (target - marker):",
              tuple(t-g for t, g in zip(target.center_px, marker.center_px)))
    else:
        print("Invalid pair; do not move robot.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), annotate(frame, target, marker)):
        raise OSError(f"Could not write {output}")
    print("Saved:", output)


if __name__ == "__main__":
    main()
