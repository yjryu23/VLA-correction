import csv
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from correction.demo import draw_scene
from correction.integration import inspect_observation, ShadowObserver, ShadowSettings


class TestVisualIntegration(unittest.TestCase):
    def setUp(self):
        self.settings = ShadowSettings("red", "top", "BGR", 0.25)
        self.frame = draw_scene([100,100], [130,120], "red")

    def test_bgr(self):
        row = inspect_observation({"top": self.frame, "joint.pos": 25.5}, self.settings)
        self.assertEqual(row["status"], "both_detected")
        self.assertAlmostEqual(row["marker_error_x_px"], -60)
        self.assertAlmostEqual(row["marker_error_y_px"], -40)
        self.assertIn("25.5", row["measured_positions_json"])

    def test_rgb(self):
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        row = inspect_observation({"top": rgb}, ShadowSettings("red", "top", "RGB"))
        self.assertEqual(row["status"], "both_detected")

    def test_missing_camera(self):
        row = inspect_observation({}, self.settings)
        self.assertEqual(row["status"], "camera_key_missing")

    def test_bad_frame(self):
        row = inspect_observation({"top": np.ones((20,20))}, self.settings)
        self.assertEqual(row["status"], "unsupported_frame_format")

    def test_ambiguous_target(self):
        frame = self.frame.copy()
        cv2.circle(frame, (400,300), 12, (0,0,255), -1)
        row = inspect_observation({"top": frame}, self.settings)
        self.assertEqual(row["status"], "missing_or_ambiguous_detection")

    def test_explicit_color_order(self):
        with self.assertRaises(ValueError):
            ShadowSettings("red", "top", "")

    def test_sample_interval_and_exclusive_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "shadow.csv"
            observer = ShadowObserver(self.settings, path)
            try:
                self.assertIsNotNone(observer.sample({"top": self.frame}, now=1))
                self.assertIsNone(observer.sample({"top": self.frame}, now=1.1))
                self.assertIsNotNone(observer.sample({"top": self.frame}, now=1.3))
            finally:
                observer.close()
            with path.open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 2)
            with self.assertRaises(FileExistsError):
                ShadowObserver(self.settings, path)


if __name__ == "__main__":
    unittest.main()
