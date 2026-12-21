import tempfile
import unittest
import numpy as np
import cv2
from correction.detection import detect_color, detect_pair
from correction.calibration import fit_homography, pixel_to_mm, calibration_rmse
from correction.jacobian import fit_jacobian, correction_step
from correction.controller import run_closed_loop, Settings
from correction.demo import draw_scene, demo


class TestCorrection(unittest.TestCase):
    def test_colors(self):
        for color in ("red", "yellow", "green"):
            frame = draw_scene([100, 100], [130, 120], color)
            t, g = detect_pair(frame, color)
            self.assertIsNotNone(t)
            self.assertIsNotNone(g)
            np.testing.assert_allclose(t.center_px, [200, 200], atol=1)
            np.testing.assert_allclose(g.center_px, [260, 240], atol=1)

    def test_ambiguity(self):
        frame = draw_scene([100, 100], [130, 120], "red")
        cv2.circle(frame, (350, 300), 12, (0, 0, 255), -1)
        self.assertIsNone(detect_color(frame, "red"))

    def test_red_wrap(self):
        hsv = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.circle(hsv, (100,100), 12, (175,255,255), -1)
        self.assertIsNotNone(detect_color(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), "red"))

    def test_missing(self):
        self.assertIsNone(detect_color(np.zeros((100, 100, 3), dtype=np.uint8), "green"))

    def test_homography(self):
        pixels = np.array([[0,0],[600,0],[600,400],[0,400]])
        H = fit_homography(pixels, pixels/2)
        np.testing.assert_allclose(pixel_to_mm([100,80], H), [50,40], atol=1e-6)
        self.assertLess(calibration_rmse(pixels, pixels/2, H), 1e-6)

    def test_degenerate_homography(self):
        with self.assertRaises(ValueError):
            fit_homography([[0,0],[1,1],[2,2],[3,3]], [[0,0],[1,1],[2,2],[3,3]])

    def test_jacobian_step(self):
        true = np.array([[3.,1.],[-1.,2.]])
        dq = np.array([[1,0],[-1,0],[0,1],[0,-1]])
        J = fit_jacobian(dq, dq @ true.T)
        np.testing.assert_allclose(J, true, atol=1e-8)
        step = correction_step([10,5], J, max_step_deg=0.5)
        self.assertLessEqual(np.linalg.norm(step), 0.5 + 1e-9)
        self.assertLess(np.linalg.norm(np.array([10,5])-J@step), np.linalg.norm([10,5]))

    def test_singular_jacobian(self):
        with self.assertRaises(ValueError):
            correction_step([3,4], [[1,1],[1,1]])

    def test_no_detection_no_motion(self):
        status, _ = run_closed_loop(lambda: None, lambda dq: self.fail("Unexpected motion"), np.eye(2))
        self.assertEqual(status, "missing_or_ambiguous_detection")

    def test_large_error_no_motion(self):
        status, _ = run_closed_loop(lambda: ([100,0], [0,0]), lambda dq: self.fail("Unexpected motion"), np.eye(2))
        self.assertEqual(status, "error_out_of_range")

    def test_stalled(self):
        status, _ = run_closed_loop(lambda: ([10,0], [0,0]), lambda dq: True, np.eye(2))
        self.assertEqual(status, "not_improving")

    def test_motion_rejected(self):
        status, _ = run_closed_loop(lambda: ([10,0], [0,0]), lambda dq: False, np.eye(2))
        self.assertEqual(status, "motion_rejected")

    def test_demo(self):
        with tempfile.TemporaryDirectory() as dest:
            status, history = demo(dest)
            self.assertEqual(status, "converged")
            self.assertLessEqual(history[-1]["error_mm"], Settings().tolerance_mm)


if __name__ == "__main__":
    unittest.main()
