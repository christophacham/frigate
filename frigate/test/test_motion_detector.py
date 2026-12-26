import unittest
from unittest.mock import patch

import cv2
import numpy as np

from frigate.config.camera.motion import MotionConfig
from frigate.config.config import RuntimeMotionConfig
from frigate.motion.improved_motion import ImprovedMotionDetector


class TestImprovedMotionDetector(unittest.TestCase):
    def setUp(self):
        # small frame for testing; actual frames are grayscale
        self.frame_shape = (100, 100)  # height, width
        self.config = MotionConfig()
        # motion detector assumes a rasterized_mask attribute exists on config
        # when update_mask() is called; add one manually by bypassing pydantic.
        object.__setattr__(
            self.config,
            "rasterized_mask",
            np.ones((self.frame_shape[0], self.frame_shape[1]), dtype=np.uint8),
        )

        # create minimal PTZ metrics stub to satisfy detector checks
        class _Stub:
            def __init__(self, value=False):
                self.value = value

            def is_set(self):
                return bool(self.value)

        class DummyPTZ:
            def __init__(self):
                self.motor_stopped = _Stub(False)
                self.stop_time = _Stub(0)

        self.detector = ImprovedMotionDetector(
            self.frame_shape, self.config, fps=30, ptz_metrics=DummyPTZ()
        )

        # establish a baseline frame (all zeros)
        base_frame = np.zeros(
            (self.frame_shape[0], self.frame_shape[1]), dtype=np.uint8
        )
        self.detector.detect(base_frame)

    def test_mask_toggle_restores_motion_after_unmasking(self):
        detector = ImprovedMotionDetector(
            self.frame_shape,
            RuntimeMotionConfig(frame_shape=self.frame_shape, improve_contrast=False),
            fps=5,
        )
        self.assertIsNone(detector.mask)
        detector.config = RuntimeMotionConfig(
            frame_shape=self.frame_shape,
            improve_contrast=False,
            mask={"top": {"coordinates": "0,0,1,0,1,0.6,0,0.6"}},
        )
        detector.update_mask()
        self.assertEqual(detector.detect(self._half_change_frame()), [])
        detector.config = RuntimeMotionConfig(
            frame_shape=self.frame_shape, improve_contrast=False
        )
        detector.update_mask()
        self.assertTrue(detector.detect(self._half_change_frame()))

    def test_first_movement_after_idle_in_reused_yuv_buffer(self):
        frame = np.zeros((150, 100), np.uint8)
        frame[:100] = np.arange(100, dtype=np.uint8) * 2
        for _ in range(500):
            self.detector.detect(frame)

        with patch("cv2.GaussianBlur", wraps=cv2.GaussianBlur) as blur:
            # Chroma changes do not affect motion detection.
            frame[100:] = 255
            self.assertEqual(self.detector.detect(frame), [])
            blur.assert_not_called()

            # One brief change at the edge must trigger on this very frame.
            frame[96:100, 96:] = 0
            self.assertEqual(self.detector.detect(frame), [(94, 94, 100, 100)])
            blur.assert_called_once()
            frame[:100] = np.arange(100, dtype=np.uint8) * 2
            self.assertEqual(self.detector.detect(frame), [])

    def test_quiet_frames_still_learn_background(self):
        self.config.improve_contrast = False
        self.config.frame_alpha = 0.25
        frame = np.full(self.frame_shape, 20, np.uint8)
        with patch("cv2.findContours", wraps=cv2.findContours) as contours:
            for level in [20, 21, 19, 20] + [20] * 50:
                frame.fill(level)
                self.assertEqual(self.detector.detect(frame), [])
            contours.assert_not_called()
        self.assertAlmostEqual(self.detector.avg_frame[0, 0], 20, places=4)
        frame[40:50, 40:50] = 51
        self.assertTrue(self.detector.detect(frame))

    def test_mask_update_invalidates_idle_frame(self):
        frame = np.zeros(self.frame_shape, np.uint8)
        frame[40:60, 40:60] = 255
        self.config.rasterized_mask[40:60, 40:60] = 0
        self.detector.update_mask()
        self.assertEqual(self.detector.detect(frame), [])
        self.assertEqual(self.detector.detect(frame), [])
        self.config.rasterized_mask[:] = 255
        self.detector.update_mask()
        self.assertTrue(self.detector.detect(frame))

    def test_idle_preserves_rolling_contrast(self):
        # Identical inputs can still change the output as old limits expire.
        self.config.threshold = 255
        self.config.frame_alpha = 1
        frame = np.tile(np.arange(100, dtype=np.uint8), (100, 1))
        history = [(0, 255)] * 50
        for offset in [0, 12, 0] + [0] * 55 + [9]:
            raw = frame + offset
            low, high = np.percentile(raw, [4, 96]).astype(np.uint8)
            history = history[1:] + [(low, high)]
            lower, upper = np.mean(history, axis=0)
            stretched = (np.clip(raw, lower, upper) - lower) / (upper - lower)
            expected = cv2.GaussianBlur(
                (stretched * 255).astype(np.uint8),
                (3, 3),
                1,
                borderType=cv2.BORDER_REFLECT,
            )
            self.assertEqual(self.detector.detect(raw), [])
            self.assertTrue(np.array_equal(self.detector.avg_frame, expected))

    def test_contrast_interpolation_matches_numpy_at_byte_boundary(self):
        self.config.frame_height = 1
        detector = ImprovedMotionDetector((1, 3), self.config, fps=5)
        frame = np.array([[0, 0, 225]], np.uint8)
        self.assertEqual(detector._contrast_limits(frame), (0, 207))

    def test_ptz_stop_resets_background_even_after_idle(self):
        frame = np.full(self.frame_shape, 10, np.uint8)
        self.detector.detect(frame)
        self.detector.autotracking_enabled = True
        self.assertTrue(self.detector.detect(frame))
        self.detector.ptz_metrics.motor_stopped.value = True
        self.detector.ptz_metrics.stop_time.value = 42
        self.assertEqual(self.detector.detect(frame), [])
        self.assertTrue(np.allclose(self.detector.avg_frame, frame))

    def _half_change_frame(self) -> np.ndarray:
        """Produce a frame where roughly half of the pixels are different."""
        frame = np.zeros((self.frame_shape[0], self.frame_shape[1]), dtype=np.uint8)
        # flip the top half to white
        frame[: self.frame_shape[0] // 2, :] = 255
        return frame

    def test_skip_motion_threshold_default(self):
        """With the default (None) setting, motion should always be reported."""
        frame = self._half_change_frame()
        boxes = self.detector.detect(frame)
        self.assertTrue(
            boxes, "Expected motion boxes when skip threshold is unset (disabled)"
        )

    def test_skip_motion_threshold_applied(self):
        """Setting a low skip threshold should prevent any boxes from being returned."""
        # change the config and update the detector reference
        self.config.skip_motion_threshold = 0.4
        self.detector.config = self.config
        self.detector.update_mask()

        frame = self._half_change_frame()
        boxes = self.detector.detect(frame)
        self.assertEqual(
            boxes,
            [],
            "Motion boxes should be empty when scene change exceeds skip threshold",
        )

    def _bright_frame(self, offset: int) -> np.ndarray:
        """Produce a bright frame with a small dark object that moves."""
        frame = np.full((self.frame_shape[0], self.frame_shape[1]), 200, dtype=np.uint8)
        x = 10 + (offset * 5) % 60
        frame[40:60, x : x + 15] = 20
        return frame

    def test_skip_motion_threshold_recovers_after_skip(self):
        """Skipped frames must still be blended into the background.

        A bright scene differs from the zeroed background across the whole
        frame, so the first frames are skipped. The background has to catch up
        anyway, otherwise motion detection never returns.
        """
        self.config.skip_motion_threshold = 0.5
        self.config.improve_contrast = False
        self.detector.config = self.config
        self.detector.update_mask()

        boxes = [len(self.detector.detect(self._bright_frame(i))) for i in range(40)]

        self.assertEqual(boxes[0], 0, "First frame should exceed the skip threshold")
        self.assertGreater(
            self.detector.avg_frame.max(),
            0,
            "Background was never updated while frames were skipped",
        )
        self.assertTrue(any(boxes), "Motion detection never recovered after a skip")

    def test_skip_motion_threshold_does_not_affect_calibration(self):
        """Even when skipping, the detector should go into calibrating state."""
        self.config.skip_motion_threshold = 0.4
        self.detector.config = self.config
        self.detector.update_mask()

        frame = self._half_change_frame()
        _ = self.detector.detect(frame)
        self.assertTrue(
            self.detector.calibrating,
            "Detector should be in calibrating state after skip event",
        )


if __name__ == "__main__":
    unittest.main()
