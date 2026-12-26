"""Detect changes against a running background at motion resolution."""

from collections import deque
from typing import NamedTuple

import cv2
import numpy as np

from frigate.camera import PTZMetrics
from frigate.config.config import RuntimeMotionConfig
from frigate.motion import MotionDetector
from frigate.util.image import grab_cv2_contours

_LEVELS = np.arange(256, dtype=np.float64)


def _interpolate(lower: int, upper: int, fraction: float) -> int:
    # Match np.percentile's rounding before truncating to a byte.
    if fraction >= 0.5:
        return int(upper - (upper - lower) * (1 - fraction))
    return int(lower + (upper - lower) * fraction)


class _IdleFrame(NamedTuple):
    raw: np.ndarray
    blurred: np.ndarray
    limits: tuple[int, int] | None


class ImprovedMotionDetector(MotionDetector):
    avg_frame: np.ndarray
    calibrating: bool
    _idle: _IdleFrame | None

    def __init__(
        self,
        frame_shape: tuple[int, ...],
        config: RuntimeMotionConfig,
        fps: int,
        ptz_metrics: PTZMetrics | None = None,
        autotracking_enabled: bool = False,
        name: str = "improved",
        blur_radius: int = 1,
        interpolation: int = cv2.INTER_NEAREST,
        contrast_frame_history: int = 50,
    ) -> None:
        self.name = name
        self.config = config
        self.frame_shape = frame_shape
        frame_height = config.frame_height or frame_shape[0]
        self.resize_factor = frame_shape[0] / frame_height
        self.motion_frame_size = (
            frame_height,
            frame_height * frame_shape[1] // frame_shape[0],
        )
        self.frame_counter = 0
        self.update_mask()
        self.save_images = False
        self.blur_radius = blur_radius
        self.interpolation = interpolation
        self.contrast_values = deque([(0, 255)] * contrast_frame_history)
        self._contrast_sum = (0, 255 * contrast_frame_history)
        self._contrast_lut = _LEVELS.astype(np.uint8)
        # NumPy's linear percentiles interpolate adjacent zero-based ranks.
        last = self.motion_frame_size[0] * self.motion_frame_size[1] - 1
        low, high = 0.04 * last, 0.96 * last
        self._ranks = np.array([int(low), int(low) + 1, int(high), int(high) + 1])
        self._fractions = (low % 1, high % 1)
        self.ptz_metrics = ptz_metrics
        self.autotracking_enabled = autotracking_enabled
        self.last_stop_time: float | None = None

    def is_calibrating(self) -> bool:
        """Return whether the background is still settling."""
        return self.calibrating

    def _contrast_limits(self, frame: np.ndarray) -> tuple[int, int] | None:
        # A single byte histogram replaces two full-frame percentile partitions.
        counts = cv2.calcHist([frame], [0], None, [256], [0, 256]).cumsum()
        a, b, c, d = counts.searchsorted(self._ranks, side="right").tolist()
        low, high = self._fractions
        minimum = _interpolate(a, b, low)
        maximum = _interpolate(c, d, high)
        return (minimum, maximum) if minimum < maximum else None

    def _update_contrast(self, limits: tuple[int, int]) -> None:
        old = self.contrast_values.popleft()
        self.contrast_values.append(limits)
        if old == limits:
            return

        low = self._contrast_sum[0] + limits[0] - old[0]
        high = self._contrast_sum[1] + limits[1] - old[1]
        self._contrast_sum = (low, high)
        avg_min = low / len(self.contrast_values)
        avg_max = high / len(self.contrast_values)
        levels = np.clip(_LEVELS, avg_min, avg_max)
        self._contrast_lut = (((levels - avg_min) / (avg_max - avg_min)) * 255).astype(
            np.uint8
        )

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return motion boxes for this frame, including the first change after idle."""
        motion_boxes: list[tuple[int, int, int, int]] = []

        if not self.config.enabled:
            return motion_boxes

        # if ptz motor is moving from autotracking, quickly return
        # a single box that is 80% of the frame
        if self.ptz_metrics is not None and (
            self.autotracking_enabled and not self.ptz_metrics.motor_stopped.is_set()
        ):
            return [
                (
                    int(self.frame_shape[1] * 0.1),
                    int(self.frame_shape[0] * 0.1),
                    int(self.frame_shape[1] * 0.9),
                    int(self.frame_shape[0] * 0.9),
                )
            ]

        gray = frame[0 : self.frame_shape[0], 0 : self.frame_shape[1]]

        # resize frame
        raw = cv2.resize(
            gray,
            dsize=(self.motion_frame_size[1], self.motion_frame_size[0]),
            interpolation=self.interpolation,
        )

        # Compare every motion pixel. A sampled grid could miss a small object.
        # Even on repeats, the contrast window and background must keep advancing.
        idle = self._idle
        self._idle = None
        can_idle = not self.save_images and not self.autotracking_enabled
        if (
            can_idle
            and idle is not None
            and (idle.limits is None or idle.limits == self.contrast_values[0])
            and cv2.norm(raw, idle.raw, cv2.NORM_INF) == 0
        ):
            if idle.limits is not None:
                self.contrast_values.rotate(-1)
            cv2.accumulateWeighted(
                idle.blurred, self.avg_frame, self.config.frame_alpha
            )
            self._idle = idle
            return []

        limits = self._contrast_limits(raw) if self.config.improve_contrast else None
        if limits is not None:
            self._update_contrast(limits)
            resized_frame = cv2.LUT(raw, self._contrast_lut)
        else:
            resized_frame = raw

        if self.save_images:
            contrasted_saved = resized_frame.copy()

        # Mask after contrast and leave the raw frame intact for comparison.
        if self.mask is not None:
            resized_frame = cv2.bitwise_and(resized_frame, self.mask)

        ksize = 2 * self.blur_radius + 1
        resized_frame = cv2.GaussianBlur(
            resized_frame,
            (ksize, ksize),
            sigmaX=1.0,
            sigmaY=1.0,
            borderType=cv2.BORDER_REFLECT,
        )

        if self.save_images:
            blurred_saved = resized_frame.copy()

        if self.save_images or self.calibrating:
            self.frame_counter += 1
        # compare to average
        frameDelta = cv2.absdiff(resized_frame, cv2.convertScaleAbs(self.avg_frame))

        # compute the threshold image for the current frame
        thresh = cv2.threshold(
            frameDelta, self.config.threshold, 255, cv2.THRESH_BINARY
        )[1]

        # With no foreground pixels there are no contours, even after dilation.
        # A normal blend can only move the background closer to this frame.
        if can_idle and not cv2.hasNonZero(thresh):
            self.calibrating = False
            self.motion_frame_count = 0
            if 0 <= self.config.frame_alpha <= 1:
                self._idle = _IdleFrame(raw, resized_frame, limits)
            cv2.accumulateWeighted(
                resized_frame, self.avg_frame, self.config.frame_alpha
            )
            return []

        # dilate the thresholded image to fill in holes, then find contours
        # on thresholded image
        thresh_dilated = cv2.dilate(thresh, None, iterations=1)  # type: ignore[call-overload]
        contours = cv2.findContours(
            thresh_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = grab_cv2_contours(contours)

        # loop over the contours
        total_contour_area: float = 0
        for c in contours:
            # if the contour is big enough, count it as motion
            contour_area = cv2.contourArea(c)
            total_contour_area += contour_area
            if contour_area > (self.config.contour_area or 0):
                x, y, w, h = cv2.boundingRect(c)
                motion_boxes.append(
                    (
                        int(x * self.resize_factor),
                        int(y * self.resize_factor),
                        int((x + w) * self.resize_factor),
                        int((y + h) * self.resize_factor),
                    )
                )

        pct_motion = total_contour_area / (
            self.motion_frame_size[0] * self.motion_frame_size[1]
        )

        # check if the motor has just stopped from autotracking
        # if so, reassign the average to the current frame so we begin with a new baseline
        if self.ptz_metrics is not None and (
            # ensure we only do this for cameras with autotracking enabled
            self.autotracking_enabled
            and self.ptz_metrics.motor_stopped.is_set()
            and (
                self.last_stop_time is None
                or self.ptz_metrics.stop_time.value != self.last_stop_time
            )
            # value is 0 on startup or when motor is moving
            and self.ptz_metrics.stop_time.value != 0
        ):
            self.last_stop_time = self.ptz_metrics.stop_time.value

            self.avg_frame = resized_frame.astype(np.float32)
            motion_boxes = []
            pct_motion = 0

        # skip motion entirely if the scene change percentage exceeds configured
        # threshold. this is useful to ignore lighting storms, IR mode switches,
        # etc. rather than registering them as brief motion and then recalibrating.
        # note: skipping means the frame is dropped and **no recording will be
        # created**, which could hide a legitimate object if the camera is actively
        # auto‑tracking. the alternative is to allow motion and accept a small
        # recording that can be reviewed in the timeline. disabled by default (None).
        if (
            self.config.skip_motion_threshold is not None
            and pct_motion > self.config.skip_motion_threshold
        ):
            # recalibrate so we transition to the new background. the frame
            # still has to be blended in here, otherwise the background stays
            # frozen and every subsequent frame skips as well
            self.calibrating = True
            cv2.accumulateWeighted(resized_frame, self.avg_frame, 0.2)
            self.motion_frame_count = 0
            return []

        # once the motion is less than 5% and the number of contours is < 4, assume its calibrated
        if pct_motion < 0.05 and len(motion_boxes) <= 4:
            self.calibrating = False

        # if calibrating or the motion contours are > 80% of the image area
        # (lightning, ir, ptz) recalibrate. the lightning threshold does **not**
        # stop motion detection entirely; it simply halts additional processing for
        # the current frame once the percentage crosses the threshold. this helps
        # reduce false positive object detections and CPU usage during high‑motion
        # events. recordings continue to be generated because users expect data
        # while a PTZ camera is moving.
        if self.calibrating or pct_motion > self.config.lightning_threshold:
            self.calibrating = True

        if self.save_images:
            thresh_dilated = cv2.cvtColor(thresh_dilated, cv2.COLOR_GRAY2BGR)
            for b in motion_boxes:
                cv2.rectangle(
                    thresh_dilated,
                    (int(b[0] / self.resize_factor), int(b[1] / self.resize_factor)),
                    (int(b[2] / self.resize_factor), int(b[3] / self.resize_factor)),
                    (0, 0, 255),
                    2,
                )
            frames = [
                cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(contrasted_saved, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(blurred_saved, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(frameDelta, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR),
                thresh_dilated,
            ]
            cv2.imwrite(
                f"debug/frames/{self.name}-{self.frame_counter}.jpg",
                (
                    cv2.hconcat(frames)
                    if self.frame_shape[0] > self.frame_shape[1]
                    else cv2.vconcat(frames)
                ),
            )

        if len(motion_boxes) > 0:
            self.motion_frame_count += 1
            if self.motion_frame_count >= 10:
                # only average in the current frame if the difference persists for a bit
                cv2.accumulateWeighted(
                    resized_frame,
                    self.avg_frame,
                    0.2 if self.calibrating else self.config.frame_alpha,
                )
        else:
            # when no motion, just keep averaging the frames together
            cv2.accumulateWeighted(
                resized_frame,
                self.avg_frame,
                0.2 if self.calibrating else self.config.frame_alpha,
            )
            self.motion_frame_count = 0

        return motion_boxes

    def update_mask(self) -> None:
        """Rebuild the motion mask and reset the background."""
        mask = self.config.rasterized_mask
        self.mask = None
        # Avoid expanding the broadcast all-white default to camera resolution.
        if mask.strides != (0, 0) or not mask[0, 0]:
            resized_mask = cv2.resize(
                mask,
                dsize=(self.motion_frame_size[1], self.motion_frame_size[0]),
                interpolation=cv2.INTER_AREA,
            )
            # Only fully masked pixels are excluded after area interpolation.
            if resized_mask.min() == 0:
                self.mask = cv2.threshold(resized_mask, 0, 255, cv2.THRESH_BINARY)[1]

        # Reset motion detection state when mask changes
        # so motion detection can quickly recalibrate with the new mask
        self.avg_frame = np.zeros(self.motion_frame_size, np.float32)
        self._idle = None
        self.calibrating = True
        self.motion_frame_count = 0

    def stop(self) -> None:
        """stop the motion detector."""
        pass
