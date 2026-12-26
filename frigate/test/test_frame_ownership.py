"""Frame ownership across capture, snapshots, Birdseye and its slow readers."""

import os
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

from frigate.camera.state import CameraState
from frigate.config import FrigateConfig
from frigate.output.birdseye import Birdseye, BirdseyeActivity, BirdsEyeFrameManager
from frigate.util.image import SharedMemoryFrameManager, frame_ledger_size
from frigate.video.ffmpeg import capture_frames


class TestFrameOwnership(unittest.TestCase):
    def setUp(self):
        self.camera = "cam_" + uuid4().hex
        self.config = FrigateConfig(
            mqtt={"enabled": False},
            birdseye={"width": 640, "height": 360, "modes": ["continuous"]},
            cameras={
                self.camera: {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://localhost/test", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"width": 640, "height": 360},
                }
            },
        )
        self.shape = self.config.cameras[self.camera].frame_shape_yuv
        self.writer = SharedMemoryFrameManager()
        self.addCleanup(self.writer.cleanup)
        self.reader = SharedMemoryFrameManager()
        self.addCleanup(self.reader.close_camera, self.camera)
        self.names = [f"{self.camera}_frame{i}" for i in range(2)]
        self.writer.create(f"{self.camera}_frame_times", frame_ledger_size(2))
        self.times = self.writer.frame_times(self.camera)
        for i, name in enumerate(self.names):
            self.writer.create(name, self.shape[0] * self.shape[1])
            self.writer.get(name, self.shape).fill(80 + i)
            self.times[i] = 1.0 + i
        self.activity = BirdseyeActivity(True, True, None)

    def _read(self, index=0):
        frame = self.reader.get_pinned(self.names[index], self.shape, self.times[index])
        self.assertIsNotNone(frame)
        self.assertFalse(frame.flags.writeable)
        return frame

    def _capture(self, value, count=1):
        stop = threading.Event()

        def readinto(buffer):
            np.frombuffer(buffer, np.uint8).fill(value + output.qsize())
            if output.qsize() + 1 == count:
                stop.set()
            return len(buffer)

        process = Mock()
        process.stdout.readinto.side_effect = readinto
        output = queue.Queue()
        capture_frames(
            process,
            self.config.cameras[self.camera],
            2,
            0,
            self.shape,
            self.writer,
            output,
            Mock(),
            Mock(),
            SimpleNamespace(value=0.0),
            stop,
        )
        return output.get_nowait()

    def test_view_pins_slot_until_last_reader_leaves(self):
        view = self._read()[:, 1:]
        other = self._read()
        self.reader.close_camera(self.camera)
        self.assertEqual(self._capture(100)[0], self.names[1])
        del other
        self.assertEqual(self._capture(101)[0], self.names[1])
        self.assertTrue(np.all(view == 80))
        del view
        self.assertEqual(self._capture(102)[0], self.names[0])
        self.assertIsNone(self.reader.get_pinned(self.names[0], self.shape, 1.0))

    def test_capture_keeps_last_delivery_readable_with_one_free_slot(self):
        pinned = self._read()
        name, stamp = self._capture(100, count=2)
        self.assertEqual(name, self.names[1])
        self.assertTrue(np.all(self.reader.get_pinned(name, self.shape, stamp) == 100))
        self.assertTrue(np.all(self._read() == 101))
        self.assertTrue(np.all(pinned == 80))

    def test_writer_excludes_readers_even_before_stamp_invalidated(self):
        name = self.names[0]
        self.assertTrue(self.writer.lock_slot(name))
        try:
            self.assertIsNone(self.reader.get_pinned(name, self.shape, 1.0))
        finally:
            self.writer.unlock_slot(name)
        self.assertIsNone(self.reader.get_pinned(name, (6, 4), 1.0))
        self.assertIsNone(self.reader.get_pinned(name, self.shape, 12.0))

    def test_all_slots_pinned_and_same_size_replacement(self):
        old = [self._read(i) for i in range(2)]
        # Prime the regular detection reader's mapping too.
        self.reader.get(self.names[0], self.shape)
        name, stamp = self._capture(111)
        self.assertEqual(name, self.names[0])
        self.assertTrue(np.all(self.reader.get(name, self.shape, stamp) == 111))
        self.assertTrue(np.all(self._read() == 111))
        self.assertTrue(np.all(old[0] == 80))
        self.assertTrue(np.all(old[1] == 81))

    def test_camera_and_thumbnails_share_read_only_pixels(self):
        state = CameraState(self.camera, self.config, self.reader, Mock())
        objects = {
            key: dict(
                id=key,
                label="person",
                frame_time=1.0,
                start_time=1.0,
                score=0.9,
                score_history=[0.9],
                box=(2, 2, 22, 32),
                area=600,
                ratio=2 / 3,
                region=(0, 0, 64, 64),
                position_changes=1,
                motionless_count=0,
                attributes=[],
            )
            for key in ("a", "b")
        }
        state.update(self.names[0], 1.0, objects, [(2, 2, 22, 32)], [])
        cached = state.frame_cache[1.0]["frame"]
        self.assertIs(cached, state._current_frame)
        self.assertFalse(cached.flags.writeable)
        plain = state.get_current_frame()
        annotated = state.get_current_frame({"motion_boxes": True})
        self.assertFalse(np.array_equal(plain, annotated))
        self.assertTrue(np.all(cached == 80))
        state.update(self.names[1], 2.0, {}, [], [])
        self.reader.close_camera(self.camera)
        self._capture(120)
        self.assertTrue(np.all(cached == 80))
        self.assertTrue(np.all(state._current_frame == 81))
        self.assertTrue(
            np.array_equal(plain, cv2.cvtColor(cached, cv2.COLOR_YUV2BGR_I420))
        )

    def test_delayed_encoder_and_api_hold_exact_published_frame(self):
        self.config.birdseye.restream = True
        name = "birdseye_" + uuid4().hex
        path = f"/dev/shm/{name}"
        with patch("frigate.output.birdseye.BIRDSEYE_SHM", path):
            manager = BirdsEyeFrameManager(self.config, threading.Event())
            self.addCleanup(manager.staging.cleanup)
            output = Birdseye.__new__(Birdseye)
            output.birdseye_manager = manager
            output.input = queue.Queue(maxsize=1)
            frame = self._read()
            manager.update(self.camera, self.activity, 1.0, frame)
            self.assertIs(manager.frame, frame)
            output._Birdseye__send_new_frame()
            self.addCleanup(os.unlink, path)
            self.assertTrue(os.path.samefile(f"/dev/shm/{self.names[0]}", path))
            api = self.reader.get_pinned(name, self.shape)
            # Force replacement of both camera mappings before redrawing.
            other = self._read(1)
            self._capture(99)
            self.assertTrue(np.all(other == 81))
            manager.update_frame()
            self.assertTrue(np.all(self.reader.get_pinned(name, self.shape) == 80))
            manager.last_output_time = 0
            manager.update(self.camera, self.activity, 2.0, None)
            self.assertTrue(np.all(manager.frame[:360] == 16))
            self.assertTrue(np.all(manager.frame[360:] == 128))
            output._Birdseye__send_new_frame()
            self.assertTrue(np.all(api == 80))
            self.assertEqual(self.reader.get_pinned(name, self.shape)[0, 0], 16)
            queued = output.input.get_nowait()
            self.assertTrue(queued.readonly)
            self.assertTrue(np.shares_memory(np.frombuffer(queued, np.uint8), frame))
            self.assertTrue(np.all(np.frombuffer(queued, np.uint8) == 80))

    def test_composite_survives_throttle_redraw_and_clear(self):
        self.config.birdseye.width = 1280
        self.config.birdseye.height = 720
        manager = BirdsEyeFrameManager(self.config, threading.Event())
        first = self._read()
        second = self._read(1)
        with patch(
            "frigate.output.birdseye.time.monotonic", side_effect=[10, 10.01, 10.2]
        ):
            manager.update(self.camera, self.activity, 1.0, first)
            original = manager.frame
            self.assertEqual(
                manager.update(self.camera, self.activity, 2.0, second), (False, False)
            )
            self.assertIs(manager.cameras[self.camera]["current_frame"], second)
            manager.update(self.camera, self.activity, 2.0, second)
            self.assertTrue(np.all(manager.frame == 81))
        manager.clear_frame()
        self.assertTrue(np.all(original == 80))

    def test_restream_does_not_recycle_a_queued_or_mapped_canvas(self):
        self.config.birdseye.restream = True
        self.config.birdseye.width = 1280
        self.config.birdseye.height = 720
        name = "birdseye_" + uuid4().hex
        path = f"/dev/shm/{name}"
        with patch("frigate.output.birdseye.BIRDSEYE_SHM", path):
            manager = BirdsEyeFrameManager(self.config, threading.Event())
            self.addCleanup(manager.staging.cleanup)
            self.addCleanup(os.unlink, path)

            def render(index):
                manager.last_output_time = 0
                changed, _ = manager.update(
                    self.camera, self.activity, 1.0 + index, self._read(index)
                )
                self.assertTrue(changed)
                return os.stat(path).st_ino

            first = render(0)
            queued = memoryview(manager.frame)
            second = render(1)
            snapshot = self.reader.get_pinned(name, manager.yuv_shape)
            self.assertNotIn(render(0), (first, second))
            self.assertNotIn(render(1), (first, second))
            self.assertTrue(np.all(np.asarray(queued) == 80))
            self.assertTrue(np.all(snapshot == 81))
            del queued
            self.assertEqual(render(1), first)
            del snapshot
            self.assertEqual(render(0), second)
