"""Tests for 10x smaller shared frame rings without dropped frames or stale pixels."""

import datetime
import multiprocessing as mp
import os
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import numpy as np
import zmq

from frigate.camera.maintainer import CameraMaintainer
from frigate.comms.events_updater import EventUpdatePublisher, EventUpdateSubscriber
from frigate.comms.zmq_proxy import ZmqProxy
from frigate.config import FrigateConfig
from frigate.const import (
    DEFAULT_SHM_MAX_FRAMES,
    MIN_SHM_FRAMES,
    RUNTIME_SHM_FRAMES,
)
from frigate.embeddings.maintainer import EmbeddingMaintainer
from frigate.events.types import EventStateEnum, EventTypeEnum
from frigate.output.preview import PreviewRecorder
from frigate.review.maintainer import ReviewSegmentMaintainer
from frigate.track.object_processing import TrackedObjectProcessor
from frigate.util.image import SharedMemoryFrameManager
from frigate.util.services import calculate_shm_requirements
from frigate.video.ffmpeg import capture_frames


def _page_align(size: int, page_size: int = 4096) -> int:
    return ((size + page_size - 1) // page_size) * page_size


def _make_config(
    camera: str,
    width: int = 320,
    height: int = 240,
    fps: int = 30,
    record_enabled: bool = True,
) -> FrigateConfig:
    return FrigateConfig(
        mqtt={"enabled": False},
        record={"enabled": record_enabled},
        cameras={
            camera: {
                "ffmpeg": {
                    "inputs": [
                        {
                            "path": f"rtsp://10.0.0.1:554/{camera}",
                            "roles": ["detect"],
                        }
                    ]
                },
                "detect": {"width": width, "height": height, "fps": fps},
            }
        },
    )


def _stamp_frame(buf: np.ndarray, seq: int) -> None:
    """Fill an entire frame deterministically from its sequence number."""
    val = (seq % 251) + 1
    buf.fill(val)
    # Distinct corner sentinels catch partial writes or mismatched planes.
    buf[0, 0] = (seq * 7) % 251
    buf[0, -1] = (seq * 13 + 5) % 251
    buf[-1, 0] = (seq * 19 + 11) % 251
    buf[-1, -1] = (seq * 29 + 17) % 251


def _verify_frame(frame: np.ndarray, seq: int) -> bool:
    """Verify every pixel of frame matches the pattern written for seq."""
    val = (seq % 251) + 1
    if (
        int(frame[0, 0]) != (seq * 7) % 251
        or int(frame[0, -1]) != (seq * 13 + 5) % 251
        or int(frame[-1, 0]) != (seq * 19 + 11) % 251
        or int(frame[-1, -1]) != (seq * 29 + 17) % 251
    ):
        return False
    # Interior rows must match fill value everywhere.
    return bool(np.all(frame[1:-1, :] == val))


def _mp_writer_worker(
    camera: str,
    shape: tuple[int, int],
    slot_count: int,
    total_frames: int,
    readers_ready: mp.synchronize.Event,
    done_event: mp.synchronize.Event,
    publish_queues: list[mp.Queue],
) -> None:
    """Writer process hammering a 4-slot /dev/shm ring at high rate."""
    writer = SharedMemoryFrameManager()
    frame_times = writer.frame_times(camera)
    assert frame_times is not None
    staging = np.empty(shape, dtype=np.uint8)

    readers_ready.wait(timeout=15)
    frame_index = 0
    last_queued_index = -1

    try:
        for seq in range(1, total_frames + 1):
            _stamp_frame(staging, seq)
            frame_name = f"{camera}_frame{frame_index}"
            locked = False
            for _ in range(slot_count):
                candidate = f"{camera}_frame{frame_index}"
                if frame_index != last_queued_index and writer.lock_slot(candidate):
                    frame_name = candidate
                    locked = True
                    break
                frame_index = (frame_index + 1) % slot_count
            if not locked:
                if frame_index == last_queued_index and slot_count > 1:
                    frame_index = (frame_index + 1) % slot_count
                frame_name = f"{camera}_frame{frame_index}"
                writer.lock_slot(frame_name, replace=True)

            frame_times[frame_index] = 0.0
            buf = writer.write(frame_name)
            assert buf is not None
            buf[:] = staging.tobytes()
            stamp = 1000.0 + seq * 0.01
            frame_times[frame_index] = stamp
            writer.unlock_slot(frame_name)
            last_queued_index = frame_index
            frame_index = (frame_index + 1) % slot_count

            for q in publish_queues:
                try:
                    q.put_nowait((frame_name, stamp, seq))
                except queue.Full:
                    pass
            time.sleep(0.001)
    finally:
        done_event.set()
        writer.close_all()


def _mp_reader_worker(
    shape: tuple[int, int],
    in_queue: mp.Queue,
    ready_event: mp.synchronize.Event,
    done_event: mp.synchronize.Event,
    result_queue: mp.Queue,
) -> None:
    """Reader process continuously pinning and verifying full-frame integrity."""
    reader = SharedMemoryFrameManager()
    verified = 0
    corrupted = 0
    missed = 0
    ready_event.set()

    try:
        while not done_event.is_set() or not in_queue.empty():
            try:
                frame_name, stamp, seq = in_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            frame = reader.get_pinned(frame_name, shape, stamp)
            if frame is None:
                missed += 1
                continue

            if frame.flags.writeable or not _verify_frame(frame, seq):
                corrupted += 1
            else:
                verified += 1
            # Hold pin briefly to force writer slot skips and replacements.
            if verified % 7 == 0:
                time.sleep(0.003)
                if not _verify_frame(frame, seq):
                    corrupted += 1
            del frame
    finally:
        reader.close_all()
        result_queue.put((verified, corrupted, missed))


class TestShmSizingShrink(unittest.TestCase):
    def test_ring_defaults_are_4_frames(self) -> None:
        self.assertEqual(DEFAULT_SHM_MAX_FRAMES, 4)
        self.assertEqual(MIN_SHM_FRAMES, 4)
        self.assertEqual(RUNTIME_SHM_FRAMES, 4)

    def test_shm_footprint_shrinks_over_10x_across_resolutions(self) -> None:
        resolutions = [
            (320, 240),
            (640, 360),
            (1280, 720),
            (1920, 1080),
            (3840, 2160),
        ]
        for width, height in resolutions:
            with self.subTest(resolution=f"{width}x{height}"):
                frame_bytes = width * height * 3 // 2
                aligned_frame = _page_align(frame_bytes)
                legacy_bytes = 50 * aligned_frame + _page_align(50 * 8)
                new_bytes = DEFAULT_SHM_MAX_FRAMES * aligned_frame + _page_align(
                    DEFAULT_SHM_MAX_FRAMES * 8
                )
                ratio = legacy_bytes / new_bytes
                self.assertGreaterEqual(ratio, 12.0)

        # Verify actual /dev/shm allocation on POSIX matches the math for 720p.
        if os.name == "posix" and os.path.isdir("/dev/shm"):
            cam = "shm_size_" + uuid4().hex[:10]
            frame_bytes = 1280 * 720 * 3 // 2
            mgr = SharedMemoryFrameManager()
            self.addCleanup(mgr.cleanup)
            for i in range(DEFAULT_SHM_MAX_FRAMES):
                mgr.create(f"{cam}_frame{i}", frame_bytes)
            mgr.create(f"{cam}_frame_times", DEFAULT_SHM_MAX_FRAMES * 8)

            actual_bytes = sum(
                _page_align(os.stat(f"/dev/shm/{name}").st_size)
                for name in list(mgr.shm_store)
            )
            legacy_720p = 50 * _page_align(frame_bytes) + 4096
            self.assertGreaterEqual(legacy_720p / actual_bytes, 12.0)

    def test_calculate_shm_requirements_uses_4_frame_cap(self) -> None:
        config = _make_config("cam1", width=1920, height=1080)
        fake_stat = SimpleNamespace(
            f_frsize=4096, f_blocks=131072, f_bfree=131072, f_bavail=131072
        )
        with (
            patch("frigate.util.services.os.path.exists", return_value=True),
            patch("frigate.util.services.os.statvfs", return_value=fake_stat),
            patch("frigate.util.services.get_cgroups_version", return_value=None),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("SHM_MAX_FRAMES", None)
            stats = calculate_shm_requirements(config)

        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats["shm_frame_count"], 4)
        # 50MB reserved + (1080p ~3MB + 2x 720p ~2.75MB) * 4 < 80MB
        self.assertLess(stats["min_shm"], 80)


@unittest.skipUnless(
    os.name == "posix" and os.path.isdir("/dev/shm"), "POSIX /dev/shm test"
)
class TestCameraMaintainerNoInodeLeak(unittest.TestCase):
    def _make_real_maintainer(self) -> CameraMaintainer:
        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer.frame_manager = SharedMemoryFrameManager()
        maintainer.camera_shm_slots = {}
        return maintainer

    def test_creator_closes_handles_and_replace_does_not_leak_inodes(self) -> None:
        cam = "leak_" + uuid4().hex[:10]
        config = _make_config(cam, width=320, height=240)
        cam_cfg = config.cameras[cam]
        shape = cam_cfg.frame_shape_yuv

        maintainer = self._make_real_maintainer()
        self.addCleanup(maintainer._CameraMaintainer__unlink_camera_frame_slots, cam)
        maintainer._ensure_camera_frame_slots(cam, cam_cfg, 4, reset_ledger=True)

        # Maintainer must not retain open fds on the created frame slots.
        self.assertEqual(maintainer.frame_manager.shm_store, {})
        for i in range(4):
            self.assertTrue(os.path.exists(f"/dev/shm/{cam}_frame{i}"))
        self.assertTrue(os.path.exists(f"/dev/shm/{cam}_frame_times"))

        # Reusing slots (reset_ledger=False) keeps exact same inodes.
        inodes_before = [os.stat(f"/dev/shm/{cam}_frame{i}").st_ino for i in range(4)]
        maintainer._ensure_camera_frame_slots(cam, cam_cfg, 4, reset_ledger=False)
        inodes_after = [os.stat(f"/dev/shm/{cam}_frame{i}").st_ino for i in range(4)]
        self.assertEqual(inodes_before, inodes_after)

        # Pin slot 0, replace it via lock_slot(replace=True), drop the pin,
        # and verify this process holds zero lingering fds to the old inode.
        writer = SharedMemoryFrameManager()
        self.addCleanup(writer.close_all)
        reader = SharedMemoryFrameManager()
        self.addCleanup(reader.close_all)

        times = writer.frame_times(cam)
        assert times is not None
        times[0] = 42.0
        pinned = reader.get_pinned(f"{cam}_frame0", shape, 42.0)
        self.assertIsNotNone(pinned)
        old_ino = inodes_before[0]

        self.assertTrue(writer.lock_slot(f"{cam}_frame0", replace=True))
        writer.unlock_slot(f"{cam}_frame0")
        new_ino = os.stat(f"/dev/shm/{cam}_frame0").st_ino
        self.assertNotEqual(old_ino, new_ino)

        del pinned
        writer.close_all()
        reader.close_all()

        if os.path.isdir("/proc/self/fd"):
            open_inodes = set()
            for fd_name in os.listdir("/proc/self/fd"):
                try:
                    open_inodes.add(os.stat(f"/proc/self/fd/{fd_name}").st_ino)
                except OSError:
                    continue
            self.assertNotIn(old_ino, open_inodes)

        # Unlinking camera cleans up all 5 segments even with empty shm_store.
        maintainer._CameraMaintainer__unlink_camera_frame_slots(cam)
        for i in range(4):
            self.assertFalse(os.path.exists(f"/dev/shm/{cam}_frame{i}"))
        self.assertFalse(os.path.exists(f"/dev/shm/{cam}_frame_times"))

    def test_unlink_exact_camera_prefix_isolation(self) -> None:
        cam = "iso_" + uuid4().hex[:8]
        sibling = f"{cam}_frame"
        config_a = _make_config(cam, width=64, height=48)
        config_b = _make_config(sibling, width=64, height=48)

        maintainer = self._make_real_maintainer()
        self.addCleanup(maintainer._CameraMaintainer__unlink_camera_frame_slots, cam)
        self.addCleanup(
            maintainer._CameraMaintainer__unlink_camera_frame_slots, sibling
        )
        maintainer._ensure_camera_frame_slots(
            cam, config_a.cameras[cam], 4, reset_ledger=True
        )
        maintainer._ensure_camera_frame_slots(
            sibling, config_b.cameras[sibling], 4, reset_ledger=True
        )

        maintainer._CameraMaintainer__unlink_camera_frame_slots(cam)
        self.assertFalse(os.path.exists(f"/dev/shm/{cam}_frame0"))
        self.assertTrue(os.path.exists(f"/dev/shm/{sibling}_frame0"))


@unittest.skipUnless(
    os.name == "posix" and os.path.isdir("/dev/shm"), "POSIX /dev/shm test"
)
class TestCaptureStagingAndDistinctTimestamps(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = "cap_" + uuid4().hex[:10]
        self.config = _make_config(self.camera, width=160, height=120)
        self.cam_cfg = self.config.cameras[self.camera]
        self.shape = self.cam_cfg.frame_shape_yuv
        self.frame_size = self.shape[0] * self.shape[1]
        self.writer = SharedMemoryFrameManager()
        self.addCleanup(self.writer.cleanup)
        self.reader = SharedMemoryFrameManager()
        self.addCleanup(self.reader.close_all)
        for i in range(4):
            self.writer.create(f"{self.camera}_frame{i}", self.frame_size)
        self.writer.create(f"{self.camera}_frame_times", 4 * 8)

    def test_blocking_readinto_preserves_all_four_slots(self) -> None:
        stop = threading.Event()
        entered_fifth = threading.Event()
        release_fifth = threading.Event()
        calls = 0

        def readinto(buf: bytearray) -> int:
            nonlocal calls
            calls += 1
            if calls <= 4:
                arr = np.frombuffer(buf, np.uint8).reshape(self.shape)
                _stamp_frame(arr, calls)
                return len(buf)
            entered_fifth.set()
            release_fifth.wait(timeout=5)
            stop.set()
            return 0

        proc = Mock()
        proc.stdout.readinto.side_effect = readinto
        out_q: queue.Queue = queue.Queue()

        t = threading.Thread(
            target=capture_frames,
            args=(
                proc,
                self.cam_cfg,
                4,
                0,
                self.shape,
                self.writer,
                out_q,
                Mock(),
                Mock(),
                SimpleNamespace(value=0.0),
                stop,
            ),
            daemon=True,
        )
        t.start()
        try:
            self.assertTrue(entered_fifth.wait(timeout=5))
            items = [out_q.get(timeout=2) for _ in range(4)]
            # All 4 previously written slots must remain readable and intact
            # while capture blocks waiting on ffmpeg for frame 5.
            for seq, (fname, ftime) in enumerate(items, start=1):
                frame = self.reader.get_pinned(fname, self.shape, ftime)
                self.assertIsNotNone(frame, f"slot {fname} lost during readinto wait")
                assert frame is not None
                self.assertTrue(_verify_frame(frame, seq))
        finally:
            release_fifth.set()
            stop.set()
            t.join(timeout=5)

    def test_identical_wall_clock_ticks_still_produce_distinct_stamps(self) -> None:
        stop = threading.Event()
        calls = 0

        def readinto(buf: bytearray) -> int:
            nonlocal calls
            calls += 1
            arr = np.frombuffer(buf, np.uint8).reshape(self.shape)
            _stamp_frame(arr, calls)
            if calls == 6:
                stop.set()
            return len(buf)

        proc = Mock()
        proc.stdout.readinto.side_effect = readinto
        out_q: queue.Queue = queue.Queue()
        frozen_now = datetime.datetime(2026, 1, 1, 12, 0, 0)

        with patch("frigate.video.ffmpeg.datetime") as mock_dt:
            mock_dt.now.return_value = frozen_now
            capture_frames(
                proc,
                self.cam_cfg,
                4,
                0,
                self.shape,
                self.writer,
                out_q,
                Mock(),
                Mock(),
                SimpleNamespace(value=0.0),
                stop,
            )

        stamps = []
        while not out_q.empty():
            _, ts = out_q.get_nowait()
            stamps.append(ts)

        self.assertEqual(len(stamps), 6)
        self.assertEqual(len(set(stamps)), 6)
        self.assertEqual(stamps, sorted(stamps))

    def test_queue_full_invalidates_reused_slot_and_preserves_queued(self) -> None:
        stop = threading.Event()
        calls = 0

        def readinto(buf: bytearray) -> int:
            nonlocal calls
            calls += 1
            arr = np.frombuffer(buf, np.uint8).reshape(self.shape)
            _stamp_frame(arr, calls)
            if calls == 6:
                stop.set()
            return len(buf)

        proc = Mock()
        proc.stdout.readinto.side_effect = readinto
        # Queue size 2 forces queue.Full drops on frames 3..6, invalidating
        # and reusing slot 2 while keeping queued slots 0 and 1 intact.
        out_q: queue.Queue = queue.Queue(maxsize=2)
        skipped_fps = SimpleNamespace(value=0.0)

        capture_frames(
            proc,
            self.cam_cfg,
            4,
            0,
            self.shape,
            self.writer,
            out_q,
            SimpleNamespace(value=0.0),
            skipped_fps,
            SimpleNamespace(value=0.0),
            stop,
        )

        self.assertEqual(out_q.qsize(), 2)
        frame_times = self.writer.frame_times(self.camera)
        assert frame_times is not None
        # Slot 2 was dropped on queue.Full, so its stamp must be invalidated.
        self.assertEqual(frame_times[2], 0.0)
        # Queued frames 1 and 2 must remain readable with exact pixels.
        for seq in (1, 2):
            fname, ftime = out_q.get_nowait()
            frame = self.reader.get_pinned(fname, self.shape, ftime)
            self.assertIsNotNone(frame)
            assert frame is not None
            self.assertTrue(_verify_frame(frame, seq))


@unittest.skipUnless(
    os.name == "posix" and os.path.isdir("/dev/shm"), "POSIX /dev/shm test"
)
class TestMultiProcessZeroTornOrStalePixels(unittest.TestCase):
    def test_concurrent_writer_and_three_readers_never_see_torn_or_stale_pixels(
        self,
    ) -> None:
        cam = "mp_" + uuid4().hex[:10]
        shape = (180, 160)  # 160x120 YUV420
        frame_size = shape[0] * shape[1]
        slot_count = 4
        total_frames = 120

        setup_mgr = SharedMemoryFrameManager()
        self.addCleanup(setup_mgr.cleanup)
        for i in range(slot_count):
            setup_mgr.create(f"{cam}_frame{i}", frame_size)
        setup_mgr.create(f"{cam}_frame_times", slot_count * 8)

        ctx = mp.get_context("spawn")
        reader_queues = [ctx.Queue(maxsize=32) for _ in range(3)]
        reader_ready_events = [ctx.Event() for _ in range(3)]
        all_readers_ready = ctx.Event()
        writer_done = ctx.Event()
        result_queue = ctx.Queue()

        readers = [
            ctx.Process(
                target=_mp_reader_worker,
                args=(
                    shape,
                    reader_queues[i],
                    reader_ready_events[i],
                    writer_done,
                    result_queue,
                ),
            )
            for i in range(3)
        ]
        writer = ctx.Process(
            target=_mp_writer_worker,
            args=(
                cam,
                shape,
                slot_count,
                total_frames,
                all_readers_ready,
                writer_done,
                reader_queues,
            ),
        )

        for r in readers:
            r.start()
        writer.start()
        try:
            for ev in reader_ready_events:
                self.assertTrue(ev.wait(timeout=15))
            all_readers_ready.set()

            writer.join(timeout=30)
            self.assertEqual(writer.exitcode, 0)
            for r in readers:
                r.join(timeout=30)
                self.assertEqual(r.exitcode, 0)
        finally:
            writer_done.set()
            all_readers_ready.set()
            for p in [writer, *readers]:
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
                p.close()

        total_verified = 0
        total_corrupted = 0
        for _ in range(3):
            verified, corrupted, _missed = result_queue.get(timeout=5)
            total_verified += verified
            total_corrupted += corrupted

        self.assertGreater(total_verified, 30)
        self.assertEqual(total_corrupted, 0)


@unittest.skipUnless(
    os.name == "posix" and os.path.isdir("/dev/shm"), "POSIX /dev/shm test"
)
class TestCameraRecreateSafety(unittest.TestCase):
    def test_same_size_and_resized_recreate_never_serve_stale_pixels(self) -> None:
        cam = "recreate_" + uuid4().hex[:8]
        small_cfg = _make_config(cam, width=160, height=120).cameras[cam]
        large_cfg = _make_config(cam, width=320, height=240).cameras[cam]

        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer.frame_manager = SharedMemoryFrameManager()
        maintainer.camera_shm_slots = {}
        self.addCleanup(maintainer._CameraMaintainer__unlink_camera_frame_slots, cam)

        reader = SharedMemoryFrameManager()
        self.addCleanup(reader.close_all)
        writer = SharedMemoryFrameManager()
        self.addCleanup(writer.close_all)

        # Generation 1: 160x120
        maintainer._ensure_camera_frame_slots(cam, small_cfg, 4, reset_ledger=True)
        buf = writer.write(f"{cam}_frame0")
        assert buf is not None
        arr = np.ndarray(small_cfg.frame_shape_yuv, np.uint8, buffer=buf)
        _stamp_frame(arr, 11)
        times = writer.frame_times(cam)
        assert times is not None
        times[0] = 500.0

        pinned_gen1 = reader.get_pinned(
            f"{cam}_frame0", small_cfg.frame_shape_yuv, 500.0
        )
        self.assertIsNotNone(pinned_gen1)
        assert pinned_gen1 is not None
        self.assertTrue(_verify_frame(pinned_gen1, 11))

        # Generation 2: same-size recreate resets ledger & replaces inodes.
        writer.close_all()
        maintainer._ensure_camera_frame_slots(cam, small_cfg, 4, reset_ledger=True)
        self.assertIsNone(
            reader.get_pinned(f"{cam}_frame0", small_cfg.frame_shape_yuv, 500.0)
        )
        # Previously pinned frame keeps exact Generation 1 pixels.
        self.assertTrue(_verify_frame(pinned_gen1, 11))

        # Generation 3: resized recreate to 320x240.
        maintainer._ensure_camera_frame_slots(cam, large_cfg, 4, reset_ledger=True)
        buf3 = writer.write(f"{cam}_frame0")
        assert buf3 is not None
        arr3 = np.ndarray(large_cfg.frame_shape_yuv, np.uint8, buffer=buf3)
        _stamp_frame(arr3, 33)
        times3 = writer.frame_times(cam)
        assert times3 is not None
        times3[0] = 700.0

        # Old shape rejected; new shape succeeds cleanly.
        self.assertIsNone(
            reader.get_pinned(f"{cam}_frame0", small_cfg.frame_shape_yuv, 700.0)
        )
        pinned_gen3 = reader.get_pinned(
            f"{cam}_frame0", large_cfg.frame_shape_yuv, 700.0
        )
        self.assertIsNotNone(pinned_gen3)
        assert pinned_gen3 is not None
        self.assertTrue(_verify_frame(pinned_gen3, 33))
        self.assertTrue(_verify_frame(pinned_gen1, 11))


@unittest.skipUnless(
    os.name == "posix" and os.path.isdir("/dev/shm"), "POSIX /dev/shm test"
)
class TestDownstreamStallZeroDrops(unittest.TestCase):
    def test_preview_recorder_needs_frame_and_async_offload(self) -> None:
        cam = "prev_" + uuid4().hex[:8]
        config = _make_config(cam, width=320, height=240, record_enabled=True)
        cam_cfg = config.cameras[cam]

        with tempfile.TemporaryDirectory() as tmpdir:
            preview_dir = os.path.join(tmpdir, "preview_frames")
            with (
                patch("frigate.output.preview.CACHE_DIR", tmpdir),
                patch("frigate.output.preview.PREVIEW_CACHE_DIR", preview_dir),
                patch("frigate.output.preview.CLIPS_DIR", tmpdir),
                patch("frigate.output.preview.InterProcessRequestor", MagicMock()),
            ):
                recorder = PreviewRecorder(cam_cfg)
                frame = np.full(cam_cfg.frame_shape_yuv, 90, dtype=np.uint8)
                submitted: list = []

                t0 = 1000.0
                self.assertTrue(recorder.needs_frame([], [[0, 0, 10, 10]], t0))
                recorder.write_data(
                    [], [[0, 0, 10, 10]], t0, frame, io_submit=submitted.append
                )
                self.assertEqual(len(submitted), 1)
                self.assertEqual(recorder.last_output_time, t0)

                # 67ms later must NOT trigger a second write (first-frame bug fix).
                self.assertFalse(recorder.needs_frame([], [[0, 0, 10, 10]], t0 + 0.067))

                # 1.05s later with motion MUST need a frame.
                self.assertTrue(recorder.needs_frame([], [[0, 0, 10, 10]], t0 + 1.05))
                recorder.write_data(
                    [], [[0, 0, 10, 10]], t0 + 1.05, frame, io_submit=submitted.append
                )
                self.assertEqual(len(submitted), 2)

                for task in submitted:
                    task()
                self.assertEqual(len(os.listdir(preview_dir)), 2)

    def test_embeddings_intake_drops_zero_frames_during_500ms_ml_stall(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name in (
            "embeddings_updater.SOCKET_REP_REQ",
            "zmq_proxy.SOCKET_PUB",
            "zmq_proxy.SOCKET_SUB",
        ):
            p = patch(
                f"frigate.comms.{name}", f"ipc://{os.path.join(folder.name, name)}"
            )
            p.start()
            self.addCleanup(p.stop)

        proxy = ZmqProxy()
        self.addCleanup(proxy.stop)

        cam = "emb_" + uuid4().hex[:8]
        config = _make_config(cam, width=160, height=120)
        shape = config.cameras[cam].frame_shape_yuv
        frame_size = shape[0] * shape[1]

        writer = SharedMemoryFrameManager()
        self.addCleanup(writer.cleanup)
        for i in range(4):
            writer.create(f"{cam}_frame{i}", frame_size)
        writer.create(f"{cam}_frame_times", 4 * 8)
        frame_times = writer.frame_times(cam)
        assert frame_times is not None

        maintainer = EmbeddingMaintainer.__new__(EmbeddingMaintainer)
        threading.Thread.__init__(maintainer, daemon=True)
        maintainer.config = config
        maintainer.stop_event = threading.Event()
        maintainer.frame_manager = SharedMemoryFrameManager()
        self.addCleanup(maintainer.frame_manager.close_all)
        maintainer.event_subscriber = EventUpdateSubscriber()
        maintainer.detection_subscriber = MagicMock()
        # Use a real detection subscriber so _start_shm_intake activates cleanly.
        from frigate.comms.detections_updater import (
            DetectionSubscriber,
            DetectionTypeEnum,
        )
        from frigate.comms.embeddings_updater import EmbeddingsResponder

        maintainer.detection_subscriber = DetectionSubscriber(
            DetectionTypeEnum.video.value
        )
        maintainer.embeddings_responder = EmbeddingsResponder()
        for attr in (
            "config_updater",
            "enrichment_config_subscriber",
            "event_end_subscriber",
            "recordings_subscriber",
            "detection_publisher",
            "event_metadata_publisher",
            "event_metadata_subscriber",
            "requestor",
        ):
            setattr(maintainer, attr, MagicMock())
        for method in (
            "_check_camera_config_updates",
            "_check_enrichment_config_updates",
            "_process_recordings_updates",
            "_process_review_updates",
            "_process_deferred_results",
            "_expire_dedicated_lpr",
            "_process_finalized",
            "_process_event_metadata",
            "_publish_runtime_devices",
        ):
            setattr(maintainer, method, MagicMock())

        total_frames = 16
        seen: list[tuple[int, bool]] = []
        all_done = threading.Event()

        class SlowMlProcessor:
            def process_frame(self, data: dict, yuv_frame: np.ndarray) -> None:
                seq = data["seq"]
                if seq == 1:
                    # Simulate a 500ms FaceRec/LPR/CLIP stall on frame 1 while
                    # frames 2..16 arrive at 30fps and wrap the 4-slot ring 4x.
                    time.sleep(0.5)
                seen.append((seq, _verify_frame(yuv_frame, seq)))
                if len(seen) >= total_frames:
                    all_done.set()

            def shutdown(self) -> None:
                pass

        maintainer.realtime_processors = [SlowMlProcessor()]
        maintainer.post_processors = []

        pub = EventUpdatePublisher()
        self.addCleanup(pub.stop)

        # Ensure ZMQ PUB/SUB subscription handshake completes before sending frames.
        deadline = time.monotonic() + 5
        while not zmq.select([maintainer.event_subscriber.socket], [], [], 0.01)[0]:
            if time.monotonic() > deadline:
                self.fail("event_subscriber handshake timed out")
            pub.publish(
                (EventTypeEnum.tracked_object, EventStateEnum.start, "", "", {}, 0.0)
            )
        while maintainer.event_subscriber.check_for_update() is not None:
            pass

        maintainer.start()
        try:
            staging = np.empty(shape, dtype=np.uint8)
            frame_index = 0
            last_idx = -1
            for seq in range(1, total_frames + 1):
                _stamp_frame(staging, seq)
                fname = f"{cam}_frame{frame_index}"
                locked = False
                for _ in range(4):
                    cand = f"{cam}_frame{frame_index}"
                    if frame_index != last_idx and writer.lock_slot(cand):
                        fname = cand
                        locked = True
                        break
                    frame_index = (frame_index + 1) % 4
                if not locked:
                    if frame_index == last_idx:
                        frame_index = (frame_index + 1) % 4
                    fname = f"{cam}_frame{frame_index}"
                    writer.lock_slot(fname, replace=True)
                frame_times[frame_index] = 0.0
                buf = writer.write(fname)
                assert buf is not None
                buf[:] = staging.tobytes()
                stamp = 2000.0 + seq * 0.033
                frame_times[frame_index] = stamp
                writer.unlock_slot(fname)
                last_idx = frame_index
                frame_index = (frame_index + 1) % 4

                pub.publish(
                    (
                        EventTypeEnum.tracked_object,
                        EventStateEnum.update,
                        cam,
                        fname,
                        {"id": f"obj_{seq}", "label": "person", "seq": seq},
                        stamp,
                    )
                )
                time.sleep(1.0 / 30.0)

            self.assertTrue(
                all_done.wait(timeout=10), f"only processed {len(seen)}/{total_frames}"
            )
        finally:
            maintainer.stop_event.set()
            maintainer.join(timeout=5)

        self.assertEqual([seq for seq, _ in seen], list(range(1, total_frames + 1)))
        self.assertTrue(all(ok for _, ok in seen), f"corrupted frames: {seen}")

    def test_review_maintainer_fifo_io_drops_zero_frames_under_slow_rpc(self) -> None:
        cam = "rev_" + uuid4().hex[:8]
        config = _make_config(cam, width=320, height=240, record_enabled=True)
        shape = config.cameras[cam].frame_shape_yuv
        frame_size = shape[0] * shape[1]

        writer = SharedMemoryFrameManager()
        self.addCleanup(writer.cleanup)
        for i in range(4):
            writer.create(f"{cam}_frame{i}", frame_size)
        writer.create(f"{cam}_frame_times", 4 * 8)
        frame_times = writer.frame_times(cam)
        assert frame_times is not None

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("frigate.review.maintainer.CLIPS_DIR", tmpdir):
                maintainer = ReviewSegmentMaintainer.__new__(ReviewSegmentMaintainer)
                threading.Thread.__init__(maintainer)
                maintainer.config = config
                maintainer.active_review_segments = {}
                maintainer.indefinite_events = {}
                maintainer.recent_classification_state_changes = {}
                maintainer.frame_manager = SharedMemoryFrameManager()
                self.addCleanup(maintainer.frame_manager.close_all)
                maintainer.config_subscriber = MagicMock()
                maintainer.config_subscriber.check_for_updates.return_value = {}
                maintainer.review_publisher = MagicMock()
                maintainer.requestor = MagicMock()

                rpc_count = 0

                def slow_rpc(_topic: str, _data: object) -> None:
                    nonlocal rpc_count
                    rpc_count += 1
                    time.sleep(0.05)

                maintainer.requestor.send_data.side_effect = slow_rpc
                maintainer.stop_event = threading.Event()

                # Feed 12 frames (3 full wraps of 4-slot ring) where each frame
                # adds a new object so every frame triggers a thumbnail + RPC.
                from frigate.comms.detections_updater import DetectionTypeEnum

                staging = np.empty(shape, dtype=np.uint8)
                frame_idx = 0
                last_idx = -1
                seq_iter = iter(range(1, 13))

                def next_detection(timeout: float = 1):
                    nonlocal frame_idx, last_idx
                    try:
                        seq = next(seq_iter)
                    except StopIteration:
                        maintainer.stop_event.set()
                        return None

                    _stamp_frame(staging, seq)
                    fname = f"{cam}_frame{frame_idx}"
                    locked = False
                    for _ in range(4):
                        cand = f"{cam}_frame{frame_idx}"
                        if frame_idx != last_idx and writer.lock_slot(cand):
                            fname = cand
                            locked = True
                            break
                        frame_idx = (frame_idx + 1) % 4
                    if not locked:
                        if frame_idx == last_idx:
                            frame_idx = (frame_idx + 1) % 4
                        fname = f"{cam}_frame{frame_idx}"
                        writer.lock_slot(fname, replace=True)
                    frame_times[frame_idx] = 0.0
                    buf = writer.write(fname)
                    assert buf is not None
                    buf[:] = staging.tobytes()
                    stamp = 3000.0 + seq * 0.033
                    frame_times[frame_idx] = stamp
                    writer.unlock_slot(fname)
                    last_idx = frame_idx
                    frame_idx = (frame_idx + 1) % 4

                    objs = [
                        {
                            "id": f"p{k}",
                            "label": "person",
                            "sub_label": None,
                            "frame_time": stamp,
                            "start_time": 3000.0,
                            "motionless_count": 0,
                            "pending_loitering": False,
                            "position_changes": 1,
                            "false_positive": False,
                            "current_zones": [],
                            "box": [20, 20, 120, 120],
                        }
                        for k in range(1, seq + 1)
                    ]
                    return (
                        DetectionTypeEnum.video.value,
                        (cam, fname, stamp, objs, [], []),
                    )

                maintainer.detection_subscriber = MagicMock()
                maintainer.detection_subscriber.check_for_update.side_effect = (
                    next_detection
                )

                t_start = time.monotonic()
                maintainer.run()
                elapsed = time.monotonic() - t_start

                # All 12 frames must have been accepted (1 start + 11 updates = 12)
                # with the thumbnail present on disk and all RPCs drained on exit.
                segment = maintainer.active_review_segments[cam]
                self.assertIsNotNone(segment)
                assert segment is not None
                self.assertEqual(segment.frame_active_count, 12)
                self.assertTrue(Path(segment.frame_path).is_file())
                # 12 publishes x 3 requestor.send_data calls = 36 RPCs completed.
                self.assertEqual(rpc_count, 36)
                self.assertLess(elapsed, 5.0)

    def test_end_to_end_30fps_4_slot_pipeline_zero_drops_and_zero_stale(self) -> None:
        """60 frames (15 wraps of a 4-slot ring) through capture -> tracker -> processor -> embeddings."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name in (
            "embeddings_updater.SOCKET_REP_REQ",
            "zmq_proxy.SOCKET_PUB",
            "zmq_proxy.SOCKET_SUB",
        ):
            p = patch(
                f"frigate.comms.{name}", f"ipc://{os.path.join(folder.name, name)}"
            )
            p.start()
            self.addCleanup(p.stop)

        proxy = ZmqProxy()
        self.addCleanup(proxy.stop)

        cam = "e2e_" + uuid4().hex[:8]
        config = _make_config(cam, width=160, height=120, fps=30, record_enabled=False)
        cam_cfg = config.cameras[cam]
        shape = cam_cfg.frame_shape_yuv
        frame_size = shape[0] * shape[1]
        total_frames = 60

        writer = SharedMemoryFrameManager()
        self.addCleanup(writer.cleanup)
        for i in range(4):
            writer.create(f"{cam}_frame{i}", frame_size)
        writer.create(f"{cam}_frame_times", 4 * 8)

        # Build TrackedObjectProcessor wired to real ZMQ EventUpdatePublisher.
        processor = TrackedObjectProcessor.__new__(TrackedObjectProcessor)
        threading.Thread.__init__(processor, daemon=True)
        processor.config = config
        processor.stop_event = threading.Event()
        processor.tracked_objects_queue = queue.Queue()
        processor.frame_manager = SharedMemoryFrameManager()
        self.addCleanup(processor.frame_manager.close_all)
        processor.camera_states = {}
        processor.camera_states_lock = threading.Lock()
        processor.camera_activity = {}
        processor.last_motion_detected = {}
        processor.ongoing_manual_events = {}
        for attr in (
            "dispatcher",
            "requestor",
            "detection_publisher",
            "ptz_autotracker_thread",
            "camera_config_subscriber",
            "sub_label_subscriber",
            "event_end_subscriber",
        ):
            setattr(processor, attr, MagicMock())
        processor.camera_config_subscriber.check_for_updates.return_value = {}
        processor.sub_label_subscriber.check_for_update.return_value = None
        processor.event_end_subscriber.check_for_update.return_value = None
        processor.event_sender = EventUpdatePublisher()
        self.addCleanup(processor.event_sender.stop)
        processor.create_camera_state(cam)

        # Build EmbeddingMaintainer receiving real ZMQ events from processor.
        from frigate.comms.detections_updater import (
            DetectionSubscriber,
            DetectionTypeEnum,
        )
        from frigate.comms.embeddings_updater import EmbeddingsResponder

        emb = EmbeddingMaintainer.__new__(EmbeddingMaintainer)
        threading.Thread.__init__(emb, daemon=True)
        emb.config = config
        emb.stop_event = threading.Event()
        emb.frame_manager = SharedMemoryFrameManager()
        self.addCleanup(emb.frame_manager.close_all)
        emb.event_subscriber = EventUpdateSubscriber()
        emb.detection_subscriber = DetectionSubscriber(DetectionTypeEnum.video.value)
        emb.embeddings_responder = EmbeddingsResponder()
        for attr in (
            "config_updater",
            "enrichment_config_subscriber",
            "event_end_subscriber",
            "recordings_subscriber",
            "detection_publisher",
            "event_metadata_publisher",
            "event_metadata_subscriber",
            "requestor",
        ):
            setattr(emb, attr, MagicMock())
        for method in (
            "_check_camera_config_updates",
            "_check_enrichment_config_updates",
            "_process_recordings_updates",
            "_process_review_updates",
            "_process_deferred_results",
            "_expire_dedicated_lpr",
            "_process_finalized",
            "_process_event_metadata",
            "_publish_runtime_devices",
        ):
            setattr(emb, method, MagicMock())

        emb_seen: list[tuple[int, bool]] = []
        emb_end_errors: list[tuple[int, int]] = []
        stamp_to_seq: dict[float, int] = {}
        emb_done = threading.Event()

        class VerifyingMlProcessor:
            def process_frame(self, data: dict, yuv_frame: np.ndarray) -> None:
                end_time = data.get("end_time")
                if end_time is not None:
                    expected_seq = stamp_to_seq.get(end_time, -1)
                    if expected_seq > 0 and not _verify_frame(yuv_frame, expected_seq):
                        emb_end_errors.append((expected_seq, int(yuv_frame[1, 1])))
                    return
                seq = int(data["id"].split("_")[1])
                if seq == 10:
                    time.sleep(0.2)
                emb_seen.append((seq, _verify_frame(yuv_frame, seq)))
                if len(emb_seen) >= total_frames:
                    emb_done.set()

            def shutdown(self) -> None:
                pass

        emb.realtime_processors = [VerifyingMlProcessor()]
        emb.post_processors = []

        # Handshake ZMQ PUB/SUB before launching pipeline.
        deadline = time.monotonic() + 5
        while not zmq.select([emb.event_subscriber.socket], [], [], 0.01)[0]:
            if time.monotonic() > deadline:
                self.fail("ZMQ handshake timed out")
            processor.event_sender.publish(
                (EventTypeEnum.tracked_object, EventStateEnum.start, "", "", {}, 0.0)
            )
        while emb.event_subscriber.check_for_update() is not None:
            pass

        tracker_reader = SharedMemoryFrameManager()
        self.addCleanup(tracker_reader.close_all)
        frame_queue: queue.Queue = queue.Queue(maxsize=2)
        capture_stop = threading.Event()
        tracker_seen: list[tuple[int, bool]] = []

        # Tracker thread consumes frame_queue -> pins frame -> forwards to processor.
        def _tracker_loop() -> None:
            seq = 0
            while seq < total_frames:
                fname, ftime = frame_queue.get(timeout=10)
                seq += 1
                stamp_to_seq[ftime] = seq
                frame = tracker_reader.get_pinned(fname, shape, ftime)
                ok = frame is not None and _verify_frame(frame, seq)
                tracker_seen.append((seq, ok))
                obj_id = f"obj_{seq}"
                det = {
                    obj_id: {
                        "id": obj_id,
                        "label": "person",
                        "frame_time": ftime,
                        "start_time": ftime,
                        "score": 0.9,
                        "score_history": [0.9],
                        "box": (10, 10, 60, 80),
                        "area": 3500,
                        "ratio": 50 / 70,
                        "region": (0, 0, 160, 120),
                        "centroid": (35, 45),
                        "position_changes": 1,
                        "motionless_count": 0,
                        "attributes": [],
                    }
                }
                processor.tracked_objects_queue.put((cam, fname, ftime, det, [], []))
                del frame

        # Capture source produces 60 frames at 30 fps.
        produced = 0

        def readinto(buf: bytearray) -> int:
            nonlocal produced
            if produced >= total_frames:
                capture_stop.set()
                return 0
            produced += 1
            if produced > 1:
                time.sleep(1.0 / 30.0)
            arr = np.frombuffer(buf, np.uint8).reshape(shape)
            _stamp_frame(arr, produced)
            return len(buf)

        ffmpeg_proc = Mock()
        ffmpeg_proc.stdout.readinto.side_effect = readinto

        emb.start()
        processor.start()
        tracker_thread = threading.Thread(target=_tracker_loop, daemon=True)
        tracker_thread.start()
        capture_thread = threading.Thread(
            target=capture_frames,
            args=(
                ffmpeg_proc,
                cam_cfg,
                4,
                0,
                shape,
                writer,
                frame_queue,
                Mock(),
                Mock(),
                SimpleNamespace(value=0.0),
                capture_stop,
            ),
            daemon=True,
        )
        capture_thread.start()

        try:
            capture_thread.join(timeout=15)
            tracker_thread.join(timeout=15)
            self.assertTrue(
                emb_done.wait(timeout=15),
                f"embeddings saw {len(emb_seen)}/{total_frames}",
            )
        finally:
            capture_stop.set()
            processor.stop_event.set()
            emb.stop_event.set()
            processor.join(timeout=5)
            emb.join(timeout=5)

        self.assertEqual(len(tracker_seen), total_frames)
        self.assertTrue(all(ok for _, ok in tracker_seen))
        self.assertEqual([seq for seq, _ in emb_seen], list(range(1, total_frames + 1)))
        self.assertTrue(all(ok for _, ok in emb_seen))
        self.assertEqual(emb_end_errors, [])


if __name__ == "__main__":
    unittest.main()
