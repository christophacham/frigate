"""Tests for cross-platform runtime primitives and cleanup fixes."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np

from frigate.comms.object_detector_signaler import DetectorProxy
from frigate.comms.zmq_endpoints import zmq_endpoint
from frigate.detectors import detection_runners
from frigate.object_detection.base import RemoteObjectDetector
from frigate.util.file import FileLock
from frigate.util.image import SharedMemoryFrameManager, _shm_size_matches


def _fake_shm(size: int) -> SimpleNamespace:
    return SimpleNamespace(size=size, buf=bytearray(size), close=lambda: None)


class TestSharedMemorySizeMatching(unittest.TestCase):
    def test_page_rounded_size_matches_only_on_win32(self) -> None:
        # 640x360 YUV = 345,600 bytes -> rounded up to 4 KiB page = 348,160 bytes
        required = 640 * 360 * 3 // 2
        rounded = ((required + 4095) // 4096) * 4096
        self.assertEqual(rounded, 348_160)

        with patch("frigate.util.image.sys.platform", "win32"):
            self.assertTrue(_shm_size_matches(required, required))
            self.assertTrue(_shm_size_matches(rounded, required))
            self.assertFalse(_shm_size_matches(1280 * 720 * 3 // 2, required))
            self.assertFalse(_shm_size_matches(required - 1, required))

        with patch("frigate.util.image.sys.platform", "linux"):
            self.assertTrue(_shm_size_matches(required, required))
            self.assertFalse(_shm_size_matches(rounded, required))

    def test_get_slices_page_rounded_buffer_to_exact_shape(self) -> None:
        manager = SharedMemoryFrameManager()
        shape = (540, 640)  # 345,600 bytes
        page_rounded = _fake_shm(size=348_160)

        with (
            patch("frigate.util.image.sys.platform", "win32"),
            patch(
                "frigate.util.image.UntrackedSharedMemory", return_value=page_rounded
            ),
        ):
            arr = manager.get("cam_frame0", shape)

        self.assertIsNotNone(arr)
        assert arr is not None
        self.assertEqual(arr.shape, shape)
        self.assertEqual(arr.nbytes, int(np.prod(shape)))


class TestZmqEndpoints(unittest.TestCase):
    def test_win32_uses_loopback_tcp(self) -> None:
        with patch("frigate.comms.zmq_endpoints.os.name", "nt"):
            ep = zmq_endpoint("config")
            self.assertTrue(ep.startswith("tcp://127.0.0.1:"))

    def test_posix_uses_ipc_under_cache_dir(self) -> None:
        with (
            patch("frigate.comms.zmq_endpoints.os.name", "posix"),
            patch("frigate.comms.zmq_endpoints.CACHE_DIR", "/tmp/cache"),
            patch(
                "frigate.comms.zmq_endpoints.os.path.join",
                side_effect=lambda *parts: "/".join(parts),
            ),
        ):
            self.assertEqual(zmq_endpoint("config"), "ipc:///tmp/cache/config")


class TestFileLockCrossPlatform(unittest.TestCase):
    def test_acquire_contention_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "test.lock"
            lock = FileLock(lock_path, timeout=2)
            self.assertTrue(lock.acquire())
            try:
                self.assertTrue(lock_path.exists())
                contender = FileLock(lock_path, timeout=0.2, poll_interval=0.05)
                self.assertFalse(contender.acquire())
            finally:
                lock.release()

            lock2 = FileLock(lock_path, timeout=2)
            self.assertTrue(lock2.acquire())
            lock2.release()


class TestCleanupAndShutdown(unittest.TestCase):
    def test_remote_detector_cleanup_closes_shm_before_unlinking(self) -> None:
        events: list[str] = []
        detector = object.__new__(RemoteObjectDetector)
        detector.detector_subscriber = MagicMock()
        detector.shm = MagicMock()
        detector.shm.close.side_effect = lambda: events.append("shm.close")
        detector.shm.unlink.side_effect = lambda: events.append("shm.unlink")
        detector.out_shm = MagicMock()
        detector.out_shm.close.side_effect = lambda: events.append("out_shm.close")
        detector.out_shm.unlink.side_effect = lambda: events.append("out_shm.unlink")

        detector.cleanup()

        detector.detector_subscriber.stop.assert_called_once()
        self.assertEqual(
            events,
            ["shm.close", "shm.unlink", "out_shm.close", "out_shm.unlink"],
        )

    def test_detector_proxy_stop_destroys_context_with_zero_linger(self) -> None:
        proxy = object.__new__(DetectorProxy)
        proxy.context = MagicMock()
        proxy.runner = MagicMock()

        proxy.stop()

        self.assertEqual(proxy.context.destroy.mock_calls, [call(linger=0)])
        proxy.runner.join.assert_called_once()


class TestCudaBlockingSyncPlatformLib(unittest.TestCase):
    def test_uses_nvcuda_dll_on_win32(self) -> None:
        detection_runners._cuda_blocking_sync_devices.clear()
        with (
            patch.object(
                detection_runners, "is_cuda_blocking_sync_enabled", return_value=True
            ),
            patch("frigate.detectors.detection_runners.sys.platform", "win32"),
            patch(
                "frigate.detectors.detection_runners.ctypes.CDLL", side_effect=OSError
            ) as cdll,
        ):
            self.assertFalse(detection_runners.enable_cuda_blocking_sync(0))
            cdll.assert_called_once_with("nvcuda.dll")

    def test_uses_libcuda_so_on_linux(self) -> None:
        detection_runners._cuda_blocking_sync_devices.clear()
        with (
            patch.object(
                detection_runners, "is_cuda_blocking_sync_enabled", return_value=True
            ),
            patch("frigate.detectors.detection_runners.sys.platform", "linux"),
            patch(
                "frigate.detectors.detection_runners.ctypes.CDLL", side_effect=OSError
            ) as cdll,
        ):
            self.assertFalse(detection_runners.enable_cuda_blocking_sync(0))
            cdll.assert_called_once_with("libcuda.so.1")


if __name__ == "__main__":
    unittest.main()
