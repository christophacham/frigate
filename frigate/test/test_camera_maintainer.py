"""Tests for CameraMaintainer SHM cleanup and per-camera self-healing."""

import multiprocessing as mp
import os
import signal
import subprocess as sp
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil

from frigate.camera.maintainer import (
    CAPTURE_HEARTBEAT_MIN_TIMEOUT_S,
    CAPTURE_MEMORY_LIMIT_MB,
    FFMPEG_MEMORY_LIMIT_MB,
    HEALTHY_RESET_SECONDS,
    INITIAL_BACKOFF_S,
    MAX_RESTARTS,
    MEMORY_CONSECUTIVE_CHECKS,
    PROCESS_GRACE_SECONDS,
    RESTART_WINDOW_S,
    TRACKER_MEMORY_LIMIT_MB,
    CameraMaintainer,
    CameraProcessHealth,
    get_process_memory_mb,
)
from frigate.config import FrigateConfig
from frigate.config.holder import ConfigHolder
from frigate.const import REPLAY_CAMERA_PREFIX
from frigate.util.image import frame_ledger_size


def _build_config(
    cameras: list[str] | None = None,
    *,
    retry_interval: float = 10.0,
    enabled_in_config: bool = True,
) -> FrigateConfig:
    cam_names = cameras or ["cam_a", "cam_b"]
    return FrigateConfig(
        **{
            "mqtt": {"host": "mqtt"},
            "cameras": {
                name: {
                    "enabled": enabled_in_config,
                    "detect": {"width": 1280, "height": 720, "fps": 5},
                    "ffmpeg": {
                        "retry_interval": retry_interval,
                        "inputs": [
                            {
                                "path": f"rtsp://10.0.0.1:554/{name}",
                                "roles": ["detect"],
                            }
                        ],
                    },
                }
                for name in cam_names
            },
        }
    )


def _fake_metrics(pid: int = 100, capture_pid: int = 200, ffmpeg_pid: int = 0):
    return SimpleNamespace(
        camera_fps=SimpleNamespace(value=5.0),
        skipped_fps=SimpleNamespace(value=0.0),
        process_fps=SimpleNamespace(value=5.0),
        detection_fps=SimpleNamespace(value=2.0),
        dropped_fps=SimpleNamespace(value=0.0),
        process_pid=SimpleNamespace(value=pid),
        capture_process_pid=SimpleNamespace(value=capture_pid),
        ffmpeg_pid=SimpleNamespace(value=ffmpeg_pid),
        active_ffmpeg_pids={},
        frame_queue=MagicMock(),
    )


def _fake_process(pid: int, *, alive: bool = True, exitcode: int | None = None):
    proc = MagicMock(spec=mp.Process)
    proc.pid = pid
    proc.exitcode = None if alive else exitcode
    proc.is_alive.return_value = alive
    return proc


def _sleep_forever(stop_event) -> None:
    while not stop_event.is_set():
        time.sleep(0.05)


def _spawn_ffmpeg_child_and_wait(ffmpeg_path: str, ready_queue, stop_event) -> None:
    """Spawn a detached real ffmpeg process (start_new_session=True) like capture."""
    child = sp.Popen(
        [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "quiet",
            "-re",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=1",
            "-f",
            "null",
            "-",
        ],
        stdout=sp.DEVNULL,
        stderr=sp.DEVNULL,
        stdin=sp.DEVNULL,
        start_new_session=True,
    )
    ready_queue.put((child.pid, psutil.Process(child.pid).create_time()))
    while not stop_event.is_set():
        time.sleep(0.05)
    child.terminate()
    child.wait(timeout=5)


def _allocate_and_wait(alloc_mb: int, ready_event, stop_event) -> None:
    """Allocate private anonymous memory (RssAnon) and wait until signaled to stop."""
    leaked = bytearray(b"\x55" * (alloc_mb * 1024 * 1024))
    ready_event.set()
    while not stop_event.is_set():
        time.sleep(0.05)
    # Keep buffer referenced until stop_event is set so RssAnon stays high.
    assert len(leaked) == alloc_mb * 1024 * 1024


class TestMaintainerUnlinkFrameSlotsOnRemove(unittest.TestCase):
    def _make_maintainer(self) -> CameraMaintainer:
        """Build a maintainer without invoking __init__ (avoids needing real
        FrigateConfig, queues, multiprocessing manager, etc.). We're only
        exercising the SHM-cleanup helper, so the surrounding init is
        irrelevant."""
        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer.frame_manager = MagicMock()
        return maintainer

    def test_unlinks_only_segments_with_matching_prefix(self) -> None:
        maintainer = self._make_maintainer()
        maintainer.frame_manager.shm_store = {
            "front_frame0": object(),
            "front_frame1": object(),
            "front_frame2": object(),
            # Different camera; must not be touched.
            "side_frame0": object(),
            # Detector input/output buffers are sized by the model and
            # cached by the long-lived DetectorRunner - must not be
            # touched even when their owning camera is removed.
            "front": object(),
            "out-front": object(),
        }

        # __name-mangled access from outside the class.
        maintainer._CameraMaintainer__unlink_camera_frame_slots("front")

        deleted = [c.args[0] for c in maintainer.frame_manager.delete.call_args_list]
        self.assertEqual(
            sorted(deleted),
            ["front_frame0", "front_frame1", "front_frame2"],
        )

    def test_handles_camera_with_no_slots(self) -> None:
        """Cameras that were removed before any frame slot was ever
        created (e.g. cancelled during preparing_clip) should be a no-op."""
        maintainer = self._make_maintainer()
        maintainer.frame_manager.shm_store = {"other_frame0": object()}

        maintainer._CameraMaintainer__unlink_camera_frame_slots("front")

        maintainer.frame_manager.delete.assert_not_called()

    def test_swallows_delete_errors(self) -> None:
        """Unlink failures shouldn't abort the remove loop - best-effort."""
        maintainer = self._make_maintainer()
        maintainer.frame_manager.shm_store = {
            "front_frame0": object(),
            "front_frame1": object(),
        }
        maintainer.frame_manager.delete.side_effect = OSError("simulated")

        # Both slots are attempted; the OSError on the first doesn't
        # prevent the second from being tried.
        with patch("frigate.camera.maintainer.logger"):
            maintainer._CameraMaintainer__unlink_camera_frame_slots("front")

        self.assertEqual(maintainer.frame_manager.delete.call_count, 2)


class TestProcessMemoryMeasurement(unittest.TestCase):
    def test_linux_proc_excludes_expected_frame_shm(self) -> None:
        # Healthy 4K camera: 90 MB private heap + 600 MB /dev/shm frame ring.
        proc_status = (
            "Name:\tfrigate.capture\n"
            "State:\tS (sleeping)\n"
            "VmRSS:\t720000 kB\n"
            "RssAnon:\t92160 kB\n"
            "RssFile:\t12288 kB\n"
            "RssShmem:\t614400 kB\n"
        )
        with (
            patch("frigate.camera.maintainer.os.path.isdir", return_value=True),
            patch(
                "builtins.open",
                unittest.mock.mock_open(read_data=proc_status),
            ),
        ):
            mem_mb = get_process_memory_mb(1234, expected_shm_mb=600.0)

        self.assertIsNotNone(mem_mb)
        self.assertAlmostEqual(mem_mb, 90.0, places=2)

    def test_linux_proc_flags_leaked_shm_beyond_expected_ring(self) -> None:
        proc_status = (
            "State:\tS (sleeping)\n"
            "RssAnon:\t92160 kB\n"
            "RssShmem:\t1433600 kB\n"  # 1400 MB vs 80 MB expected ring
        )
        with (
            patch("frigate.camera.maintainer.os.path.isdir", return_value=True),
            patch(
                "builtins.open",
                unittest.mock.mock_open(read_data=proc_status),
            ),
        ):
            mem_mb = get_process_memory_mb(1234, expected_shm_mb=80.0)

        # 90 MB anon + (1400 - 80 * 1.25) = 1390 MB
        self.assertIsNotNone(mem_mb)
        self.assertAlmostEqual(mem_mb, 1390.0, places=2)

    def test_zombie_process_returns_none(self) -> None:
        proc_status = "State:\tZ (zombie)\nRssAnon:\t1024000 kB\n"
        with (
            patch("frigate.camera.maintainer.os.path.isdir", return_value=True),
            patch(
                "builtins.open",
                unittest.mock.mock_open(read_data=proc_status),
            ),
        ):
            self.assertIsNone(get_process_memory_mb(1234))

    def test_invalid_pid_returns_none(self) -> None:
        self.assertIsNone(get_process_memory_mb(None))
        self.assertIsNone(get_process_memory_mb(0))
        self.assertIsNone(get_process_memory_mb(-1))

    @unittest.skipUnless(os.path.isdir("/proc"), "Linux /proc only")
    def test_real_proc_distinguishes_shm_from_private_heap(self) -> None:
        from multiprocessing import shared_memory

        # Keep SHM allocation well within Docker's default 64 MB /dev/shm so
        # filling the segment never triggers SIGBUS on tmpfs ENOSPC.
        shm_mb = 16
        heap_mb = 32

        baseline = get_process_memory_mb(os.getpid(), expected_shm_mb=float(shm_mb))
        self.assertIsNotNone(baseline)

        shm = shared_memory.SharedMemory(create=True, size=shm_mb * 1024 * 1024)
        try:
            shm.buf[:] = b"\x01" * (shm_mb * 1024 * 1024)
            after_shm = get_process_memory_mb(
                os.getpid(), expected_shm_mb=float(shm_mb)
            )
            self.assertIsNotNone(after_shm)
            # Expected /dev/shm should not spike measured private memory.
            self.assertLess(after_shm - baseline, 8.0)

            leaked = bytearray(b"\x02" * (heap_mb * 1024 * 1024))
            try:
                after_heap = get_process_memory_mb(
                    os.getpid(), expected_shm_mb=float(shm_mb)
                )
                self.assertIsNotNone(after_heap)
                self.assertGreater(after_heap - after_shm, 20.0)
            finally:
                del leaked
        finally:
            shm.close()
            shm.unlink()


class TestCameraSelfHealing(unittest.TestCase):
    def _make_maintainer(
        self,
        cameras: list[str] | None = None,
        *,
        retry_interval: float = 10.0,
    ) -> tuple[CameraMaintainer, ConfigHolder]:
        config = _build_config(cameras, retry_interval=retry_interval)
        holder = ConfigHolder(config)

        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer._config_holder = holder
        maintainer.update_subscriber = MagicMock()
        maintainer.update_subscriber.config = config
        holder.subscribe(maintainer._on_config_update)

        maintainer.stop_event = MagicMock()
        maintainer.stop_event.is_set.return_value = False
        maintainer.frame_manager = MagicMock()
        maintainer.frame_manager.shm_store = {}
        maintainer.shm_count = 20
        maintainer.camera_shm_counts = {c: 20 for c in config.cameras}
        maintainer.detection_queues = {"default": MagicMock()}
        maintainer.detected_frames_queue = MagicMock()
        maintainer.metrics_manager = MagicMock()
        maintainer.region_grids = {c: [] for c in config.cameras}
        maintainer.ptz_metrics = {c: MagicMock() for c in config.cameras}
        maintainer.camera_metrics = {
            c: _fake_metrics(pid=1000 + i, capture_pid=2000 + i)
            for i, c in enumerate(config.cameras)
        }
        maintainer.camera_processes = {
            c: _fake_process(1000 + i, alive=True) for i, c in enumerate(config.cameras)
        }
        maintainer.capture_processes = {
            c: _fake_process(2000 + i, alive=True) for i, c in enumerate(config.cameras)
        }
        maintainer.capture_stop_events = {c: MagicMock() for c in config.cameras}
        maintainer.tracker_stop_events = {c: MagicMock() for c in config.cameras}
        maintainer.capture_heartbeats = {
            c: SimpleNamespace(value=100.0) for c in config.cameras
        }
        maintainer.process_health = {}
        for c in config.cameras:
            maintainer.process_health[(c, "capture")] = CameraProcessHealth(
                started_at=0.0, started_wall=1000.0
            )
            maintainer.process_health[(c, "tracker")] = CameraProcessHealth(
                started_at=0.0, started_wall=1000.0
            )
        return maintainer, holder

    def test_dead_capture_restarts_only_failed_camera(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a", "cam_b"])
        dead_cam_a = _fake_process(2000, alive=False, exitcode=-9)
        healthy_cam_b = maintainer.capture_processes["cam_b"]
        healthy_tracker_a = maintainer.camera_processes["cam_a"]
        maintainer.capture_processes["cam_a"] = dead_cam_a

        new_capture = _fake_process(9001, alive=True)

        with (
            patch("frigate.camera.maintainer.CameraCapture", return_value=new_capture),
            patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            maintainer.check_camera_health(now=100.0, now_wall=2000.0)

        # cam_a got a fresh capture process and updated metrics.
        self.assertIs(maintainer.capture_processes["cam_a"], new_capture)
        new_capture.start.assert_called_once()
        self.assertEqual(
            maintainer.camera_metrics["cam_a"].capture_process_pid.value, 9001
        )
        self.assertEqual(maintainer.camera_metrics["cam_a"].camera_fps.value, 0)
        self.assertEqual(maintainer.camera_metrics["cam_a"].ffmpeg_pid.value, 0)

        # cam_b and cam_a's tracker were completely untouched.
        self.assertIs(maintainer.capture_processes["cam_b"], healthy_cam_b)
        self.assertIs(maintainer.camera_processes["cam_a"], healthy_tracker_a)
        maintainer.capture_stop_events["cam_b"].set.assert_not_called()
        maintainer.tracker_stop_events["cam_a"].set.assert_not_called()

        mock_notice.assert_called_once_with(
            "capture_process_restarted", scope="cam_a", params=None
        )

    def test_dead_capture_with_zero_exitcode_is_still_restarted(self) -> None:
        """An unexpected exitcode=0 while stop_event is unset must still self-heal."""
        maintainer, _ = self._make_maintainer(["cam_a"])
        maintainer.capture_processes["cam_a"] = _fake_process(
            2000, alive=False, exitcode=0
        )
        new_capture = _fake_process(9002, alive=True)

        with (
            patch("frigate.camera.maintainer.CameraCapture", return_value=new_capture),
            patch("frigate.camera.maintainer.raise_notice"),
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            maintainer.check_camera_health(now=100.0, now_wall=2000.0)

        self.assertIs(maintainer.capture_processes["cam_a"], new_capture)
        new_capture.start.assert_called_once()

    def test_high_memory_honors_grace_and_consecutive_checks_and_isolates_camera(
        self,
    ) -> None:
        maintainer, _ = self._make_maintainer(["cam_a", "cam_b"])
        old_stop_a = maintainer.capture_stop_events["cam_a"]
        old_tracker_stop_a = maintainer.tracker_stop_events["cam_a"]
        old_stop_b = maintainer.capture_stop_events["cam_b"]
        healthy_cam_b = maintainer.capture_processes["cam_b"]
        new_capture = _fake_process(9100, alive=True)

        # Keep heartbeats fresh across the whole scenario.
        def tick(now: float, cam_a_mb: float) -> None:
            maintainer.capture_heartbeats["cam_a"].value = now
            maintainer.capture_heartbeats["cam_b"].value = now

            def fake_mem(pid, expected_shm_mb=0.0):
                return cam_a_mb if pid == 2000 else 120.0

            with (
                patch(
                    "frigate.camera.maintainer.CameraCapture",
                    return_value=new_capture,
                ),
                patch("frigate.camera.maintainer.raise_notice") as self.mock_notice,
                patch(
                    "frigate.camera.maintainer.get_process_memory_mb",
                    side_effect=fake_mem,
                ),
            ):
                maintainer.check_camera_health(now=now, now_wall=2000.0 + now)

        # 1. During startup grace (<90s), even huge RSS must not trigger a restart.
        tick(PROCESS_GRACE_SECONDS - 10.0, 2048.0)
        tick(PROCESS_GRACE_SECONDS - 1.0, 2048.0)
        new_capture.start.assert_not_called()

        # 2. Single transient spike after grace does not restart (1/2 checks),
        #    and returning below the limit clears the counter.
        tick(PROCESS_GRACE_SECONDS + 10.0, CAPTURE_MEMORY_LIMIT_MB + 200.0)
        new_capture.start.assert_not_called()
        self.assertEqual(
            maintainer.process_health[("cam_a", "capture")].high_memory_checks, 1
        )
        tick(PROCESS_GRACE_SECONDS + 20.0, 200.0)
        self.assertEqual(
            maintainer.process_health[("cam_a", "capture")].high_memory_checks, 0
        )

        # 3. Sustained high memory for MEMORY_CONSECUTIVE_CHECKS recycles ONLY cam_a.
        for i in range(MEMORY_CONSECUTIVE_CHECKS - 1):
            tick(
                PROCESS_GRACE_SECONDS + 30.0 + i * 10.0, CAPTURE_MEMORY_LIMIT_MB + 300.0
            )
            new_capture.start.assert_not_called()

        # Simulate graceful exit once its dedicated capture stop event is set.
        old_cam_a = maintainer.capture_processes["cam_a"]
        old_cam_a.is_alive.side_effect = [True, True, False]

        tick(PROCESS_GRACE_SECONDS + 50.0, CAPTURE_MEMORY_LIMIT_MB + 300.0)

        old_stop_a.set.assert_called_once()
        old_tracker_stop_a.set.assert_not_called()
        old_stop_b.set.assert_not_called()
        new_capture.start.assert_called_once()
        self.assertIs(maintainer.capture_processes["cam_a"], new_capture)
        self.assertIs(maintainer.capture_processes["cam_b"], healthy_cam_b)
        self.mock_notice.assert_called_once_with(
            "capture_process_high_memory",
            scope="cam_a",
            params={
                "rss_mb": CAPTURE_MEMORY_LIMIT_MB + 300,
                "limit_mb": CAPTURE_MEMORY_LIMIT_MB,
            },
        )

    def test_leaking_ffmpeg_child_recycles_only_that_camera(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a", "cam_b"])
        maintainer.camera_metrics["cam_a"].ffmpeg_pid.value = 6001
        maintainer.camera_metrics["cam_a"].active_ffmpeg_pids = {
            6001: 1000.0,  # real leaking ffmpeg
            6002: 1000.0,  # recycled PID with different create_time -> ignored
            6003: 1000.0,  # non-ffmpeg process -> ignored
        }
        healthy_cam_b = maintainer.capture_processes["cam_b"]
        old_stop_a = maintainer.capture_stop_events["cam_a"]
        new_capture = _fake_process(9150, alive=True)

        proc_real = MagicMock()
        proc_real.status.return_value = psutil.STATUS_SLEEPING
        proc_real.name.return_value = "ffmpeg"
        proc_real.create_time.return_value = 1000.1

        proc_recycled = MagicMock()
        proc_recycled.status.return_value = psutil.STATUS_SLEEPING
        proc_recycled.name.return_value = "ffmpeg"
        proc_recycled.create_time.return_value = 2500.0

        proc_other = MagicMock()
        proc_other.status.return_value = psutil.STATUS_SLEEPING
        proc_other.name.return_value = "nginx"
        proc_other.create_time.return_value = 1000.0

        fake_procs = {6001: proc_real, 6002: proc_recycled, 6003: proc_other}

        def fake_mem(pid, expected_shm_mb=0.0):
            if pid == 6001:
                return FFMPEG_MEMORY_LIMIT_MB + 200.0
            if pid in (6002, 6003):
                return FFMPEG_MEMORY_LIMIT_MB + 9999.0
            return 120.0

        with (
            patch("frigate.camera.maintainer.CameraCapture", return_value=new_capture),
            patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            patch(
                "frigate.camera.maintainer.psutil.Process",
                side_effect=lambda pid: fake_procs[pid],
            ),
            patch(
                "frigate.camera.maintainer.psutil.wait_procs",
                return_value=([proc_real], []),
            ),
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", side_effect=fake_mem
            ),
        ):
            maintainer.capture_heartbeats["cam_a"].value = 200.0
            maintainer.capture_heartbeats["cam_b"].value = 200.0
            maintainer.check_camera_health(now=200.0, now_wall=3000.0)
            new_capture.start.assert_not_called()

            maintainer.capture_heartbeats["cam_a"].value = 210.0
            maintainer.capture_heartbeats["cam_b"].value = 210.0
            maintainer.capture_processes["cam_a"].is_alive.side_effect = [
                True,
                True,
                False,
            ]
            maintainer.check_camera_health(now=210.0, now_wall=3010.0)

        old_stop_a.set.assert_called_once()
        maintainer.capture_stop_events["cam_b"].set.assert_not_called()
        new_capture.start.assert_called_once()
        self.assertIs(maintainer.capture_processes["cam_a"], new_capture)
        self.assertIs(maintainer.capture_processes["cam_b"], healthy_cam_b)
        mock_notice.assert_called_once_with(
            "capture_process_high_memory",
            scope="cam_a",
            params={
                "rss_mb": FFMPEG_MEMORY_LIMIT_MB + 200,
                "limit_mb": FFMPEG_MEMORY_LIMIT_MB,
            },
        )

    def test_hung_restart_reaps_fallback_ffmpeg_started_long_before_restart(
        self,
    ) -> None:
        """Stopping before record_restart preserves prior started_wall for fallback reaping."""
        maintainer, _ = self._make_maintainer(["cam_a"], retry_interval=15.0)
        # Capture started at wall time 1000.0; active_ffmpeg_pids missed PID 6100,
        # which only appears in fallback metrics.ffmpeg_pid and started at 1005.0.
        maintainer.process_health[("cam_a", "capture")] = CameraProcessHealth(
            started_at=0.0, started_wall=1000.0
        )
        maintainer.camera_metrics["cam_a"].active_ffmpeg_pids = {}
        maintainer.camera_metrics["cam_a"].ffmpeg_pid.value = 6100
        maintainer.capture_heartbeats["cam_a"].value = 100.0
        maintainer.capture_processes["cam_a"].is_alive.side_effect = [
            True,
            True,
            False,
        ]

        fallback_proc = MagicMock()
        fallback_proc.status.return_value = psutil.STATUS_SLEEPING
        fallback_proc.name.return_value = "ffmpeg"
        fallback_proc.create_time.return_value = 1005.0

        new_capture = _fake_process(9250, alive=True)

        with (
            patch("frigate.camera.maintainer.CameraCapture", return_value=new_capture),
            patch("frigate.camera.maintainer.raise_notice"),
            patch(
                "frigate.camera.maintainer.psutil.Process",
                side_effect=lambda pid: fallback_proc if pid == 6100 else MagicMock(),
            ),
            patch(
                "frigate.camera.maintainer.psutil.wait_procs",
                return_value=([fallback_proc], []),
            ),
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            # Trigger hung-watchdog restart at wall time 3000.0 (>2s after 1005.0).
            maintainer.check_camera_health(now=225.0, now_wall=3000.0)

        fallback_proc.terminate.assert_called_once()
        new_capture.start.assert_called_once()
        self.assertEqual(
            maintainer.process_health[("cam_a", "capture")].started_wall, 3000.0
        )

    def test_clear_camera_tracking_resolves_backoff_notice(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"])
        with patch("frigate.camera.maintainer.resolve_notice") as mock_resolve:
            maintainer._clear_camera_tracking("cam_a")

        mock_resolve.assert_called_once_with("camera_process_backoff", "cam_a")
        self.assertNotIn("cam_a", maintainer.capture_processes)
        self.assertNotIn(("cam_a", "capture"), maintainer.process_health)

    def test_unresponsive_capture_watchdog_restarts_only_hung_camera(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a", "cam_b"], retry_interval=15.0)
        healthy_cam_b = maintainer.capture_processes["cam_b"]
        new_capture = _fake_process(9200, alive=True)

        # retry_interval=15 => timeout = max(120, 15*2 + 60) = 120s.
        # cam_a stopped heartbeating at t=100; cam_b keeps ticking.
        maintainer.capture_heartbeats["cam_a"].value = 100.0
        maintainer.capture_heartbeats["cam_b"].value = 219.0

        with (
            patch("frigate.camera.maintainer.CameraCapture", return_value=new_capture),
            patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            # Just inside timeout (119s elapsed): no restart.
            maintainer.check_camera_health(now=219.0, now_wall=3000.0)
            new_capture.start.assert_not_called()

            # Past timeout (125s elapsed): cam_a is restarted, cam_b untouched.
            maintainer.capture_heartbeats["cam_b"].value = 225.0
            maintainer.capture_processes["cam_a"].is_alive.side_effect = [
                True,
                True,
                False,
            ]
            maintainer.check_camera_health(now=225.0, now_wall=3006.0)

        new_capture.start.assert_called_once()
        self.assertIs(maintainer.capture_processes["cam_a"], new_capture)
        self.assertIs(maintainer.capture_processes["cam_b"], healthy_cam_b)
        mock_notice.assert_called_once_with(
            "capture_process_restarted", scope="cam_a", params=None
        )

    def test_large_retry_interval_scales_heartbeat_timeout(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"], retry_interval=90.0)
        # timeout = max(120, 90*2 + 60) = 240s; grace = max(90, 90 + 30) = 120s.
        maintainer.capture_heartbeats["cam_a"].value = 10.0

        with (
            patch("frigate.camera.maintainer.CameraCapture") as capture_cls,
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            maintainer.check_camera_health(
                now=CAPTURE_HEARTBEAT_MIN_TIMEOUT_S + 80.0, now_wall=3000.0
            )

        capture_cls.assert_not_called()

    def test_tracker_self_heals_without_stopping_capture_or_closing_queue(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"])
        healthy_capture = maintainer.capture_processes["cam_a"]
        maintainer.camera_processes["cam_a"] = _fake_process(
            1000, alive=False, exitcode=-11
        )
        new_tracker = _fake_process(9300, alive=True)

        with (
            patch("frigate.camera.maintainer.CameraTracker", return_value=new_tracker),
            patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            maintainer.check_camera_health(now=100.0, now_wall=2000.0)

        new_tracker.start.assert_called_once()
        self.assertIs(maintainer.camera_processes["cam_a"], new_tracker)
        self.assertIs(maintainer.capture_processes["cam_a"], healthy_capture)
        maintainer.capture_stop_events["cam_a"].set.assert_not_called()
        maintainer.camera_metrics["cam_a"].frame_queue.close.assert_not_called()
        self.assertEqual(maintainer.camera_metrics["cam_a"].process_pid.value, 9300)
        mock_notice.assert_called_once_with(
            "detect_process_restarted", scope="cam_a", params=None
        )

    def test_tracker_high_memory_recycles_tracker_only(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"])
        healthy_capture = maintainer.capture_processes["cam_a"]
        old_tracker_stop = maintainer.tracker_stop_events["cam_a"]
        new_tracker = _fake_process(9301, alive=True)

        def fake_mem(pid, expected_shm_mb=0.0):
            return (TRACKER_MEMORY_LIMIT_MB + 250.0) if pid == 1000 else 120.0

        with (
            patch("frigate.camera.maintainer.CameraTracker", return_value=new_tracker),
            patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", side_effect=fake_mem
            ),
        ):
            maintainer.capture_heartbeats["cam_a"].value = 200.0
            maintainer.check_camera_health(now=200.0, now_wall=3000.0)
            new_tracker.start.assert_not_called()

            maintainer.capture_heartbeats["cam_a"].value = 210.0
            maintainer.camera_processes["cam_a"].is_alive.side_effect = [
                True,
                True,
                False,
            ]
            maintainer.check_camera_health(now=210.0, now_wall=3010.0)

        old_tracker_stop.set.assert_called_once()
        maintainer.capture_stop_events["cam_a"].set.assert_not_called()
        self.assertIs(maintainer.capture_processes["cam_a"], healthy_capture)
        self.assertIs(maintainer.camera_processes["cam_a"], new_tracker)
        mock_notice.assert_called_once_with(
            "detect_process_high_memory",
            scope="cam_a",
            params={
                "rss_mb": TRACKER_MEMORY_LIMIT_MB + 250,
                "limit_mb": TRACKER_MEMORY_LIMIT_MB,
            },
        )

    def test_backoff_rate_limit_and_recovery(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"])
        next_pid = 9400
        spawned: list[MagicMock] = []

        def make_capture(*_args, **_kwargs):
            nonlocal next_pid
            next_pid += 1
            proc = _fake_process(next_pid, alive=False, exitcode=1)
            spawned.append(proc)
            return proc

        with (
            patch("frigate.camera.maintainer.CameraCapture", side_effect=make_capture),
            patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            patch("frigate.camera.maintainer.resolve_notice") as mock_resolve,
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            # Initial crash at t=100 restarts immediately.
            maintainer.capture_processes["cam_a"] = _fake_process(
                2000, alive=False, exitcode=1
            )
            t = 100.0
            maintainer.check_camera_health(now=t, now_wall=2000.0 + t)
            self.assertEqual(len(spawned), 1)

            # Checking inside the 5s backoff does not spawn a second process,
            # but still zeroes stale FPS immediately.
            maintainer.camera_metrics["cam_a"].camera_fps.value = 5.0
            maintainer.check_camera_health(
                now=t + INITIAL_BACKOFF_S - 1.0, now_wall=2000.0 + t
            )
            self.assertEqual(len(spawned), 1)
            self.assertEqual(maintainer.camera_metrics["cam_a"].camera_fps.value, 0)

            # Trigger remaining restarts up to MAX_RESTARTS.
            for attempt in range(1, MAX_RESTARTS):
                t += INITIAL_BACKOFF_S * (2 ** (attempt - 1)) + 1.0
                maintainer.check_camera_health(now=t, now_wall=2000.0 + t)
            self.assertEqual(len(spawned), MAX_RESTARTS)

            # Next failure inside RESTART_WINDOW_S hits the rate limit and raises
            # camera_process_backoff ONCE (not repeatedly on subsequent checks).
            mock_notice.reset_mock()
            t += 100.0
            maintainer.check_camera_health(now=t, now_wall=2000.0 + t)
            maintainer.check_camera_health(now=t + 10.0, now_wall=2010.0 + t)
            self.assertEqual(len(spawned), MAX_RESTARTS)
            backoff_calls = [
                c
                for c in mock_notice.call_args_list
                if c.args[0] == "camera_process_backoff"
            ]
            self.assertEqual(len(backoff_calls), 1)

            # Once the rolling window expires, automatic retries resume and succeed.
            healthy_replacement = _fake_process(9999, alive=True)
            with patch(
                "frigate.camera.maintainer.CameraCapture",
                return_value=healthy_replacement,
            ):
                t_resume = 100.0 + RESTART_WINDOW_S + 1.0
                maintainer.check_camera_health(now=t_resume, now_wall=2000.0 + t_resume)

            self.assertIs(maintainer.capture_processes["cam_a"], healthy_replacement)

            # After HEALTHY_RESET_SECONDS of healthy uptime, backoff resets and
            # the backoff notice is resolved.
            t_healthy = t_resume + HEALTHY_RESET_SECONDS + 1.0
            maintainer.capture_heartbeats["cam_a"].value = t_healthy
            maintainer.check_camera_health(now=t_healthy, now_wall=2000.0 + t_healthy)
            self.assertEqual(
                maintainer.process_health[("cam_a", "capture")].consecutive_restarts, 0
            )
            mock_resolve.assert_called_once_with("camera_process_backoff", "cam_a")

    def test_restart_uses_latest_config_from_config_holder(self) -> None:
        maintainer, holder = self._make_maintainer(["cam_a"], retry_interval=10.0)
        updated_config = _build_config(["cam_a"], retry_interval=25.0)
        holder.set(updated_config)

        maintainer.capture_processes["cam_a"] = _fake_process(
            2000, alive=False, exitcode=-9
        )
        new_capture = _fake_process(9500, alive=True)

        with (
            patch(
                "frigate.camera.maintainer.CameraCapture", return_value=new_capture
            ) as capture_cls,
            patch("frigate.camera.maintainer.raise_notice"),
            patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ),
        ):
            maintainer.check_camera_health(now=100.0, now_wall=2000.0)

        self.assertIs(maintainer.update_subscriber.config, updated_config)
        passed_camera_config = capture_cls.call_args.args[0]
        self.assertEqual(passed_camera_config.ffmpeg.retry_interval, 25.0)

    def test_skips_replay_cameras_and_shutdown(self) -> None:
        replay_name = f"{REPLAY_CAMERA_PREFIX}1"
        maintainer, _ = self._make_maintainer([replay_name, "cam_a"])
        maintainer.capture_processes[replay_name] = _fake_process(
            2000, alive=False, exitcode=1
        )
        maintainer.capture_processes["cam_a"] = _fake_process(
            2001, alive=False, exitcode=1
        )
        maintainer.stop_event.is_set.return_value = True

        with patch("frigate.camera.maintainer.CameraCapture") as capture_cls:
            maintainer.check_camera_health(now=100.0, now_wall=2000.0)
            capture_cls.assert_not_called()

            # Even with stop_event unset, replay cameras are not self-healed.
            maintainer.stop_event.is_set.return_value = False
            maintainer.capture_processes["cam_a"] = _fake_process(2001, alive=True)
            maintainer.capture_heartbeats["cam_a"].value = 100.0
            with patch(
                "frigate.camera.maintainer.get_process_memory_mb", return_value=120.0
            ):
                maintainer.check_camera_health(now=100.0, now_wall=2000.0)
            capture_cls.assert_not_called()

    def test_reap_orphaned_ffmpeg_validates_name_and_create_time(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"])
        maintainer.camera_metrics["cam_a"].active_ffmpeg_pids = {
            5001: 1000.0,  # real orphaned ffmpeg -> must be terminated
            5002: 1000.0,  # recycled PID (different create_time) -> must NOT touch
            5003: 1000.0,  # unrelated process name -> must NOT touch
        }
        maintainer.camera_metrics["cam_a"].ffmpeg_pid.value = 5004  # fallback detect

        proc_real = MagicMock()
        proc_real.status.return_value = psutil.STATUS_SLEEPING
        proc_real.name.return_value = "ffmpeg"
        proc_real.create_time.return_value = 1000.2

        proc_recycled = MagicMock()
        proc_recycled.status.return_value = psutil.STATUS_SLEEPING
        proc_recycled.name.return_value = "ffmpeg"
        proc_recycled.create_time.return_value = 2500.0

        proc_other = MagicMock()
        proc_other.status.return_value = psutil.STATUS_SLEEPING
        proc_other.name.return_value = "nginx"
        proc_other.create_time.return_value = 1000.0

        proc_fallback = MagicMock()
        proc_fallback.status.return_value = psutil.STATUS_SLEEPING
        proc_fallback.name.return_value = "ffmpeg"
        proc_fallback.create_time.return_value = 1005.0

        procs = {
            5001: proc_real,
            5002: proc_recycled,
            5003: proc_other,
            5004: proc_fallback,
        }

        with (
            patch(
                "frigate.camera.maintainer.psutil.Process",
                side_effect=lambda pid: procs[pid],
            ),
            patch(
                "frigate.camera.maintainer.psutil.wait_procs",
                return_value=([proc_real, proc_fallback], []),
            ),
        ):
            reaped = maintainer._reap_camera_ffmpeg_processes(
                "cam_a", started_wall=1000.0
            )

        self.assertEqual(reaped, 2)
        proc_real.terminate.assert_called_once()
        proc_fallback.terminate.assert_called_once()
        proc_recycled.terminate.assert_not_called()
        proc_other.terminate.assert_not_called()
        self.assertEqual(maintainer.camera_metrics["cam_a"].active_ffmpeg_pids, {})

    def test_ensure_frame_slots_reuses_existing_shm_without_unlinking(self) -> None:
        maintainer, _ = self._make_maintainer(["cam_a"])
        cam_config = maintainer.config.cameras["cam_a"]
        frame_size = cam_config.frame_shape_yuv[0] * cam_config.frame_shape_yuv[1]
        maintainer.frame_manager.shm_store = {
            f"cam_a_frame{i}": SimpleNamespace(size=frame_size) for i in range(3)
        }
        maintainer.frame_manager.shm_store["cam_a_frame_times"] = SimpleNamespace(
            size=frame_ledger_size(3)
        )

        maintainer._ensure_camera_frame_slots(
            "cam_a", cam_config, count=3, reset_ledger=False
        )

        maintainer.frame_manager.delete.assert_not_called()
        maintainer.frame_manager.create.assert_not_called()


@unittest.skipUnless(os.name == "posix", "POSIX real-subprocess self-healing test")
class TestRealSubprocessSelfHealing(unittest.TestCase):
    """End-to-end test using real OS child processes and real SIGKILL + ffmpeg orphan."""

    def test_sigkill_on_flaky_camera_reaps_orphan_ffmpeg_and_preserves_healthy_cam(
        self,
    ) -> None:
        config = _build_config(["cam_flaky", "cam_healthy"])
        holder = ConfigHolder(config)

        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer._config_holder = holder
        maintainer.stop_event = mp.Event()
        maintainer.frame_manager = MagicMock()
        maintainer.frame_manager.shm_store = {
            f"cam_flaky_frame{i}": SimpleNamespace(
                size=config.cameras["cam_flaky"].frame_shape_yuv[0]
                * config.cameras["cam_flaky"].frame_shape_yuv[1]
            )
            for i in range(2)
        }
        maintainer.frame_manager.shm_store["cam_flaky_frame_times"] = SimpleNamespace(
            size=frame_ledger_size(2)
        )
        maintainer.shm_count = 2
        maintainer.camera_shm_counts = {"cam_flaky": 2, "cam_healthy": 2}
        maintainer.camera_metrics = {
            "cam_flaky": _fake_metrics(),
            "cam_healthy": _fake_metrics(),
        }
        maintainer.capture_stop_events = {
            "cam_flaky": mp.Event(),
            "cam_healthy": mp.Event(),
        }
        maintainer.tracker_stop_events = {}
        maintainer.camera_processes = {}
        maintainer.capture_heartbeats = {
            "cam_flaky": mp.Value("d", time.monotonic()),
            "cam_healthy": mp.Value("d", time.monotonic()),
        }
        now_mono = time.monotonic()
        now_wall = time.time()
        maintainer.process_health = {
            ("cam_flaky", "capture"): CameraProcessHealth(
                started_at=now_mono, started_wall=now_wall
            ),
            ("cam_healthy", "capture"): CameraProcessHealth(
                started_at=now_mono, started_wall=now_wall
            ),
        }

        ready_q: mp.Queue = mp.Queue()
        ffmpeg_path = config.cameras["cam_flaky"].ffmpeg.ffmpeg_path
        flaky_proc = mp.Process(
            target=_spawn_ffmpeg_child_and_wait,
            args=(ffmpeg_path, ready_q, maintainer.capture_stop_events["cam_flaky"]),
        )
        healthy_proc = mp.Process(
            target=_sleep_forever,
            args=(maintainer.capture_stop_events["cam_healthy"],),
        )
        replacement_procs: list[mp.Process] = []

        def spawn_replacement(_cfg, _count, _metrics, stop_ev, _log, heartbeat=None):
            proc = mp.Process(target=_sleep_forever, args=(stop_ev,))
            replacement_procs.append(proc)
            return proc

        flaky_proc.start()
        healthy_proc.start()
        maintainer.capture_processes = {
            "cam_flaky": flaky_proc,
            "cam_healthy": healthy_proc,
        }
        healthy_pid = healthy_proc.pid

        try:
            ffmpeg_pid, ffmpeg_create_time = ready_q.get(timeout=10)
            maintainer.camera_metrics["cam_flaky"].active_ffmpeg_pids[ffmpeg_pid] = (
                ffmpeg_create_time
            )
            maintainer.camera_metrics["cam_flaky"].ffmpeg_pid.value = ffmpeg_pid
            self.assertTrue(psutil.pid_exists(ffmpeg_pid))

            # Simulate OOM killer SIGKILL on cam_flaky's capture process only.
            os.kill(flaky_proc.pid, signal.SIGKILL)
            flaky_proc.join(timeout=5)
            self.assertFalse(flaky_proc.is_alive())
            # Detached ffmpeg child survives the SIGKILL as an orphan.
            self.assertTrue(psutil.pid_exists(ffmpeg_pid))

            with (
                patch(
                    "frigate.camera.maintainer.CameraCapture",
                    side_effect=spawn_replacement,
                ),
                patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            ):
                maintainer.check_camera_health(
                    now=time.monotonic(), now_wall=time.time()
                )

            # 1. Orphaned ffmpeg was reaped.
            self.assertFalse(psutil.pid_exists(ffmpeg_pid))
            # 2. cam_flaky got a brand-new live replacement capture process.
            self.assertEqual(len(replacement_procs), 1)
            new_flaky = replacement_procs[0]
            self.assertTrue(new_flaky.is_alive())
            self.assertEqual(
                maintainer.camera_metrics["cam_flaky"].capture_process_pid.value,
                new_flaky.pid,
            )
            # 3. cam_healthy stayed running with the exact same PID.
            self.assertTrue(healthy_proc.is_alive())
            self.assertEqual(healthy_proc.pid, healthy_pid)
            self.assertIs(maintainer.capture_processes["cam_healthy"], healthy_proc)
            mock_notice.assert_called_once_with(
                "capture_process_restarted", scope="cam_flaky", params=None
            )
        finally:
            for ev in maintainer.capture_stop_events.values():
                ev.set()
            for proc in [flaky_proc, healthy_proc, *replacement_procs]:
                try:
                    if proc.is_alive():
                        proc.join(timeout=3)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=3)
                    proc.close()
                except (ValueError, OSError):
                    pass
            ready_q.close()
            ready_q.join_thread()

    @unittest.skipUnless(os.path.isdir("/proc"), "Linux /proc RSS measurement only")
    def test_real_memory_leak_recycles_only_leaking_camera(self) -> None:
        config = _build_config(["cam_leaking", "cam_healthy"])
        holder = ConfigHolder(config)

        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer._config_holder = holder
        maintainer.stop_event = mp.Event()
        maintainer.frame_manager = MagicMock()
        maintainer.frame_manager.shm_store = {
            f"cam_leaking_frame{i}": SimpleNamespace(
                size=config.cameras["cam_leaking"].frame_shape_yuv[0]
                * config.cameras["cam_leaking"].frame_shape_yuv[1]
            )
            for i in range(2)
        }
        maintainer.frame_manager.shm_store["cam_leaking_frame_times"] = SimpleNamespace(
            size=frame_ledger_size(2)
        )
        maintainer.shm_count = 2
        maintainer.camera_shm_counts = {"cam_leaking": 2, "cam_healthy": 2}
        maintainer.camera_metrics = {
            "cam_leaking": _fake_metrics(),
            "cam_healthy": _fake_metrics(),
        }
        maintainer.capture_stop_events = {
            "cam_leaking": mp.Event(),
            "cam_healthy": mp.Event(),
        }
        maintainer.tracker_stop_events = {}
        maintainer.camera_processes = {}

        now_mono = time.monotonic()
        now_wall = time.time()
        maintainer.capture_heartbeats = {
            "cam_leaking": mp.Value("d", now_mono),
            "cam_healthy": mp.Value("d", now_mono),
        }
        # Backdate started_at past PROCESS_GRACE_SECONDS so RSS checks are active.
        maintainer.process_health = {
            ("cam_leaking", "capture"): CameraProcessHealth(
                started_at=now_mono - PROCESS_GRACE_SECONDS - 10.0,
                started_wall=now_wall - PROCESS_GRACE_SECONDS - 10.0,
            ),
            ("cam_healthy", "capture"): CameraProcessHealth(
                started_at=now_mono - PROCESS_GRACE_SECONDS - 10.0,
                started_wall=now_wall - PROCESS_GRACE_SECONDS - 10.0,
            ),
        }

        ready_event = mp.Event()
        leaking_proc = mp.Process(
            target=_allocate_and_wait,
            args=(96, ready_event, maintainer.capture_stop_events["cam_leaking"]),
        )
        healthy_proc = mp.Process(
            target=_sleep_forever,
            args=(maintainer.capture_stop_events["cam_healthy"],),
        )
        replacement_procs: list[mp.Process] = []

        def spawn_replacement(_cfg, _count, _metrics, stop_ev, _log, heartbeat=None):
            proc = mp.Process(target=_sleep_forever, args=(stop_ev,))
            replacement_procs.append(proc)
            return proc

        leaking_proc.start()
        healthy_proc.start()
        maintainer.capture_processes = {
            "cam_leaking": leaking_proc,
            "cam_healthy": healthy_proc,
        }
        healthy_pid = healthy_proc.pid

        try:
            self.assertTrue(ready_event.wait(timeout=10))
            healthy_mb = get_process_memory_mb(healthy_proc.pid)
            leaking_mb = get_process_memory_mb(leaking_proc.pid)
            self.assertIsNotNone(healthy_mb)
            self.assertIsNotNone(leaking_mb)
            # Pick a test limit strictly between the healthy and leaking processes.
            test_limit_mb = int(healthy_mb + (leaking_mb - healthy_mb) / 2)
            self.assertGreater(leaking_mb, test_limit_mb)
            self.assertLess(healthy_mb, test_limit_mb)

            with (
                patch(
                    "frigate.camera.maintainer.CAPTURE_MEMORY_LIMIT_MB", test_limit_mb
                ),
                patch(
                    "frigate.camera.maintainer.CameraCapture",
                    side_effect=spawn_replacement,
                ),
                patch("frigate.camera.maintainer.raise_notice") as mock_notice,
            ):
                # Check 1: above limit, below consecutive threshold -> no restart yet.
                t1 = time.monotonic()
                maintainer.capture_heartbeats["cam_leaking"].value = t1
                maintainer.capture_heartbeats["cam_healthy"].value = t1
                maintainer.check_camera_health(now=t1, now_wall=time.time())
                self.assertEqual(len(replacement_procs), 0)
                self.assertTrue(leaking_proc.is_alive())

                # Check 2: sustained above limit -> gracefully recycles cam_leaking only.
                t2 = time.monotonic()
                maintainer.capture_heartbeats["cam_leaking"].value = t2
                maintainer.capture_heartbeats["cam_healthy"].value = t2
                maintainer.check_camera_health(now=t2, now_wall=time.time())

            self.assertEqual(len(replacement_procs), 1)
            new_proc = replacement_procs[0]
            self.assertTrue(new_proc.is_alive())
            new_mb = get_process_memory_mb(new_proc.pid)
            self.assertIsNotNone(new_mb)
            self.assertLess(new_mb, test_limit_mb)

            # cam_healthy stayed running untouched with the exact same PID.
            self.assertTrue(healthy_proc.is_alive())
            self.assertEqual(healthy_proc.pid, healthy_pid)
            self.assertIs(maintainer.capture_processes["cam_healthy"], healthy_proc)
            mock_notice.assert_called_once()
            self.assertEqual(
                mock_notice.call_args.args[0], "capture_process_high_memory"
            )
            self.assertEqual(mock_notice.call_args.kwargs["scope"], "cam_leaking")
        finally:
            for ev in maintainer.capture_stop_events.values():
                ev.set()
            for proc in [leaking_proc, healthy_proc, *replacement_procs]:
                try:
                    if proc.is_alive():
                        proc.join(timeout=3)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=3)
                    proc.close()
                except (ValueError, OSError):
                    pass


if __name__ == "__main__":
    unittest.main()
