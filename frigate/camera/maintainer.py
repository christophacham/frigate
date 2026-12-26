"""Create and maintain camera processes with per-camera self-healing."""

import logging
import multiprocessing as mp
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import Queue
from multiprocessing.managers import DictProxy, SyncManager
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event as MpEvent
from typing import Literal

import psutil

from frigate.camera import CameraMetrics, PTZMetrics
from frigate.config import FrigateConfig
from frigate.config.camera import CameraConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.config.holder import ConfigHolder
from frigate.const import MIN_SHM_FRAMES, REPLAY_CAMERA_PREFIX, RUNTIME_SHM_FRAMES
from frigate.models import Regions
from frigate.notices import raise_notice, resolve_notice
from frigate.object_detection.util import create_detection_input_shm
from frigate.util.builtin import empty_and_close_queue
from frigate.util.image import SharedMemoryFrameManager, UntrackedSharedMemory
from frigate.util.object import get_camera_regions_grid
from frigate.util.services import calculate_shm_requirements
from frigate.video import CameraCapture, CameraTracker

logger = logging.getLogger(__name__)

CameraRole = Literal["capture", "tracker"]

# Self-healing supervision thresholds (per camera, per process role).
HEALTH_CHECK_INTERVAL_S = 10.0
PROCESS_GRACE_SECONDS = 90.0
CAPTURE_MEMORY_LIMIT_MB = 1024
FFMPEG_MEMORY_LIMIT_MB = 1536
TRACKER_MEMORY_LIMIT_MB = 1024
MEMORY_CONSECUTIVE_CHECKS = 2
SHM_ALLOWANCE_MULTIPLIER = 1.25
TRACKER_EXTRA_SHM_MB = 16.0
CAPTURE_HEARTBEAT_MIN_TIMEOUT_S = 120.0
MAX_RESTARTS = 5
RESTART_WINDOW_S = 600.0
INITIAL_BACKOFF_S = 5.0
MAX_BACKOFF_S = 60.0
HEALTHY_RESET_SECONDS = 300.0
GRACEFUL_STOP_TIMEOUT_S = 15.0
FORCE_STOP_TIMEOUT_S = 5.0


@dataclass
class CameraProcessHealth:
    """Tracks liveness, memory pressure, and restart backoff for one camera process."""

    started_at: float
    started_wall: float
    high_memory_checks: int = 0
    ffmpeg_high_memory_checks: int = 0
    restart_timestamps: deque[float] = field(
        default_factory=lambda: deque(maxlen=MAX_RESTARTS)
    )
    consecutive_restarts: int = 0
    next_restart_at: float = 0.0
    rate_limit_logged: bool = False

    def prune_restarts(self, now: float, window_s: float = RESTART_WINDOW_S) -> None:
        """Drop restart timestamps older than the rolling window."""
        while self.restart_timestamps and now - self.restart_timestamps[0] > window_s:
            self.restart_timestamps.popleft()

    def is_rate_limited(self, now: float) -> bool:
        """Whether this process has exhausted its rolling restart budget."""
        self.prune_restarts(now)
        return len(self.restart_timestamps) >= MAX_RESTARTS

    def is_in_backoff(self, now: float) -> bool:
        """Whether exponential backoff is still deferring the next restart."""
        return now < self.next_restart_at

    def record_restart(self, now: float, now_wall: float) -> None:
        """Record a restart attempt and advance exponential backoff."""
        self.started_at = now
        self.started_wall = now_wall
        self.high_memory_checks = 0
        self.ffmpeg_high_memory_checks = 0
        self.restart_timestamps.append(now)
        self.consecutive_restarts += 1
        delay = min(
            MAX_BACKOFF_S,
            INITIAL_BACKOFF_S * (2 ** (self.consecutive_restarts - 1)),
        )
        self.next_restart_at = now + delay
        self.rate_limit_logged = False

    def maybe_reset_backoff(self, now: float) -> bool:
        """Clear backoff state after sustained healthy uptime.

        Returns True when a prior backoff/restart streak was cleared.
        """
        if (
            self.consecutive_restarts > 0
            and self.high_memory_checks == 0
            and self.ffmpeg_high_memory_checks == 0
            and (now - self.started_at) >= HEALTHY_RESET_SECONDS
        ):
            self.consecutive_restarts = 0
            self.next_restart_at = 0.0
            self.rate_limit_logged = False
            return True
        return False


def get_process_memory_mb(
    pid: int | None, expected_shm_mb: float = 0.0
) -> float | None:
    """Measure private memory (MB) used by a process, excluding expected frame SHM.

    On Linux, reads RssAnon and RssShmem from /proc/<pid>/status so legitimate
    /dev/shm frame rings and shared libraries never false-trigger recycling,
    while both anonymous heap leaks and leaked SHM mappings beyond the camera's
    frame ring are caught. Returns None if the process is gone or a zombie.
    """
    if pid is None or pid <= 0:
        return None

    status_path = f"/proc/{pid}/status"
    if os.path.isdir("/proc"):
        try:
            with open(status_path) as f:
                lines = f.readlines()
        except OSError:
            return None

        rss_anon_kb: int | None = None
        rss_shmem_kb = 0
        vm_rss_kb: int | None = None
        for line in lines:
            if line.startswith("State:"):
                state = line.split(":", 1)[1].strip()
                if state.startswith("Z"):
                    return None
            elif line.startswith("RssAnon:"):
                try:
                    rss_anon_kb = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("RssShmem:"):
                try:
                    rss_shmem_kb = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("VmRSS:"):
                try:
                    vm_rss_kb = int(line.split()[1])
                except (IndexError, ValueError):
                    pass

        if rss_anon_kb is not None:
            anon_mb = rss_anon_kb / 1024.0
            shmem_mb = rss_shmem_kb / 1024.0
            excess_shm_mb = max(
                0.0, shmem_mb - expected_shm_mb * SHM_ALLOWANCE_MULTIPLIER
            )
            return anon_mb + excess_shm_mb

        if vm_rss_kb is not None:
            return max(0.0, vm_rss_kb / 1024.0 - expected_shm_mb)

        return None

    try:
        mem = psutil.Process(pid).memory_info()
    except (psutil.Error, OSError):
        return None

    shared = int(getattr(mem, "shared", 0))
    private_bytes = max(0, int(mem.rss) - shared)
    return private_bytes / (1024.0 * 1024.0)


def _snapshot_child_processes(pid: int | None) -> list[tuple[int, float]]:
    """Return (pid, create_time) for all current descendant processes of pid."""
    if pid is None or pid <= 0:
        return []

    children: list[tuple[int, float]] = []
    try:
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            try:
                children.append((child.pid, child.create_time()))
            except (psutil.Error, OSError):
                continue
    except (psutil.Error, OSError):
        return []

    return children


def _expected_ffmpeg_names(ffmpeg_binary: str | None) -> set[str]:
    """Return lowercase executable name substrings accepted as camera ffmpeg processes."""
    expected_names = {"ffmpeg"}
    if ffmpeg_binary:
        base = os.path.basename(ffmpeg_binary).lower()
        if base:
            expected_names.add(base)
    return expected_names


def _validate_camera_ffmpeg_process(
    pid: int,
    *,
    expected_names: set[str],
    expected_create_time: float | None,
    started_wall: float,
    require_ffmpeg_name: bool = True,
) -> psutil.Process | None:
    """Return psutil.Process if pid still belongs to this camera's ffmpeg, else None."""
    if pid <= 1 or pid == os.getpid():
        return None
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        proc_name = proc.name().lower()
        if require_ffmpeg_name and not any(
            name in proc_name for name in expected_names
        ):
            return None
        proc_create_time = proc.create_time()
        if expected_create_time is not None:
            if abs(proc_create_time - expected_create_time) > 2.0:
                return None
        elif started_wall > 0.0 and proc_create_time < started_wall - 2.0:
            return None
        return proc
    except (psutil.Error, OSError):
        return None


def _close_process_handle(process: mp.Process | None) -> None:
    """Release an exited multiprocessing.Process handle and its sentinel fd."""
    if process is None:
        return
    try:
        process.join(timeout=0)
    except (AssertionError, ValueError, OSError):
        pass
    try:
        process.close()
    except (ValueError, OSError):
        pass


class CameraMaintainer(threading.Thread):
    def __init__(
        self,
        config: FrigateConfig | ConfigHolder,
        detection_queues: dict[str, Queue],
        detected_frames_queue: Queue,
        camera_metrics: DictProxy,
        ptz_metrics: dict[str, PTZMetrics],
        stop_event: MpEvent,
        metrics_manager: SyncManager,
    ):
        super().__init__(name="camera_processor")
        if isinstance(config, ConfigHolder):
            self._config_holder = config
            self._config_holder.subscribe(self._on_config_update)
        else:
            self._config_holder = ConfigHolder(config)

        self.detection_queues = detection_queues
        self.detected_frames_queue = detected_frames_queue
        self.stop_event = stop_event
        self.camera_metrics = camera_metrics
        self.ptz_metrics = ptz_metrics
        self.frame_manager = SharedMemoryFrameManager()
        self.region_grids: dict[str, list[list[dict[str, int]]]] = {}
        self.update_subscriber = CameraConfigUpdateSubscriber(
            self.config,
            {},
            [
                CameraConfigUpdateEnum.add,
                CameraConfigUpdateEnum.remove,
                CameraConfigUpdateEnum.refresh,
            ],
        )
        self.shm_count = self.__calculate_shm_frame_count()
        self.camera_shm_counts: dict[str, int] = {}
        self.camera_shm_slots: dict[str, set[str]] = {}
        self.camera_processes: dict[str, mp.Process | None] = {}
        self.capture_processes: dict[str, mp.Process | None] = {}
        self.capture_stop_events: dict[str, MpEvent] = {}
        self.tracker_stop_events: dict[str, MpEvent] = {}
        self.capture_heartbeats: dict[str, Synchronized] = {}
        self.process_health: dict[tuple[str, CameraRole], CameraProcessHealth] = {}
        self.metrics_manager = metrics_manager

    @property
    def config(self) -> FrigateConfig:
        """The current runtime config, following /api/config/set swaps."""
        return self._config_holder.config

    def _on_config_update(self, new_config: FrigateConfig) -> None:
        """Keep the update subscriber pointed at the latest swapped config."""
        self.update_subscriber.config = new_config

    def _new_stop_event(self, store: dict[str, MpEvent], camera: str) -> MpEvent:
        """Create a fresh stop event for a newly spawned camera process."""
        event = mp.Event()
        store[camera] = event
        return event

    def _ensure_heartbeat(self, camera: str) -> Synchronized:
        """Return a reset monotonic heartbeat slot for a camera capture process."""
        hb = self.capture_heartbeats.get(camera)
        if hb is None:
            hb = mp.Value("d", 0.0)
            self.capture_heartbeats[camera] = hb
        else:
            hb.value = 0.0
        return hb

    def _get_or_init_health(
        self, camera: str, role: CameraRole, now: float, now_wall: float
    ) -> CameraProcessHealth:
        key = (camera, role)
        health = self.process_health.get(key)
        if health is None:
            health = CameraProcessHealth(started_at=now, started_wall=now_wall)
            self.process_health[key] = health
        return health

    def __init_historical_regions(self) -> None:
        # delete region grids for removed or renamed cameras
        cameras = list(self.config.cameras.keys())
        Regions.delete().where(~(Regions.camera << cameras)).execute()

        # create or update region grids for each camera
        for camera in self.config.cameras.values():
            assert camera.name is not None
            model = self.config.model_for_camera(camera.name)
            self.region_grids[camera.name] = get_camera_regions_grid(
                camera.name,
                camera.detect,
                max(model.width, model.height),
            )

    def __calculate_shm_frame_count(self) -> int:
        shm_stats = calculate_shm_requirements(self.config)

        if not shm_stats:
            # /dev/shm not available
            return 0

        logger.debug(
            f"Calculated total camera size {shm_stats['available']} / "
            f"{shm_stats['camera_frame_size']} :: {shm_stats['shm_frame_count']} "
            f"frames for each camera in SHM"
        )

        if shm_stats["shm_frame_count"] < MIN_SHM_FRAMES:
            logger.warning(
                f"The current SHM size of {shm_stats['total']}MB is too small, "
                f"recommend increasing it to at least {shm_stats['min_shm']}MB."
            )

        return int(shm_stats["shm_frame_count"])

    def _get_camera_shm_slots(self) -> dict[str, set[str]]:
        slots: dict[str, set[str]] | None = getattr(self, "camera_shm_slots", None)
        if slots is None:
            slots = {}
            self.camera_shm_slots = slots
        return slots

    def _ensure_camera_frame_slots(
        self,
        name: str,
        config: CameraConfig,
        count: int,
        *,
        reset_ledger: bool,
    ) -> None:
        """Ensure per-frame YUV SHM slots and frame-times ledger exist at the right size."""
        camera_name = config.name or name
        frame_size = config.frame_shape_yuv[0] * config.frame_shape_yuv[1]
        is_real_shm = isinstance(self.frame_manager, SharedMemoryFrameManager)
        tracked = self._get_camera_shm_slots().setdefault(camera_name, set())

        for i in range(count):
            slot_name = f"{camera_name}_frame{i}"
            tracked.add(slot_name)
            existing = self.frame_manager.shm_store.get(slot_name)
            if existing is not None:
                if not reset_ledger and existing.size == frame_size:
                    continue
                self.frame_manager.delete(slot_name)
            elif is_real_shm:
                try:
                    existing_size: int | None = os.stat(f"/dev/shm/{slot_name}").st_size
                except FileNotFoundError:
                    existing_size = None
                if existing_size is not None:
                    if not reset_ledger and existing_size == frame_size:
                        continue
                    self.frame_manager.delete(slot_name)

            self.frame_manager.create(slot_name, frame_size)
            if is_real_shm:
                # Close the creator handle immediately so lock_slot(replace=True)
                # does not keep replaced unlinked inodes pinned in /dev/shm.
                self.frame_manager.close(slot_name)

        ledger_name = f"{camera_name}_frame_times"
        tracked.add(ledger_name)
        ledger_size = max(count, 1) * 8
        existing_ledger = self.frame_manager.shm_store.get(ledger_name)
        reuse_ledger = False
        if not reset_ledger:
            if existing_ledger is not None and existing_ledger.size == ledger_size:
                reuse_ledger = True
            elif is_real_shm:
                try:
                    reuse_ledger = (
                        os.stat(f"/dev/shm/{ledger_name}").st_size == ledger_size
                    )
                except FileNotFoundError:
                    reuse_ledger = False

        if not reuse_ledger:
            # a leftover ledger from an unclean exit may be the wrong length
            self.frame_manager.delete(ledger_name)
            self.frame_manager.create(ledger_name, ledger_size)
            if is_real_shm:
                self.frame_manager.close(ledger_name)

    def __start_camera_processor(
        self,
        name: str,
        config: CameraConfig,
        runtime: bool = False,
        *,
        reuse_resources: bool = False,
    ) -> None:
        if not config.enabled_in_config:
            logger.info("Camera processor not started for disabled camera %s", name)
            return

        tracker_stop_event = self._new_stop_event(self.tracker_stop_events, name)
        model = self.config.model_for_camera(name)

        if runtime and not reuse_resources:
            self.camera_metrics[name] = CameraMetrics(self.metrics_manager)
            self.ptz_metrics[name] = PTZMetrics()
            self.region_grids[name] = get_camera_regions_grid(
                name,
                config.detect,
                max(model.width, model.height),
            )

            create_detection_input_shm(name, self.config.models)

            try:
                UntrackedSharedMemory(name=f"out-{name}", create=True, size=20 * 6 * 4)
            except FileExistsError:
                pass
        elif name not in self.region_grids:
            self.region_grids[name] = get_camera_regions_grid(
                name,
                config.detect,
                max(model.width, model.height),
            )

        camera_process = CameraTracker(
            config,
            model,
            model.merged_labelmap,
            self.detection_queues[model.scene],
            self.detected_frames_queue,
            self.camera_metrics[name],
            self.ptz_metrics[name],
            self.region_grids[name],
            tracker_stop_event,
            self.config.logger,
        )
        self.camera_processes[name] = camera_process
        camera_process.start()
        self.camera_metrics[name].process_pid.value = camera_process.pid or 0
        if not reuse_resources:
            self.process_health[(name, "tracker")] = CameraProcessHealth(
                started_at=time.monotonic(), started_wall=time.time()
            )
        logger.info("Camera processor started for %s: %s", name, camera_process.pid)

    def __start_camera_capture(
        self,
        name: str,
        config: CameraConfig,
        runtime: bool = False,
        *,
        reuse_shm: bool = False,
    ) -> None:
        if not config.enabled_in_config:
            logger.info("Capture process not started for disabled camera %s", name)
            return

        capture_stop_event = self._new_stop_event(self.capture_stop_events, name)
        heartbeat = self._ensure_heartbeat(name)

        if reuse_shm and name in self.camera_shm_counts:
            count = self.camera_shm_counts[name]
        else:
            if runtime:
                count = (
                    min(self.shm_count, RUNTIME_SHM_FRAMES)
                    if self.shm_count > 0
                    else RUNTIME_SHM_FRAMES
                )
            else:
                count = self.shm_count
            self.camera_shm_counts[name] = count

        self._ensure_camera_frame_slots(name, config, count, reset_ledger=not reuse_shm)
        config.create_ffmpeg_cmds()

        capture_process = CameraCapture(
            config,
            count,
            self.camera_metrics[name],
            capture_stop_event,
            self.config.logger,
            heartbeat=heartbeat,
        )
        capture_process.daemon = True
        self.capture_processes[name] = capture_process
        capture_process.start()
        self.camera_metrics[name].capture_process_pid.value = capture_process.pid or 0
        if not reuse_shm:
            self.process_health[(name, "capture")] = CameraProcessHealth(
                started_at=time.monotonic(), started_wall=time.time()
            )
        logger.info("Capture process started for %s: %s", name, capture_process.pid)

    def _reap_camera_ffmpeg_processes(
        self,
        camera: str,
        *,
        extra_children: list[tuple[int, float]] | None = None,
        started_wall: float = 0.0,
        ffmpeg_binary: str | None = None,
    ) -> int:
        """Terminate and reap any orphaned ffmpeg processes left by a dead capture process."""
        metrics = self.camera_metrics.get(camera)
        candidates: dict[int, tuple[float | None, bool]] = {}

        # (expected_create_time, require_ffmpeg_name)
        for pid, create_time in extra_children or []:
            candidates[pid] = (create_time, False)

        active_registry = getattr(metrics, "active_ffmpeg_pids", None)
        if active_registry is not None:
            try:
                registered = list(active_registry.items())
                active_registry.clear()
            except OSError:
                registered = []
            for pid, create_time in registered:
                if isinstance(pid, int) and pid > 1:
                    candidates.setdefault(pid, (float(create_time), True))

        if metrics is not None and metrics.ffmpeg_pid.value:
            detect_pid = int(metrics.ffmpeg_pid.value)
            if detect_pid > 1 and detect_pid not in candidates:
                candidates[detect_pid] = (None, True)

        if not candidates:
            return 0

        expected_names = _expected_ffmpeg_names(ffmpeg_binary)
        to_wait: list[psutil.Process] = []
        for pid, (expected_create_time, require_ffmpeg_name) in candidates.items():
            proc = _validate_camera_ffmpeg_process(
                pid,
                expected_names=expected_names,
                expected_create_time=expected_create_time,
                started_wall=started_wall,
                require_ffmpeg_name=require_ffmpeg_name,
            )
            if proc is None:
                continue
            try:
                proc.terminate()
                to_wait.append(proc)
            except (psutil.Error, OSError):
                continue

        if not to_wait:
            return 0

        _, alive = psutil.wait_procs(to_wait, timeout=FORCE_STOP_TIMEOUT_S)
        for proc in alive:
            try:
                proc.kill()
            except (psutil.Error, OSError):
                pass
        if alive:
            psutil.wait_procs(alive, timeout=3.0)

        logger.warning(
            "Cleaned up %d orphaned ffmpeg process(es) for %s",
            len(to_wait),
            camera,
        )
        return len(to_wait)

    def __stop_camera_capture_process(
        self,
        camera: str,
        *,
        graceful_timeout: float = 10.0,
        reap_orphans: bool = True,
    ) -> None:
        capture_process = self.capture_processes.get(camera)
        if capture_process is None:
            return

        health = self.process_health.get((camera, "capture"))
        started_wall = health.started_wall if health is not None else 0.0
        extra_children: list[tuple[int, float]] = []

        if capture_process.is_alive():
            logger.info("Waiting for capture process for %s to stop", camera)
            capture_stop_event = self.capture_stop_events.get(camera)
            if capture_stop_event is not None:
                capture_stop_event.set()

            capture_process.join(timeout=graceful_timeout)
            if capture_process.is_alive():
                extra_children = _snapshot_child_processes(capture_process.pid)
                logger.warning(
                    "Capture process for %s didn't exit, forcing termination",
                    camera,
                )
                capture_process.terminate()
                capture_process.join(timeout=FORCE_STOP_TIMEOUT_S)
                if capture_process.is_alive():
                    logger.warning(
                        "Capture process for %s ignored SIGTERM, killing",
                        camera,
                    )
                    capture_process.kill()
                    capture_process.join(timeout=FORCE_STOP_TIMEOUT_S)

        _close_process_handle(capture_process)
        if reap_orphans:
            camera_config = self.config.cameras.get(camera)
            ffmpeg_binary = (
                camera_config.ffmpeg.ffmpeg_path if camera_config is not None else None
            )
            self._reap_camera_ffmpeg_processes(
                camera,
                extra_children=extra_children,
                started_wall=started_wall,
                ffmpeg_binary=ffmpeg_binary,
            )

    def __unlink_camera_frame_slots(self, camera: str) -> None:
        """Drop the camera's per-frame YUV SHM segments from this
        process's frame_manager and unlink them at the OS level.

        Safe to call after the camera's capture/processor subprocesses
        have been joined - they no longer hold mappings, so unlink frees
        the segments immediately. Other long-lived processes that opened
        these slots will continue using their existing mappings until
        they drop them or reopen by name.
        """
        tracked = set(self._get_camera_shm_slots().pop(camera, set()))
        for name in list(self.frame_manager.shm_store):
            owner, _, suffix = name.rpartition("_frame")
            if owner == camera and (suffix.isdigit() or suffix == "_times"):
                tracked.add(name)
        for name in sorted(tracked):
            try:
                self.frame_manager.delete(name)
            except Exception as exc:
                logger.debug("Could not unlink SHM %s: %s", name, exc)

    def __stop_camera_process(
        self,
        camera: str,
        *,
        close_frame_queue: bool = True,
        graceful_timeout: float = 10.0,
    ) -> None:
        camera_process = self.camera_processes.get(camera)
        if camera_process is None:
            return

        if camera_process.is_alive():
            logger.info("Waiting for process for %s to stop", camera)
            tracker_stop_event = self.tracker_stop_events.get(camera)
            if tracker_stop_event is not None:
                tracker_stop_event.set()

            camera_process.join(timeout=graceful_timeout)
            if camera_process.is_alive():
                logger.warning(
                    "Process for %s didn't exit, forcing termination", camera
                )
                camera_process.terminate()
                camera_process.join(timeout=FORCE_STOP_TIMEOUT_S)
                if camera_process.is_alive():
                    logger.warning("Process for %s ignored SIGTERM, killing", camera)
                    camera_process.kill()
                    camera_process.join(timeout=FORCE_STOP_TIMEOUT_S)

        _close_process_handle(camera_process)
        if close_frame_queue and camera in self.camera_metrics:
            logger.info("Closing frame queue for %s", camera)
            empty_and_close_queue(self.camera_metrics[camera].frame_queue)

    def _expected_shm_mb(
        self, camera: str, camera_config: CameraConfig, role: CameraRole
    ) -> float:
        count = self.camera_shm_counts.get(camera, self.shm_count)
        frame_size = camera_config.frame_shape_yuv[0] * camera_config.frame_shape_yuv[1]
        ring_bytes = count * frame_size + max(count, 1) * 8
        extra = TRACKER_EXTRA_SHM_MB if role == "tracker" else 0.0
        return ring_bytes / (1024.0 * 1024.0) + extra

    def _allow_restart(
        self, camera: str, role: CameraRole, health: CameraProcessHealth, now: float
    ) -> bool:
        """Enforce rolling rate limit and exponential backoff before a restart."""
        if health.is_rate_limited(now):
            if not health.rate_limit_logged:
                logger.error(
                    "%s process for %s restarted %d times in %ds; backing off",
                    role.capitalize(),
                    camera,
                    MAX_RESTARTS,
                    int(RESTART_WINDOW_S),
                )
                raise_notice(
                    "camera_process_backoff",
                    scope=camera,
                    params={
                        "max_restarts": MAX_RESTARTS,
                        "window_minutes": max(1, int(RESTART_WINDOW_S // 60)),
                    },
                )
                health.rate_limit_logged = True
            return False

        return not health.is_in_backoff(now)

    def _restart_capture_process(
        self,
        camera: str,
        camera_config: CameraConfig,
        health: CameraProcessHealth,
        now: float,
        now_wall: float,
        *,
        reason: str,
        notice_kind: str,
        notice_params: dict[str, int] | None = None,
        graceful: bool,
        live_clock: bool = False,
    ) -> None:
        """Recycle only this camera's capture process without affecting other cameras."""
        if not self._allow_restart(camera, "capture", health, now):
            return

        logger.warning(
            "Restarting capture process for %s: %s",
            camera,
            reason,
        )
        recorded = False

        try:
            # Stop and reap before updating health.started_wall so fallback
            # ffmpeg_pid reaping still validates against the old process start
            # time, and the new process keeps its full startup grace window.
            self.__stop_camera_capture_process(
                camera,
                graceful_timeout=GRACEFUL_STOP_TIMEOUT_S if graceful else 1.0,
                reap_orphans=True,
            )
            self.capture_processes[camera] = None

            if self.stop_event.is_set():
                return

            restart_now = time.monotonic() if live_clock else now
            restart_wall = time.time() if live_clock else now_wall
            health.record_restart(restart_now, restart_wall)
            recorded = True

            metrics = self.camera_metrics.get(camera)
            if metrics is not None:
                metrics.camera_fps.value = 0
                metrics.skipped_fps.value = 0
                metrics.ffmpeg_pid.value = 0

            self.__start_camera_capture(camera, camera_config, reuse_shm=True)
            raise_notice(notice_kind, scope=camera, params=notice_params)
        except Exception:
            if not recorded:
                restart_now = time.monotonic() if live_clock else now
                restart_wall = time.time() if live_clock else now_wall
                health.record_restart(restart_now, restart_wall)
            self.capture_processes[camera] = None
            logger.exception("Failed to restart capture process for %s", camera)

    def _restart_tracker_process(
        self,
        camera: str,
        camera_config: CameraConfig,
        health: CameraProcessHealth,
        now: float,
        now_wall: float,
        *,
        reason: str,
        notice_kind: str,
        notice_params: dict[str, int] | None = None,
        graceful: bool,
        live_clock: bool = False,
    ) -> None:
        """Recycle only this camera's tracking process without interrupting capture."""
        if not self._allow_restart(camera, "tracker", health, now):
            return

        logger.warning(
            "Restarting detection process for %s: %s",
            camera,
            reason,
        )
        recorded = False

        try:
            self.__stop_camera_process(
                camera,
                close_frame_queue=False,
                graceful_timeout=GRACEFUL_STOP_TIMEOUT_S if graceful else 1.0,
            )
            self.camera_processes[camera] = None

            if self.stop_event.is_set():
                return

            restart_now = time.monotonic() if live_clock else now
            restart_wall = time.time() if live_clock else now_wall
            health.record_restart(restart_now, restart_wall)
            recorded = True

            metrics = self.camera_metrics.get(camera)
            if metrics is not None:
                metrics.process_fps.value = 0
                metrics.detection_fps.value = 0
                metrics.dropped_fps.value = 0

            self.__start_camera_processor(camera, camera_config, reuse_resources=True)
            raise_notice(notice_kind, scope=camera, params=notice_params)
        except Exception:
            if not recorded:
                restart_now = time.monotonic() if live_clock else now
                restart_wall = time.time() if live_clock else now_wall
                health.record_restart(restart_now, restart_wall)
            self.camera_processes[camera] = None
            logger.exception("Failed to restart detection process for %s", camera)

    def _maybe_resolve_backoff_notice(self, camera: str, now: float) -> None:
        """Resolve the backoff notice once both roles for camera are healthy."""
        for role in ("capture", "tracker"):
            health = self.process_health.get((camera, role))
            if health is not None and (
                health.is_rate_limited(now) or health.consecutive_restarts > 0
            ):
                return
        resolve_notice("camera_process_backoff", camera)

    def _peak_camera_ffmpeg_memory_mb(
        self,
        camera: str,
        camera_config: CameraConfig,
        *,
        started_wall: float = 0.0,
    ) -> tuple[int, float] | None:
        """Return (pid, private_mb) for the highest-memory active ffmpeg child of camera."""
        metrics = self.camera_metrics.get(camera)
        if metrics is None:
            return None

        candidates: dict[int, float | None] = {}
        active_registry = getattr(metrics, "active_ffmpeg_pids", None)
        if active_registry is not None:
            try:
                registered = list(active_registry.items())
            except OSError:
                registered = []
            for pid, create_time in registered:
                if isinstance(pid, int) and pid > 1:
                    candidates[pid] = float(create_time)

        if metrics.ffmpeg_pid.value:
            detect_pid = int(metrics.ffmpeg_pid.value)
            if detect_pid > 1 and detect_pid not in candidates:
                candidates[detect_pid] = None

        if not candidates:
            return None

        expected_names = _expected_ffmpeg_names(camera_config.ffmpeg.ffmpeg_path)
        peak: tuple[int, float] | None = None
        for pid, expected_create_time in candidates.items():
            proc = _validate_camera_ffmpeg_process(
                pid,
                expected_names=expected_names,
                expected_create_time=expected_create_time,
                started_wall=started_wall,
                require_ffmpeg_name=True,
            )
            if proc is None:
                continue
            mem_mb = get_process_memory_mb(pid)
            if mem_mb is None:
                continue
            if peak is None or mem_mb > peak[1]:
                peak = (pid, mem_mb)
        return peak

    def _check_capture_health(
        self,
        camera: str,
        camera_config: CameraConfig,
        now: float,
        now_wall: float,
        *,
        live_clock: bool = False,
    ) -> None:
        process = self.capture_processes.get(camera)
        health = self._get_or_init_health(camera, "capture", now, now_wall)

        if process is None or not process.is_alive():
            health.high_memory_checks = 0
            health.ffmpeg_high_memory_checks = 0
            exitcode = process.exitcode if process is not None else None
            pid = process.pid if process is not None else None
            if process is not None:
                # Reap the dead process and any orphaned ffmpeg right away so
                # backoff/rate-limiting never leaves zombies or stale FPS behind.
                self.__stop_camera_capture_process(
                    camera, graceful_timeout=0.0, reap_orphans=True
                )
                self.capture_processes[camera] = None
                metrics = self.camera_metrics.get(camera)
                if metrics is not None:
                    metrics.camera_fps.value = 0
                    metrics.skipped_fps.value = 0
                    metrics.ffmpeg_pid.value = 0
            self._restart_capture_process(
                camera,
                camera_config,
                health,
                now,
                now_wall,
                reason=f"process exited unexpectedly (PID {pid}, code {exitcode})",
                notice_kind="capture_process_restarted",
                graceful=False,
                live_clock=live_clock,
            )
            return

        if health.maybe_reset_backoff(now):
            self._maybe_resolve_backoff_notice(camera, now)

        age_s = now - health.started_at
        retry_interval = float(camera_config.ffmpeg.retry_interval)
        heartbeat_grace_s = max(PROCESS_GRACE_SECONDS, retry_interval + 30.0)
        heartbeat_timeout_s = max(
            CAPTURE_HEARTBEAT_MIN_TIMEOUT_S, retry_interval * 2.0 + 60.0
        )

        heartbeat = self.capture_heartbeats.get(camera)
        if heartbeat is not None and age_s >= heartbeat_grace_s:
            last_heartbeat = float(heartbeat.value)
            stalled_s = (now - last_heartbeat) if last_heartbeat > 0.0 else age_s
            if stalled_s > heartbeat_timeout_s:
                self._restart_capture_process(
                    camera,
                    camera_config,
                    health,
                    now,
                    now_wall,
                    reason=(
                        f"watchdog unresponsive for {int(stalled_s)}s "
                        f"(PID {process.pid}, timeout {int(heartbeat_timeout_s)}s)"
                    ),
                    notice_kind="capture_process_restarted",
                    graceful=False,
                    live_clock=live_clock,
                )
                return

        if age_s < PROCESS_GRACE_SECONDS:
            return

        expected_shm_mb = self._expected_shm_mb(camera, camera_config, "capture")
        mem_mb = get_process_memory_mb(process.pid, expected_shm_mb=expected_shm_mb)
        if mem_mb is not None and mem_mb > CAPTURE_MEMORY_LIMIT_MB:
            health.high_memory_checks += 1
            if health.high_memory_checks >= MEMORY_CONSECUTIVE_CHECKS:
                rss_rounded = round(mem_mb)
                self._restart_capture_process(
                    camera,
                    camera_config,
                    health,
                    now,
                    now_wall,
                    reason=(
                        f"private memory {rss_rounded} MB exceeded "
                        f"{CAPTURE_MEMORY_LIMIT_MB} MB limit for "
                        f"{health.high_memory_checks} checks (PID {process.pid})"
                    ),
                    notice_kind="capture_process_high_memory",
                    notice_params={
                        "rss_mb": rss_rounded,
                        "limit_mb": CAPTURE_MEMORY_LIMIT_MB,
                    },
                    graceful=True,
                    live_clock=live_clock,
                )
                return
        else:
            health.high_memory_checks = 0

        ffmpeg_peak = self._peak_camera_ffmpeg_memory_mb(
            camera, camera_config, started_wall=health.started_wall
        )
        if ffmpeg_peak is not None and ffmpeg_peak[1] > FFMPEG_MEMORY_LIMIT_MB:
            health.ffmpeg_high_memory_checks += 1
            if health.ffmpeg_high_memory_checks >= MEMORY_CONSECUTIVE_CHECKS:
                ffmpeg_pid, ffmpeg_mb = ffmpeg_peak
                rss_rounded = round(ffmpeg_mb)
                self._restart_capture_process(
                    camera,
                    camera_config,
                    health,
                    now,
                    now_wall,
                    reason=(
                        f"ffmpeg child PID {ffmpeg_pid} private memory {rss_rounded} MB "
                        f"exceeded {FFMPEG_MEMORY_LIMIT_MB} MB limit for "
                        f"{health.ffmpeg_high_memory_checks} checks"
                    ),
                    notice_kind="capture_process_high_memory",
                    notice_params={
                        "rss_mb": rss_rounded,
                        "limit_mb": FFMPEG_MEMORY_LIMIT_MB,
                    },
                    graceful=True,
                    live_clock=live_clock,
                )
        else:
            health.ffmpeg_high_memory_checks = 0

    def _check_tracker_health(
        self,
        camera: str,
        camera_config: CameraConfig,
        now: float,
        now_wall: float,
        *,
        live_clock: bool = False,
    ) -> None:
        process = self.camera_processes.get(camera)
        health = self._get_or_init_health(camera, "tracker", now, now_wall)

        if process is None or not process.is_alive():
            health.high_memory_checks = 0
            exitcode = process.exitcode if process is not None else None
            pid = process.pid if process is not None else None
            if process is not None:
                self.__stop_camera_process(
                    camera, close_frame_queue=False, graceful_timeout=0.0
                )
                self.camera_processes[camera] = None
                metrics = self.camera_metrics.get(camera)
                if metrics is not None:
                    metrics.process_fps.value = 0
                    metrics.detection_fps.value = 0
                    metrics.dropped_fps.value = 0
            self._restart_tracker_process(
                camera,
                camera_config,
                health,
                now,
                now_wall,
                reason=f"process exited unexpectedly (PID {pid}, code {exitcode})",
                notice_kind="detect_process_restarted",
                graceful=False,
                live_clock=live_clock,
            )
            return

        if health.maybe_reset_backoff(now):
            self._maybe_resolve_backoff_notice(camera, now)

        age_s = now - health.started_at
        if age_s < PROCESS_GRACE_SECONDS:
            return

        expected_shm_mb = self._expected_shm_mb(camera, camera_config, "tracker")
        mem_mb = get_process_memory_mb(process.pid, expected_shm_mb=expected_shm_mb)
        if mem_mb is not None and mem_mb > TRACKER_MEMORY_LIMIT_MB:
            health.high_memory_checks += 1
            if health.high_memory_checks >= MEMORY_CONSECUTIVE_CHECKS:
                rss_rounded = round(mem_mb)
                self._restart_tracker_process(
                    camera,
                    camera_config,
                    health,
                    now,
                    now_wall,
                    reason=(
                        f"private memory {rss_rounded} MB exceeded "
                        f"{TRACKER_MEMORY_LIMIT_MB} MB limit for "
                        f"{health.high_memory_checks} checks (PID {process.pid})"
                    ),
                    notice_kind="detect_process_high_memory",
                    notice_params={
                        "rss_mb": rss_rounded,
                        "limit_mb": TRACKER_MEMORY_LIMIT_MB,
                    },
                    graceful=True,
                    live_clock=live_clock,
                )
        else:
            health.high_memory_checks = 0

    def check_camera_health(
        self, now: float | None = None, now_wall: float | None = None
    ) -> None:
        """Inspect every supervised camera process and self-heal dead or leaking ones."""
        if self.stop_event.is_set():
            return

        live_clock = now is None and now_wall is None
        check_now = time.monotonic() if now is None else now
        check_wall = time.time() if now_wall is None else now_wall
        current_config = self.config

        for camera in list(self.capture_processes.keys()):
            if self.stop_event.is_set():
                return
            if camera.startswith(REPLAY_CAMERA_PREFIX):
                continue
            camera_config = current_config.cameras.get(camera)
            if camera_config is None or not camera_config.enabled_in_config:
                continue
            self._check_capture_health(
                camera, camera_config, check_now, check_wall, live_clock=live_clock
            )

        for camera in list(self.camera_processes.keys()):
            if self.stop_event.is_set():
                return
            if camera.startswith(REPLAY_CAMERA_PREFIX):
                continue
            camera_config = current_config.cameras.get(camera)
            if camera_config is None or not camera_config.enabled_in_config:
                continue
            self._check_tracker_health(
                camera, camera_config, check_now, check_wall, live_clock=live_clock
            )

    def _clear_camera_tracking(self, camera: str) -> None:
        """Drop per-camera supervision state after camera removal."""
        self.capture_processes.pop(camera, None)
        self.camera_processes.pop(camera, None)
        self.capture_stop_events.pop(camera, None)
        self.tracker_stop_events.pop(camera, None)
        self.capture_heartbeats.pop(camera, None)
        self.camera_shm_counts.pop(camera, None)
        self._get_camera_shm_slots().pop(camera, None)
        self.process_health.pop((camera, "capture"), None)
        self.process_health.pop((camera, "tracker"), None)
        resolve_notice("camera_process_backoff", camera)

    def run(self) -> None:
        self.__init_historical_regions()

        # start camera processes
        for camera, config in self.config.cameras.items():
            self.__start_camera_processor(camera, config)
            self.__start_camera_capture(camera, config)

        last_health_check = time.monotonic()

        while not self.stop_event.wait(1):
            updates = self.update_subscriber.check_for_updates()

            for update_type, updated_cameras in updates.items():
                if update_type == CameraConfigUpdateEnum.add.name:
                    for camera in updated_cameras:
                        if (
                            camera in self.camera_processes
                            or camera in self.capture_processes
                        ):
                            continue

                        self.__start_camera_processor(
                            camera,
                            self.update_subscriber.camera_configs[camera],
                            runtime=True,
                        )
                        self.__start_camera_capture(
                            camera,
                            self.update_subscriber.camera_configs[camera],
                            runtime=True,
                        )
                elif update_type == CameraConfigUpdateEnum.remove.name:
                    for camera in updated_cameras:
                        self.__stop_camera_capture_process(camera)
                        self.__stop_camera_process(camera)
                        self.__unlink_camera_frame_slots(camera)
                        self._clear_camera_tracking(camera)
                        self.region_grids.pop(camera, None)
                        self.camera_metrics.pop(camera, None)
                        self.ptz_metrics.pop(camera, None)
                elif update_type == CameraConfigUpdateEnum.refresh.name:
                    # Recycle replay cameras so detect width/height/fps
                    # propagate through ffmpeg args, SHM sizing, and the
                    # region grid. Regular cameras detect change still
                    # requires a full restart.
                    for camera in updated_cameras:
                        if not camera.startswith(REPLAY_CAMERA_PREFIX):
                            continue

                        new_config = self.update_subscriber.camera_configs.get(camera)
                        if new_config is None:
                            # remove arrived in the same batch
                            continue

                        if (
                            camera not in self.camera_processes
                            and camera not in self.capture_processes
                        ):
                            continue

                        # rebuild ffmpeg cmds on the shared config so the
                        # new subprocesses spawn with current args
                        new_config.recreate_ffmpeg_cmds()

                        self.__stop_camera_capture_process(camera)
                        self.__stop_camera_process(camera)
                        self.__unlink_camera_frame_slots(camera)
                        self.capture_processes.pop(camera, None)
                        self.camera_processes.pop(camera, None)

                        self.__start_camera_processor(camera, new_config, runtime=True)
                        self.__start_camera_capture(camera, new_config, runtime=True)

            now = time.monotonic()
            if now - last_health_check >= HEALTH_CHECK_INTERVAL_S:
                self.check_camera_health()
                last_health_check = time.monotonic()

        # signal all camera processes concurrently before joining them
        for event in self.capture_stop_events.values():
            event.set()
        for event in self.tracker_stop_events.values():
            event.set()

        # ensure the capture processes are done
        for camera in list(self.capture_processes.keys()):
            self.__stop_camera_capture_process(camera)

        # ensure the camera processors are done
        for camera in list(self.camera_processes.keys()):
            self.__stop_camera_process(camera)

        for camera in list(self._get_camera_shm_slots().keys()):
            self.__unlink_camera_frame_slots(camera)

        self.update_subscriber.stop()
        self.frame_manager.cleanup()
