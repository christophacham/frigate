"""Manages ffmpeg processes for camera frame capture."""

import logging
import mmap
import queue
import subprocess as sp
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from multiprocessing import Queue, Value
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import psutil

from frigate.camera import CameraMetrics
from frigate.comms.inter_process import InterProcessRequestor
from frigate.comms.recordings_updater import (
    RecordingsDataSubscriber,
    RecordingsDataTypeEnum,
)
from frigate.config import CameraConfig, LoggerConfig
from frigate.config.camera.ffmpeg import CameraRoleEnum
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.const import (
    PROCESS_PRIORITY_HIGH,
    RECORD_STREAM_TYPES,
    ROLE_TO_STREAM_TYPE,
    STREAM_TYPE_MAIN,
    STREAM_TYPE_SUB,
    STREAM_TYPE_TO_ROLE,
)
from frigate.log import LogPipe
from frigate.util.builtin import EventsPerSecond, get_record_segment_time
from frigate.util.ffmpeg import start_or_restart_ffmpeg, stop_ffmpeg
from frigate.util.image import (
    FrameLedger,
    FrameManager,
    SharedMemoryFrameManager,
)
from frigate.util.process import FrigateProcess

logger = logging.getLogger(__name__)

RECORD_GRACE_SECONDS = 90
MAX_STRANDED_CAPTURE_THREADS = 3
# Allow for a frame being filled, two queued, one in tracking and one in
# output. Slower subscribers can use the full configured SHM capacity.
MIN_ACTIVE_SLOTS = 5


@dataclass
class _FrameTimestamp:
    """In-process timestamp slot shared between capture_frames and CameraWatchdog.

    Replaces multiprocessing.Value inside CameraCaptureRunner so every ffmpeg
    reconnect does not allocate and leak a POSIX semaphore and anonymous mmap.
    """

    value: float = 0.0


def _close_process_stdout(process: sp.Popen[Any] | None) -> None:
    """Close a terminated Popen's stdout pipe to free its BufferedReader memory."""
    stdout = getattr(process, "stdout", None)
    if stdout is None:
        return
    try:
        stdout.close()
    except (OSError, ValueError):
        pass


class _FrameRing:
    """Reserve writable slots in capture order, including across reconnects."""

    def __init__(
        self, manager: FrameManager, camera: str, ledger: FrameLedger, start: int
    ) -> None:
        self.manager = manager
        self.ledger = ledger
        self.caught_up = 0
        self.last_queued: int | None = None
        self.retry: int | None = None
        self.names = [f"{camera}_frame{i}" for i in range(len(ledger.times))]
        # Wall time can step backwards. The sequence lives in the same shared
        # ledger as the stamp, surviving both FFmpeg and worker replacement.
        sequences = ledger.sequences.tolist()
        self.next_sequence = max(sequences) + 1
        self.pending = sorted(
            (i for i, seq in enumerate(sequences) if seq and ledger.times[i]),
            key=sequences.__getitem__,
        )
        self.free = deque(
            i
            for i in (*range(start, len(sequences)), *range(start))
            if not sequences[i] or not ledger.times[i]
        )

    def _lock_consumed(self, cursor: int) -> int | None:
        for index in self.pending:
            seq = int(self.ledger.sequences[index])
            if seq >= cursor:
                break
            # The object queue is independent of video. Retain just the slots
            # with outstanding work, bounded by the normal FIFO lifetime if a
            # message was dropped or the subscriber restarted.
            outstanding = (
                self.ledger.events_sent[index] != self.ledger.events_read[index]
            )
            if outstanding and self.next_sequence - seq < len(self.names):
                continue
            if self.manager.lock_slot(self.names[index]):
                self.pending.remove(index)
                return index
        return None

    def _discard_locked(self, index: int) -> None:
        # MADV_REMOVE changes pixels in every mapping. Hold the same exclusive
        # lock as a write so a thumbnail or Birdseye pin can never be punched.
        name = self.names[index]
        try:
            self.ledger.times[index] = 0
            self.ledger.sequences[index] = 0
            buf = self.manager.write(name)
            if buf is not None and hasattr(mmap, "MADV_REMOVE"):
                try:
                    buf.obj.madvise(mmap.MADV_REMOVE)
                except OSError:
                    # Unsupported backing stores still allow normal slot reuse.
                    pass
            self.free.appendleft(index)
        finally:
            self.manager.unlock_slot(name)

    def take(self) -> int:
        """Lock a released slot, growing up to capacity for lag or pins."""
        if self.retry is not None:
            index, self.retry = self.retry, None
            if self.manager.lock_slot(self.names[index]):
                return index
            self.free.append(index)

        if len(self.pending) >= MIN_ACTIVE_SLOTS:
            # A zero cursor means the subscriber has not acknowledged *any*
            # frames yet. It can already have work waiting in its socket.
            cursor = min(self.ledger.readers.tolist())
            index = self._lock_consumed(cursor)
            if index is not None:
                timely = self.next_sequence - cursor < MIN_ACTIVE_SLOTS
                self.caught_up = self.caught_up + 1 if timely else 0
                if (
                    self.caught_up >= MIN_ACTIVE_SLOTS
                    and len(self.pending) >= MIN_ACTIVE_SLOTS
                ):
                    spare = self._lock_consumed(cursor)
                    if spare is not None:
                        self._discard_locked(spare)
                return index

        self.caught_up = 0
        for _ in range(len(self.free)):
            index = self.free.popleft()
            if self.manager.lock_slot(self.names[index]):
                return index
            self.free.append(index)

        # At capacity, keep the last delivery readable through the pipe wait.
        # If every other slot is pinned, replace an inode without disturbing
        # readers that still own the old mapping.
        for index in self.pending:
            if index != self.last_queued and self.manager.lock_slot(self.names[index]):
                self.pending.remove(index)
                return index
        index = self.free.popleft() if self.free else self.pending.pop(0)
        self.ledger.times[index] = 0
        self.manager.lock_slot(self.names[index], replace=True)
        return index

    def stamp(self, index: int, frame_time: float) -> None:
        """Publish all metadata before readers can receive the queue entry."""
        self.ledger.events_sent[index] = 0
        self.ledger.events_read[index] = 0
        self.ledger.sequences[index] = self.next_sequence
        self.ledger.times[index] = frame_time

    def publish(self, index: int) -> None:
        """Keep the delivered slot until readers advance or the ring fills."""
        self.pending.append(index)
        self.last_queued = index
        self.next_sequence += 1


def capture_frames(
    ffmpeg_process: sp.Popen[Any],
    config: CameraConfig,
    shm_frame_count: int,
    frame_index: int,
    frame_shape: tuple[int, int],
    frame_manager: FrameManager,
    frame_queue,
    fps: Value,
    skipped_fps: Value,
    current_frame: Any,
    stop_event: MpEvent,
) -> None:
    frame_size = frame_shape[0] * frame_shape[1]
    frame_rate = EventsPerSecond()
    frame_rate.start()
    skipped_eps = EventsPerSecond()
    skipped_eps.start()
    ledger = frame_manager.frame_ledger(config.name)
    if ledger is None or len(ledger.times) != shm_frame_count:
        logger.error(
            "%s: Frame times shared memory is unavailable, exiting capture thread",
            config.name,
        )
        return

    ring = _FrameRing(frame_manager, config.name, ledger, frame_index)
    while not stop_event.is_set():
        # CameraWatchdog applies enabled updates onto this same CameraConfig
        # before it stops ffmpeg. Do not subscribe here: it would be rebuilt per
        # ffmpeg restart and strand a pipe in the idle main process config PUB.
        if not config.enabled:
            logger.debug(f"Stopping capture thread for disabled {config.name}")
            break

        fps.value = frame_rate.eps()
        skipped_fps.value = skipped_eps.eps()
        current_frame.value = datetime.now().timestamp()
        try:
            frame_index = ring.take()
            frame_name = ring.names[frame_index]
        except OSError:
            logger.exception("%s: Unable to reserve a frame buffer", config.name)
            return

        try:
            ledger.times[frame_index] = 0
            frame_buffer = frame_manager.write(frame_name)
            if frame_buffer is None:
                logger.error(
                    "%s: Frame buffer %s is unavailable", config.name, frame_name
                )
                return
            if ffmpeg_process.stdout.readinto(frame_buffer) != frame_size:
                raise EOFError("incomplete frame")
            ring.stamp(frame_index, current_frame.value)
        except Exception:
            ring.retry = frame_index
            if stop_event.is_set():
                break

            logger.error(f"{config.name}: Unable to read frames from ffmpeg process.")

            if ffmpeg_process.poll() is not None:
                logger.error(
                    f"{config.name}: ffmpeg process is not running. exiting capture thread..."
                )
                break

            continue
        finally:
            frame_manager.unlock_slot(frame_name)

        frame_rate.update()

        # don't lock the queue to check, just try since it should rarely be full
        try:
            # add to the queue
            frame_queue.put((frame_name, current_frame.value), False)
        except queue.Full:
            # Nobody was told about this slot, so retry it on the next read.
            ledger.times[frame_index] = 0
            ring.retry = frame_index
            skipped_eps.update()
            continue

        ring.publish(frame_index)


@dataclass
class RoleStatus:
    """Publishes a role's status when it changes or the resend interval elapses."""

    requestor: InterProcessRequestor
    topic: str
    resend_interval: float
    last_status: str | None = None
    last_update_time: float = 0.0

    def send(self, status: str, now: float) -> None:
        """Publish a changed status or resend it after the configured interval."""
        if (
            status != self.last_status
            or (now - self.last_update_time) >= self.resend_interval
        ):
            self.requestor.send_data(self.topic, status)
            self.last_status = status
            self.last_update_time = now


class CameraWatchdog(threading.Thread):
    def __init__(
        self,
        config: CameraConfig,
        shm_frame_count: int,
        frame_queue: Queue,
        camera_fps,
        skipped_fps,
        ffmpeg_pid,
        stalls,
        reconnects,
        detection_frame,
        stop_event,
        active_ffmpeg_pids: Any | None = None,
        heartbeat: Any | None = None,
    ):
        threading.Thread.__init__(self)
        self.logger = logging.getLogger(f"watchdog.{config.name}")
        self.config = config
        self.shm_frame_count = shm_frame_count
        self.capture_thread = None
        self.ffmpeg_detect_process = None
        self.logpipe = LogPipe(f"ffmpeg.{self.config.name}.detect")
        self.ffmpeg_other_processes: list[dict[str, Any]] = []
        self.camera_fps = camera_fps
        self.skipped_fps = skipped_fps
        self.ffmpeg_pid = ffmpeg_pid
        self.active_ffmpeg_pids = active_ffmpeg_pids
        self.heartbeat = heartbeat
        self.exception: BaseException | None = None
        self._stranded_capture_threads = 0
        self.frame_manager = SharedMemoryFrameManager()
        self.frame_queue = frame_queue
        self.frame_shape = self.config.frame_shape_yuv
        self.frame_size = self.frame_shape[0] * self.frame_shape[1]
        self.fps_overflow_count = 0
        self.frame_index = 0
        self.stop_event = stop_event
        self.sleeptime = self.config.ffmpeg.retry_interval
        self.reconnect_timestamps = deque()
        # current_frame is wall clock because it doubles as the frame time, so
        # track the monotonic time it last changed for the no frames check
        self.last_frame_value = 0.0
        self.last_frame_change = 0.0
        self.stalls = stalls
        self.reconnects = reconnects
        self.detection_frame = detection_frame

        self.config_subscriber = CameraConfigUpdateSubscriber(
            None,
            {config.name: config},
            [
                CameraConfigUpdateEnum.enabled,
                CameraConfigUpdateEnum.ffmpeg,
                CameraConfigUpdateEnum.record,
            ],
        )
        self.requestor = InterProcessRequestor()
        self.was_enabled = self.config.enabled
        self.was_record_enabled_in_config = self.config.record.enabled_in_config
        self.was_record_sub_enabled = self.config.record.sub.enabled
        self.was_record_enabled = self.config.record.enabled

        self.segment_subscriber = RecordingsDataSubscriber(RecordingsDataTypeEnum.all)
        self.latest_valid_segment_time: dict[str, float] = defaultdict(float)
        self.latest_invalid_segment_time: dict[str, float] = defaultdict(float)
        self.latest_cache_segment_time: dict[str, float] = defaultdict(float)
        self.record_enable_time: datetime | None = None
        self.stream_grace_until: dict[str, datetime] = {}
        # when each stream's staleness checks began, the baseline for a stream
        # that hasn't produced any segments yet
        self.stream_watch_start: dict[str, datetime] = {}

        # `valid` segments are published with the segment's start time, so the
        # gap between consecutive publishes can reach 2 * segment_time. Pad the
        # staleness threshold so it's never tighter than that worst case.
        self.record_stale_threshold: dict[str, int] = {
            stream_type: max(
                120, 2 * get_record_segment_time(self.config, stream_type) + 30
            )
            for stream_type in RECORD_STREAM_TYPES
        }

        # record streams that share their input, and therefore their ffmpeg
        # process, with detect (commonly the sub stream, or main on a single
        # input camera). they aren't in ffmpeg_other_processes and need their
        # own staleness check
        self.detect_process_record_streams: list[str] = []

        # Stall tracking (based on last processed frame)
        self._stall_timestamps: deque[float] = deque()
        self._stall_active: bool = False

        # Status caching to reduce message volume
        self.detect_status = self._role_status("detect")
        self.record_status = {
            stream_type: self._role_status(role)
            for stream_type, role in STREAM_TYPE_TO_ROLE.items()
        }

    def _record_heartbeat(self) -> None:
        """Stamp monotonic liveness so CameraMaintainer can detect hung watchdogs."""
        if self.heartbeat is not None:
            self.heartbeat.value = time.monotonic()

    def _register_ffmpeg_pid(self, process: sp.Popen[Any] | None) -> None:
        """Record an active ffmpeg PID and its OS create time for orphan reaping."""
        if self.active_ffmpeg_pids is None or process is None:
            return
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int) or pid <= 0:
            return
        try:
            create_time = psutil.Process(pid).create_time()
        except (psutil.Error, OSError):
            create_time = time.time()
        try:
            self.active_ffmpeg_pids[pid] = create_time
        except OSError:
            pass

    def _unregister_ffmpeg_pid(self, process: sp.Popen[Any] | None) -> None:
        """Remove a stopped ffmpeg PID from the active registry."""
        if self.active_ffmpeg_pids is None or process is None:
            return
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int) or pid <= 0:
            return
        try:
            self.active_ffmpeg_pids.pop(pid, None)
        except OSError:
            pass

    def _role_status(self, role: str) -> RoleStatus:
        return RoleStatus(
            self.requestor, f"{self.config.name}/status/{role}", self.sleeptime
        )

    def _send_roles_offline(self, roles: list[CameraRoleEnum], now: float) -> None:
        """Send offline status for each role of a restarted ffmpeg process."""
        for role in roles:
            # record roles go through the status cache so the recovery to
            # online is published once the stream is healthy again
            stream_type = ROLE_TO_STREAM_TYPE.get(role.value)

            if stream_type is not None:
                self.record_status[stream_type].send("offline", now)
            else:
                self.requestor.send_data(
                    f"{self.config.name}/status/{role.value}", "offline"
                )

    def _reset_segment_times(self) -> None:
        self.latest_valid_segment_time.clear()
        self.latest_invalid_segment_time.clear()
        self.latest_cache_segment_time.clear()
        self.stream_grace_until.clear()
        self.stream_watch_start.clear()

    def _grant_restart_grace(self, stream_types: list[str], now_utc: datetime) -> None:
        for stream_type in stream_types:
            self.stream_grace_until[stream_type] = now_utc + timedelta(
                seconds=RECORD_GRACE_SECONDS
            )
            self.stream_watch_start.pop(stream_type, None)

    def _stream_staleness(self, stream_type: str, now_utc: datetime) -> str | None:
        """Return why the stream's segments are stale, or None if they're healthy."""
        # ffmpeg needs time to create a first segment after recording is
        # enabled and after a restart, per stream
        in_grace_period = (
            self.record_enable_time is not None
            and (now_utc - self.record_enable_time)
            < timedelta(seconds=RECORD_GRACE_SECONDS)
        ) or now_utc < self.stream_grace_until.get(stream_type, now_utc)

        if in_grace_period:
            return None

        latest_cache = self.latest_cache_segment_time[stream_type]
        latest_valid = self.latest_valid_segment_time[stream_type]
        latest_invalid = self.latest_invalid_segment_time[stream_type]

        watch_start = self.stream_watch_start.setdefault(stream_type, now_utc)

        def as_dt(timestamp: float) -> datetime:
            if timestamp > 0:
                return datetime.fromtimestamp(timestamp, tz=UTC)

            # no segment yet, so measure from when the checks began
            return watch_start

        stale_window = timedelta(seconds=self.record_stale_threshold[stream_type])

        if now_utc > (as_dt(latest_cache) + stale_window):
            return "No new recording segments were created"

        if now_utc > (as_dt(latest_valid) + stale_window):
            return "No new valid recording segments were created"

        if (
            latest_invalid > 0
            and now_utc > (as_dt(latest_invalid) + stale_window)
            and latest_valid <= latest_invalid
        ):
            return "No valid segments created since last invalid segment"

        return None

    def _no_frames_received(self, now: float, timeout: float = 20) -> bool:
        """Return True if the capture thread hasn't started a new frame read in timeout seconds."""
        frame_value = self.capture_thread.current_frame.value

        if frame_value != self.last_frame_value:
            self.last_frame_value = frame_value
            self.last_frame_change = now
            return False

        return now - self.last_frame_change > timeout

    def _recorded_streams(self, roles: list[Any]) -> list[str]:
        """Record stream types the given roles cover that are currently recording."""
        return [
            stream_type
            for role, stream_type in ROLE_TO_STREAM_TYPE.items()
            if role in roles and self.config.record.stream_enabled(stream_type)
        ]

    def _check_config_updates(self) -> dict[str, list[str]]:
        """Check for config updates and return the update dict."""
        return self.config_subscriber.check_for_updates()

    def _update_enabled_state(self) -> bool:
        """Fetch the latest config and update enabled state."""
        self._check_config_updates()
        return self.config.enabled

    def reset_capture_thread(self, terminate: bool = True) -> None:
        old_process = self.ffmpeg_detect_process
        self._record_heartbeat()

        if old_process is not None and (terminate or old_process.poll() is None):
            # The capture thread keeps draining stdout, so wait() is enough here.
            # communicate() would also buffer every frame ffmpeg writes before it
            # exits, which can be many duplicates after a stall.
            old_process.terminate()
            try:
                self.logger.info("Waiting for ffmpeg to exit gracefully...")
                old_process.wait(timeout=30)
            except sp.TimeoutExpired:
                self.logger.info("FFmpeg did not exit. Force killing...")
                old_process.kill()

                old_process.wait()

        self._record_heartbeat()

        # Update reconnects
        now = datetime.now().timestamp()
        self.reconnect_timestamps.append(now)
        while self.reconnect_timestamps and self.reconnect_timestamps[0] < now - 3600:
            self.reconnect_timestamps.popleft()
        if self.reconnects:
            self.reconnects.value = len(self.reconnect_timestamps)

        # Wait for old capture thread to fully exit before starting a new one
        capture_still_alive = False
        if self.capture_thread is not None and self.capture_thread.is_alive():
            self.logger.info("Waiting for capture thread to exit...")
            self.capture_thread.join(timeout=5)

            if self.capture_thread.is_alive():
                capture_still_alive = True
                self._stranded_capture_threads += 1
                self.logger.warning(
                    "Capture thread for %s did not exit in time (%d stranded)",
                    self.config.name,
                    self._stranded_capture_threads,
                )
            else:
                self._stranded_capture_threads = 0
        else:
            self._stranded_capture_threads = 0

        if not capture_still_alive:
            _close_process_stdout(old_process)
        self._unregister_ffmpeg_pid(old_process)

        if self._stranded_capture_threads >= MAX_STRANDED_CAPTURE_THREADS:
            raise RuntimeError(
                f"Capture process for {self.config.name} accumulated "
                f"{self._stranded_capture_threads} stranded capture threads"
            )

        self.logpipe.dump()
        self.logger.info("Restarting ffmpeg...")
        self.start_ffmpeg_detect()

        # this process produces these streams' segments too, so they get the
        # same startup grace however the reset was triggered
        if self.detect_process_record_streams:
            self._grant_restart_grace(
                self.detect_process_record_streams, datetime.now().astimezone(UTC)
            )

    def run(self) -> None:
        try:
            self._record_heartbeat()
            if self._update_enabled_state():
                self.start_all_ffmpeg()
                # If recording is enabled at startup, set the grace period timer
                if self.config.record.enabled:
                    self.record_enable_time = datetime.now().astimezone(UTC)

            self._record_heartbeat()
            time.sleep(self.sleeptime)
            last_restart_time = time.monotonic()

            # 1 second watchdog loop
            while not self.stop_event.wait(1):
                self._record_heartbeat()
                updates = self._check_config_updates()

                # Handle ffmpeg config changes by restarting all ffmpeg processes
                if "ffmpeg" in updates and self.config.enabled:
                    self.logger.debug(
                        "FFmpeg config updated for %s, restarting ffmpeg processes",
                        self.config.name,
                    )
                    self.stop_all_ffmpeg()
                    self.start_all_ffmpeg()
                    self._reset_segment_times()
                    self.record_enable_time = datetime.now().astimezone(UTC)
                    last_restart_time = time.monotonic()
                    continue

                enabled = self.config.enabled
                if enabled != self.was_enabled:
                    if enabled:
                        self.logger.debug(f"Enabling camera {self.config.name}")
                        self.start_all_ffmpeg()

                        # reset all timestamps and record the enable time for grace period
                        self._reset_segment_times()
                        self.record_enable_time = datetime.now().astimezone(UTC)
                    else:
                        self.logger.debug(f"Disabling camera {self.config.name}")
                        self.stop_all_ffmpeg()
                        self.record_enable_time = None

                        # update camera status
                        now = time.monotonic()
                        self.detect_status.send("disabled", now)
                        self.record_status[STREAM_TYPE_MAIN].send("disabled", now)
                        # cameras without a sub stream never get a record_sub topic
                        if self.config.record.sub.enabled:
                            self.record_status[STREAM_TYPE_SUB].send("disabled", now)
                    self.was_enabled = enabled
                    continue

                record_enabled_in_config = self.config.record.enabled_in_config
                if record_enabled_in_config != self.was_record_enabled_in_config:
                    if record_enabled_in_config and enabled:
                        self.logger.debug(
                            f"Record enabled in config for {self.config.name}, restarting ffmpeg"
                        )
                        self.stop_all_ffmpeg()
                        self.start_all_ffmpeg()
                        self._reset_segment_times()
                        self.record_enable_time = datetime.now().astimezone(UTC)
                        last_restart_time = time.monotonic()
                    self.was_record_enabled_in_config = record_enabled_in_config
                    continue

                record_sub_enabled = self.config.record.sub.enabled
                if record_sub_enabled != self.was_record_sub_enabled:
                    # adding and removing the record_sub output both require a
                    # restart, unlike the main record toggle
                    if record_enabled_in_config and enabled:
                        self.logger.debug(
                            f"Sub stream recording toggled in config for {self.config.name}, restarting ffmpeg"
                        )
                        self.stop_all_ffmpeg()
                        self.start_all_ffmpeg()
                        self._reset_segment_times()
                        self.record_enable_time = datetime.now().astimezone(UTC)
                        last_restart_time = time.monotonic()
                    self.was_record_sub_enabled = record_sub_enabled
                    continue

                if not enabled:
                    continue

                # recording turned on at runtime: ffmpeg kept writing segments while
                # it was off, but none were validated, so give it time to produce one
                record_enabled = self.config.record.enabled
                if record_enabled != self.was_record_enabled:
                    if record_enabled:
                        self.record_enable_time = datetime.now().astimezone(UTC)
                    self.was_record_enabled = record_enabled

                while True:
                    update = self.segment_subscriber.check_for_update(timeout=0)

                    if update == (None, None):
                        break

                    raw_topic, payload = update
                    if raw_topic and payload:
                        topic = str(raw_topic)
                        camera, stream_type, segment_time, _ = payload

                        if camera != self.config.name:
                            continue

                        if topic.endswith(RecordingsDataTypeEnum.invalid.value):
                            self.logger.warning(
                                f"Invalid recording segment detected for {camera} ({stream_type}) at {segment_time}"
                            )
                            self.latest_invalid_segment_time[stream_type] = segment_time
                        elif topic.endswith(RecordingsDataTypeEnum.valid.value):
                            self.logger.debug(
                                f"Latest valid recording segment time on {camera} ({stream_type}): {segment_time}"
                            )
                            self.latest_valid_segment_time[stream_type] = segment_time
                        elif topic.endswith(RecordingsDataTypeEnum.latest.value):
                            # an empty cache keeps the last known segment time so
                            # the stream still ages toward stale
                            if segment_time is not None:
                                self.latest_cache_segment_time[stream_type] = (
                                    segment_time
                                )

                # monotonic so a wall clock step can't trigger or block restarts
                now = time.monotonic()

                # Check if enough time has passed to allow ffmpeg restart (backoff pacing)
                time_since_last_restart = now - last_restart_time
                can_restart = time_since_last_restart >= self.sleeptime

                if not self.capture_thread.is_alive():
                    self.detect_status.send("offline", now)
                    self.camera_fps.value = 0
                    if can_restart:
                        self.logger.error(
                            f"Ffmpeg process crashed unexpectedly for {self.config.name}."
                        )
                        self.reset_capture_thread(terminate=False)
                        last_restart_time = now
                elif self.camera_fps.value >= (self.config.detect.fps + 10):
                    self.fps_overflow_count += 1

                    # Require 3 retry intervals of sustained overflow. camera_fps
                    # averages the last 10s, so one burst of buffered frames stays
                    # over the limit for several 1s ticks.
                    if self.fps_overflow_count >= 3 * self.sleeptime and can_restart:
                        self.detect_status.send("offline", now)
                        self.fps_overflow_count = 0
                        self.camera_fps.value = 0
                        self.logger.info(
                            f"{self.config.name} exceeded fps limit. Exiting ffmpeg..."
                        )
                        self.reset_capture_thread()
                        last_restart_time = now
                elif self._no_frames_received(now):
                    self.detect_status.send("offline", now)
                    self.camera_fps.value = 0
                    if can_restart:
                        self.logger.info(
                            f"No frames received from {self.config.name} in 20 seconds. Exiting ffmpeg..."
                        )
                        self.reset_capture_thread()
                        last_restart_time = now
                else:
                    # process is running normally
                    self.detect_status.send("online", now)
                    self.fps_overflow_count = 0

                for p in self.ffmpeg_other_processes:
                    poll = p["process"].poll()

                    recorded_streams = self._recorded_streams(p["roles"])

                    if recorded_streams:
                        now_utc = datetime.now().astimezone(UTC)

                        # ensure segments are still being created and that they have
                        # valid video data. each stream is tracked separately so a
                        # healthy one can't mask a stalled one.
                        stale_stream = None
                        stale_reason = None
                        for stream_type in recorded_streams:
                            stale_reason = self._stream_staleness(stream_type, now_utc)

                            if stale_reason is not None:
                                stale_stream = stream_type
                                break

                        if stale_stream is not None and can_restart:
                            self.logger.error(
                                f"{stale_reason} for {self.config.name} ({stale_stream}) in the last {self.record_stale_threshold[stale_stream]}s. Restarting the ffmpeg record process..."
                            )
                            self._record_heartbeat()
                            old_other = p["process"]
                            p["process"] = start_or_restart_ffmpeg(
                                p["cmd"],
                                self.logger,
                                p["logpipe"],
                                ffmpeg_process=old_other,
                            )
                            self._unregister_ffmpeg_pid(old_other)
                            self._register_ffmpeg_pid(p["process"])
                            self._record_heartbeat()

                            self._send_roles_offline(p["roles"], now)

                            self._grant_restart_grace(recorded_streams, now_utc)
                            last_restart_time = now

                            continue
                        elif stale_stream is None:
                            if poll is None:
                                for stream_type in recorded_streams:
                                    self.record_status[stream_type].send("online", now)

                            p["latest_segment_time"] = max(
                                self.latest_cache_segment_time[stream_type]
                                for stream_type in recorded_streams
                            )

                    if poll is None:
                        continue

                    self._send_roles_offline(p["roles"], now)

                    if can_restart:
                        self._record_heartbeat()
                        old_other = p["process"]
                        p["process"] = start_or_restart_ffmpeg(
                            p["cmd"],
                            self.logger,
                            p["logpipe"],
                            ffmpeg_process=old_other,
                        )
                        self._unregister_ffmpeg_pid(old_other)
                        self._register_ffmpeg_pid(p["process"])
                        self._record_heartbeat()
                        last_restart_time = now

                for stream_type in self.detect_process_record_streams:
                    if not self.config.record.stream_enabled(stream_type):
                        continue

                    now_utc = datetime.now().astimezone(UTC)
                    stale_reason = self._stream_staleness(stream_type, now_utc)

                    if self.detect_status.last_status == "offline":
                        # the stream is down whenever the detect process is
                        self.record_status[stream_type].send("offline", now)
                    elif stale_reason is None:
                        self.record_status[stream_type].send("online", now)
                    elif can_restart:
                        self.logger.error(
                            f"{stale_reason} for {self.config.name} ({stream_type}, shared with detect) in the last {self.record_stale_threshold[stream_type]}s. Restarting ffmpeg..."
                        )
                        self.record_status[stream_type].send("offline", now)
                        self.reset_capture_thread()
                        last_restart_time = now
                        # the restart covers every stream this process records
                        break

                # Prune expired reconnect timestamps. wall clock from here on,
                # since processed_ts below is a frame time
                now = datetime.now().timestamp()
                while (
                    self.reconnect_timestamps
                    and self.reconnect_timestamps[0] < now - 3600
                ):
                    self.reconnect_timestamps.popleft()
                if self.reconnects:
                    self.reconnects.value = len(self.reconnect_timestamps)

                # Update stall metrics based on last processed frame timestamp
                processed_ts = (
                    float(self.detection_frame.value) if self.detection_frame else 0.0
                )
                if processed_ts > 0:
                    delta = now - processed_ts
                    observed_fps = (
                        self.camera_fps.value
                        if self.camera_fps.value > 0
                        else self.config.detect.fps
                    )
                    interval = 1.0 / max(observed_fps, 0.1)
                    stall_threshold = max(2.0 * interval, 2.0)

                    if delta > stall_threshold:
                        if not self._stall_active:
                            self._stall_timestamps.append(now)
                            self._stall_active = True
                    else:
                        self._stall_active = False

                    while (
                        self._stall_timestamps
                        and self._stall_timestamps[0] < now - 3600
                    ):
                        self._stall_timestamps.popleft()

                    if self.stalls:
                        self.stalls.value = len(self._stall_timestamps)
        except Exception as exc:
            self.exception = exc
            self.logger.exception(
                "Unhandled error in camera watchdog for %s", self.config.name
            )
        finally:
            self.stop_all_ffmpeg()
            self.logpipe.close()
            self.config_subscriber.stop()
            self.segment_subscriber.stop()
            self.requestor.stop()
            self.frame_manager.close_camera(self.config.name)

    def start_ffmpeg_detect(self):
        detect_cmd = [c for c in self.config.ffmpeg_cmds if "detect" in c["roles"]][0]
        ffmpeg_cmd = detect_cmd["cmd"]
        self.detect_process_record_streams = [
            stream_type
            for role, stream_type in ROLE_TO_STREAM_TYPE.items()
            if role in detect_cmd["roles"]
        ]
        self.ffmpeg_detect_process = start_or_restart_ffmpeg(
            ffmpeg_cmd, self.logger, self.logpipe, self.frame_size
        )
        self._register_ffmpeg_pid(self.ffmpeg_detect_process)
        self.ffmpeg_pid.value = self.ffmpeg_detect_process.pid
        self.capture_thread = CameraCaptureRunner(
            self.config,
            self.shm_frame_count,
            self.frame_index,
            self.ffmpeg_detect_process,
            self.frame_shape,
            self.frame_queue,
            self.camera_fps,
            self.skipped_fps,
            self.stop_event,
            frame_manager=self.frame_manager,
        )
        self.capture_thread.start()

    def start_all_ffmpeg(self):
        """Start all ffmpeg processes (detection and others)."""
        logger.debug(f"Starting all ffmpeg processes for {self.config.name}")
        self.start_ffmpeg_detect()
        for c in self.config.ffmpeg_cmds:
            if "detect" in c["roles"]:
                continue
            logpipe = LogPipe(
                f"ffmpeg.{self.config.name}.{'_'.join(sorted(c['roles']))}"
            )
            process = start_or_restart_ffmpeg(c["cmd"], self.logger, logpipe)
            self._register_ffmpeg_pid(process)
            self.ffmpeg_other_processes.append(
                {
                    "cmd": c["cmd"],
                    "roles": c["roles"],
                    "logpipe": logpipe,
                    "process": process,
                }
            )

    def stop_all_ffmpeg(self):
        """Stop all ffmpeg processes (detection and others)."""
        logger.debug(f"Stopping all ffmpeg processes for {self.config.name}")
        capture_reading = False
        if self.capture_thread is not None and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=5)
            if self.capture_thread.is_alive():
                capture_reading = True
                self.logger.warning(
                    f"Capture thread for {self.config.name} did not stop gracefully."
                )
        if self.ffmpeg_detect_process is not None:
            self._record_heartbeat()
            old_process = self.ffmpeg_detect_process
            # A live capture thread drains stdout, so communicate() would race it
            # for the pipe. Without a reader, ffmpeg needs communicate() to exit.
            if capture_reading:
                old_process.terminate()
                try:
                    old_process.wait(timeout=30)
                except sp.TimeoutExpired:
                    old_process.kill()
                    old_process.wait()
                if self.capture_thread is not None:
                    self.capture_thread.join(timeout=5)
                    if not self.capture_thread.is_alive():
                        _close_process_stdout(old_process)
            else:
                stop_ffmpeg(old_process, self.logger)
            self._unregister_ffmpeg_pid(old_process)
            self.ffmpeg_detect_process = None
            if self.ffmpeg_pid is not None:
                self.ffmpeg_pid.value = 0
            self._record_heartbeat()
        for p in self.ffmpeg_other_processes[:]:
            self._record_heartbeat()
            if p["process"] is not None:
                stop_ffmpeg(p["process"], self.logger)
                self._unregister_ffmpeg_pid(p["process"])
            p["logpipe"].close()
            self._record_heartbeat()
        self.ffmpeg_other_processes.clear()


class CameraCaptureRunner(threading.Thread):
    def __init__(
        self,
        config: CameraConfig,
        shm_frame_count: int,
        frame_index: int,
        ffmpeg_process,
        frame_shape: tuple[int, int],
        frame_queue: Queue,
        fps: Value,
        skipped_fps: Value,
        stop_event: MpEvent,
        frame_manager: FrameManager | None = None,
    ):
        threading.Thread.__init__(self)
        self.name = f"capture:{config.name}"
        self.config = config
        self.shm_frame_count = shm_frame_count
        self.frame_index = frame_index
        self.frame_shape = frame_shape
        self.frame_queue = frame_queue
        self.fps = fps
        self.stop_event = stop_event
        self.skipped_fps = skipped_fps
        self._owns_frame_manager = frame_manager is None
        self.frame_manager = (
            frame_manager if frame_manager is not None else SharedMemoryFrameManager()
        )
        self.ffmpeg_process = ffmpeg_process
        self.current_frame = _FrameTimestamp()
        self.last_frame = 0

    def run(self):
        try:
            capture_frames(
                self.ffmpeg_process,
                self.config,
                self.shm_frame_count,
                self.frame_index,
                self.frame_shape,
                self.frame_manager,
                self.frame_queue,
                self.fps,
                self.skipped_fps,
                self.current_frame,
                self.stop_event,
            )
        finally:
            if self._owns_frame_manager:
                self.frame_manager.close_camera(self.config.name)


class CameraCapture(FrigateProcess):
    def __init__(
        self,
        config: CameraConfig,
        shm_frame_count: int,
        camera_metrics: CameraMetrics,
        stop_event: MpEvent,
        log_config: LoggerConfig | None = None,
        heartbeat: Any | None = None,
    ) -> None:
        super().__init__(
            stop_event,
            PROCESS_PRIORITY_HIGH,
            name=f"frigate.capture:{config.name}",
            daemon=True,
        )
        self.config = config
        self.shm_frame_count = shm_frame_count
        self.camera_metrics = camera_metrics
        self.log_config = log_config
        self.heartbeat = heartbeat

    def run(self) -> None:
        self.pre_run_setup(self.log_config)
        camera_watchdog = CameraWatchdog(
            self.config,
            self.shm_frame_count,
            self.camera_metrics.frame_queue,
            self.camera_metrics.camera_fps,
            self.camera_metrics.skipped_fps,
            self.camera_metrics.ffmpeg_pid,
            self.camera_metrics.stalls_last_hour,
            self.camera_metrics.reconnects_last_hour,
            self.camera_metrics.detection_frame,
            self.stop_event,
            active_ffmpeg_pids=getattr(self.camera_metrics, "active_ffmpeg_pids", None),
            heartbeat=self.heartbeat,
        )
        camera_watchdog.start()
        camera_watchdog.join()

        if camera_watchdog.exception is not None:
            raise camera_watchdog.exception

        if not self.stop_event.is_set():
            raise RuntimeError(
                f"Camera watchdog for {self.config.name} exited unexpectedly"
            )
