"""Handle outputting raw frigate frames"""

import datetime
import logging
import os
import queue
import shutil
import threading
from collections.abc import Callable
from multiprocessing.synchronize import Event as MpEvent
from wsgiref.simple_server import make_server

import cv2
from ws4py.server.wsgirefserver import (
    WebSocketWSGIHandler,
    WebSocketWSGIRequestHandler,
    WSGIServer,
)

from frigate.comms.config_updater import ConfigSubscriber
from frigate.comms.detections_updater import DetectionSubscriber, DetectionTypeEnum
from frigate.comms.ws import OriginCheckedWebSocketApplication, WebSocket
from frigate.config import AuthConfig, FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.const import (
    CACHE_DIR,
    CLIPS_DIR,
    PROCESS_PRIORITY_MED,
    REPLAY_CAMERA_PREFIX,
)
from frigate.output.birdseye import Birdseye
from frigate.output.camera import JsmpegCamera
from frigate.output.preview import PreviewRecorder
from frigate.output.ws_auth import ws_has_camera_access
from frigate.util.image import SharedMemoryFrameManager
from frigate.util.process import FrigateProcess

logger = logging.getLogger(__name__)


def check_disabled_camera_update(
    config: FrigateConfig,
    birdseye: Birdseye | None,
    previews: dict[str, PreviewRecorder],
    write_times: dict[str, float],
    io_submit: Callable[[Callable[[], None]], None] | None = None,
) -> None:
    """Check if camera is disabled / offline and needs an update."""
    now = datetime.datetime.now().timestamp()
    has_enabled_camera = False

    for camera, last_update in write_times.items():
        offline_time = now - last_update
        camera_config = config.cameras.get(camera)

        if camera_config is None:
            continue

        if camera_config.enabled:
            has_enabled_camera = True
        else:
            # flag camera as offline when it is disabled
            previews[camera].flag_offline(now, io_submit=io_submit)

        if birdseye and 1 < offline_time < 10:
            # Clear the tile directly instead of allocating a full offline frame.
            birdseye.write_data(camera, [], [], now, None)

    if not has_enabled_camera and birdseye:
        birdseye.all_cameras_disabled()


class OutputProcess(FrigateProcess):
    def __init__(self, config: FrigateConfig, stop_event: MpEvent) -> None:
        super().__init__(
            stop_event, PROCESS_PRIORITY_MED, name="frigate.output", daemon=True
        )
        self.config = config

    def is_debug_replay_camera(self, camera: str) -> bool:
        return camera.startswith(REPLAY_CAMERA_PREFIX)

    def add_camera(
        self,
        camera: str,
        websocket_server: WSGIServer,
        jsmpeg_cameras: dict[str, JsmpegCamera],
        preview_recorders: dict[str, PreviewRecorder],
        preview_write_times: dict[str, float],
        birdseye: Birdseye | None,
    ) -> None:
        camera_config = self.config.cameras[camera]
        jsmpeg_cameras[camera] = JsmpegCamera(
            camera_config, self.config, self.stop_event, websocket_server
        )
        preview_recorders[camera] = PreviewRecorder(camera_config)
        preview_write_times[camera] = 0

        if (
            birdseye is not None
            and self.config.birdseye.enabled
            and camera_config.birdseye.enabled
        ):
            birdseye.add_camera(camera)

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        # birdseye resizes are small, and OpenCV's per-core thread pool burns
        # ~3x the CPU of running them inline
        cv2.setNumThreads(1)

        frame_manager = SharedMemoryFrameManager()

        # start a websocket server on 8082
        WebSocketWSGIHandler.http_version = "1.1"
        websocket_server = make_server(
            "127.0.0.1",
            8082,
            server_class=WSGIServer,
            handler_class=WebSocketWSGIRequestHandler,
            app=OriginCheckedWebSocketApplication(handler_cls=WebSocket),
        )
        websocket_server.initialize_websockets_manager()
        websocket_thread = threading.Thread(target=websocket_server.serve_forever)

        detection_subscriber = DetectionSubscriber(DetectionTypeEnum.video.value)
        config_subscriber = CameraConfigUpdateSubscriber(
            self.config,
            self.config.cameras,
            [
                CameraConfigUpdateEnum.add,
                CameraConfigUpdateEnum.birdseye,
                CameraConfigUpdateEnum.enabled,
                CameraConfigUpdateEnum.record,
                CameraConfigUpdateEnum.remove,
            ],
        )
        birdseye_config_subscriber = ConfigSubscriber("config/birdseye", exact=True)
        auth_config_subscriber = ConfigSubscriber("config/auth", exact=True)

        jsmpeg_cameras: dict[str, JsmpegCamera] = {}
        birdseye: Birdseye | None = None
        preview_recorders: dict[str, PreviewRecorder] = {}
        preview_write_times: dict[str, float] = {}
        failed_frame_requests: dict[str, int] = {}
        last_disabled_cam_check = datetime.datetime.now().timestamp()

        move_preview_frames("cache")

        for camera, cam_config in self.config.cameras.items():
            if not cam_config.enabled_in_config or self.is_debug_replay_camera(camera):
                continue

            self.add_camera(
                camera,
                websocket_server,
                jsmpeg_cameras,
                preview_recorders,
                preview_write_times,
                birdseye,
            )

        if self.config.birdseye.enabled:
            birdseye = Birdseye(self.config, self.stop_event, websocket_server)

        preview_io_queue: queue.Queue[Callable[[], None] | None] = queue.Queue()

        def _preview_io_loop() -> None:
            while True:
                task = preview_io_queue.get()
                if task is None:
                    break
                try:
                    task()
                except Exception:
                    logger.exception("Error in output preview I/O worker")

        preview_io_worker = threading.Thread(
            target=_preview_io_loop,
            name="output_preview_io",
            daemon=True,
        )
        preview_io_worker.start()

        websocket_thread.start()

        while not self.stop_event.is_set():
            update_topic, birdseye_config = (
                birdseye_config_subscriber.check_for_update()
            )

            if update_topic is not None and birdseye_config is not None:
                # only the global-only fields are applied here; the per-camera
                # enabled and mode arrive on config/cameras/<name>/birdseye,
                # already resolved against yaml by the config parse
                self.config.birdseye = birdseye_config
                logger.debug("Applied dynamic birdseye config update")

            # user endpoints publish None on this topic and role edits an AuthConfig
            while True:
                auth_topic, auth_config = auth_config_subscriber.check_for_update()
                if auth_topic is None:
                    break
                if isinstance(auth_config, AuthConfig):
                    self.config.auth = auth_config
                    logger.debug("Applied dynamic auth config update")

            # drain review updates every iteration, not just when birdseye is
            # being consumed, so a dropped end never strands a camera
            if birdseye is not None:
                birdseye.check_review_updates()

            # check if there is an updated config
            updates = config_subscriber.check_for_updates()

            if CameraConfigUpdateEnum.add in updates:
                for camera in updates["add"]:
                    if not self.is_debug_replay_camera(camera):
                        self.add_camera(
                            camera,
                            websocket_server,
                            jsmpeg_cameras,
                            preview_recorders,
                            preview_write_times,
                            birdseye,
                        )

            if CameraConfigUpdateEnum.remove in updates:
                for camera in updates["remove"]:
                    if birdseye is not None:
                        birdseye.remove_camera(camera)
                    frame_manager.close_camera(camera)

            _result = detection_subscriber.check_for_update(timeout=1)
            if _result is None:
                continue
            (topic, data) = _result
            now = datetime.datetime.now().timestamp()

            if now - last_disabled_cam_check > 5:
                # check disabled cameras every 5 seconds
                last_disabled_cam_check = now
                check_disabled_camera_update(
                    self.config,
                    birdseye,
                    preview_recorders,
                    preview_write_times,
                    io_submit=preview_io_queue.put,
                )

            if not topic or data is None:
                continue

            (
                camera,
                frame_name,
                frame_time,
                current_tracked_objects,
                motion_boxes,
                _,
            ) = data

            if (
                camera not in self.config.cameras
                or not self.config.cameras[camera].enabled
                or self.is_debug_replay_camera(camera)
            ):
                continue

            preview_recorder = preview_recorders[camera]
            needs_preview = preview_recorder.needs_frame(
                current_tracked_objects, motion_boxes, frame_time
            )

            manager = websocket_server.manager
            with manager.lock:
                websockets = list(manager.websockets.values())

            needs_jsmpeg = any(
                not ws.terminated
                and ws.environ["PATH_INFO"].endswith(camera)
                and ws_has_camera_access(ws, camera, self.config)
                for ws in websockets
            )
            needs_birdseye = (
                self.config.birdseye.enabled
                and birdseye is not None
                and (
                    self.config.birdseye.restream
                    or any(
                        not ws.terminated
                        and ws.environ["PATH_INFO"].endswith("birdseye")
                        and ws_has_camera_access(ws, "birdseye", self.config)
                        for ws in websockets
                    )
                )
            )

            if not (needs_preview or needs_jsmpeg or needs_birdseye):
                preview_recorder.offline = False
                preview_write_times[camera] = frame_time
                continue

            frame = frame_manager.get_pinned(
                frame_name, self.config.cameras[camera].frame_shape_yuv, frame_time
            )

            if frame is None:
                logger.debug(f"Failed to get frame {frame_name} from SHM")
                failed_frame_requests[camera] = failed_frame_requests.get(camera, 0) + 1

                if (
                    failed_frame_requests[camera]
                    > self.config.cameras[camera].detect.fps
                ):
                    logger.warning(
                        f"Failed to retrieve many frames for {camera} from SHM, consider increasing SHM size if this continues."
                    )

                continue
            else:
                failed_frame_requests[camera] = 0

            # send frames for low fps recording
            if needs_preview:
                preview_recorder.write_data(
                    current_tracked_objects,
                    motion_boxes,
                    frame_time,
                    frame,
                    io_submit=preview_io_queue.put,
                )
            else:
                preview_recorder.offline = False
            preview_write_times[camera] = frame_time

            # send camera frame to ffmpeg process if websockets are connected
            if needs_jsmpeg:
                # write to the converter for the camera if clients are listening to the specific camera
                jsmpeg_cameras[camera].write_frame(frame.tobytes())

            # send output data to birdseye if websocket is connected or restreaming
            if needs_birdseye and birdseye is not None:
                birdseye.write_data(
                    camera,
                    current_tracked_objects,
                    motion_boxes,
                    frame_time,
                    frame,
                )

        preview_io_queue.put(None)
        preview_io_worker.join(timeout=10)
        move_preview_frames("clips")

        while True:
            _cleanup_result = detection_subscriber.check_for_update(timeout=0)
            if _cleanup_result is None:
                break
            (topic, data) = _cleanup_result

            if not topic or data is None:
                break

        detection_subscriber.stop()

        for jsmpeg in jsmpeg_cameras.values():
            jsmpeg.stop()

        for preview in preview_recorders.values():
            preview.stop()

        if birdseye is not None:
            birdseye.stop()

        config_subscriber.stop()
        birdseye_config_subscriber.stop()
        auth_config_subscriber.stop()
        websocket_server.manager.close_all()
        websocket_server.manager.stop()
        websocket_server.manager.join()
        websocket_server.shutdown()
        websocket_thread.join()
        logger.info("exiting output process...")


def move_preview_frames(loc: str) -> None:
    preview_holdover = os.path.join(CLIPS_DIR, "preview_restart_cache")
    preview_cache = os.path.join(CACHE_DIR, "preview_frames")

    if loc == "clips":
        src = preview_cache
        dst = preview_holdover
    elif loc == "cache":
        src = preview_holdover
        dst = preview_cache
    else:
        return

    try:
        if not os.path.exists(src):
            return

        shutil.move(src, dst)

    except PermissionError:
        logger.error(
            "Insufficient permissions while moving preview restart cache from %s to %s",
            src,
            dst,
        )
    except OSError:
        logger.error(
            "Failed to move preview restart cache from %s to %s",
            src,
            dst,
        )
