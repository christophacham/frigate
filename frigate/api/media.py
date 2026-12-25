"""Live frame, MJPEG, region grid, and recording clip/snapshot media APIs."""

import asyncio
import logging
import math
import os
import subprocess as sp
import tempfile
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path as FilePath
from typing import IO, Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Path, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pathvalidate import sanitize_filename
from peewee import DoesNotExist

from frigate.api import media_event, media_preview, media_vod
from frigate.api.api_util import api_error, api_ok, plus_rate_limited_response
from frigate.api.auth import require_camera_access, require_role
from frigate.api.defs.query.media_query_parameters import (
    Extension,
    MediaLatestFrameQueryParams,
    MediaMjpegFeedQueryParams,
)
from frigate.api.defs.tags import Tags
from frigate.api.media_vod import _vod_response as _vod_response
from frigate.const import CACHE_DIR, INSTALL_DIR, STREAM_TYPE_MAIN, STREAM_TYPE_SUB
from frigate.models import Recordings, Regions
from frigate.output.preview import get_most_recent_preview_frame
from frigate.plus import PlusRateLimitError
from frigate.track.object_processing import TrackedObjectProcessor
from frigate.util.ffmpeg import terminate_ffmpeg_stream
from frigate.util.image import (
    get_image_from_recording,
    get_image_quality_params,
    read_image,
)
from frigate.util.object import create_empty_regions_grid
from frigate.util.recording_coverage import recording_overlap

logger = logging.getLogger(__name__)

CLIP_STDERR_LOG_BYTES = 8192
CLIP_FFMPEG_EXIT_TIMEOUT = 10

_GRID_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
}

router = APIRouter(tags=[Tags.media])


def _get_recording_at(
    camera_name: str, frame_time: float, *, retry_ceil: bool = False
) -> tuple[Recordings | None, float]:
    def query(ts: float) -> Recordings:
        return (
            Recordings.select(Recordings.path, Recordings.start_time)
            .where(recording_overlap(ts, ts))
            .where(Recordings.camera == camera_name)
            .order_by(Recordings.stream_type.asc(), Recordings.start_time.desc())
            .limit(1)
            .get()
        )

    try:
        return query(frame_time), frame_time
    except DoesNotExist:
        if not retry_ceil:
            return None, frame_time
        rounded = math.ceil(frame_time)
        try:
            return query(rounded), rounded
        except DoesNotExist:
            return None, rounded


@router.get(
    "/{camera_name}",
    dependencies=[Depends(require_camera_access)],
    description=(
        "An MJPEG stream of the camera's latest processed frame, intended for debugging only. "
        "Every frame of every open stream is color converted, annotated, resized, and JPEG "
        "encoded in Frigate's main process, which adds load to the system and can slow down "
        "Frigate's processing. It is strictly not recommended to view this stream "
        "continuously, such as on a dashboard. For live viewing, use a go2rtc restream "
        "instead. The frame rate and resolution can be raised with the fps and height "
        "parameters, for example ?fps=10&height=1080, at the cost of additional load."
    ),
)
async def mjpeg_feed(
    request: Request,
    camera_name: str,
    params: MediaMjpegFeedQueryParams = Depends(),
):
    if camera_name not in request.app.frigate_config.cameras:
        return api_error("Camera not found", 404)

    draw_options = {
        "bounding_boxes": params.bbox,
        "timestamp": params.timestamp,
        "zones": params.zones,
        "mask": params.mask,
        "motion_boxes": params.motion,
        "regions": params.regions,
    }
    return StreamingResponse(
        imagestream(
            request.app.detected_frames_processor,
            camera_name,
            params.fps,
            params.height,
            draw_options,
        ),
        media_type="multipart/x-mixed-replace;boundary=frame",
    )


def imagestream(
    detected_frames_processor: TrackedObjectProcessor,
    camera_name: str,
    fps: int,
    height: int,
    draw_options: dict[str, Any],
):
    while True:
        time.sleep(1 / fps)
        frame = detected_frames_processor.get_current_frame(camera_name, draw_options)
        if frame is None:
            frame = np.zeros((360, 640, 3), np.uint8)

        frame_height = min(height, frame.shape[0])
        width = int(frame_height * frame.shape[1] / frame.shape[0])
        frame = cv2.resize(
            frame, dsize=(width, frame_height), interpolation=cv2.INTER_LINEAR
        )
        _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + bytearray(jpg.tobytes()) + b"\r\n\r\n"
        )


@router.get("/{camera_name}/ptz/info", dependencies=[Depends(require_camera_access)])
async def camera_ptz_info(request: Request, camera_name: str):
    if camera_name not in request.app.frigate_config.cameras:
        return api_error("Camera not found", 404)

    future = asyncio.run_coroutine_threadsafe(
        request.app.onvif.get_camera_info(camera_name), request.app.onvif.loop
    )
    return JSONResponse(content=await asyncio.wrap_future(future))


@router.get(
    "/{camera_name}/latest.{extension}",
    dependencies=[Depends(require_camera_access)],
    description="Returns the latest frame from the specified camera in the requested format (jpg, png, webp). Falls back to preview frames if the camera is offline.",
)
async def latest_frame(
    request: Request,
    camera_name: str,
    extension: Extension,
    params: MediaLatestFrameQueryParams = Depends(),
):
    frame_processor: TrackedObjectProcessor = request.app.detected_frames_processor
    camera_config = request.app.frigate_config.cameras.get(camera_name)
    is_offline = False

    if camera_config is not None:
        draw_options = {
            "bounding_boxes": params.bbox,
            "timestamp": params.timestamp,
            "zones": params.zones,
            "mask": params.mask,
            "motion_boxes": params.motion,
            "paths": params.paths,
            "regions": params.regions,
        }
        frame = frame_processor.get_current_frame(camera_name, draw_options)
        retry_interval = float(camera_config.ffmpeg.retry_interval or 10)
        last_frame_time = frame_processor.get_current_frame_time(camera_name)

        if (
            frame is None
            or datetime.now().timestamp() > last_frame_time + retry_interval
        ):
            preview_path = get_most_recent_preview_frame(
                camera_name, before=last_frame_time
            )
            if preview_path:
                frame = read_image(preview_path, cv2.IMREAD_UNCHANGED)
                if frame is not None:
                    is_offline = True

            if frame is None or not is_offline:
                if request.app.camera_error_image is None:
                    error_path = os.path.join(
                        INSTALL_DIR, "frigate/images/camera-error.jpg"
                    )
                    if os.path.isfile(error_path):
                        request.app.camera_error_image = cv2.imread(
                            error_path, cv2.IMREAD_UNCHANGED
                        )
                frame = request.app.camera_error_image
    elif (
        camera_name == "birdseye"
        and request.app.frigate_config.birdseye.enabled
        and request.app.frigate_config.birdseye.restream
    ):
        frame = frame_processor.get_current_frame(camera_name)
        if frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
    else:
        return api_error("Camera not found", 404)

    if frame is None:
        return api_error("Unable to get valid frame", 500)

    height = min(params.height or frame.shape[0], frame.shape[0])
    width = int(height * frame.shape[1] / frame.shape[0])
    if height < 1 or width < 1:
        return JSONResponse(
            content=f"Invalid height / width requested :: {height} / {width}",
            status_code=400,
        )

    frame = cv2.resize(frame, dsize=(width, height), interpolation=cv2.INTER_AREA)
    quality_params = get_image_quality_params(extension.value, params.quality)
    _, img = cv2.imencode(f".{extension.value}", frame, quality_params)

    headers = {
        "Cache-Control": "no-store" if not params.store else "private, max-age=60",
    }
    if is_offline:
        headers["X-Frigate-Offline"] = "true"
    return Response(
        content=img.tobytes(), media_type=extension.get_mime_type(), headers=headers
    )


@router.get(
    "/{camera_name}/recordings/{frame_time}/snapshot.{format}",
    dependencies=[Depends(require_camera_access)],
)
async def get_snapshot_from_recording(
    request: Request,
    camera_name: str,
    frame_time: float,
    format: str = Path(json_schema_extra={"enum": ["png", "jpg"]}),
    height: int = None,
):
    if camera_name not in request.app.frigate_config.cameras:
        return api_error("Camera not found", 404)

    recording, resolved_time = _get_recording_at(
        camera_name, frame_time, retry_ceil=True
    )
    if recording is None:
        return api_error(f"Recording not found at {resolved_time}", 404)

    codec = "png" if format == "png" else "mjpeg"
    mime_type = "png" if format == "png" else "jpeg"
    image_data = await asyncio.to_thread(
        get_image_from_recording,
        request.app.frigate_config.ffmpeg,
        recording.path,
        resolved_time - recording.start_time,
        codec,
        height,
    )
    if not image_data:
        return api_error(f"Unable to parse frame at time {resolved_time}", 404)
    return Response(image_data, headers={"Content-Type": f"image/{mime_type}"})


@router.post(
    "/{camera_name}/plus/{frame_time}", dependencies=[Depends(require_role(["admin"]))]
)
async def submit_recording_snapshot_to_plus(
    request: Request, camera_name: str, frame_time: str
):
    if camera_name not in request.app.frigate_config.cameras:
        return api_error("Camera not found", 404)

    ts = float(frame_time)
    recording, _ = _get_recording_at(camera_name, ts)
    if recording is None:
        return api_error(f"Recording not found at {ts}", 404)

    image_data = await asyncio.to_thread(
        get_image_from_recording,
        request.app.frigate_config.ffmpeg,
        recording.path,
        ts - recording.start_time,
        "png",
    )
    if not image_data:
        return api_error(f"Unable to parse frame at time {ts}", 404)

    nd = cv2.imdecode(np.frombuffer(image_data, dtype=np.int8), cv2.IMREAD_COLOR)
    try:
        await asyncio.to_thread(
            request.app.frigate_config.plus_api.upload_image, nd, camera_name
        )
    except PlusRateLimitError as err:
        return plus_rate_limited_response(err)
    return api_ok("Successfully submitted image.")


def _read_stderr_tail(stderr_file: IO[bytes]) -> str:
    stderr_file.seek(0, os.SEEK_END)
    stderr_file.seek(max(0, stderr_file.tell() - CLIP_STDERR_LOG_BYTES))
    return stderr_file.read().decode("utf-8", "replace")


def _run_clip_download(ffmpeg_cmd: list[str], file_path: str) -> Iterator[bytes]:
    """Stream an ffmpeg concat remux to the client, always cleaning up after it."""
    stderr_file = None
    ffmpeg = None
    try:
        stderr_file = tempfile.TemporaryFile()
        ffmpeg = sp.Popen(ffmpeg_cmd, stdout=sp.PIPE, stderr=stderr_file)
        while data := ffmpeg.stdout.read(8192):
            yield data
        try:
            ffmpeg.wait(timeout=CLIP_FFMPEG_EXIT_TIMEOUT)
        except sp.TimeoutExpired:
            pass
    finally:
        if ffmpeg is not None:
            exit_code = ffmpeg.poll()
            terminate_ffmpeg_stream(ffmpeg)
            if exit_code:
                logger.error(
                    "Failed to generate clip, ffmpeg logs: %s",
                    _read_stderr_tail(stderr_file),
                )
        if stderr_file is not None:
            stderr_file.close()
        FilePath(file_path).unlink(missing_ok=True)


@router.get(
    "/{camera_name}/start/{start_ts}/end/{end_ts}/clip.mp4",
    dependencies=[Depends(require_camera_access)],
    description="For iOS devices, use the master.m3u8 HLS link instead of clip.mp4. Safari does not reliably process progressive mp4 files.",
)
async def recording_clip(
    request: Request,
    camera_name: str,
    start_ts: float,
    end_ts: float,
):
    def fetch_clips(stream_type: str) -> list[Recordings]:
        return list(
            Recordings.select(
                Recordings.path, Recordings.start_time, Recordings.end_time
            )
            .where(recording_overlap(start_ts, end_ts))
            .where(
                Recordings.camera == camera_name,
                Recordings.stream_type == stream_type,
            )
            .order_by(Recordings.start_time.asc())
        )

    clips = fetch_clips(STREAM_TYPE_MAIN) or fetch_clips(STREAM_TYPE_SUB)
    if not clips:
        return api_error("No recordings found for the specified time range")

    file_name = sanitize_filename(
        f"playlist_{camera_name}_{start_ts}-{end_ts}_{os.urandom(4).hex()}.txt"
    )
    if len(file_name) > 1000:
        return api_error("Filename exceeded max length of 1000", 403)

    file_path = os.path.join(CACHE_DIR, file_name)
    with open(file_path, "w") as file:
        for clip in clips:
            file.write(f"file '{clip.path}'\n")
            if clip.start_time < start_ts:
                file.write(f"inpoint {int(start_ts - clip.start_time)}\n")
            if clip.end_time > end_ts:
                file.write(f"outpoint {int(end_ts - clip.start_time)}\n")

    ffmpeg_cmd = [
        request.app.frigate_config.ffmpeg.ffmpeg_path,
        "-hide_banner",
        "-y",
        "-protocol_whitelist",
        "pipe,file",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        file_path,
        "-c",
        "copy",
        "-movflags",
        "frag_keyframe+empty_moov",
        "-f",
        "mp4",
        "pipe:",
    ]
    return StreamingResponse(
        _run_clip_download(ffmpeg_cmd, file_path), media_type="video/mp4"
    )


router.routes.extend(media_vod.router.routes)
router.routes.extend(media_event.router.routes[:2])


@router.get("/{camera_name}/grid.jpg", dependencies=[Depends(require_camera_access)])
def grid_snapshot(
    request: Request, camera_name: str, color: str = "green", font_scale: float = 0.5
):
    camera_cfg = request.app.frigate_config.cameras.get(camera_name)
    if camera_cfg is None:
        return api_error("Camera not found", 404)

    frame_processor: TrackedObjectProcessor = request.app.detected_frames_processor
    frame = frame_processor.get_current_frame(camera_name, {})
    retry_interval = float(camera_cfg.ffmpeg.retry_interval or 10)
    if frame is None or datetime.now().timestamp() > (
        frame_processor.get_current_frame_time(camera_name) + retry_interval
    ):
        return api_error("Unable to get valid frame", 500)

    try:
        grid = (
            Regions.select(Regions.grid).where(Regions.camera == camera_name).get().grid
        )
    except DoesNotExist:
        return api_error("Unable to get region grid", 500)

    draw_color = _GRID_COLORS.get(color.lower(), (0, 255, 0))
    grid_size = len(grid)
    grid_coef = 1.0 / grid_size
    width, height = camera_cfg.detect.width, camera_cfg.detect.height

    for x in range(grid_size):
        for y in range(grid_size):
            cell = grid[x][y]
            if not cell["sizes"]:
                continue
            cv2.rectangle(
                frame,
                (int(x * grid_coef * width), int(y * grid_coef * height)),
                (int((x + 1) * grid_coef * width), int((y + 1) * grid_coef * height)),
                draw_color,
                2,
            )
            labels = (
                (0.02, f"#: {len(cell['sizes'])}"),
                (0.05, f"std: {round(cell['std_dev'] * width, 2)}"),
                (0.08, f"avg: {round(cell['mean'] * width, 2)}"),
            )
            for y_off, text in labels:
                cv2.putText(
                    frame,
                    text,
                    (
                        int(x * grid_coef * width + 10),
                        int((y * grid_coef + y_off) * height),
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=font_scale,
                    color=draw_color,
                    thickness=2,
                )

    _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return Response(
        jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"}
    )


@router.delete(
    "/{camera_name}/region_grid", dependencies=[Depends(require_role(["admin"]))]
)
def clear_region_grid(request: Request, camera_name: str):
    """Clear the region grid for a camera."""
    if camera_name not in request.app.frigate_config.cameras:
        return api_error("Camera not found", 404)

    region = {
        Regions.camera: camera_name,
        Regions.grid: create_empty_regions_grid(),
        Regions.last_update: datetime.now().timestamp(),
    }
    Regions.insert(region).on_conflict(
        conflict_target=[Regions.camera], update=region
    ).execute()
    return api_ok("Region grid cleared")


router.routes.extend(media_event.router.routes[2:])
router.routes.extend(media_preview.router.routes)
router.routes.extend(media_event.label_router.routes)
