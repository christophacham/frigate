"""Debug replay API endpoints."""

import asyncio
import logging
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from peewee import DoesNotExist
from pydantic import BaseModel, Field

from frigate.api.api_util import api_error, api_ok
from frigate.api.auth import require_role
from frigate.api.defs.tags import Tags
from frigate.jobs.debug_replay import (
    ExportDebugReplaySource,
    NoRecordingsError,
    RecordingDebugReplaySource,
    start_debug_replay_job,
)
from frigate.models import Export
from frigate.util.services import get_video_properties

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.app], dependencies=[Depends(require_role(["admin"]))])


class DebugReplayStartBody(BaseModel):
    """Request body for starting a debug replay session."""

    camera: str = Field(title="Source camera name")
    start_time: float = Field(title="Start timestamp")
    end_time: float = Field(title="End timestamp")


class DebugReplayStartFromExportBody(BaseModel):
    """Request body for starting a debug replay session from an export."""

    export_id: str = Field(title="Export id")


class DebugReplayStartResponse(BaseModel):
    """Response for starting a debug replay session."""

    success: bool
    replay_camera: str
    job_id: str


class DebugReplayStatusResponse(BaseModel):
    """Response for debug replay status.

    Returns only session-presence fields. Startup progress and error
    details flow through the job_state WebSocket topic via the
    debug_replay job (see frigate.jobs.debug_replay); the
    Replay page subscribes there with useJobStatus("debug_replay").
    """

    active: bool
    replay_camera: str | None = None
    source_camera: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    live_ready: bool = False


class DebugReplayStopResponse(BaseModel):
    """Response for stopping a debug replay session."""

    success: bool


async def _launch_replay_job(request: Request, source: Any) -> JSONResponse:
    """Start a debug replay job in a worker thread and map errors to HTTP responses."""
    replay_manager = request.app.replay_manager
    try:
        job_id = await asyncio.to_thread(
            start_debug_replay_job,
            source=source,
            frigate_config=request.app.frigate_config,
            config_publisher=request.app.config_publisher,
            replay_manager=replay_manager,
        )
    except RuntimeError:
        return api_error("A replay session is already active", 409)
    except NoRecordingsError:
        return api_error("No recordings found in the selected time range", 404)
    except ValueError:
        logger.exception("Rejected debug replay start request")
        return api_error("Invalid debug replay parameters", 400)

    return api_ok(
        status_code=202,
        replay_camera=replay_manager.replay_camera_name,
        job_id=job_id,
    )


@router.post(
    "/debug_replay/start",
    response_model=DebugReplayStartResponse,
    status_code=202,
    responses={
        400: {"description": "Invalid camera or time range"},
        404: {"description": "No recordings in the requested time range"},
        409: {"description": "A replay session is already active"},
    },
    summary="Start debug replay",
    description="Start a debug replay session from camera recordings. Returns "
    "immediately while clip generation runs as a background job; subscribe "
    "to the 'debug_replay' job_state WS topic to track progress.",
)
async def start_debug_replay(request: Request, body: DebugReplayStartBody):
    """Start a debug replay session asynchronously."""
    source = RecordingDebugReplaySource(
        source_camera=body.camera,
        start_ts=body.start_time,
        end_ts=body.end_time,
        internal_port=request.app.frigate_config.networking.listen.internal_port,
    )
    return await _launch_replay_job(request, source)


@router.post(
    "/debug_replay/start_from_export",
    response_model=DebugReplayStartResponse,
    status_code=202,
    responses={
        400: {"description": "Invalid export, time range, or no recordings"},
        404: {"description": "Export not found"},
        409: {"description": "A replay session is already active"},
    },
    summary="Start debug replay from an export",
    description="Start a debug replay session covering an existing export's "
    "time range. The end time is derived from the export's video duration.",
)
async def start_debug_replay_from_export(
    request: Request, body: DebugReplayStartFromExportBody
):
    """Start a debug replay session from an existing export."""
    try:
        export: Export = Export.get(Export.id == body.export_id)
    except DoesNotExist:
        return api_error("Export not found", 404)

    properties = await get_video_properties(
        request.app.frigate_config.ffmpeg, export.video_path, get_duration=True
    )
    duration = properties.get("duration", -1)
    if duration is None or duration <= 0:
        return api_error("Could not determine export duration", 400)

    source = ExportDebugReplaySource(export=export, duration=float(duration))
    return await _launch_replay_job(request, source)


@router.get(
    "/debug_replay/status",
    response_model=DebugReplayStatusResponse,
    summary="Get debug replay status",
    description="Get the status of the current debug replay session.",
)
def get_debug_replay_status(request: Request):
    """Get the current replay session status."""
    replay_manager = request.app.replay_manager
    live_ready = False
    replay_camera = replay_manager.replay_camera_name

    if replay_manager.active and replay_camera:
        frame_processor = request.app.detected_frames_processor
        frame = (
            frame_processor.get_current_frame(replay_camera)
            if frame_processor is not None
            else None
        )
        if frame is not None:
            frame_time = frame_processor.get_current_frame_time(replay_camera)
            camera_config = request.app.frigate_config.cameras.get(replay_camera)
            retry_interval = (
                float(camera_config.ffmpeg.retry_interval or 10)
                if camera_config is not None
                else 10.0
            )
            live_ready = datetime.now().timestamp() <= frame_time + retry_interval

    return DebugReplayStatusResponse(
        active=replay_manager.active,
        replay_camera=replay_camera,
        source_camera=replay_manager.source_camera,
        start_time=replay_manager.start_ts,
        end_time=replay_manager.end_ts,
        live_ready=live_ready,
    )


@router.post(
    "/debug_replay/stop",
    response_model=DebugReplayStopResponse,
    summary="Stop debug replay",
    description="Stop the active debug replay session and clean up all artifacts.",
)
async def stop_debug_replay(request: Request):
    """Stop the active replay session."""
    replay_manager = request.app.replay_manager
    if not replay_manager.active:
        return api_error("No active replay session", 400)

    try:
        await asyncio.to_thread(
            replay_manager.stop,
            frigate_config=request.app.frigate_config,
            config_publisher=request.app.config_publisher,
        )
    except (ValueError, RuntimeError, OSError) as e:
        logger.error("Error stopping replay: %s", e)
        return api_error("Failed to stop replay session due to an internal error.", 500)

    return DebugReplayStopResponse(success=True)
