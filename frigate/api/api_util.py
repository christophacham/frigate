"""Shared helpers for HTTP API routes."""

from typing import Any
from urllib.parse import unquote

from fastapi import Request
from fastapi.responses import JSONResponse
from peewee import Expression, fn
from pydantic import BaseModel

from frigate.models import Previews
from frigate.plus import PlusRateLimitError


class GenericResponse(BaseModel):
    success: bool
    message: str


def api_ok(
    message: str | None = None,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    """Return a standard JSON success response."""
    content: dict[str, Any] = {"success": True}
    if message is not None:
        content["message"] = message
    content.update(extra)
    return JSONResponse(content=content, status_code=status_code, headers=headers)


def api_error(
    message: str,
    status_code: int = 400,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    """Return a standard JSON error response."""
    content: dict[str, Any] = {"success": False, "message": message}
    content.update(extra)
    return JSONResponse(content=content, status_code=status_code, headers=headers)


def plus_rate_limited_response(err: PlusRateLimitError) -> JSONResponse:
    """Tell the client Frigate+ is rate limiting requests and how long to wait."""
    headers = (
        {"Retry-After": str(err.retry_after)} if err.retry_after is not None else None
    )
    return api_error(
        "Frigate+ is rate limiting requests, try again later",
        status_code=429,
        headers=headers,
        retry_after=err.retry_after,
    )


def filter_allowed_cameras(
    cameras: str | None,
    allowed_cameras: list[str],
    *,
    unquote_param: bool = False,
) -> list[str]:
    """Intersect a comma-separated camera filter string with allowed cameras."""
    if not cameras or cameras == "all":
        return list(allowed_cameras)
    raw = unquote(cameras) if unquote_param else cameras
    requested = set(raw.split(","))
    return list(requested.intersection(allowed_cameras))


def find_tracked_object(request: Request, event_id: str) -> tuple[Any, Any]:
    """Locate an in-progress tracked object and its CameraState by event ID."""
    processor = request.app.detected_frames_processor
    if not processor:
        return None, None
    for camera_state in processor.get_camera_states():
        tracked_obj = camera_state.tracked_objects.get(event_id)
        if tracked_obj is not None:
            return camera_state, tracked_obj
    return None, None


def sqlite_local_strftime(column: Any, fmt: str, hour_mod: str, min_mod: str) -> Any:
    """Format a Unix-epoch SQLite column after applying hour/minute offset modifiers."""
    return fn.strftime(fmt, fn.datetime(column, "unixepoch", hour_mod, min_mod))


def preview_overlap(start_ts: float, end_ts: float) -> Expression:
    """Return a Peewee predicate matching preview rows overlapping [start_ts, end_ts]."""
    return (
        Previews.start_time.between(start_ts, end_ts)
        | Previews.end_time.between(start_ts, end_ts)
        | ((start_ts > Previews.start_time) & (end_ts < Previews.end_time))
    )
