"""Preview APIs."""

import bisect
import os
import threading

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from frigate.api.api_util import api_error, preview_overlap
from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    require_camera_access,
)
from frigate.api.defs.tags import Tags
from frigate.const import BASE_DIR, CACHE_DIR, PREVIEW_FRAME_TYPE
from frigate.models import Previews
from frigate.output.preview import is_camera_preview_frame
from frigate.util.time import hour_to_utc_range

router = APIRouter(tags=[Tags.preview])


class PreviewModel(BaseModel):
    """Model representing a single preview clip."""

    camera: str = Field(description="Camera name for this preview")
    src: str = Field(description="Path to the preview video file")
    type: str = Field(description="MIME type of the preview video (video/mp4)")
    start: float = Field(description="Unix timestamp when the preview starts")
    end: float = Field(description="Unix timestamp when the preview ends")


PreviewsResponse = list[PreviewModel]
PreviewFramesResponse = list[str]


@router.get(
    "/preview/{camera_name}/start/{start_ts}/end/{end_ts}",
    response_model=PreviewsResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get preview clips for time range",
    description="""Gets all preview clips for a specified camera and time range.
    Returns a list of preview video clips that overlap with the requested time period,
    ordered by start time. Use camera_name='all' to get previews from all cameras.
    Returns an error if no previews are found.""",
)
def preview_ts(
    camera_name: str,
    start_ts: float,
    end_ts: float,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Get all mp4 previews relevant for time period."""
    if camera_name != "all":
        if camera_name not in allowed_cameras:
            raise HTTPException(status_code=403, detail="Access denied for camera")
        camera_list = [camera_name]
    else:
        camera_list = allowed_cameras

    if not camera_list:
        return api_error("No previews found.", 404)

    rows = (
        Previews.select(
            Previews.camera, Previews.path, Previews.start_time, Previews.end_time
        )
        .where(preview_overlap(start_ts, end_ts))
        .where(Previews.camera << camera_list)
        .order_by(Previews.start_time.asc())
        .dicts()
        .iterator()
    )
    clips = [
        {
            "camera": p["camera"],
            "src": p["path"].replace(BASE_DIR, ""),
            "type": "video/mp4",
            "start": p["start_time"],
            "end": p["end_time"],
        }
        for p in rows
    ]
    if not clips:
        return api_error("No previews found.", 404)
    return JSONResponse(content=clips, status_code=200)


@router.get(
    "/preview/{year_month}/{day}/{hour}/{camera_name}/{tz_name}",
    response_model=PreviewsResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get preview clips for specific hour",
    description="""Gets all preview clips for a specific hour in a given timezone.
    Converts the provided date/time from the specified timezone to UTC and retrieves
    all preview clips for that hour. Use camera_name='all' to get previews from all cameras.
    The tz_name should be a timezone like 'America/New_York' (use commas instead of slashes).""",
)
def preview_hour(
    year_month: str,
    day: int,
    hour: int,
    camera_name: str,
    tz_name: str,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Get all mp4 previews relevant for time period given the timezone"""
    start_ts, end_ts = hour_to_utc_range(year_month, day, hour, tz_name)
    return preview_ts(camera_name, start_ts, end_ts, allowed_cameras)


_preview_listing_lock = threading.Lock()
_preview_listing_cache: tuple[float, list[str]] = (-1.0, [])


def _get_preview_frame_listing(preview_dir: str) -> list[str]:
    global _preview_listing_cache
    mtime = os.stat(preview_dir).st_mtime
    cached_mtime, files = _preview_listing_cache
    if mtime == cached_mtime:
        return files

    with _preview_listing_lock:
        cached_mtime, files = _preview_listing_cache
        if mtime == cached_mtime:
            return files
        files = sorted(entry.name for entry in os.scandir(preview_dir))
        _preview_listing_cache = (mtime, files)
        return files


@router.get(
    "/preview/{camera_name}/start/{start_ts}/end/{end_ts}/frames",
    response_model=PreviewFramesResponse,
    dependencies=[Depends(require_camera_access)],
    summary="Get cached preview frame filenames",
    description="""Gets a list of cached preview frame filenames for a specific camera and time range.
    Returns an array of filenames for preview frames that fall within the specified time period,
    sorted in chronological order. These are individual frame images cached for quick preview display.""",
)
def get_preview_frames_from_cache(camera_name: str, start_ts: float, end_ts: float):
    """Get list of cached preview frames"""
    preview_dir = os.path.join(CACHE_DIR, "preview_frames")
    prefix = f"preview_{camera_name}-"
    files = _get_preview_frame_listing(preview_dir)
    left = bisect.bisect_left(files, f"{prefix}{start_ts}.{PREVIEW_FRAME_TYPE}")
    right = bisect.bisect_right(files, f"{prefix}{end_ts}.{PREVIEW_FRAME_TYPE}")
    return JSONResponse(
        content=[
            f for f in files[left:right] if is_camera_preview_frame(f, camera_name)
        ],
        status_code=200,
    )
