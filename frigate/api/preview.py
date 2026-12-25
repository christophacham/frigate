"""Preview apis."""

import bisect
import logging
import math
import os
import struct
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse

from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    require_camera_access,
)
from frigate.api.defs.response.preview_response import (
    PreviewFramesResponse,
    PreviewsResponse,
)
from frigate.api.defs.tags import Tags
from frigate.const import BASE_DIR, CACHE_DIR, PREVIEW_FRAME_TYPE
from frigate.models import Previews
from frigate.output.preview import is_camera_preview_frame
from frigate.util.time import get_normalized_tz_name

logger = logging.getLogger(__name__)


router = APIRouter(tags=[Tags.preview])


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
        return JSONResponse(
            content={"success": False, "message": "No previews found."},
            status_code=404,
        )

    previews = (
        Previews.select(
            Previews.camera,
            Previews.path,
            Previews.duration,
            Previews.start_time,
            Previews.end_time,
        )
        .where(
            Previews.start_time.between(start_ts, end_ts)
            | Previews.end_time.between(start_ts, end_ts)
            | ((start_ts > Previews.start_time) & (end_ts < Previews.end_time))
        )
        .where(Previews.camera << camera_list)
        .order_by(Previews.start_time.asc())
        .dicts()
        .iterator()
    )

    clips = []

    preview: Previews
    for preview in previews:
        clips.append(
            {
                "camera": preview["camera"],
                "src": preview["path"].replace(BASE_DIR, ""),
                "type": "video/mp4",
                "start": preview["start_time"],
                "end": preview["end_time"],
            }
        )

    if not clips:
        return JSONResponse(
            content={
                "success": False,
                "message": "No previews found.",
            },
            status_code=404,
        )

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
    parts = year_month.split("-")
    start_date = (
        datetime(int(parts[0]), int(parts[1]), int(day), int(hour), tzinfo=UTC)
        - datetime.now(
            ZoneInfo(get_normalized_tz_name(tz_name.replace(",", "/")))
        ).utcoffset()
    )
    end_date = start_date + timedelta(hours=1) - timedelta(milliseconds=1)
    start_ts = start_date.timestamp()
    end_ts = end_date.timestamp()

    return preview_ts(camera_name, start_ts, end_ts, allowed_cameras)


# cache one sorted listing of the shared preview_frames dir
_preview_listing_lock = threading.Lock()
_preview_listing_cache: tuple[float, list[str]] = (-1.0, [])


def _get_preview_frame_listing(preview_dir: str) -> list[str]:
    """Return the sorted preview_frames listing, cached until the dir changes."""
    global _preview_listing_cache

    # mtime bumps when a frame is added or removed, invalidating the cache
    mtime = os.stat(preview_dir).st_mtime
    cached_mtime, files = _preview_listing_cache
    if mtime == cached_mtime:
        return files

    with _preview_listing_lock:
        # another thread may have refreshed the cache while we waited
        cached_mtime, files = _preview_listing_cache
        if mtime == cached_mtime:
            return files

        files = sorted(entry.name for entry in os.scandir(preview_dir))
        _preview_listing_cache = (mtime, files)
        return files


def _select_preview_frames(
    camera_name: str, start_ts: float, end_ts: float
) -> tuple[str, list[str]]:
    """Return (preview_dir, selected_filenames) for a camera and time range."""
    preview_dir = os.path.join(CACHE_DIR, "preview_frames")
    file_start = f"preview_{camera_name}-"
    start_file = f"{file_start}{start_ts}.{PREVIEW_FRAME_TYPE}"
    end_file = f"{file_start}{end_ts}.{PREVIEW_FRAME_TYPE}"

    files = _get_preview_frame_listing(preview_dir)

    # a camera's frames form a contiguous slice of the sorted listing;
    # bisect locates it without scanning the whole directory
    left = bisect.bisect_left(files, start_file)
    right = bisect.bisect_right(files, end_file)
    selected_previews = [
        file for file in files[left:right] if is_camera_preview_frame(file, camera_name)
    ]
    return preview_dir, selected_previews


_FRAME_PACK_MAGIC = b"FPK1"
_FRAME_PACK_FLUSH_BYTES = 64 * 1024


def _stream_frame_pack(preview_dir: str, filenames: list[str]) -> Iterator[bytes]:
    """Stream raw cached WebP preview frames in a compact binary pack.

    Format (little-endian):
      - 4-byte magic: b"FPK1"
      - uint32: planned frame count hint (reader consumes records until EOF)
      - repeated records: float64 timestamp, uint32 byte_len, raw WebP bytes
    """
    ext_suffix = f".{PREVIEW_FRAME_TYPE}"
    buf = bytearray()
    buf.extend(_FRAME_PACK_MAGIC)
    buf.extend(struct.pack("<I", len(filenames)))

    for name in filenames:
        if not name.endswith(ext_suffix):
            continue
        ts_str = name.rsplit("-", 1)[-1][: -len(ext_suffix)]
        try:
            frame_ts = float(ts_str)
        except ValueError:
            continue

        file_path = os.path.join(preview_dir, name)
        try:
            with open(file_path, "rb") as f:
                data = f.read()
        except OSError:
            continue

        if not data:
            continue

        buf.extend(struct.pack("<dI", frame_ts, len(data)))
        buf.extend(data)
        if len(buf) >= _FRAME_PACK_FLUSH_BYTES:
            yield bytes(buf)
            buf.clear()

    if buf:
        yield bytes(buf)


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
    _, selected_previews = _select_preview_frames(camera_name, start_ts, end_ts)

    return JSONResponse(
        content=selected_previews,
        status_code=200,
    )


@router.get(
    "/preview/{camera_name}/start/{start_ts}/end/{end_ts}/frame_pack",
    dependencies=[Depends(require_camera_access)],
    summary="Stream packed cached preview WebP frames",
    description="""Streams cached preview WebP frames for a camera and time range in a single
    binary response (FPK1) so timeline scrubbing can decode frames locally without per-frame
    HTTP roundtrips or any image re-encoding.""",
)
def get_preview_frame_pack(
    camera_name: str,
    start_ts: float,
    end_ts: float,
    max_frames: int = Query(
        default=1800,
        ge=1,
        le=3600,
        description="Maximum number of frames to include in the pack.",
    ),
):
    """Stream a binary pack of cached WebP preview frames for zero-roundtrip scrubbing."""
    preview_dir, selected = _select_preview_frames(camera_name, start_ts, end_ts)
    if len(selected) > max_frames:
        step = math.ceil(len(selected) / max_frames)
        downsampled = selected[::step]
        if downsampled[-1] != selected[-1]:
            downsampled.append(selected[-1])
        selected = downsampled

    return StreamingResponse(
        _stream_frame_pack(preview_dir, selected),
        media_type="application/octet-stream",
        headers={"Cache-Control": "private, no-store"},
    )
