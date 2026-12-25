"""VOD playlist mapping APIs."""

import json
import logging
import threading
from collections import OrderedDict
from datetime import datetime
from enum import Enum
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import JSONResponse
from peewee import DoesNotExist
from tzlocal import get_localzone_name

from frigate.api.api_util import api_error
from frigate.api.auth import allow_any_authenticated, require_camera_access
from frigate.api.defs.tags import Tags
from frigate.const import STREAM_TYPE_MAIN, STREAM_TYPE_SUB
from frigate.models import Event
from frigate.util.recording_coverage import (
    build_spans,
    get_recordings_db_version,
    null_audio_glitches,
    plan_clip,
    resolve_coverage,
    sequence_needs_audio,
)
from frigate.util.time import hour_to_utc_range

logger = logging.getLogger(__name__)

# Matches patched MAX_CLIPS in docker/main/build_nginx.sh.
NGINX_VOD_MAX_CLIPS = 1080
_VOD_CACHE_MAX_ENTRIES = 256
_vod_cache_lock = threading.Lock()
_vod_response_cache: OrderedDict[
    tuple[str, float, float, bool, str | None],
    tuple[tuple[int, int, int, int], bytes],
] = OrderedDict()

router = APIRouter(tags=[Tags.media])


class VodStreamPreference(str, Enum):
    """Stream pin for the path-segment VOD route.

    nginx-vod derives its mapping fetch URI from the playlist URL path
    (query params are dropped), so the preference must be a path segment.
    """

    main = STREAM_TYPE_MAIN
    sub = STREAM_TYPE_SUB


def _build_vod_clip(
    row: Any, start: float, end: float, needs_audio: bool
) -> tuple[dict[str, Any], int] | None:
    """Build one nginx-vod clip dict and duration (ms) for a trimmed recording row."""
    plan = plan_clip(row, start, end, needs_audio)
    if plan.skipped:
        return None

    clip: dict[str, Any] = {"type": "source", "path": row.path}
    if plan.clip_from_ms is not None:
        clip["clipFrom"] = plan.clip_from_ms
    if plan.key_frame_durations is not None:
        if plan.first_key_frame_offset_ms > 0:
            clip["firstKeyFrameOffset"] = plan.first_key_frame_offset_ms
        clip["keyFrameDurations"] = plan.key_frame_durations
    else:
        clip["keyFrameDurations"] = [plan.duration_ms]
    logger.debug(
        "VOD: added clip %s duration_ms=%s clipFrom=%s",
        row.path,
        plan.duration_ms,
        clip.get("clipFrom"),
    )
    return clip, plan.duration_ms


async def _vod_response(
    camera_name: str,
    start_ts: float,
    end_ts: float,
    force_discontinuity: bool = False,
    stream_preference: str | None = None,
) -> Response:
    """Build a single-sequence nginx-vod mapping JSON for a camera time range."""
    cache_key = (
        camera_name,
        start_ts,
        end_ts,
        force_discontinuity,
        stream_preference,
    )
    db_version = get_recordings_db_version()
    if db_version is not None:
        with _vod_cache_lock:
            cached = _vod_response_cache.get(cache_key)
            if cached is not None and cached[0] == db_version:
                _vod_response_cache.move_to_end(cache_key)
                return Response(
                    content=cached[1], status_code=200, media_type="application/json"
                )

    spans = build_spans(
        null_audio_glitches(resolve_coverage(camera_name, start_ts, end_ts)),
        stream_preference,
    )
    needs_audio = sequence_needs_audio(spans)

    durations: list[int] = []
    clips: list[dict[str, Any]] = []
    video_codecs: set[str] = set()
    audio_presence: set[bool] = set()
    audio_params: set[tuple[str | None, int | None]] = set()
    span_streams: set[bool] = set()

    for row, span_start, span_end, span_is_main in spans:
        built = _build_vod_clip(row, span_start, span_end, needs_audio)
        if built is None:
            continue
        clips.append(built[0])
        durations.append(built[1])
        span_streams.add(span_is_main)
        if row.video_codec is not None:
            video_codecs.add(row.video_codec)
        audio_presence.add(row.has_audio is not False)
        if row.has_audio is not False and (
            row.audio_codec is not None or row.audio_rate is not None
        ):
            audio_params.add((row.audio_codec, row.audio_rate))

    if len(audio_presence) > 1:
        for clip in clips:
            clip["tracks"] = "v"

    use_discontinuity = (
        len(video_codecs) > 1 or len(audio_params) > 1 or len(span_streams) > 1
    )
    if not clips:
        logger.error(
            "No recordings found for %s during the requested time range", camera_name
        )
        return api_error("No recordings found.", 404)

    if len(clips) > NGINX_VOD_MAX_CLIPS:
        logger.warning(
            "VOD: %s needs %d clips between %s and %s, exceeding nginx's limit of %d",
            camera_name,
            len(clips),
            start_ts,
            end_ts,
            NGINX_VOD_MAX_CLIPS,
        )

    content: dict[str, Any] = {
        "cache": False,
        "discontinuity": force_discontinuity or use_discontinuity,
        "consistentSequenceMediaInfo": True,
        "durations": durations,
        "sequences": [{"clips": clips}],
    }
    if use_discontinuity:
        content["initialClipIndex"] = 1

    body_bytes = json.dumps(content, separators=(",", ":")).encode("utf-8")
    if db_version is not None:
        with _vod_cache_lock:
            _vod_response_cache[cache_key] = (db_version, body_bytes)
            _vod_response_cache.move_to_end(cache_key)
            while len(_vod_response_cache) > _VOD_CACHE_MAX_ENTRIES:
                _vod_response_cache.popitem(last=False)

    return Response(content=body_bytes, status_code=200, media_type="application/json")


@router.get(
    "/vod/{camera_name}/start/{start_ts}/end/{end_ts}",
    dependencies=[Depends(require_camera_access)],
    description="Returns an HLS playlist for the specified timestamp-range on the specified camera. Append /master.m3u8 or /index.m3u8 for HLS playback.",
)
async def vod_ts(
    camera_name: str,
    start_ts: float,
    end_ts: float,
    force_discontinuity: bool = False,
):
    return await _vod_response(
        camera_name, start_ts, end_ts, force_discontinuity=force_discontinuity
    )


@router.get(
    "/vod/{year_month}/{day}/{hour}/{camera_name}",
    dependencies=[Depends(require_camera_access)],
    description="Returns an HLS playlist for the specified date-time on the specified camera. Append /master.m3u8 or /index.m3u8 for HLS playback.",
)
async def vod_hour_no_timezone(year_month: str, day: int, hour: int, camera_name: str):
    """VOD for specific hour. Uses the default timezone (UTC)."""
    return await vod_hour(
        year_month, day, hour, camera_name, get_localzone_name().replace("/", ",")
    )


@router.get(
    "/vod/{year_month}/{day}/{hour}/{camera_name}/{tz_name}",
    dependencies=[Depends(require_camera_access)],
    description="Returns an HLS playlist for the specified date-time (with timezone) on the specified camera. Append /master.m3u8 or /index.m3u8 for HLS playback.",
)
async def vod_hour(
    year_month: str, day: int, hour: int, camera_name: str, tz_name: str
):
    start_ts, end_ts = hour_to_utc_range(year_month, day, hour, tz_name)
    return await vod_ts(camera_name, start_ts, end_ts)


@router.get(
    "/vod/event/{event_id}",
    dependencies=[Depends(allow_any_authenticated())],
    description="Returns an HLS playlist for the specified object. Append /master.m3u8 or /index.m3u8 for HLS playback.",
)
async def vod_event(
    request: Request,
    event_id: str,
    padding: int = Query(0, ge=0, description="Padding to apply to the vod."),
):
    try:
        ev: Event = Event.get(Event.id == event_id)
    except DoesNotExist:
        logger.error("Event not found: %s", event_id)
        return api_error("Event not found.", 404)

    await require_camera_access(ev.camera, request=request)
    end_ts = (
        datetime.now().timestamp() if ev.end_time is None else ev.end_time + padding
    )
    vod_response = await vod_ts(ev.camera, ev.start_time - padding, end_ts)
    if (
        ev.start_time < datetime.now().timestamp() - 300
        and isinstance(vod_response, JSONResponse)
        and vod_response.status_code == 404
    ):
        Event.update(has_clip=False).where(Event.id == event_id).execute()
    return vod_response


@router.get(
    "/vod/clip/{camera_name}/start/{start_ts}/end/{end_ts}",
    dependencies=[Depends(require_camera_access)],
    description="Returns an HLS playlist for a timestamp range with HLS discontinuity enabled. Append /master.m3u8 or /index.m3u8 for HLS playback.",
)
async def vod_clip(camera_name: str, start_ts: float, end_ts: float):
    return await _vod_response(camera_name, start_ts, end_ts, force_discontinuity=True)


# Registered after /vod/clip/... so Starlette matches the literal segment before {stream}.
@router.get(
    "/vod/{camera_name}/{stream}/start/{start_ts}/end/{end_ts}",
    dependencies=[Depends(require_camera_access)],
    description="Returns an HLS playlist pinned to one stream type (main or sub) for the specified timestamp-range on the specified camera. Append /master.m3u8 or /index.m3u8 for HLS playback.",
)
async def vod_ts_stream(
    camera_name: str,
    stream: VodStreamPreference,
    start_ts: float,
    end_ts: float,
    force_discontinuity: bool = False,
):
    """VOD for a timestamp range pinned to one stream type."""
    return await _vod_response(
        camera_name,
        start_ts,
        end_ts,
        force_discontinuity=force_discontinuity,
        stream_preference=stream.value,
    )
