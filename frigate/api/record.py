"""Recording APIs."""

import datetime as dt
import logging
import math
from datetime import datetime, timedelta
from functools import reduce
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse
from peewee import fn, operator
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from frigate.api.api_util import (
    GenericResponse,
    api_error,
    api_ok,
    filter_allowed_cameras,
    sqlite_local_strftime,
)
from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    require_camera_access,
    require_role,
)
from frigate.api.defs.tags import Tags
from frigate.const import (
    MAX_SEGMENT_DURATION,
    RECORD_DIR,
    STREAM_TYPE_MAIN,
    STREAM_TYPE_SUB,
)
from frigate.models import Event, Recordings
from frigate.util.recording_coverage import (
    coverage_spans,
    known_video_codecs,
    realized_timelines,
    recording_overlap,
    resolve_coverage,
    stream_media_summary,
)
from frigate.util.time import get_dst_transitions, offset_to_sqlite_modifiers

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.recordings])


class MediaRecordingsSummaryQueryParams(BaseModel):
    timezone: str = "UTC"
    cameras: str | None = "all"


class MediaRecordingsAvailabilityQueryParams(BaseModel):
    cameras: str = "all"
    before: float | SkipJsonSchema[None] = Field(default=None, allow_inf_nan=False)
    after: float | SkipJsonSchema[None] = Field(default=None, allow_inf_nan=False)
    scale: int = Field(default=30, ge=1)


class RecordingsDeleteQueryParams(BaseModel):
    keep: str | None = None
    cameras: str | None = "all"


@router.get("/recordings/storage", dependencies=[Depends(require_role(["admin"]))])
def get_recordings_storage_usage(request: Request):
    recording_stats = request.app.stats_emitter.get_latest_stats()["service"][
        "storage"
    ][RECORD_DIR]
    if not recording_stats:
        return JSONResponse({})

    total_mb = recording_stats["total"]
    camera_usages: dict[str, dict] = (
        request.app.storage_maintainer.calculate_camera_usages()
    )
    for usage in camera_usages.values():
        if usage.get("usage"):
            usage["usage_percent"] = (usage["usage"] / total_mb) * 100
    return JSONResponse(content=camera_usages)


@router.get("/recordings/summary", dependencies=[Depends(allow_any_authenticated())])
async def all_recordings_summary(
    params: MediaRecordingsSummaryQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Returns true/false by day indicating if recordings exist"""
    camera_list = filter_allowed_cameras(
        params.cameras, allowed_cameras, unquote_param=True
    )
    if not camera_list:
        return JSONResponse(content={})

    min_time: float | None = None
    max_time: float | None = None
    for camera in camera_list:
        cam_min = (
            Recordings.select(fn.MIN(Recordings.start_time))
            .where(Recordings.camera == camera)
            .scalar()
        )
        if cam_min is None:
            continue
        cam_max = (
            Recordings.select(fn.MAX(Recordings.start_time))
            .where(Recordings.camera == camera)
            .scalar()
        )
        min_time = cam_min if min_time is None else min(min_time, cam_min)
        max_time = cam_max if max_time is None else max(max_time, cam_max)

    if min_time is None or max_time is None:
        return JSONResponse(content={})

    days: dict[str, bool] = {}
    for period_start, period_end, period_offset in get_dst_transitions(
        params.timezone, min_time, max_time
    ):
        first_day = int(
            (max(min_time, period_start - MAX_SEGMENT_DURATION) + period_offset)
            // 86400
        )
        last_day = int((min(max_time, period_end) + period_offset) // 86400)

        day_idx = first_day
        while day_idx <= last_day:
            day_str = (dt.date(1970, 1, 1) + dt.timedelta(days=day_idx)).isoformat()
            day_start = day_idx * 86400 - period_offset
            day_end = day_start + 86400

            if day_str in days:
                day_idx += 1
                continue

            upper = (
                Recordings.start_time < day_end
                if day_end <= period_end
                else Recordings.start_time <= period_end
            )
            if (
                Recordings.select(Recordings.id)
                .where(
                    (Recordings.camera << camera_list)
                    & (Recordings.end_time >= period_start)
                    & (Recordings.start_time >= day_start)
                    & upper
                )
                .exists()
            ):
                days[day_str] = True
                day_idx += 1
                continue

            next_starts = [
                s
                for camera in camera_list
                if (
                    s := Recordings.select(fn.MIN(Recordings.start_time))
                    .where(
                        Recordings.camera == camera,
                        Recordings.start_time >= day_end,
                        Recordings.start_time <= period_end,
                    )
                    .scalar()
                )
                is not None
            ]
            if not next_starts:
                break
            day_idx = max(day_idx + 1, int((min(next_starts) + period_offset) // 86400))

    return JSONResponse(content=dict(sorted(days.items())))


def _query_recording_hours(
    camera_name: str,
    stream_type: str,
    hour_expr: Any,
    period_start: float,
    period_end: float,
    period_offset: float,
    *extra_cols: Any,
):
    query = (
        Recordings.select(
            hour_expr.alias("hour"),
            fn.SUM(Recordings.duration).alias("duration"),
            *extra_cols,
        )
        .where(
            (Recordings.camera == camera_name)
            & (Recordings.stream_type == stream_type)
            & (Recordings.end_time >= period_start)
            & (Recordings.start_time <= period_end)
        )
        .group_by((Recordings.start_time + period_offset).cast("int") / 3600)
    )
    if stream_type == STREAM_TYPE_MAIN:
        query = query.order_by(Recordings.start_time.desc())
    return query.namedtuples()


@router.get(
    "/{camera_name}/recordings/summary", dependencies=[Depends(require_camera_access)]
)
async def recordings_summary(camera_name: str, timezone: str = "UTC"):
    """Returns hourly summary for recordings of given camera"""
    bounds = (
        Recordings.select(
            fn.MIN(Recordings.start_time).alias("min_time"),
            fn.MAX(Recordings.start_time).alias("max_time"),
        )
        .where(Recordings.camera == camera_name)
        .dicts()
        .get()
    )
    if bounds["min_time"] is None or bounds["max_time"] is None:
        return JSONResponse(content=[])

    days: dict[str, dict[str, Any]] = {}
    for period_start, period_end, period_offset in get_dst_transitions(
        timezone, bounds["min_time"], bounds["max_time"]
    ):
        hour_mod, min_mod = offset_to_sqlite_modifiers(period_offset)
        rec_hour = sqlite_local_strftime(
            Recordings.start_time, "%Y-%m-%d %H", hour_mod, min_mod
        )
        main_groups = _query_recording_hours(
            camera_name,
            STREAM_TYPE_MAIN,
            rec_hour,
            period_start,
            period_end,
            period_offset,
            fn.SUM(Recordings.motion).alias("motion"),
            fn.SUM(Recordings.objects).alias("objects"),
        )
        sub_groups = _query_recording_hours(
            camera_name,
            STREAM_TYPE_SUB,
            rec_hour,
            period_start,
            period_end,
            period_offset,
        )
        event_groups = (
            Event.select(
                sqlite_local_strftime(
                    Event.start_time, "%Y-%m-%d %H", hour_mod, min_mod
                ).alias("hour"),
                fn.COUNT(Event.id).alias("count"),
            )
            .where(Event.camera == camera_name, Event.has_clip)
            .where(
                (Event.start_time >= period_start) & (Event.start_time <= period_end)
            )
            .group_by((Event.start_time + period_offset).cast("int") / 3600)
            .namedtuples()
        )
        event_map = {g.hour: g.count for g in event_groups}

        hour_stats = [
            (
                g.hour,
                {
                    "motion": g.motion,
                    "objects": g.objects,
                    "duration": round(g.duration),
                },
            )
            for g in main_groups
        ]
        main_hours = {h for h, _ in hour_stats}
        hour_stats.extend(
            (
                g.hour,
                {
                    "motion": 0,
                    "objects": 0,
                    "duration": round(g.duration),
                    "sub_only": True,
                },
            )
            for g in sub_groups
            if g.hour not in main_hours
        )
        hour_stats.sort(key=lambda entry: entry[0], reverse=True)

        for group_hour, stats in hour_stats:
            day, hour = group_hour.split()
            events_count = event_map.get(group_hour, 0)
            hour_data = {"hour": hour, "events": events_count, **stats}
            if day in days:
                days[day]["events"] += events_count or 0
                days[day]["hours"].append(hour_data)
            else:
                days[day] = {
                    "events": events_count or 0,
                    "hours": [hour_data],
                    "day": day,
                }

    return JSONResponse(content=list(days.values()))


@router.get(
    "/{camera_name}/recordings/coverage",
    dependencies=[Depends(require_camera_access)],
)
async def recordings_coverage(
    camera_name: str, after: float, before: float, timelines: bool = False
):
    """Returns merged recording coverage spans plus codec compatibility.

    codecs_compatible is false only when more than one known video codec
    appears across the range's rows, the case where the merged vod route
    degrades to a single-stream manifest.
    """
    intervals = resolve_coverage(camera_name, after, before)
    content: dict[str, Any] = {
        "spans": coverage_spans(intervals),
        "codecs_compatible": len(known_video_codecs(intervals)) <= 1,
        "streams": stream_media_summary(intervals),
    }
    if timelines:
        content["timelines"] = realized_timelines(intervals)
    return JSONResponse(content=content)


@router.get("/{camera_name}/recordings", dependencies=[Depends(require_camera_access)])
async def recordings(
    camera_name: str,
    after: float | None = None,
    before: float | None = None,
):
    """Return specific camera recordings between the given 'after'/'end' times. If not provided the last hour will be used"""
    now = datetime.now()
    after = after if after is not None else (now - timedelta(hours=1)).timestamp()
    before = before if before is not None else now.timestamp()
    rows = (
        Recordings.select(
            Recordings.id,
            Recordings.start_time,
            Recordings.end_time,
            Recordings.segment_size,
            Recordings.motion,
            Recordings.objects,
            Recordings.motion_heatmap,
            Recordings.duration,
        )
        .where(
            Recordings.camera == camera_name,
            Recordings.stream_type == STREAM_TYPE_MAIN,
            recording_overlap(after, before),
        )
        .order_by(Recordings.start_time)
        .dicts()
        .iterator()
    )
    return JSONResponse(content=list(rows))


@router.get(
    "/recordings/unavailable",
    response_model=list[dict],
    dependencies=[Depends(allow_any_authenticated())],
)
async def no_recordings(
    params: MediaRecordingsAvailabilityQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Get time ranges with no recordings."""
    camera_list = filter_allowed_cameras(
        params.cameras, allowed_cameras, unquote_param=True
    )
    if not camera_list:
        return JSONResponse(content=[])

    now = datetime.now()
    before = params.before or now.timestamp()
    after = params.after or (now - timedelta(hours=1)).timestamp()
    scale = params.scale

    spans: list[tuple[float, float]] = []
    for camera in camera_list:
        spans.extend(
            Recordings.select(Recordings.start_time, Recordings.end_time)
            .where(Recordings.camera == camera, recording_overlap(after, before))
            .tuples()
            .iterator()
        )
    spans.sort()

    covered: list[tuple[float, float]] = []
    for rec_start, rec_end in spans:
        if covered and rec_start <= covered[-1][1]:
            covered[-1] = (covered[-1][0], max(covered[-1][1], rec_end))
        else:
            covered.append((rec_start, rec_end))

    bucket_count = math.ceil((before - after) / scale)
    gaps: list[list[float]] = []
    free_start = -math.inf

    for rec_start, rec_end in covered + [(math.inf, math.inf)]:
        first = 0 if free_start <= after else math.ceil((free_start - after) / scale)
        last = (
            bucket_count - 1
            if rec_start >= before
            else min(math.floor((rec_start - after) / scale), bucket_count) - 1
        )
        if first <= last:
            gap_start = after + first * scale
            gap_end = before if last == bucket_count - 1 else after + (last + 1) * scale
            if gaps and gaps[-1][1] == gap_start:
                gaps[-1][1] = gap_end
            else:
                gaps.append([gap_start, gap_end])
        free_start = rec_end
        if free_start >= before:
            break

    return JSONResponse(
        content=[{"start_time": int(s), "end_time": int(e)} for s, e in gaps]
    )


@router.delete(
    "/recordings/start/{start}/end/{end}",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete recordings",
    description="""Deletes recordings within the specified time range.
    Recordings can be filtered by cameras and kept based on motion, objects, or audio attributes.
    """,
)
def delete_recordings(
    start: float = PathParam(..., description="Start timestamp (unix)"),
    end: float = PathParam(..., description="End timestamp (unix)"),
    params: RecordingsDeleteQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Delete recordings in the specified time range."""
    if start >= end:
        return api_error("Start time must be less than end time.")

    camera_list = filter_allowed_cameras(params.cameras, allowed_cameras)
    if not camera_list:
        return api_error("No valid cameras found in the request.")

    keep_set = set(params.keep.split(",")) if params.keep else set()
    clauses: list[Any] = [
        recording_overlap(start, end),
        Recordings.camera << camera_list,
    ]
    keep_map = {
        "motion": Recordings.motion.is_null(False) & (Recordings.motion > 0),
        "object": Recordings.objects.is_null(False) & (Recordings.objects > 0),
        "audio": Recordings.dBFS.is_null(False),
    }
    if keep_clauses := [expr for key, expr in keep_map.items() if key in keep_set]:
        clauses.append(~reduce(operator.or_, keep_clauses))

    recording_ids: list[str] = []
    deleted_count = 0
    error_count = 0
    for rec in (
        Recordings.select(Recordings.id, Recordings.path)
        .where(reduce(operator.and_, clauses))
        .dicts()
        .iterator()
    ):
        recording_ids.append(rec["id"])
        try:
            Path(rec["path"]).unlink(missing_ok=True)
            deleted_count += 1
        except Exception as e:
            logger.error("Failed to delete recording file %s: %s", rec["path"], e)
            error_count += 1

    for i in range(0, len(recording_ids), 100000):
        Recordings.delete().where(
            Recordings.id << recording_ids[i : i + 100000]
        ).execute()

    message = f"Successfully deleted {deleted_count} recording(s)."
    if error_count:
        message += f" {error_count} file deletion error(s) occurred."
    return api_ok(message)
