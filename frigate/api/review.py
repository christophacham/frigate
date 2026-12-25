"""Review APIs."""

import asyncio
import datetime
import logging
from functools import reduce
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Request
from fastapi.params import Depends
from fastapi.responses import JSONResponse
from peewee import Case, DoesNotExist, fn, operator
from playhouse.shortcuts import model_to_dict
from pydantic import BaseModel, conlist, constr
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
    get_current_user,
    require_camera_access,
    require_full_camera_access,
    require_role,
)
from frigate.api.defs.response.review_response import (
    ReviewActivityMotionResponse,
    ReviewSegmentResponse,
    ReviewSummaryResponse,
)
from frigate.api.defs.tags import Tags
from frigate.const import STREAM_TYPE_MAIN
from frigate.models import Recordings, ReviewSegment, UserReviewStatus
from frigate.review.types import SeverityEnum
from frigate.util.recording_coverage import recording_overlap
from frigate.util.time import get_dst_transitions, offset_to_sqlite_modifiers

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.review])


class ReviewQueryParams(BaseModel):
    cameras: str = "all"
    labels: str = "all"
    zones: str = "all"
    reviewed: int | SkipJsonSchema[None] = None
    limit: int | SkipJsonSchema[None] = None
    severity: SeverityEnum | SkipJsonSchema[None] = None
    before: float | SkipJsonSchema[None] = None
    after: float | SkipJsonSchema[None] = None
    sort: str | SkipJsonSchema[None] = None


class ReviewSummaryQueryParams(BaseModel):
    cameras: str = "all"
    labels: str = "all"
    zones: str = "all"
    timezone: str = "UTC"


class ReviewActivityMotionQueryParams(BaseModel):
    cameras: str = "all"
    before: float | SkipJsonSchema[None] = None
    after: float | SkipJsonSchema[None] = None
    scale: int = 30


class ReviewModifyMultipleBody(BaseModel):
    ids: conlist(constr(min_length=1), min_length=1)
    reviewed: bool = True


_SUMMARY_COUNT_KEYS = (
    "reviewed_alert",
    "reviewed_detection",
    "total_alert",
    "total_detection",
)


def get_label_clause(label: str, include_audio: bool = True):
    """Build a clause matching a label (including `-verified`) in review data."""
    clause = (ReviewSegment.data["objects"].cast("text") % f'*"{label}"*') | (
        ReviewSegment.data["objects"].cast("text") % f'*"{label}-verified"*'
    )
    if include_audio:
        clause |= ReviewSegment.data["audio"].cast("text") % f'*"{label}"*'
    return clause


def _build_review_filters(
    camera_list: list[str],
    labels: str | None,
    zones: str | None = None,
    *,
    include_audio: bool = True,
) -> list[Any]:
    clauses: list[Any] = [ReviewSegment.camera << camera_list]
    if labels and labels != "all":
        clauses.append(
            reduce(
                operator.or_,
                (
                    get_label_clause(lbl, include_audio=include_audio)
                    for lbl in labels.split(",")
                ),
            )
        )
    if zones and zones != "all":
        clauses.append(
            reduce(
                operator.or_,
                (
                    ReviewSegment.data["zones"].cast("text") % f'*"{z}"*'
                    for z in zones.split(",")
                ),
            )
        )
    return clauses


def _join_user_status(query: Any, user_id: str) -> Any:
    return query.left_outer_join(
        UserReviewStatus,
        on=(
            (ReviewSegment.id == UserReviewStatus.review_segment)
            & (UserReviewStatus.user_id == user_id)
        ),
    )


def _severity_count_fields() -> tuple[Any, ...]:
    is_alert = ReviewSegment.severity == SeverityEnum.alert
    is_det = ReviewSegment.severity == SeverityEnum.detection
    reviewed = UserReviewStatus.has_been_reviewed == True  # noqa: E712
    return (
        fn.SUM(Case(None, [(is_alert & reviewed, 1)], 0)).alias("reviewed_alert"),
        fn.SUM(Case(None, [(is_det & reviewed, 1)], 0)).alias("reviewed_detection"),
        fn.SUM(Case(None, [(is_alert, 1)], 0)).alias("total_alert"),
        fn.SUM(Case(None, [(is_det, 1)], 0)).alias("total_detection"),
    )


@router.get(
    "/review",
    response_model=list[ReviewSegmentResponse],
    dependencies=[Depends(allow_any_authenticated())],
)
async def review(
    params: ReviewQueryParams = Depends(),
    current_user: dict = Depends(get_current_user),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    if isinstance(current_user, JSONResponse):
        return current_user

    camera_list = filter_allowed_cameras(params.cameras, allowed_cameras)
    if not camera_list:
        return JSONResponse(content=[])

    now = datetime.datetime.now()
    before = params.before if params.before is not None else now.timestamp()
    after = (
        params.after
        if params.after is not None
        else (
            0
            if params.before is not None
            else (now - datetime.timedelta(hours=24)).timestamp()
        )
    )

    clauses: list[Any] = [
        (ReviewSegment.start_time < before)
        & ((ReviewSegment.end_time.is_null(True)) | (ReviewSegment.end_time > after)),
        *_build_review_filters(camera_list, params.labels, params.zones),
    ]
    if params.severity:
        clauses.append(ReviewSegment.severity == params.severity)

    query = _join_user_status(
        ReviewSegment.select(
            ReviewSegment.id,
            ReviewSegment.camera,
            ReviewSegment.start_time,
            ReviewSegment.end_time,
            ReviewSegment.severity,
            ReviewSegment.thumb_path,
            ReviewSegment.data,
            fn.COALESCE(UserReviewStatus.has_been_reviewed, False).alias(
                "has_been_reviewed"
            ),
        ),
        current_user["username"],
    ).where(reduce(operator.and_, clauses))

    if params.reviewed == 0:
        query = query.where(
            (UserReviewStatus.has_been_reviewed == False)  # noqa: E712
            | UserReviewStatus.has_been_reviewed.is_null()
        )
    elif params.reviewed == 1:
        query = query.where(UserReviewStatus.has_been_reviewed == True)  # noqa: E712

    order_by = (
        ReviewSegment.start_time.asc()
        if params.sort == "date_asc"
        else ReviewSegment.start_time.desc()
    )
    return JSONResponse(
        content=list(query.order_by(order_by).limit(params.limit).dicts().iterator())
    )


@router.get(
    "/review_ids",
    response_model=list[ReviewSegmentResponse],
    dependencies=[Depends(allow_any_authenticated())],
)
async def review_ids(request: Request, ids: str):
    id_list = ids.split(",")
    try:
        reviews = list(
            ReviewSegment.select().where(ReviewSegment.id << id_list).dicts().iterator()
        )
    except Exception:
        return api_error("Review segments not found")

    found_ids = {r["id"] for r in reviews}
    for review_id in id_list:
        if review_id not in found_ids:
            return api_error(f"Review {review_id} not found", 404)

    for item in reviews:
        await require_camera_access(item["camera"], request=request)
    return JSONResponse(reviews)


@router.get(
    "/review/summary",
    response_model=ReviewSummaryResponse,
    dependencies=[Depends(allow_any_authenticated())],
)
async def review_summary(
    params: ReviewSummaryQueryParams = Depends(),
    current_user: dict = Depends(get_current_user),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    if isinstance(current_user, JSONResponse):
        return current_user

    camera_list = filter_allowed_cameras(params.cameras, allowed_cameras)
    if not camera_list:
        return JSONResponse(content={})

    user_id = current_user["username"]
    day_ago = (datetime.datetime.now() - datetime.timedelta(hours=24)).timestamp()
    last_24_clauses = [
        ReviewSegment.start_time > day_ago,
        *_build_review_filters(camera_list, params.labels, params.zones),
    ]
    last_24 = (
        _join_user_status(ReviewSegment.select(*_severity_count_fields()), user_id)
        .where(reduce(operator.and_, last_24_clauses))
        .dicts()
        .get()
    )

    all_time_clauses = _build_review_filters(
        camera_list, params.labels, include_audio=False
    )
    all_time_where = reduce(operator.and_, all_time_clauses)
    bounds = (
        ReviewSegment.select(
            fn.MIN(ReviewSegment.start_time).alias("min_time"),
            fn.MAX(ReviewSegment.start_time).alias("max_time"),
        )
        .where(all_time_where)
        .dicts()
        .get()
    )

    data: dict[str, Any] = {"last24Hours": last_24}
    if bounds["min_time"] is None or bounds["max_time"] is None:
        return JSONResponse(content=data)

    for period_start, period_end, period_offset in get_dst_transitions(
        params.timezone, bounds["min_time"], bounds["max_time"]
    ):
        hour_mod, min_mod = offset_to_sqlite_modifiers(period_offset)
        period_query = (
            _join_user_status(
                ReviewSegment.select(
                    sqlite_local_strftime(
                        ReviewSegment.start_time, "%Y-%m-%d", hour_mod, min_mod
                    ).alias("day"),
                    *_severity_count_fields(),
                ),
                user_id,
            )
            .where(
                all_time_where
                & (ReviewSegment.start_time >= period_start)
                & (ReviewSegment.start_time <= period_end)
            )
            .group_by((ReviewSegment.start_time + period_offset).cast("int") / 86400)
            .order_by(ReviewSegment.start_time.desc())
        )
        for row in period_query.dicts().iterator():
            day_key = row["day"]
            if day_key in data:
                for key in _SUMMARY_COUNT_KEYS:
                    data[day_key][key] += row[key] or 0
            else:
                data[day_key] = row

    return JSONResponse(content=data)


@router.post(
    "/reviews/viewed",
    response_model=GenericResponse,
    dependencies=[Depends(allow_any_authenticated())],
)
async def set_multiple_reviewed(
    request: Request,
    body: ReviewModifyMultipleBody,
    current_user: dict = Depends(get_current_user),
):
    if isinstance(current_user, JSONResponse):
        return current_user

    user_id = current_user["username"]
    reviews = list(
        ReviewSegment.select(ReviewSegment.id, ReviewSegment.camera).where(
            ReviewSegment.id << body.ids
        )
    )
    for item in reviews:
        await require_camera_access(item.camera, request=request)

    if found_ids := [r.id for r in reviews]:
        existing = {
            s.review_segment_id: s
            for s in UserReviewStatus.select().where(
                (UserReviewStatus.user_id == user_id)
                & (UserReviewStatus.review_segment << found_ids)
            )
        }
        to_update, to_create = [], []
        for review_id in found_ids:
            if review_id in existing:
                status = existing[review_id]
                if status.has_been_reviewed != body.reviewed:
                    status.has_been_reviewed = body.reviewed
                    to_update.append(status)
            else:
                to_create.append(
                    {
                        "user_id": user_id,
                        "review_segment_id": review_id,
                        "has_been_reviewed": body.reviewed,
                    }
                )
        if to_update:
            UserReviewStatus.bulk_update(
                to_update, fields=[UserReviewStatus.has_been_reviewed], batch_size=100
            )
        if to_create:
            UserReviewStatus.insert_many(to_create).on_conflict_ignore().execute()

    return api_ok(
        f"Marked multiple items as {'reviewed' if body.reviewed else 'unreviewed'}"
    )


@router.post(
    "/reviews/delete",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
)
def delete_reviews(body: ReviewModifyMultipleBody):
    reviews = (
        ReviewSegment.select(
            ReviewSegment.camera, ReviewSegment.start_time, ReviewSegment.end_time
        )
        .where(ReviewSegment.id << body.ids)
        .dicts()
        .iterator()
    )
    recording_ids = []
    for item in reviews:
        recs = (
            Recordings.select(Recordings.id, Recordings.path)
            .where(recording_overlap(item["start_time"], item["end_time"]))
            .where(Recordings.camera == item["camera"])
            .dicts()
            .iterator()
        )
        for rec in recs:
            Path(rec["path"]).unlink(missing_ok=True)
            recording_ids.append(rec["id"])

    Recordings.delete().where(Recordings.id << recording_ids).execute()
    ReviewSegment.delete().where(ReviewSegment.id << body.ids).execute()
    UserReviewStatus.delete().where(
        UserReviewStatus.review_segment << body.ids
    ).execute()
    return api_ok("Deleted review items.")


@router.get(
    "/review/activity/motion",
    response_model=list[ReviewActivityMotionResponse],
    dependencies=[Depends(allow_any_authenticated())],
)
def motion_activity(
    params: ReviewActivityMotionQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Get motion and audio activity."""
    camera_list = filter_allowed_cameras(params.cameras, allowed_cameras)
    if not camera_list:
        return JSONResponse(content=[])

    now = datetime.datetime.now()
    before = params.before or now.timestamp()
    after = params.after or (now - datetime.timedelta(hours=1)).timestamp()
    scale = params.scale

    data = (
        Recordings.select(Recordings.camera, Recordings.start_time, Recordings.motion)
        .where(
            (Recordings.start_time > after)
            & (Recordings.end_time < before)
            & (Recordings.motion > 0)
            & (Recordings.stream_type == STREAM_TYPE_MAIN)
            & (Recordings.camera << camera_list)
        )
        .order_by(Recordings.start_time.asc())
        .dicts()
        .iterator()
    )

    df = pd.DataFrame(data, columns=["start_time", "motion", "camera"])
    if df.empty:
        logger.warning("No motion data found for the requested time range")
        return JSONResponse(content=[])

    df = df.astype(dtype={"motion": "float32"})
    df["start_time"] = pd.to_datetime(df["start_time"], unit="s")
    df.set_index(["start_time"], inplace=True)

    motion = df["motion"].resample(f"{scale}s").max().fillna(0.0).to_frame()
    cameras_series = (
        df["camera"].resample(f"{scale}s").first().fillna("")
        if len(camera_list) == 1
        else df["camera"].resample(f"{scale}s").agg(lambda x: ",".join(set(x)))
    )
    df = motion.join(cameras_series)

    chunk = int(60 * (60 / scale))
    for i in range(0, df.shape[0], chunk):
        part = df.iloc[i : i + chunk]
        min_val, max_val = part["motion"].min(), part["motion"].max()
        df.iloc[i : i + chunk, 0] = (
            part["motion"].sub(min_val).div(max_val - min_val).mul(100).fillna(0)
            if min_val != max_val
            else 0.0
        )

    df = df[df["camera"] != ""]
    df.index = df.index.as_unit("s").astype(int)
    return JSONResponse(content=df.reset_index().to_dict("records"))


@router.get(
    "/review/event/{event_id}",
    response_model=ReviewSegmentResponse,
    dependencies=[Depends(allow_any_authenticated())],
)
async def get_review_from_event(
    event_id: str,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    try:
        item = ReviewSegment.get(
            (ReviewSegment.camera << allowed_cameras)
            & (
                fn.instr(ReviewSegment.data["detections"].cast("text"), f'"{event_id}"')
                > 0
            )
        )
        return JSONResponse(model_to_dict(item))
    except DoesNotExist:
        return api_error("Review item not found", 404)


@router.get(
    "/review/{review_id}",
    response_model=ReviewSegmentResponse,
    dependencies=[Depends(allow_any_authenticated())],
)
async def get_review(request: Request, review_id: str):
    try:
        item = ReviewSegment.get(ReviewSegment.id == review_id)
        await require_camera_access(item.camera, request=request)
        return JSONResponse(content=model_to_dict(item))
    except DoesNotExist:
        return api_error("Review item not found", 404)


@router.put(
    "/review/{review_id}/regenerate_description",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Generate a review item description",
    description="""Re-runs a review item through the GenAI descriptions process.
    Frames are always taken from recordings, and both alerts and detections are
    accepted regardless of the camera's GenAI alerts/detections toggles.
    """,
)
async def regenerate_review_description(request: Request, review_id: str):
    try:
        item: ReviewSegment = ReviewSegment.get(ReviewSegment.id == review_id)
    except DoesNotExist:
        return api_error(f"Review {review_id} not found", 404)

    await require_camera_access(item.camera, request=request)
    if item.end_time is None:
        return api_error(f"Review {review_id} has not ended yet")

    camera_config = request.app.frigate_config.cameras.get(item.camera)
    if camera_config is None or not camera_config.review.genai.enabled:
        return api_error("GenAI descriptions must be enabled for this camera")
    if request.app.genai_manager.description_client is None:
        return api_error(
            "A GenAI provider with the descriptions role must be configured"
        )

    await asyncio.to_thread(
        request.app.embeddings.regenerate_review_description, review_id
    )
    return api_ok(f"Review {review_id} description generation has been requested", 202)


@router.delete(
    "/review/{review_id}/viewed",
    response_model=GenericResponse,
    dependencies=[Depends(allow_any_authenticated())],
)
async def set_not_reviewed(
    request: Request,
    review_id: str,
    current_user: dict = Depends(get_current_user),
):
    if isinstance(current_user, JSONResponse):
        return current_user

    try:
        item: ReviewSegment = ReviewSegment.get(ReviewSegment.id == review_id)
    except DoesNotExist:
        return api_error(f"Review {review_id} not found", 404)

    await require_camera_access(item.camera, request=request)
    UserReviewStatus.delete().where(
        (UserReviewStatus.user_id == current_user["username"])
        & (UserReviewStatus.review_segment == item)
    ).execute()
    return api_ok(f"Set Review {review_id} as not viewed")


@router.post(
    "/review/summarize/start/{start_ts}/end/{end_ts}",
    dependencies=[Depends(require_full_camera_access)],
    description="Use GenAI to summarize review items over a period of time.",
)
def generate_review_summary(request: Request, start_ts: float, end_ts: float):
    if not request.app.genai_manager.description_client:
        return api_error("GenAI must be configured to use this feature.")

    summary = request.app.embeddings.generate_review_summary(start_ts, end_ts)
    if summary:
        return api_ok(summary=summary)
    return api_error("Failed to create summary.", 500)
