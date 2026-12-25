"""Event query, explore, semantic search, and summary APIs."""

import json
from functools import reduce
from typing import Any
from urllib.parse import unquote

from fastapi import APIRouter, Request
from fastapi.params import Depends
from fastapi.responses import JSONResponse
from peewee import DoesNotExist, fn, operator

from frigate.api.api_util import (
    api_error,
    filter_allowed_cameras,
    sqlite_local_strftime,
)
from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
)
from frigate.api.defs.query.events_query_parameters import (
    DEFAULT_TIME_RANGE,
    EventsQueryParams,
    EventsSearchQueryParams,
    EventsSummaryQueryParams,
)
from frigate.api.defs.response.event_response import EventResponse
from frigate.api.defs.tags import Tags
from frigate.embeddings import EmbeddingsContext
from frigate.models import Event
from frigate.util.time import (
    get_dst_transitions,
    get_tz_modifiers,
    offset_to_sqlite_modifiers,
)

router = APIRouter(tags=[Tags.events])

_EVENT_BASE_COLUMNS = (
    Event.id,
    Event.camera,
    Event.label,
    Event.zones,
    Event.start_time,
    Event.end_time,
    Event.has_clip,
    Event.has_snapshot,
    Event.plus_id,
    Event.sub_label,
    Event.top_score,
    Event.false_positive,
    Event.box,
    Event.data,
)
_SEARCH_COLUMNS = (
    Event.id,
    Event.camera,
    Event.label,
    Event.sub_label,
    Event.zones,
    Event.start_time,
    Event.end_time,
    Event.has_clip,
    Event.has_snapshot,
    Event.top_score,
    Event.data,
    Event.plus_id,
)
_SUMMARY_DATA_KEYS = frozenset(
    {
        "type",
        "score",
        "top_score",
        "description",
        "sub_label_score",
        "average_estimated_speed",
        "velocity_angle",
        "path_data",
        "recognized_license_plate",
        "recognized_license_plate_score",
    }
)
_SEARCH_DATA_KEYS = _SUMMARY_DATA_KEYS | {"attributes"}


def _build_attribute_filter_clause(attributes: str):
    """Build an OR clause matching any custom classification attribute value."""
    clauses = []
    for attr in (a.strip() for a in attributes.split(",") if a.strip()):
        clauses.append(Event.data.cast("text") % f'*:"{attr}"*')
        escaped = json.dumps(attr, ensure_ascii=True)[1:-1]
        if escaped != attr:
            clauses.append(Event.data.cast("text") % f'*:"{escaped}"*')
    return reduce(operator.or_, clauses) if clauses else None


def _build_event_filter_clauses(
    params: EventsQueryParams | EventsSearchQueryParams,
    allowed_cameras: list[str],
    *,
    cameras: str | None = None,
    labels: str | None = None,
    sub_labels: str | None = None,
    zones: str | None = None,
) -> list[Any] | None:
    """Build shared SQLite WHERE clauses for /events and /events/search.

    Returns None when camera intersection is empty so the caller returns [].
    """
    cameras = params.cameras if cameras is None else cameras
    labels = params.labels if labels is None else labels
    sub_labels = params.sub_labels if sub_labels is None else sub_labels
    zones = params.zones if zones is None else zones
    attributes = unquote(params.attributes or "all")

    clauses: list[Any] = []
    if cameras != "all":
        camera_list = filter_allowed_cameras(cameras, allowed_cameras)
        if not camera_list:
            return None
        clauses.append(Event.camera << camera_list)
    else:
        clauses.append(Event.camera << allowed_cameras)

    if labels != "all" and labels is not None:
        clauses.append(Event.label << labels.split(","))

    if sub_labels != "all" and sub_labels is not None:
        sub_clauses = []
        items = sub_labels.split(",")
        if "None" in items:
            items.remove("None")
            sub_clauses.append(Event.sub_label.is_null())
        for label in items:
            stored = fn.LOWER(Event.sub_label.cast("text"))
            sub_clauses.extend(
                (
                    stored == fn.LOWER(label),
                    stored % fn.LOWER(f"*{label},*"),
                    stored % fn.LOWER(f"*, {label}*"),
                )
            )
        clauses.append(reduce(operator.or_, sub_clauses))

    if attributes != "all":
        if (attr_clause := _build_attribute_filter_clause(attributes)) is not None:
            clauses.append(attr_clause)

    plates_param = params.recognized_license_plate
    if plates_param != "all" and plates_param is not None:
        plate_clauses = []
        items = plates_param.split(",")
        if "None" in items:
            items.remove("None")
            plate_clauses.append(Event.data["recognized_license_plate"].is_null())
        plain_plates = []
        for plate in items:
            if plate.startswith("^") or any(ch in plate for ch in ".[]?+*"):
                plate_clauses.append(
                    Event.data["recognized_license_plate"].cast("text").regexp(plate)
                )
            else:
                plain_plates.append(plate)
        if plain_plates:
            plate_clauses.append(
                Event.data["recognized_license_plate"].cast("text").in_(plain_plates)
            )
        clauses.append(reduce(operator.or_, plate_clauses))

    if zones != "all" and zones is not None:
        zone_clauses = []
        items = zones.split(",")
        if "None" in items:
            items.remove("None")
            zone_clauses.append(Event.zones.length() == 0)
        zone_clauses.extend(Event.zones.cast("text") % f'*"{z}"*' for z in items)
        clauses.append(reduce(operator.or_, zone_clauses))

    if params.after:
        clauses.append(Event.start_time > params.after)
    if params.before:
        clauses.append(Event.start_time < params.before)

    if params.time_range and params.time_range != DEFAULT_TIME_RANGE:
        hour_mod, min_mod, _ = get_tz_modifiers(params.timezone or "UTC")
        time_after, time_before = params.time_range.split(",")
        start_hhmm = sqlite_local_strftime(Event.start_time, "%H:%M", hour_mod, min_mod)
        if time_after > time_before:
            clauses.append((start_hhmm >= time_after) | (start_hhmm < time_before))
        else:
            clauses.append(start_hhmm >= time_after)
            clauses.append(start_hhmm < time_before)

    if params.has_clip is not None:
        clauses.append(Event.has_clip == params.has_clip)
    if params.has_snapshot is not None:
        clauses.append(Event.has_snapshot == params.has_snapshot)
    if params.min_score is not None:
        clauses.append(Event.data["score"] >= params.min_score)
    if params.max_score is not None:
        clauses.append(Event.data["score"] <= params.max_score)
    if params.min_speed is not None:
        clauses.append(Event.data["average_estimated_speed"] >= params.min_speed)
    if params.max_speed is not None:
        clauses.append(Event.data["average_estimated_speed"] <= params.max_speed)
    if params.is_submitted is not None:
        if params.is_submitted == 0:
            clauses.append(Event.plus_id.is_null())
        elif params.is_submitted > 0:
            clauses.append(Event.plus_id != "")

    return clauses


@router.get(
    "/events",
    response_model=list[EventResponse],
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get events",
    description="Returns a list of events.",
)
def events(
    params: EventsQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    cameras = (
        params.camera
        if params.cameras == "all" and params.camera != "all"
        else params.cameras
    )
    label = unquote(params.label or "all")
    labels = label if params.labels == "all" and label != "all" else params.labels
    sub_labels = (
        params.sub_label
        if params.sub_labels == "all" and params.sub_label != "all"
        else params.sub_labels
    )
    zones = (
        params.zone if params.zones == "all" and params.zone != "all" else params.zones
    )

    clauses = _build_event_filter_clauses(
        params,
        allowed_cameras,
        cameras=cameras,
        labels=labels,
        sub_labels=sub_labels,
        zones=zones,
    )
    if clauses is None:
        return JSONResponse(content=[])

    if params.camera != "all":
        clauses.insert(0, Event.camera == params.camera)
    if params.in_progress is not None:
        clauses.append(Event.end_time.is_null(params.in_progress))
    if params.min_length is not None:
        clauses.append((Event.end_time - Event.start_time) >= params.min_length)
    if params.max_length is not None:
        clauses.append((Event.end_time - Event.start_time) <= params.max_length)
    if params.event_id is not None:
        clauses.append(Event.id == params.event_id)

    selected_columns = list(_EVENT_BASE_COLUMNS)
    if params.include_thumbnails:
        selected_columns.append(Event.thumbnail)

    sort_map = {
        "score_asc": Event.data["score"].asc(),
        "score_desc": Event.data["score"].desc(),
        "speed_asc": Event.data["average_estimated_speed"].asc(),
        "speed_desc": Event.data["average_estimated_speed"].desc(),
        "date_asc": Event.start_time.asc(),
        "date_desc": Event.start_time.desc(),
    }
    order_by = sort_map.get(params.sort or "", Event.start_time.desc())
    tiebreaker = (
        [Event.id] if params.sort and params.sort.startswith(("score", "speed")) else []
    )

    rows = (
        Event.select(*selected_columns)
        .where(reduce(operator.and_, clauses))
        .order_by(order_by, *tiebreaker)
        .limit(params.limit)
        .offset(params.offset)
        .dicts()
        .iterator()
    )
    return JSONResponse(content=list(rows))


@router.get(
    "/events/explore",
    response_model=list[EventResponse],
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get summary of objects",
    description="""Gets a summary of objects from the database.
    Returns a list of objects with a max of `limit` objects for each label.
    """,
)
def events_explore(
    limit: int = 10,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    if not allowed_cameras:
        return JSONResponse(content=[])

    distinct_labels = (
        Event.select(Event.label)
        .where(Event.camera << allowed_cameras)
        .distinct()
        .order_by(Event.label)
    )
    processed: list[dict[str, Any]] = []
    for label_obj in distinct_labels.iterator():
        label = label_obj.label
        cond = (Event.label == label) & (Event.camera << allowed_cameras)
        count = Event.select().where(cond).count()
        for row in (
            Event.select(*_EVENT_BASE_COLUMNS)
            .where(cond)
            .order_by(Event.start_time.desc())
            .limit(limit)
            .dicts()
            .iterator()
        ):
            row["data"] = {
                k: v for k, v in row["data"].items() if k in _SUMMARY_DATA_KEYS
            }
            row["event_count"] = count
            processed.append(row)

    processed.sort(key=lambda x: (x["event_count"], x["start_time"]), reverse=True)
    return JSONResponse(content=processed)


@router.get(
    "/events/search",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Search events",
    description="""Searches for events in the database.
    Returns a list of events.
    """,
)
def events_search(
    request: Request,
    params: EventsSearchQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    if not params.query and not params.event_id:
        return api_error("A search query must be supplied")
    if not request.app.frigate_config.semantic_search.enabled:
        return api_error("Semantic search is not enabled")

    event_filters = _build_event_filter_clauses(params, allowed_cameras)
    if event_filters is None:
        return JSONResponse(content=[])

    context: EmbeddingsContext = request.app.embeddings
    search_results: dict[str, dict[str, Any]] = {}

    if params.search_type == "similarity":
        try:
            search_event: Event = Event.get(Event.id == params.event_id)
        except DoesNotExist:
            return api_error("Event not found", 404)
        if search_event.camera not in allowed_cameras:
            return api_error("Event not found", 404)
        search_results = {
            eid: {"distance": dist, "source": "thumbnail"}
            for eid, dist in context.search_thumbnail(search_event)
        }
    else:
        search_types = (params.search_type or "thumbnail").split(",")
        save_stats = "thumbnail" in search_types and "description" in search_types
        if "thumbnail" in search_types:
            thumb_res = context.search_thumbnail(params.query)
            dists = context.thumb_stats.normalize([r[1] for r in thumb_res], save_stats)
            for (eid, _), dist in zip(thumb_res, dists):
                search_results[eid] = {"distance": dist, "source": "thumbnail"}
        if "description" in search_types:
            desc_res = context.search_description(params.query)
            dists = context.desc_stats.normalize([r[1] for r in desc_res], save_stats)
            for (eid, _), dist in zip(desc_res, dists):
                if eid not in search_results or dist < search_results[eid]["distance"]:
                    search_results[eid] = {"distance": dist, "source": "description"}

    if not search_results:
        return JSONResponse(content=[])

    selected_columns = list(_SEARCH_COLUMNS)
    if params.include_thumbnails:
        selected_columns.append(Event.thumbnail)

    rows = (
        Event.select(*selected_columns)
        .where(reduce(operator.and_, event_filters))
        .where(Event.id << list(search_results.keys()))
        .order_by(Event.id)
        .dicts()
    )
    processed: list[dict[str, Any]] = []
    for row in rows:
        row["data"] = {k: v for k, v in row["data"].items() if k in _SEARCH_DATA_KEYS}
        match = search_results[row["id"]]
        row["search_distance"] = match["distance"]
        row["search_source"] = match["source"]
        processed.append(row)

    sort = params.sort
    if sort is None or sort == "relevance":
        processed.sort(key=lambda x: x.get("search_distance", float("inf")))
    elif sort == "score_asc":
        processed.sort(key=lambda x: x["data"]["score"])
    elif sort == "score_desc":
        processed.sort(key=lambda x: x["data"]["score"], reverse=True)
    elif sort == "speed_asc":
        processed.sort(
            key=lambda x: (
                x["data"].get("average_estimated_speed") is None,
                x["data"].get("average_estimated_speed"),
            )
        )
    elif sort == "speed_desc":
        processed.sort(
            key=lambda x: (
                x["data"].get("average_estimated_speed") is None,
                x["data"].get("average_estimated_speed", float("-inf")),
            ),
            reverse=True,
        )
    elif sort == "date_asc":
        processed.sort(key=lambda x: x["start_time"])
    else:
        processed.sort(key=lambda x: x["start_time"], reverse=True)

    return JSONResponse(content=processed[params.offset :][: params.limit])


@router.get("/events/summary", dependencies=[Depends(allow_any_authenticated())])
def events_summary(
    params: EventsSummaryQueryParams = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    clauses: list[Any] = [Event.camera << allowed_cameras]
    if params.has_clip is not None:
        clauses.append(Event.has_clip == params.has_clip)
    if params.has_snapshot is not None:
        clauses.append(Event.has_snapshot == params.has_snapshot)
    base_where = reduce(operator.and_, clauses)

    bounds = (
        Event.select(
            fn.MIN(Event.start_time).alias("min_time"),
            fn.MAX(Event.start_time).alias("max_time"),
        )
        .where(base_where)
        .dicts()
        .get()
    )
    if bounds["min_time"] is None or bounds["max_time"] is None:
        return JSONResponse(content=[])

    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for period_start, period_end, period_offset in get_dst_transitions(
        params.timezone or "UTC", bounds["min_time"], bounds["max_time"]
    ):
        hour_mod, min_mod = offset_to_sqlite_modifiers(period_offset)
        period_groups = (
            Event.select(
                Event.camera,
                Event.label,
                Event.sub_label,
                sqlite_local_strftime(
                    Event.start_time, "%Y-%m-%d", hour_mod, min_mod
                ).alias("day"),
                Event.zones,
                fn.COUNT(Event.id).alias("count"),
            )
            .where(
                base_where
                & (Event.start_time >= period_start)
                & (Event.start_time <= period_end)
            )
            .group_by(
                Event.camera,
                Event.label,
                Event.sub_label,
                (Event.start_time + period_offset).cast("int") / (3600 * 24),
                Event.zones,
            )
            .namedtuples()
        )
        for g in period_groups:
            key = (
                g.camera,
                g.label,
                g.sub_label,
                g.day,
                json.dumps(g.zones, sort_keys=True) if g.zones is not None else None,
            )
            if key in grouped:
                grouped[key]["count"] += int(g.count or 0)
            else:
                grouped[key] = {
                    "camera": g.camera,
                    "label": g.label,
                    "sub_label": g.sub_label,
                    "day": g.day,
                    "zones": g.zones,
                    "count": int(g.count or 0),
                }

    return JSONResponse(content=sorted(grouped.values(), key=lambda x: x["day"]))
