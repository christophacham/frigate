"""Tool execution implementations for the chat API."""

import asyncio
import base64
import json
import logging
import operator
from datetime import datetime
from functools import reduce
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import Request
from peewee import fn

from frigate.api.api_util import filter_allowed_cameras
from frigate.api.chat_util import (
    distance_to_score,
    format_local_time,
    fuse_scores,
    hydrate_event,
    parse_iso_to_timestamp,
)
from frigate.api.config_util import apply_camera_state
from frigate.api.defs.query.events_query_parameters import EventsQueryParams
from frigate.api.event import _build_attribute_filter_clause, events
from frigate.api.export import _build_export_job, _validate_export_source
from frigate.config import FrigateConfig
from frigate.config.classification import SemanticSearchModelEnum
from frigate.jobs.export import ExportQueueFullError
from frigate.models import Event, Export, ExportCase, ReviewSegment
from frigate.record.export import PlaybackSourceEnum
from frigate.util.file import load_event_snapshot_image
from frigate.util.object_names import get_categorized_object_names

logger = logging.getLogger("frigate.api.chat")

_THREAT_LABELS = {0: "normal", 1: "needs_review", 2: "security_concern"}


def _embeddings_language(config: FrigateConfig) -> Literal["english", "multi"]:
    """Return language capability of the configured embeddings model."""
    if config.semantic_search.model == SemanticSearchModelEnum.jinav1:
        return "english"
    return "multi"


def _resolve_zones(
    zones: list[str],
    config: FrigateConfig,
    target_cameras: list[str],
) -> list[str]:
    """Map zone names or friendly names to canonical config keys, case-insensitively."""
    if not zones:
        return zones

    lookup: dict[str, str] = {}
    for camera_id in target_cameras:
        camera_config = config.cameras.get(camera_id)
        if camera_config is None:
            continue
        for zone_name, zone_config in camera_config.zones.items():
            lookup.setdefault(zone_name.lower(), zone_name)
            lookup.setdefault(
                zone_config.get_formatted_name(zone_name).lower(), zone_name
            )
    return [lookup.get(z.lower(), z) for z in zones]


def _query_and_rank_vec_events(
    vec_ids: set[str],
    visual_distances: dict[str, float],
    description_distances: dict[str, float],
    context: Any,
    limit: int,
    *,
    after: float | None,
    before: float | None,
    cameras: list[str] | None,
    zones: list[str] | None,
    extra_clauses: list[Any] | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Filter vector candidates by structured clauses, fuse scores, and hydrate."""
    clauses: list[Any] = [Event.id.in_(list(vec_ids))]
    if after is not None:
        clauses.append(Event.start_time >= after)
    if before is not None:
        clauses.append(Event.start_time <= before)
    if cameras:
        clauses.append(Event.camera.in_(cameras))
    if extra_clauses:
        clauses.extend(extra_clauses)
    if zones:
        clauses.append(
            reduce(operator.or_, [Event.zones.cast("text") % f'*"{z}"*' for z in zones])
        )

    eligible = {e.id: e for e in Event.select().where(reduce(operator.and_, clauses))}
    scored: list[tuple[str, float]] = []
    for eid in eligible:
        v_score = (
            distance_to_score(visual_distances[eid], context.thumb_stats)
            if eid in visual_distances
            else None
        )
        d_score = (
            distance_to_score(description_distances[eid], context.desc_stats)
            if eid in description_distances
            else None
        )
        fused = fuse_scores(v_score, d_score)
        if fused is None or (min_score is not None and fused < min_score):
            continue
        scored.append((eid, fused))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [hydrate_event(eligible[eid], score=score) for eid, score in scored[:limit]]


def _encode_frame_data_url(frame: np.ndarray, target_height: int = 480) -> str:
    """Downscale a BGR frame and encode it as a JPEG data URL for the model."""
    height, width = frame.shape[:2]
    if height > target_height:
        scale = target_height / height
        frame = cv2.resize(
            frame,
            (int(width * scale), target_height),
            interpolation=cv2.INTER_AREA,
        )
    _, img_encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(img_encoded.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _request_roles(request: Request) -> list[str]:
    """Roles from the auth proxy header, split on the configured separator."""
    separator = request.app.frigate_config.proxy.separator
    header = request.headers.get("remote-role", "")
    return [r.strip() for r in header.split(separator) if r.strip()]


async def _execute_search_objects(
    request: Request,
    arguments: dict[str, Any],
    allowed_cameras: list[str],
) -> list[dict[str, Any]] | dict[str, Any]:
    """Execute search_objects via semantic search or standard event filters."""
    config = request.app.frigate_config
    raw_query = arguments.get("semantic_query")
    semantic_query = raw_query.strip() or None if isinstance(raw_query, str) else None

    if semantic_query and getattr(config.semantic_search, "enabled", False):
        return await _execute_search_objects_semantic(
            request, arguments, allowed_cameras, semantic_query
        )

    zones = arguments.get("zones")
    if isinstance(zones, list):
        camera_arg = arguments.get("camera")
        target_cameras = (
            [camera_arg] if camera_arg and camera_arg != "all" else allowed_cameras
        )
        zones = ",".join(_resolve_zones(zones, config, target_cameras))
    elif zones is None:
        zones = "all"

    query_params = EventsQueryParams(
        cameras=arguments.get("camera", "all"),
        labels=arguments.get("label", "all"),
        sub_labels=arguments.get("sub_label", "all"),
        attributes=arguments.get("attribute") or "all",
        zones=zones,
        zone=zones,
        after=parse_iso_to_timestamp(arguments.get("after")),
        before=parse_iso_to_timestamp(arguments.get("before")),
        limit=arguments.get("limit", 25),
    )
    try:
        response = events(query_params, allowed_cameras)
        return json.loads(response.body.decode("utf-8"))
    except Exception as e:
        logger.exception("Error executing search_objects: %s", e)
        return {"success": False, "message": "Error searching objects"}


async def _execute_search_objects_semantic(
    request: Request,
    arguments: dict[str, Any],
    allowed_cameras: list[str],
    semantic_query: str,
) -> list[dict[str, Any]]:
    """Search objects via fused thumbnail + description embeddings."""
    config = request.app.frigate_config
    context = request.app.embeddings
    if context is None:
        logger.warning(
            "semantic_query supplied but embeddings context is unavailable; returning empty results"
        )
        return []

    camera_arg = arguments.get("camera")
    if camera_arg and camera_arg != "all":
        if camera_arg not in allowed_cameras:
            return []
        cameras = [camera_arg]
    else:
        cameras = list(allowed_cameras) if allowed_cameras else []
    if not cameras:
        return []

    after = parse_iso_to_timestamp(arguments.get("after"))
    before = parse_iso_to_timestamp(arguments.get("before"))
    raw_zones = arguments.get("zones")
    zones = (
        _resolve_zones(raw_zones, config, cameras)
        if isinstance(raw_zones, list) and raw_zones
        else None
    )
    limit = max(1, min(int(arguments.get("limit", 25)), 100))

    visual_distances: dict[str, float] = {}
    description_distances: dict[str, float] = {}
    try:
        rows = await asyncio.to_thread(context.search_thumbnail, semantic_query)
        visual_distances = {row[0]: row[1] for row in rows}
    except Exception:
        logger.exception(
            "search_thumbnail failed for semantic_query: %s", semantic_query
        )
    try:
        rows = await asyncio.to_thread(context.search_description, semantic_query)
        description_distances = {row[0]: row[1] for row in rows}
    except Exception:
        logger.exception(
            "search_description failed for semantic_query: %s", semantic_query
        )

    vec_ids = set(visual_distances) | set(description_distances)
    if not vec_ids:
        return []

    extra_clauses: list[Any] = []
    if label := arguments.get("label"):
        extra_clauses.append(Event.label == label)
    if sub_label := arguments.get("sub_label"):
        extra_clauses.append(
            fn.LOWER(Event.sub_label.cast("text")) == sub_label.lower()
        )
    if attribute := arguments.get("attribute"):
        if attribute_clause := _build_attribute_filter_clause(attribute):
            extra_clauses.append(attribute_clause)

    return _query_and_rank_vec_events(
        vec_ids,
        visual_distances,
        description_distances,
        context,
        limit,
        after=after,
        before=before,
        cameras=cameras,
        zones=zones,
        extra_clauses=extra_clauses,
    )


async def _execute_find_similar_objects(
    request: Request,
    arguments: dict[str, Any],
    allowed_cameras: list[str],
) -> dict[str, Any]:
    """Execute the find_similar_objects tool."""
    config = request.app.frigate_config
    if not getattr(config.semantic_search, "enabled", False):
        return {
            "error": "semantic_search_disabled",
            "message": (
                "Semantic search must be enabled to find similar objects. "
                "Enable it in the Frigate config under semantic_search."
            ),
        }
    context = request.app.embeddings
    if context is None:
        return {
            "error": "semantic_search_disabled",
            "message": "Embeddings context is not available.",
        }

    event_id = arguments.get("event_id")
    if not event_id:
        return {"error": "missing_event_id", "message": "event_id is required."}
    try:
        anchor = Event.get(Event.id == event_id)
    except Event.DoesNotExist:
        return {
            "error": "anchor_not_found",
            "message": f"Could not find event {event_id}.",
        }

    after = parse_iso_to_timestamp(arguments.get("after"))
    before = parse_iso_to_timestamp(arguments.get("before"))
    raw_cameras = arguments.get("cameras")
    cameras = (
        [c for c in raw_cameras if c in allowed_cameras]
        if raw_cameras
        else (list(allowed_cameras) if allowed_cameras else None)
    )
    labels = arguments.get("labels") or [anchor.label]
    sub_labels = arguments.get("sub_labels")
    zones = arguments.get("zones")
    if zones:
        zones = _resolve_zones(zones, config, cameras or list(allowed_cameras))

    similarity_mode = arguments.get("similarity_mode", "fused")
    if similarity_mode not in ("visual", "semantic", "fused"):
        similarity_mode = "fused"
    min_score = arguments.get("min_score")
    limit = max(1, min(int(arguments.get("limit", 10)), 50))

    visual_distances: dict[str, float] = {}
    description_distances: dict[str, float] = {}
    try:
        if similarity_mode in ("visual", "fused"):
            rows = await asyncio.to_thread(context.search_thumbnail, anchor)
            visual_distances = {row[0]: row[1] for row in rows}
        if similarity_mode in ("semantic", "fused"):
            query_text = (
                (anchor.data or {}).get("description")
                or anchor.sub_label
                or anchor.label
            )
            rows = await asyncio.to_thread(context.search_description, query_text)
            description_distances = {row[0]: row[1] for row in rows}
    except Exception:
        logger.exception("Similarity search failed")
        return {
            "error": "similarity_search_failed",
            "message": "Failed to run similarity search.",
        }

    vec_ids = (set(visual_distances) | set(description_distances)) - {anchor.id}
    candidate_truncated = (
        len(visual_distances) >= 100 or len(description_distances) >= 100
    )
    if not vec_ids:
        return {
            "anchor": hydrate_event(anchor),
            "results": [],
            "similarity_mode": similarity_mode,
            "candidate_truncated": candidate_truncated,
        }

    extra_clauses: list[Any] = []
    if labels:
        extra_clauses.append(Event.label.in_(labels))
    if sub_labels:
        extra_clauses.append(Event.sub_label.in_(sub_labels))

    results = _query_and_rank_vec_events(
        vec_ids,
        visual_distances,
        description_distances,
        context,
        limit,
        after=after,
        before=before,
        cameras=cameras,
        zones=zones,
        extra_clauses=extra_clauses,
        min_score=min_score,
    )
    return {
        "anchor": hydrate_event(anchor),
        "results": results,
        "similarity_mode": similarity_mode,
        "candidate_truncated": candidate_truncated,
    }


async def _execute_get_live_context(
    request: Request,
    camera: str,
    allowed_cameras: list[str],
) -> dict[str, Any]:
    if not camera or camera in ("*", "all"):
        return {
            "error": (
                "get_live_context requires a single camera name; wildcards "
                "are not supported. Call this tool once per camera."
            ),
            "available_cameras": allowed_cameras,
        }
    if camera not in allowed_cameras:
        return {
            "error": f"Camera '{camera}' not found or access denied",
            "available_cameras": allowed_cameras,
        }
    if camera not in request.app.frigate_config.cameras:
        return {"error": f"Camera '{camera}' not found"}

    try:
        frame_processor = request.app.detected_frames_processor
        camera_state = frame_processor.get_camera_state(camera)
        if camera_state is None:
            return {"error": f"Camera '{camera}' state not available"}

        with camera_state.current_frame_lock:
            tracked_objects = camera_state.tracked_objects.copy()
            frame_time = camera_state.current_frame_time

        detections = [
            {
                "label": obj_dict.get("label"),
                "zones": obj_dict.get("current_zones", []),
                "sub_label": obj_dict.get("sub_label"),
                "stationary": obj_dict.get("stationary", False),
            }
            for tracked_obj in tracked_objects.values()
            if (obj_dict := tracked_obj.to_dict()).get("frame_time") == frame_time
        ]
        result: dict[str, Any] = {
            "camera": camera,
            "timestamp": frame_time,
            "detections": detections,
        }

        chat_client = request.app.genai_manager.chat_client
        if chat_client is not None and chat_client.supports_vision:
            try:
                frame = frame_processor.get_current_frame(camera, {})
                if frame is not None:
                    result["_image_url"] = _encode_frame_data_url(frame)
            except Exception as e:
                logger.debug("Failed to get live frame for %s: %s", camera, e)
        return result
    except Exception as e:
        logger.exception("Error executing get_live_context: %s", e)
        return {"error": "Error getting live context"}


async def _execute_set_camera_state(
    request: Request,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    if "admin" not in _request_roles(request):
        return {"error": "Admin privileges required to change camera settings."}

    camera = arguments.get("camera", "").strip()
    feature = arguments.get("feature", "").strip()
    value = arguments.get("value", "").strip()
    if not camera or not feature or not value:
        return {"error": "camera, feature, and value are all required."}

    ok, _, error = apply_camera_state(
        request.app.dispatcher,
        request.app.frigate_config,
        camera,
        feature,
        value,
        allow_sub_commands=False,
        camera_param_label="camera",
        trailing_period=True,
    )
    if not ok:
        return {"error": error}
    return {"success": True, "camera": camera, "feature": feature, "value": value}


def _execute_get_categorized_object_names(
    request: Request,
    allowed_cameras: list[str],
) -> dict[str, Any]:
    names = get_categorized_object_names(request.app.frigate_config, allowed_cameras)
    if not names:
        return {
            "names": {},
            "message": "No names configured; search by label or semantic_query.",
        }
    return {"names": names}


def _execute_get_export_cases(allowed_cameras: list[str]) -> dict[str, Any]:
    """List export cases with how many accessible exports each one holds."""
    counts = dict(
        Export.select(Export.export_case, fn.COUNT(Export.id))
        .where(Export.camera << allowed_cameras, Export.export_case.is_null(False))
        .group_by(Export.export_case)
        .tuples()
    )
    cases = [
        {
            "id": case.id,
            "name": case.name,
            "description": case.description,
            "created_at_local": (
                format_local_time(case.created_at.timestamp())
                if isinstance(case.created_at, datetime)
                else str(case.created_at)
            ),
            "export_count": counts.get(case.id, 0),
        }
        for case in ExportCase.select().order_by(ExportCase.created_at.desc())
    ]
    if not cases:
        return {"cases": [], "message": "No export cases exist yet."}
    return {"cases": cases}


async def _execute_create_export(
    request: Request,
    arguments: dict[str, Any],
    allowed_cameras: list[str],
) -> dict[str, Any]:
    """Queue a recording export, optionally attached to an existing case."""
    from frigate.api import chat as chat_mod

    config = request.app.frigate_config
    camera = (arguments.get("camera") or "").strip()
    start_time = parse_iso_to_timestamp(arguments.get("start_time"))
    end_time = parse_iso_to_timestamp(arguments.get("end_time"))
    name = (arguments.get("name") or "").strip() or None

    if not camera or start_time is None or end_time is None:
        return {"error": "camera, start_time, and end_time are all required."}
    if camera not in config.cameras:
        return {"error": f"Camera '{camera}' not found."}
    if camera not in allowed_cameras:
        return {"error": f"Camera '{camera}' not found or access denied"}
    if end_time <= start_time:
        return {"error": "end_time must be after start_time."}

    try:
        playback_source = PlaybackSourceEnum(arguments.get("source") or "recordings")
    except ValueError:
        return {"error": "source must be 'recordings' or 'preview'."}

    export_case_id = (arguments.get("export_case_id") or "").strip() or None
    if export_case_id is not None:
        if "admin" not in _request_roles(request):
            return {"error": "Only admins can attach exports to an existing case."}
        try:
            ExportCase.get(ExportCase.id == export_case_id)
        except ExportCase.DoesNotExist:
            return {"error": f"Export case '{export_case_id}' not found."}

    if source_error := _validate_export_source(
        camera, start_time, end_time, playback_source
    ):
        return {"error": source_error}

    export_job = _build_export_job(
        camera,
        start_time,
        end_time,
        name,
        None,
        playback_source,
        export_case_id,
        chapters=config.cameras[camera].record.export.chapters,
    )
    try:
        chat_mod.start_export_job(config, export_job)
    except ExportQueueFullError:
        return {"error": "Export queue is full. Try again once current exports finish."}

    return {
        "success": True,
        "export_id": export_job.id,
        "status": "queued",
        "camera": camera,
        "name": name,
        "source": playback_source.value,
        "start_time_local": format_local_time(start_time),
        "end_time_local": format_local_time(end_time),
        "export_case_id": export_case_id,
        "message": "Export queued. It will appear on the Export page when finished.",
    }


async def _execute_get_event_image(
    request: Request,
    arguments: dict[str, Any],
    allowed_cameras: list[str],
) -> dict[str, Any]:
    """Attach an event's thumbnail or snapshot for a vision model to view."""
    from frigate.api import chat as chat_mod

    event_id = (arguments.get("event_id") or "").strip()
    if not event_id:
        return {"error": "event_id is required."}

    image_type = arguments.get("image") or "thumbnail"
    if image_type not in ("thumbnail", "snapshot"):
        return {"error": "image must be 'thumbnail' or 'snapshot'."}

    try:
        event = Event.get(Event.id == event_id)
    except Event.DoesNotExist:
        return {"error": f"Could not find event {event_id}."}
    if event.camera not in allowed_cameras:
        return {"error": f"Event {event_id} not found or access denied"}

    chat_client = request.app.genai_manager.chat_client
    if chat_client is None or not chat_client.supports_vision:
        return {
            "error": (
                "The configured chat model does not support vision, so images "
                "cannot be viewed."
            )
        }

    note = None
    frame = None
    if image_type == "snapshot":
        if event.has_snapshot:
            frame, _ = load_event_snapshot_image(event)
        if frame is None:
            note = "Snapshot not available; returning the thumbnail instead."
            image_type = "thumbnail"

    if frame is None and (thumbnail := chat_mod.get_event_thumbnail_bytes(event)):
        frame = cv2.imdecode(np.frombuffer(thumbnail, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": f"No image is available for event {event_id}."}

    result: dict[str, Any] = {
        "id": event.id,
        "camera": event.camera,
        "label": event.label,
        "sub_label": event.sub_label,
        "zones": event.zones,
        "start_time_local": format_local_time(event.start_time),
        "image": image_type,
        "_image_url": _encode_frame_data_url(frame),
        "_image_text": (
            f"Here is the {image_type} for event {event.id} "
            f"({event.sub_label or event.label} on {event.camera})."
        ),
    }
    if event.end_time is not None:
        result["end_time_local"] = format_local_time(event.end_time)
    if description := (event.data or {}).get("description"):
        result["description"] = description
    if note:
        result["note"] = note
    return result


def _execute_get_profile_status(request: Request) -> dict[str, Any]:
    """Return profile status including active profile and activation timestamps."""
    profile_manager = getattr(request.app, "profile_manager", None)
    if profile_manager is None:
        return {"error": "Profile manager is not available."}

    info = profile_manager.get_profile_info()
    last_activated = {}
    for name, ts in info.get("last_activated", {}).items():
        try:
            last_activated[name] = format_local_time(ts)
        except (TypeError, ValueError, OSError):
            last_activated[name] = str(ts)

    return {
        "active_profile": info.get("active_profile"),
        "profiles": info.get("profiles", []),
        "last_activated": last_activated,
    }


def _execute_get_recap(
    arguments: dict[str, Any],
    allowed_cameras: list[str],
) -> dict[str, Any]:
    """Fetch review segments with GenAI metadata for a time period."""
    after_str = arguments.get("after")
    before_str = arguments.get("before")
    if (after := parse_iso_to_timestamp(after_str)) is None:
        return {"error": f"Invalid 'after' timestamp: {after_str}"}
    if (before := parse_iso_to_timestamp(before_str)) is None:
        return {"error": f"Invalid 'before' timestamp: {before_str}"}

    cameras = arguments.get("cameras", "all")
    camera_list = filter_allowed_cameras(cameras, allowed_cameras)
    if cameras != "all" and not camera_list:
        return {"events": [], "message": "No accessible cameras matched."}

    clauses = [
        (ReviewSegment.start_time < before)
        & ((ReviewSegment.end_time.is_null(True)) | (ReviewSegment.end_time > after)),
        ReviewSegment.camera << camera_list,
    ]
    if severity_filter := arguments.get("severity"):
        clauses.append(ReviewSegment.severity == severity_filter)

    try:
        rows = (
            ReviewSegment.select(
                ReviewSegment.camera,
                ReviewSegment.start_time,
                ReviewSegment.end_time,
                ReviewSegment.severity,
                ReviewSegment.data,
            )
            .where(reduce(operator.and_, clauses))
            .order_by(ReviewSegment.start_time.asc())
            .limit(100)
            .dicts()
            .iterator()
        )

        recap_events: list[dict[str, Any]] = []
        for row in rows:
            data = row.get("data") or {}
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except json.JSONDecodeError:
                    data = {}

            event: dict[str, Any] = {
                "camera": row["camera"].replace("_", " ").title(),
                "severity": row.get("severity", "detection"),
            }
            if isinstance(metadata := data.get("metadata"), dict):
                if metadata.get("title"):
                    event["title"] = metadata["title"]
                if metadata.get("scene"):
                    event["description"] = metadata["scene"]
                if (threat := metadata.get("potential_threat_level")) is not None:
                    event["threat_level"] = _THREAT_LABELS.get(threat, str(threat))

            if "description" not in event:
                for key in ("objects", "zones", "audio"):
                    if val := data.get(key):
                        event[key] = val

            start_ts, end_ts = row.get("start_time"), row.get("end_time")
            if start_ts is not None:
                try:
                    event["time"] = datetime.fromtimestamp(start_ts).strftime(
                        "%I:%M %p"
                    )
                except (TypeError, ValueError, OSError):
                    pass
            if end_ts is not None and start_ts is not None:
                try:
                    event["duration_seconds"] = round(end_ts - start_ts)
                except (TypeError, ValueError):
                    pass

            recap_events.append(event)

        if not recap_events:
            return {
                "events": [],
                "message": "No activity was found during this time period.",
            }
        return {"events": recap_events}
    except Exception as e:
        logger.exception("Error executing get_recap: %s", e)
        return {"error": "Failed to fetch recap data."}
