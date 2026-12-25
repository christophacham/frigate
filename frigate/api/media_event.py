"""Event and label snapshot, thumbnail, clip, and preview media APIs."""

import logging
from datetime import datetime
from typing import Any
from urllib.parse import unquote

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Query, Request, Response
from peewee import DoesNotExist, fn

from frigate.api.api_util import api_error, find_tracked_object
from frigate.api.auth import require_camera_access
from frigate.api.defs.query.media_query_parameters import (
    Extension,
    MediaEventsSnapshotQueryParams,
)
from frigate.api.defs.tags import Tags
from frigate.api.media_preview import _resolve_cache_age, preview_gif
from frigate.config.camera.snapshots import SnapshotsConfig
from frigate.models import Event, ReviewSegment
from frigate.util.file import (
    get_event_snapshot_bytes,
    get_event_snapshot_path,
    get_event_thumbnail_bytes,
    load_event_snapshot_image,
)
from frigate.util.image import get_image_quality_params

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.media])
# Dynamic /{camera_name}/{label}/... routes must be mounted last in media.router.
label_router = APIRouter(tags=[Tags.media])


def _resolve_snapshot_settings(
    cfg: SnapshotsConfig, params: MediaEventsSnapshotQueryParams
) -> dict[str, Any]:
    return {
        "timestamp": cfg.timestamp
        if params.timestamp is None
        else bool(params.timestamp),
        "bounding_box": cfg.bounding_box if params.bbox is None else bool(params.bbox),
        "crop": cfg.crop if params.crop is None else bool(params.crop),
        "height": cfg.height if params.height is None else params.height,
        "quality": cfg.quality if params.quality is None else params.quality,
    }


def _blank_jpeg(
    height: int, width: int, *, cache_control: str | None = None
) -> Response:
    frame = np.zeros((height, width, 3), np.uint8)
    _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    headers = {"Cache-Control": cache_control} if cache_control else None
    return Response(jpg.tobytes(), media_type="image/jpeg", headers=headers)


@router.get(
    "/events/{event_id}/snapshot.jpg",
    description="Returns a snapshot image for the specified object id.",
)
async def event_snapshot(
    request: Request,
    event_id: str,
    params: MediaEventsSnapshotQueryParams = Depends(),
):
    event_complete = False
    jpg_bytes = None
    frame_time = 0

    try:
        ev = Event.get(Event.id == event_id, Event.end_time.is_null(False))
        await require_camera_access(ev.camera, request=request)
    except DoesNotExist:
        ev = None

    if ev is not None:
        event_complete = True
        if not ev.has_snapshot:
            return api_error("Snapshot not available", 404)
        try:
            cam_cfg = request.app.frigate_config.cameras[ev.camera]
            settings = _resolve_snapshot_settings(cam_cfg.snapshots, params)
            jpg_bytes, frame_time = get_event_snapshot_bytes(
                ev,
                ext="jpg",
                **settings,
                timestamp_style=cam_cfg.timestamp_style,
                colormap=request.app.frigate_config.model_for_camera(
                    ev.camera
                ).colormap,
            )
        except Exception:
            return api_error("Unknown error occurred", 404)
    else:
        camera_state, tracked_obj = find_tracked_object(request, event_id)
        if tracked_obj is not None:
            await require_camera_access(camera_state.name, request=request)
            try:
                settings = _resolve_snapshot_settings(
                    camera_state.camera_config.snapshots, params
                )
                jpg_bytes, frame_time = tracked_obj.get_img_bytes(ext="jpg", **settings)
            except Exception:
                return api_error("Ongoing event not found", 404)

    if jpg_bytes is None:
        return api_error("Live frame not available", 404)

    headers = {
        "Cache-Control": "private, max-age=31536000" if event_complete else "no-store",
        "X-Frame-Time": str(frame_time),
    }
    if params.download:
        headers["Content-Disposition"] = f"attachment; filename=snapshot-{event_id}.jpg"
    return Response(jpg_bytes, media_type="image/jpeg", headers=headers)


@router.get("/events/{event_id}/thumbnail.{extension}")
async def event_thumbnail(
    request: Request,
    event_id: str,
    extension: Extension,
    max_cache_age: int = Query(
        2592000, description="Max cache age in seconds. Default 30 days in seconds."
    ),
    format: str = Query(default="ios", json_schema_extra={"enum": ["ios", "android"]}),
):
    thumbnail_bytes = None
    event_complete = False
    try:
        ev: Event = Event.get(Event.id == event_id)
        await require_camera_access(ev.camera, request=request)
        event_complete = ev.end_time is not None
        thumbnail_bytes = get_event_thumbnail_bytes(ev)
    except DoesNotExist:
        pass

    if not thumbnail_bytes:
        camera_state, tracked_obj = find_tracked_object(request, event_id)
        if tracked_obj is not None:
            await require_camera_access(camera_state.name, request=request)
            try:
                thumbnail_bytes = tracked_obj.get_thumbnail(extension.value)
            except Exception:
                return api_error("Event not found", 404)

    if not thumbnail_bytes:
        return api_error("Event not found", 404)

    img = cv2.imdecode(np.frombuffer(thumbnail_bytes, dtype=np.uint8), flags=1)
    if img is None:
        return api_error("Event not found", 404)

    if format == "android":
        pad = int(img.shape[1] * 0.5)
        img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, (0, 0, 0))

    quality_params = None
    if extension in (Extension.jpg, Extension.jpeg):
        quality_params = [int(cv2.IMWRITE_JPEG_QUALITY), 70]
    elif extension == Extension.webp:
        quality_params = [int(cv2.IMWRITE_WEBP_QUALITY), 60]

    _, encoded = cv2.imencode(f".{extension.value}", img, quality_params)
    return Response(
        encoded.tobytes(),
        media_type=extension.get_mime_type(),
        headers={
            "Cache-Control": f"private, max-age={_resolve_cache_age(max_cache_age)}"
            if event_complete
            else "no-store",
        },
    )


@router.get("/events/{event_id}/snapshot-clean.webp")
async def event_snapshot_clean(request: Request, event_id: str, download: bool = False):
    webp_bytes = None
    try:
        ev = Event.get(Event.id == event_id)
    except DoesNotExist:
        return api_error("Event not found", 404)

    event_complete = ev.end_time is not None
    await require_camera_access(ev.camera, request=request)
    snapshot_config = request.app.frigate_config.cameras[ev.camera].snapshots
    if not (snapshot_config.enabled and ev.has_snapshot):
        return api_error("Snapshots must be enabled in the config", 404)

    if ev.end_time is None:
        try:
            _, tracked_obj = find_tracked_object(request, event_id)
            if tracked_obj is not None:
                webp_bytes = tracked_obj.get_clean_webp()
        except Exception:
            return api_error("Event not found", 404)

    if webp_bytes is None:
        try:
            image_path, is_clean = get_event_snapshot_path(ev, clean_only=True)
            if not is_clean or image_path is None:
                return api_error("Clean snapshot not available", 404)
            if image_path.endswith(".webp"):
                with open(image_path, "rb") as image_file:
                    webp_bytes = image_file.read()
            else:
                image = load_event_snapshot_image(ev, clean_only=True)[0]
                if image is None:
                    return api_error("Unable to load clean snapshot for event")
                ret, webp_data = cv2.imencode(
                    ".webp", image, get_image_quality_params("webp", None)
                )
                if not ret:
                    return api_error("Unable to convert snapshot to webp")
                webp_bytes = webp_data.tobytes()
        except Exception:
            logger.error("Unable to load clean snapshot for event: %s", ev.id)
            return api_error("Unable to load clean snapshot for event")

    headers = {
        "Cache-Control": "private, max-age=31536000" if event_complete else "no-cache",
    }
    if download:
        headers["Content-Disposition"] = (
            f"attachment; filename=snapshot-{event_id}-clean.webp"
        )
    return Response(webp_bytes, media_type="image/webp", headers=headers)


@router.get("/events/{event_id}/clip.mp4")
async def event_clip(
    request: Request,
    event_id: str,
    padding: int = Query(0, description="Padding to apply to clip."),
):
    from frigate.api.media import recording_clip

    try:
        ev: Event = Event.get(Event.id == event_id)
    except DoesNotExist:
        return api_error("Event not found", 404)

    await require_camera_access(ev.camera, request=request)
    if not ev.has_clip:
        return api_error("Clip not available", 404)

    end_ts = (
        datetime.now().timestamp() if ev.end_time is None else ev.end_time + padding
    )
    return await recording_clip(request, ev.camera, ev.start_time - padding, end_ts)


@router.get("/review/{review_id}/clip.mp4")
async def review_clip(
    request: Request,
    review_id: str,
    padding: int = Query(0, description="Padding to apply to clip."),
):
    from frigate.api.media import recording_clip

    try:
        review: ReviewSegment = ReviewSegment.get(ReviewSegment.id == review_id)
    except DoesNotExist:
        return api_error("Review not found", 404)

    await require_camera_access(review.camera, request=request)
    end_ts = (
        datetime.now().timestamp()
        if review.end_time is None
        else review.end_time + padding
    )
    return await recording_clip(
        request, review.camera, review.start_time - padding, end_ts
    )


@router.get("/events/{event_id}/preview.gif")
async def event_preview(request: Request, event_id: str):
    try:
        ev: Event = Event.get(Event.id == event_id)
    except DoesNotExist:
        return api_error("Event not found", 404)

    await require_camera_access(ev.camera, request=request)
    end_ts = ev.start_time + (
        min(ev.end_time - ev.start_time, 20) if ev.end_time else 20
    )
    return await preview_gif(request, ev.camera, ev.start_time, end_ts)


@label_router.get(
    "/{camera_name}/{label}/best.jpg", dependencies=[Depends(require_camera_access)]
)
@label_router.get(
    "/{camera_name}/{label}/thumbnail.jpg",
    dependencies=[Depends(require_camera_access)],
)
async def label_thumbnail(request: Request, camera_name: str, label: str):
    label = unquote(label)
    query = Event.select(fn.MAX(Event.id)).where(Event.camera == camera_name)
    if label != "any":
        query = query.where(Event.label == label)
    try:
        return await event_thumbnail(request, query.scalar(), Extension.jpg, 60)
    except DoesNotExist:
        return _blank_jpeg(175, 175, cache_control="no-store")


@label_router.get(
    "/{camera_name}/{label}/clip.mp4", dependencies=[Depends(require_camera_access)]
)
async def label_clip(request: Request, camera_name: str, label: str):
    label = unquote(label)
    query = Event.select(fn.MAX(Event.id)).where(
        Event.camera == camera_name,
        Event.has_clip == True,  # noqa: E712
    )
    if label != "any":
        query = query.where(Event.label == label)
    try:
        return await event_clip(request, query.get().id, 0)
    except DoesNotExist:
        return api_error("Event not found", 404)


@label_router.get(
    "/{camera_name}/{label}/snapshot.jpg", dependencies=[Depends(require_camera_access)]
)
async def label_snapshot(request: Request, camera_name: str, label: str):
    """Returns the snapshot image from the latest event for the given camera and label combo"""
    label = unquote(label)
    query = Event.select(Event.id).where(
        Event.camera == camera_name,
        Event.has_snapshot == True,  # noqa: E712
    )
    if label != "any":
        query = query.where(Event.label == label)
    try:
        ev: Event = query.order_by(Event.start_time.desc()).get()
        return await event_snapshot(request, ev.id, MediaEventsSnapshotQueryParams())
    except DoesNotExist:
        return _blank_jpeg(720, 1280)
