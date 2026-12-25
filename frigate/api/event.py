"""Event APIs."""

import asyncio
import datetime
import logging
import os
import random
import string
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.params import Depends
from fastapi.responses import JSONResponse
from peewee import DoesNotExist
from playhouse.shortcuts import model_to_dict

from frigate.api import event_search, trigger
from frigate.api.api_util import (
    GenericResponse,
    api_error,
    api_ok,
    find_tracked_object,
    plus_rate_limited_response,
)
from frigate.api.auth import (
    allow_any_authenticated,
    require_camera_access,
    require_role,
)
from frigate.api.defs.query.events_query_parameters import RegenerateQueryParameters
from frigate.api.defs.request.events_body import (
    EventsAttributesBody,
    EventsCreateBody,
    EventsDeleteBody,
    EventsDescriptionBody,
    EventsEndBody,
    EventsLPRBody,
    EventsSubLabelBody,
    SubmitPlusBody,
)
from frigate.api.defs.response.event_response import (
    EventCreateResponse,
    EventMultiDeleteResponse,
    EventResponse,
    EventUploadPlusResponse,
)
from frigate.api.defs.tags import Tags
from frigate.api.event_search import (
    _build_attribute_filter_clause as _build_attribute_filter_clause,
)
from frigate.api.event_search import events as events
from frigate.comms.event_metadata_updater import EventMetadataTypeEnum
from frigate.config.classification import ObjectClassificationType
from frigate.const import CLIPS_DIR
from frigate.embeddings import EmbeddingsContext
from frigate.models import Event, Timeline
from frigate.plus import PlusRateLimitError
from frigate.util.file import load_event_snapshot_image
from frigate.util.path import safe_join

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.events])

# event.data key holding a Frigate+ image id until its annotation is uploaded
PLUS_PENDING_ID_KEY = "plus_pending_id"

# Preserve exact route registration order for Starlette matching and OpenAPI spec.
router.routes.extend(event_search.router.routes[:2])


def _log_error(message: str, status_code: int = 400) -> JSONResponse:
    logger.error(message)
    return api_error(message, status_code)


async def _fetch_event(
    request: Request, event_id: str, *, period: bool = False, log: bool = False
) -> tuple[Event | None, JSONResponse | None]:
    try:
        ev = Event.get(Event.id == event_id)
        await require_camera_access(ev.camera, request=request)
        return ev, None
    except DoesNotExist:
        msg = f"Event {event_id} not found{'.' if period else ''}"
        return None, (_log_error(msg, 404) if log else api_error(msg, 404))


async def _ensure_event_or_tracked(
    request: Request, event_id: str
) -> JSONResponse | None:
    try:
        ev: Event | None = Event.get(Event.id == event_id)
        await require_camera_access(ev.camera, request=request)
    except DoesNotExist:
        ev = None
    _, tracked = find_tracked_object(request, event_id)
    if not ev and not tracked:
        return api_error(f"Event {event_id} not found.", 404)
    return None


@router.get(
    "/event_ids",
    response_model=list[EventResponse],
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get events by ids",
    description="""Gets events by a list of ids.
    Returns a list of events.
    """,
)
async def event_ids(ids: str, request: Request):
    id_list = ids.split(",")
    try:
        rows = list(Event.select().where(Event.id << id_list).dicts().iterator())
    except Exception:
        return api_error("Events not found")

    for ev in rows:
        await require_camera_access(ev["camera"], request=request)
    return JSONResponse(rows)


router.routes.extend(event_search.router.routes[2:])


@router.get(
    "/events/{event_id}",
    response_model=EventResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get event by id",
    description="Gets an event by its id.",
)
async def event(event_id: str, request: Request):
    try:
        ev = Event.get(Event.id == event_id)
        await require_camera_access(ev.camera, request=request)
        return model_to_dict(ev)
    except DoesNotExist:
        return JSONResponse(content="Event not found", status_code=404)


@router.post(
    "/events/{event_id}/plus",
    response_model=EventUploadPlusResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Send event to Frigate+",
    description="""Sends an event to Frigate+.
    Returns a success message or an error if the event is not found.
    """,
)
async def send_to_plus(request: Request, event_id: str, body: SubmitPlusBody = None):
    plus_api = request.app.frigate_config.plus_api
    if not plus_api.is_active():
        return _log_error("PLUS_API_KEY environment variable is not set")

    ev, err = await _fetch_event(request, event_id, log=True)
    if err is not None or ev is None:
        return err

    include_annotation = (
        body.include_annotation
        if body is not None and ev.data.get("box") is not None
        else None
    )
    if ev.end_time is None:
        logger.error("Unable to load clean snapshot for in-progress event: %s", ev.id)
        return api_error("Unable to load clean snapshot for in-progress event")
    if ev.plus_id:
        return _log_error("Already submitted to plus")

    plus_id = ev.data.get(PLUS_PENDING_ID_KEY)
    if plus_id is None:
        try:
            image, is_clean = load_event_snapshot_image(ev, clean_only=True)
        except Exception:
            logger.error("Unable to load clean snapshot for event: %s", ev.id)
            return api_error("Unable to load clean snapshot for event")
        if not is_clean or image is None or image.size == 0:
            logger.error("Unable to find clean snapshot for event: %s", ev.id)
            return api_error("Unable to find clean snapshot for event")

        try:
            plus_id = await asyncio.to_thread(plus_api.upload_image, image, ev.camera)
        except PlusRateLimitError as rate_err:
            return plus_rate_limited_response(rate_err)
        except Exception as ex:
            logger.exception(ex)
            return api_error("Error uploading image")

        if include_annotation is not None:
            ev.data[PLUS_PENDING_ID_KEY] = plus_id
            ev.save()

    if include_annotation is not None:
        try:
            await asyncio.to_thread(
                plus_api.add_annotation, plus_id, ev.data["box"], ev.label
            )
        except PlusRateLimitError as rate_err:
            return plus_rate_limited_response(rate_err)
        except ValueError:
            return _log_error("Error uploading annotation, unsupported label provided.")
        except Exception as ex:
            logger.exception(ex)
            return api_error("Error uploading annotation")

    ev.plus_id = plus_id
    ev.data.pop(PLUS_PENDING_ID_KEY, None)
    ev.save()
    return api_ok(plus_id=plus_id)


@router.put(
    "/events/{event_id}/false_positive",
    response_model=EventUploadPlusResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Submit false positive to Frigate+",
    description="""Submit an event as a false positive to Frigate+.
    This endpoint is the same as the standard Frigate+ submission endpoint,
    but is specifically for marking an event as a false positive.""",
)
async def false_positive(request: Request, event_id: str):
    plus_api = request.app.frigate_config.plus_api
    if not plus_api.is_active():
        return _log_error("PLUS_API_KEY environment variable is not set")

    ev, err = await _fetch_event(request, event_id, log=True)
    if err is not None or ev is None:
        return err
    if ev.data.get("box") is None:
        return _log_error("Events prior to 0.13 cannot be submitted as false positives")
    if ev.false_positive:
        return _log_error("False positive already submitted to Frigate+")

    if not ev.plus_id:
        plus_response = await send_to_plus(request, event_id)
        if plus_response.status_code != 200:
            return plus_response
        ev = Event.get(Event.id == event_id)

    score = (
        ev.data["top_score"] or ev.top_score
        if ev.data["score"] is None
        else ev.data["score"]
    )
    try:
        await asyncio.to_thread(
            plus_api.add_false_positive,
            ev.plus_id,
            ev.data["region"],
            ev.data["box"],
            score,
            ev.label,
            ev.model_hash,
            ev.model_type,
            ev.detector_type,
        )
    except PlusRateLimitError as rate_err:
        return plus_rate_limited_response(rate_err)
    except ValueError:
        return _log_error("Error uploading false positive, unsupported label provided.")
    except Exception as ex:
        logger.exception(ex)
        return api_error("Error uploading false positive")

    ev.false_positive = True
    ev.save()
    return api_ok(plus_id=ev.plus_id)


@router.post(
    "/events/{event_id}/sub_label",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Set event sub label",
    description="""Sets an event's sub label.
    Returns a success message or an error if the event is not found.
    """,
)
async def set_sub_label(request: Request, event_id: str, body: EventsSubLabelBody):
    if err := await _ensure_event_or_tracked(request, event_id):
        return err

    new_sub_label = None if body.subLabel == "" else body.subLabel
    new_score = None if body.subLabel == "" else body.subLabelScore
    request.app.event_metadata_updater.publish(
        (event_id, new_sub_label, new_score), EventMetadataTypeEnum.sub_label.value
    )
    return api_ok(
        f"Event {event_id} sub label set to {new_sub_label if new_sub_label is not None else 'None'}"
    )


@router.post(
    "/events/{event_id}/recognized_license_plate",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Set event license plate",
    description="""Sets an event's license plate.
    Returns a success message or an error if the event is not found.
    """,
)
async def set_plate(request: Request, event_id: str, body: EventsLPRBody):
    if err := await _ensure_event_or_tracked(request, event_id):
        return err

    new_plate = (
        None if body.recognizedLicensePlate == "" else body.recognizedLicensePlate
    )
    new_score = (
        None if body.recognizedLicensePlate == "" else body.recognizedLicensePlateScore
    )
    request.app.event_metadata_updater.publish(
        (event_id, "recognized_license_plate", new_plate, new_score),
        EventMetadataTypeEnum.attribute.value,
    )
    return api_ok(
        f"Event {event_id} license plate set to {new_plate if new_plate is not None else 'None'}"
    )


@router.post(
    "/events/{event_id}/attributes",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Set custom classification attributes",
    description=(
        "Sets an event's custom classification attributes for all attribute-type "
        "models that apply to the event's object type."
    ),
)
async def set_attributes(request: Request, event_id: str, body: EventsAttributesBody):
    ev, err = await _fetch_event(request, event_id, period=True)
    if err is not None or ev is None:
        return err

    selected = set(body.attributes or [])
    applied: list[dict[str, str | float | None]] = []

    for model_key, cfg in request.app.frigate_config.classification.custom.items():
        if (
            not cfg.enabled
            or not cfg.object_config
            or cfg.object_config.classification_type
            != ObjectClassificationType.attribute
            or ev.label not in (cfg.object_config.objects or [])
        ):
            continue

        dataset_dir = safe_join(CLIPS_DIR, model_key, "dataset")
        available = (
            {
                name
                for name in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, name))
            }
            if dataset_dir and os.path.exists(dataset_dir)
            else set()
        )
        if not available:
            logger.warning(
                "No dataset found for custom attribute model %s at %s",
                model_key,
                dataset_dir,
            )
            continue

        model_name = cfg.name or model_key
        targets = [(attr, 1.0) for attr in (selected & available)] or [(None, None)]
        for attr, score in targets:
            request.app.event_metadata_updater.publish(
                (event_id, model_name, attr, score),
                EventMetadataTypeEnum.attribute.value,
            )
            applied.append({"model": model_name, "label": attr, "score": score})

    if not applied:
        return api_error("No matching attributes found for this object type.")
    return api_ok(f"Updated {len(applied)} attribute(s)", applied=applied)


@router.post(
    "/events/{event_id}/description",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Set event description",
    description="""Sets an event's description.
    Returns a success message or an error if the event is not found.
    """,
)
async def set_description(request: Request, event_id: str, body: EventsDescriptionBody):
    ev, err = await _fetch_event(request, event_id)
    if err is not None or ev is None:
        return err

    new_desc = body.description
    ev.data["description"] = new_desc
    ev.save()

    context: EmbeddingsContext | None = request.app.embeddings
    if context is not None:
        if new_desc:
            if request.app.frigate_config.semantic_search.enabled:
                await asyncio.to_thread(context.update_description, event_id, new_desc)
        else:
            context.db.delete_embeddings_description(event_ids=[event_id])

    msg = (
        f"Event {event_id} description set to {new_desc}"
        if new_desc
        else f"Event {event_id} description is now blank"
    )
    return api_ok(msg)


@router.put(
    "/events/{event_id}/description/regenerate",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Regenerate event description",
    description="""Regenerates an event's description.
    Returns a success message or an error if the event is not found.
    """,
)
async def regenerate_description(
    request: Request, event_id: str, params: RegenerateQueryParameters = Depends()
):
    ev, err = await _fetch_event(request, event_id)
    if err is not None or ev is None:
        return err

    if (
        request.app.frigate_config.cameras[ev.camera].objects.genai.enabled
        or params.force
    ):
        request.app.event_metadata_updater.publish(
            (ev.id, params.source, params.force),
            EventMetadataTypeEnum.regenerate_description.value,
        )
        return api_ok(
            f"Event {event_id} description regeneration has been requested using {params.source}"
        )
    return api_error(
        "Semantic Search and Generative AI must be enabled to regenerate a description"
    )


@router.post(
    "/description/generate",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Generate description embedding",
    description="""Generates an embedding for an event's description.
    Returns a success message or an error if the event is not found.
    """,
)
def generate_description_embedding(request: Request, body: EventsDescriptionBody):
    result = None
    if request.app.frigate_config.semantic_search.enabled and body.description:
        result = request.app.embeddings.generate_description_embedding(body.description)
    return api_ok(
        f"Embedding for description is {result}"
        if result
        else "Failed to generate embedding"
    )


async def delete_single_event(event_id: str, request: Request) -> dict:
    try:
        ev = Event.get(Event.id == event_id)
        await require_camera_access(ev.camera, request=request)
    except DoesNotExist:
        return {"success": False, "message": f"Event {event_id} not found"}

    if ev.has_snapshot:
        base = os.path.join(CLIPS_DIR, f"{ev.camera}-{ev.id}")
        for suffix in (".jpg", "-clean.png", "-clean.webp"):
            Path(f"{base}{suffix}").unlink(missing_ok=True)

    ev.delete_instance()
    Timeline.delete().where(Timeline.source_id == event_id).execute()

    if request.app.embeddings is not None:
        request.app.embeddings.db.delete_embeddings_thumbnail(event_ids=[event_id])
        request.app.embeddings.db.delete_embeddings_description(event_ids=[event_id])

    return {"success": True, "message": f"Event {event_id} deleted"}


@router.delete(
    "/events/{event_id}",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete event",
    description="""Deletes an event from the database.
    Returns a success message or an error if the event is not found.
    """,
)
async def delete_event(request: Request, event_id: str):
    result = await delete_single_event(event_id, request)
    return JSONResponse(content=result, status_code=200 if result["success"] else 404)


@router.delete(
    "/events/",
    response_model=EventMultiDeleteResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete events",
    description="""Deletes a list of events from the database.
    Returns a success message or an error if the events are not found.
    """,
)
async def delete_events(request: Request, body: EventsDeleteBody):
    if not body.event_ids:
        return api_error("No event IDs provided.", 404)

    deleted_events: list[str] = []
    not_found_events: list[str] = []
    for event_id in body.event_ids:
        result = await delete_single_event(event_id, request)
        (deleted_events if result["success"] else not_found_events).append(event_id)
    return api_ok(deleted_events=deleted_events, not_found_events=not_found_events)


@router.post(
    "/events/{camera_name}/{label}/create",
    response_model=EventCreateResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Create manual event",
    description="""Creates a manual event in the database.
    Returns a success message or an error if the event is not found.
    NOTES:
    - Creating a manual event does not trigger an update to /events MQTT topic.
    - If a duration is set to null, the event will need to be ended manually by calling /events/{event_id}/end.
    - The review item is an alert unless the label is listed in the camera's review -> detections -> labels config.
    """,
)
def create_event(
    request: Request,
    camera_name: str,
    label: str,
    body: EventsCreateBody = EventsCreateBody(),
):
    if not camera_name or not request.app.frigate_config.cameras.get(camera_name):
        return api_error(f"{camera_name} is not a valid camera.", 404)
    if not label:
        return api_error(f"{label} must be set.", 404)

    now = datetime.datetime.now().timestamp()
    rand_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    event_id = f"{now}-{rand_id}"

    request.app.event_metadata_updater.publish(
        (
            now,
            camera_name,
            label,
            event_id,
            body.include_recording,
            body.score,
            body.sub_label,
            body.duration,
            "api",
            body.draw,
            body.pre_capture,
            body.path_data,
        ),
        EventMetadataTypeEnum.manual_event_create.value,
    )
    return api_ok("Successfully created event.", event_id=event_id)


@router.put(
    "/events/{event_id}/end",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="End manual event",
    description="""Ends a manual event.
    Returns a success message or an error if the event is not found.
    NOTE: This should only be used for manual events.
    """,
)
async def end_event(request: Request, event_id: str, body: EventsEndBody):
    try:
        ev: Event = Event.get(Event.id == event_id)
        await require_camera_access(ev.camera, request=request)
        if body.end_time is not None and body.end_time < ev.start_time:
            return api_error(
                f"end_time ({body.end_time}) cannot be before start_time ({ev.start_time})."
            )
        end_time = body.end_time or datetime.datetime.now().timestamp()
        request.app.event_metadata_updater.publish(
            (event_id, end_time), EventMetadataTypeEnum.manual_event_end.value
        )
    except DoesNotExist:
        return api_error(f"Event {event_id} not found.", 404)
    except Exception:
        return api_error(f"{event_id} must be set and valid.", 404)
    return api_ok("Event successfully ended.")


router.routes.extend(trigger.router.routes)
