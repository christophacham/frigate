"""Semantic search trigger embedding and status APIs."""

import base64
import logging
import os
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.params import Depends
from fastapi.responses import JSONResponse
from peewee import DoesNotExist

from frigate.api.api_util import api_error, api_ok
from frigate.api.auth import require_role
from frigate.api.defs.request.events_body import TriggerEmbeddingBody
from frigate.api.defs.tags import Tags
from frigate.embeddings import EmbeddingsContext
from frigate.models import Event, Trigger
from frigate.util.file import get_event_thumbnail_bytes
from frigate.util.path import get_trigger_thumbnail_path

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.events], dependencies=[Depends(require_role(["admin"]))])


def _write_trigger_thumbnail(camera_name: str, data_id: str, thumbnail: bytes) -> None:
    try:
        webp_path = get_trigger_thumbnail_path(camera_name, data_id)
        if webp_path is None:
            raise ValueError(f"Invalid trigger thumbnail path for {data_id}")
        os.makedirs(os.path.dirname(webp_path), exist_ok=True)
        with open(webp_path, "wb") as f:
            f.write(thumbnail)
        logger.debug(
            "Writing thumbnail for trigger with data %s in %s", data_id, camera_name
        )
    except Exception:
        logger.exception(
            "Failed to write thumbnail for trigger with data %s in %s",
            data_id,
            camera_name,
        )


def _delete_trigger_thumbnail(camera_name: str, data_id: str) -> None:
    try:
        path = get_trigger_thumbnail_path(camera_name, data_id)
        if path is None:
            raise ValueError(f"Invalid trigger thumbnail path for {data_id}")
        os.remove(path)
        logger.debug(
            "Deleted thumbnail for trigger with data %s in %s", data_id, camera_name
        )
    except Exception:
        logger.exception(
            "Failed to delete thumbnail for trigger with data %s in %s",
            data_id,
            camera_name,
        )


def _compute_trigger_embedding(
    context: EmbeddingsContext,
    camera_name: str,
    body: TriggerEmbeddingBody,
    *,
    is_update: bool,
) -> tuple[Any, bytes | None, JSONResponse | None, bool]:
    """Compute trigger embedding & thumbnail bytes.

    Returns (embedding, thumbnail_bytes, error_response, skip_none).
    """
    if body.type == "description":
        embedding = context.generate_description_embedding(body.data)
        thumbnail = None
    elif body.type == "thumbnail":
        webp_path = get_trigger_thumbnail_path(camera_name, body.data)
        if is_update and webp_path is None:
            return None, None, api_error(f"Invalid data for {body.type} trigger"), False

        thumbnail = None
        try:
            event: Event = Event.get(Event.id == body.data)
            if event.data.get("type") != "object":
                if is_update:
                    return (
                        None,
                        None,
                        api_error(
                            f"Event {body.data} is not a tracked object for {body.type} trigger"
                        ),
                        False,
                    )
                return None, None, None, True

            thumbnail = get_event_thumbnail_bytes(event)
            if not is_update and thumbnail is None:
                return (
                    None,
                    None,
                    api_error(
                        f"Failed to get thumbnail for {body.data} for {body.type} trigger"
                    ),
                    False,
                )
        except DoesNotExist:
            if not is_update or not webp_path or not os.path.exists(webp_path):
                return (
                    None,
                    None,
                    api_error(f"Failed to fetch event for {body.type} trigger"),
                    False,
                )
            with open(webp_path, "rb") as f:
                thumbnail = f.read()

        embedding = None
        if not is_update:
            cursor = context.db.execute_sql(
                "SELECT thumbnail_embedding FROM vec_thumbnails WHERE id = ?",
                [body.data],
            )
            row = cursor.fetchone() if cursor else None
            if row:
                embedding = np.frombuffer(row[0], dtype=np.float32)

        if embedding is None:
            assert thumbnail is not None
            embedding = context.generate_image_embedding(
                body.data, base64.b64encode(thumbnail).decode("ASCII")
            )
    else:
        embedding, thumbnail = None, None

    if embedding is None or (
        isinstance(embedding, (list, np.ndarray)) and len(embedding) == 0
    ):
        return (
            None,
            None,
            api_error(f"Failed to generate embedding for {body.type} trigger"),
            False,
        )
    return embedding, thumbnail, None, False


@router.post(
    "/trigger/embedding",
    response_model=dict,
    summary="Create trigger embedding",
    description="""Creates a trigger embedding for a specific trigger.
    Returns a success message or an error if the trigger is not found.
    """,
)
def create_trigger_embedding(
    request: Request,
    body: TriggerEmbeddingBody,
    camera_name: str,
    name: str,
):
    try:
        if not request.app.frigate_config.semantic_search.enabled:
            return api_error("Semantic search is not enabled")
        if (
            Trigger.select()
            .where(Trigger.camera == camera_name, Trigger.name == name)
            .exists()
        ):
            return api_error(f"Trigger {camera_name}:{name} already exists")

        embedding, thumbnail, err, skip = _compute_trigger_embedding(
            request.app.embeddings, camera_name, body, is_update=False
        )
        if skip:
            return
        if err is not None:
            return err

        if body.type == "thumbnail" and thumbnail is not None:
            _write_trigger_thumbnail(camera_name, body.data, thumbnail)

        Trigger.create(
            camera=camera_name,
            name=name,
            type=body.type,
            data=body.data,
            threshold=body.threshold,
            model=request.app.frigate_config.semantic_search.model,
            embedding=np.array(embedding, dtype=np.float32).tobytes(),
            triggering_event_id="",
            last_triggered=None,
        )
        return api_ok(f"Trigger created successfully for {camera_name}:{name}")
    except Exception:
        logger.exception("Error creating trigger embedding")
        return api_error("Error creating trigger embedding", 500)


@router.put(
    "/trigger/embedding/{camera_name}/{name}",
    response_model=dict,
    summary="Update trigger embedding",
    description="""Updates a trigger embedding for a specific trigger.
    Returns a success message or an error if the trigger is not found.
    """,
)
def update_trigger_embedding(
    request: Request,
    camera_name: str,
    name: str,
    body: TriggerEmbeddingBody,
):
    try:
        if not request.app.frigate_config.semantic_search.enabled:
            return api_error("Semantic search is not enabled")

        embedding, thumbnail, err, _ = _compute_trigger_embedding(
            request.app.embeddings, camera_name, body, is_update=True
        )
        if err is not None:
            return err

        fields = {
            "data": body.data,
            "model": request.app.frigate_config.semantic_search.model,
            "embedding": np.array(embedding, dtype=np.float32).tobytes(),
            "threshold": body.threshold,
            "triggering_event_id": "",
            "last_triggered": None,
        }
        trigger = Trigger.get_or_none(
            Trigger.camera == camera_name, Trigger.name == name
        )
        if trigger:
            if trigger.data != body.data:
                _delete_trigger_thumbnail(camera_name, trigger.data)
            Trigger.update(**fields).where(
                Trigger.camera == camera_name, Trigger.name == name
            ).execute()
        else:
            Trigger.create(camera=camera_name, name=name, type=body.type, **fields)

        if body.type == "thumbnail" and thumbnail is not None:
            _write_trigger_thumbnail(camera_name, body.data, thumbnail)

        return api_ok(f"Trigger updated successfully for {camera_name}:{name}")
    except Exception:
        logger.exception("Error updating trigger embedding")
        return api_error("Error updating trigger embedding", 500)


@router.delete(
    "/trigger/embedding/{camera_name}/{name}",
    response_model=dict,
    summary="Delete trigger embedding",
    description="""Deletes a trigger embedding for a specific trigger.
    Returns a success message or an error if the trigger is not found.
    """,
)
def delete_trigger_embedding(request: Request, camera_name: str, name: str):
    try:
        trigger = Trigger.get_or_none(
            Trigger.camera == camera_name, Trigger.name == name
        )
        if trigger is None:
            return api_error(f"Trigger {camera_name}:{name} not found", 500)

        deleted = (
            Trigger.delete()
            .where(Trigger.camera == camera_name, Trigger.name == name)
            .execute()
        )
        if deleted == 0:
            return api_error(f"Error deleting trigger {camera_name}:{name}", 401)

        _delete_trigger_thumbnail(camera_name, trigger.data)
        return api_ok(f"Trigger deleted successfully for {camera_name}:{name}")
    except Exception:
        logger.exception("Error deleting trigger embedding")
        return api_error("Error deleting trigger embedding", 500)


@router.get(
    "/triggers/status/{camera_name}",
    response_model=dict,
    summary="Get triggers status",
    description="""Gets the status of all triggers for a specific camera.
    Returns a success message or an error if the camera is not found.
    """,
)
def get_triggers_status(camera_name: str):
    try:
        status = {
            t.name: {
                "last_triggered": t.last_triggered.timestamp()
                if t.last_triggered
                else None,
                "triggering_event_id": t.triggering_event_id or None,
            }
            for t in Trigger.select().where(Trigger.camera == camera_name)
        }
        if not status:
            return api_error(f"No triggers found for camera {camera_name}", 404)
        return {"success": True, "triggers": status}
    except Exception as ex:
        logger.exception(ex)
        return api_error("Error fetching trigger status")
