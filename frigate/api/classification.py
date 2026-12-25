"""Object classification, LPR reprocess, reindex, and audio transcription APIs."""

import logging
import os
import shutil

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from peewee import DoesNotExist
from playhouse.shortcuts import model_to_dict

from frigate.api import classification_custom, classification_faces
from frigate.api.api_util import GenericResponse, api_error, api_ok
from frigate.api.auth import require_role
from frigate.api.classification_faces import invalid_name_response
from frigate.api.defs.request.classification_body import AudioTranscriptionBody
from frigate.api.defs.tags import Tags
from frigate.const import CLIPS_DIR, MODEL_CACHE_DIR
from frigate.models import Event
from frigate.util.path import safe_join

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.classification])
router.routes.extend(classification_faces.router.routes)


def _job_start_response(
    response: str, started_msg: str, in_progress_msg: str, failed_msg: str
) -> JSONResponse:
    if response == "started":
        return api_ok(started_msg, 202)
    if response == "in_progress":
        return api_error(in_progress_msg, 409)
    return api_error(failed_msg, 500)


@router.put(
    "/lpr/reprocess",
    summary="Reprocess a license plate",
    description="""Reprocesses a license plate image to update the plate.
    Requires license plate recognition to be enabled in the configuration. The event_id
    must exist in the database. Returns a success message or an error if license plate
    recognition is not enabled or the event_id is invalid.""",
)
def reprocess_license_plate(request: Request, event_id: str):
    if not request.app.frigate_config.lpr.enabled:
        msg = "License plate recognition is not enabled."
        logger.error(msg)
        return api_error(msg)

    try:
        ev = Event.get(Event.id == event_id)
    except DoesNotExist:
        msg = f"Event {event_id} not found"
        logger.error(msg)
        return api_error(msg, 404)

    return JSONResponse(
        content=request.app.embeddings.reprocess_plate(model_to_dict(ev)),
        status_code=200,
    )


@router.put(
    "/reindex",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Reindex embeddings",
    description="""Reindexes the embeddings for all tracked objects.
    Requires semantic search to be enabled in the configuration. Returns a success message or an error if semantic search is not enabled.""",
)
def reindex_embeddings(request: Request):
    if not request.app.frigate_config.semantic_search.enabled:
        msg = (
            "Cannot reindex tracked object embeddings, Semantic Search is not enabled."
        )
        logger.error(msg)
        return api_error(msg)

    return _job_start_response(
        request.app.embeddings.reindex_embeddings(),
        "Embeddings reindexing has started.",
        "Embeddings reindexing is already in progress.",
        "Failed to start reindexing.",
    )


@router.put(
    "/audio/transcribe",
    response_model=GenericResponse,
    summary="Transcribe audio",
    description="""Transcribes audio from a specific event.
    Requires audio transcription to be enabled in the configuration. The event_id
    must exist in the database. Returns a success message or an error if audio transcription is not enabled or the event_id is invalid.""",
)
def transcribe_audio(request: Request, body: AudioTranscriptionBody):
    try:
        ev = Event.get(Event.id == body.event_id)
    except DoesNotExist:
        msg = f"Event {body.event_id} not found"
        logger.error(msg)
        return api_error(msg, 404)

    if not request.app.frigate_config.cameras[ev.camera].audio_transcription.enabled:
        msg = f"Audio transcription is not enabled for {ev.camera}."
        logger.error(msg)
        return api_error(msg)

    response = request.app.embeddings.transcribe_audio(model_to_dict(ev))
    if response not in ("started", "in_progress"):
        logger.debug("Failed to transcribe audio, response: %s", response)
    return _job_start_response(
        response,
        "Audio transcription has started.",
        "Audio transcription for a speech event is currently in progress. Try again later.",
        "Failed to transcribe audio.",
    )


router.routes.extend(classification_custom.router.routes)


@router.delete(
    "/classification/{name}",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete a classification model",
    description="""Deletes a specific classification model and all its associated data.
    Works even if the model is not in the config (e.g., partially created during wizard).
    Returns a success message.""",
)
def delete_classification_model(name: str):
    data_dir = safe_join(CLIPS_DIR, name)
    model_dir = safe_join(MODEL_CACHE_DIR, name)
    if data_dir is None or model_dir is None:
        return invalid_name_response(name)

    for label, path in (("data", data_dir), ("model", model_dir)):
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
                logger.info("Deleted classification %s directory for %s", label, name)
            except Exception as e:
                logger.debug("Failed to delete %s directory for %s: %s", label, name, e)

    return api_ok(f"Successfully deleted classification model {name}.")
