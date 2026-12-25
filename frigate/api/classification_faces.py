"""Face recognition dataset and inference APIs."""

import datetime
import logging
import os
import shutil
from typing import Any

import cv2
from fastapi import APIRouter, Depends, Request, UploadFile
from fastapi.responses import JSONResponse
from peewee import DoesNotExist

from frigate.api.api_util import GenericResponse, api_error, api_ok
from frigate.api.auth import require_role
from frigate.api.defs.request.classification_body import (
    DeleteFaceImagesBody,
    RenameFaceBody,
)
from frigate.api.defs.response.classification_response import (
    FaceRecognitionResponse,
    FacesResponse,
)
from frigate.api.defs.tags import Tags
from frigate.const import FACE_DIR
from frigate.models import Event
from frigate.util.file import get_event_snapshot
from frigate.util.path import safe_join, sanitize_path_component

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.classification])

IMAGE_EXTENSIONS = (".webp", ".png", ".jpg", ".jpeg")


def invalid_name_response(value: str) -> JSONResponse:
    """Response for a name that cannot be used as a path component."""
    return api_error(f"Invalid name: {value}")


def list_images(directory: str) -> list[str]:
    """List image filenames in directory."""
    return [f for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTENSIONS)]


def list_category_images(base_dir: str) -> dict[str, list[str]]:
    """Map each subdirectory under base_dir to its image filenames."""
    result: dict[str, list[str]] = {}
    for name in os.listdir(base_dir):
        sub = os.path.join(base_dir, name)
        if os.path.isdir(sub):
            result[name] = list_images(sub)
    return result


def _require_face_recognition(request: Request) -> JSONResponse | None:
    if not request.app.frigate_config.face_recognition.enabled:
        return JSONResponse(
            status_code=400,
            content={"message": "Face recognition is not enabled.", "success": False},
        )
    return None


def _embeddings_dict_response(
    result: Any, error_msg: str = "Could not process request. Try restarting Frigate."
) -> JSONResponse:
    if not isinstance(result, dict):
        return api_error(error_msg, 500)
    return JSONResponse(
        status_code=200 if result.get("success", True) else 400, content=result
    )


@router.get(
    "/faces",
    response_model=FacesResponse,
    summary="Get all registered faces",
    description="""Returns a dictionary mapping face names to lists of image filenames.
    Each key represents a registered face name, and the value is a list of image
    files associated with that face. Supported image formats include .webp, .png,
    .jpg, and .jpeg.""",
)
def get_faces():
    if not os.path.exists(FACE_DIR):
        return JSONResponse(status_code=200, content={})
    return JSONResponse(status_code=200, content=list_category_images(FACE_DIR))


@router.post(
    "/faces/reprocess",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Reprocess a face training image",
    description="""Reprocesses a face training image to update the prediction.
    Requires face recognition to be enabled in the configuration. The training file
    must exist in the faces/train directory. Returns a success response or an error
    message if face recognition is not enabled or the training file is invalid.""",
)
def reclassify_face(request: Request, body: dict = None):
    if err := _require_face_recognition(request):
        return err

    training_file = safe_join(FACE_DIR, "train", (body or {}).get("training_file", ""))
    if not training_file or not os.path.isfile(training_file):
        return api_error(f"Invalid filename or no file exists: {training_file}", 404)

    return _embeddings_dict_response(
        request.app.embeddings.reprocess_face(training_file),
        error_msg="Could not process request.",
    )


@router.post(
    "/faces/train/{name}/classify",
    response_model=GenericResponse,
    summary="Classify and save a face training image",
    description="""Adds a training image to a specific face name for face recognition.
    Accepts either a training file from the train directory or an event_id to extract
    the face from. The image is saved to the face's directory and the face classifier
    is cleared to incorporate the new training data. Returns a success message with
    the new filename or an error if face recognition is not enabled, the file/event
    is invalid, or the face cannot be extracted.""",
)
def train_face(request: Request, name: str, body: dict = None):
    if err := _require_face_recognition(request):
        return err

    payload: dict[str, Any] = body or {}
    training_file_name = payload.get("training_file", "")
    training_file = (
        safe_join(FACE_DIR, "train", training_file_name) if training_file_name else None
    )
    event_id = payload.get("event_id")

    if not training_file_name and not event_id:
        return api_error("A training file or event_id must be passed.")
    if training_file_name and (
        training_file is None or not os.path.isfile(training_file)
    ):
        return api_error(
            f"Invalid filename or no file exists: {training_file_name}", 404
        )

    sanitized_name = sanitize_path_component(name)
    new_folder = safe_join(FACE_DIR, name)
    if sanitized_name is None or new_folder is None:
        return invalid_name_response(name)

    new_name = f"{sanitized_name}-{datetime.datetime.now().timestamp()}.webp"
    os.makedirs(new_folder, exist_ok=True)

    if training_file_name:
        assert training_file is not None
        shutil.move(training_file, os.path.join(new_folder, new_name))
    else:
        try:
            event: Event = Event.get(Event.id == event_id)
        except DoesNotExist:
            return api_error(f"Invalid event_id or no event exists: {event_id}", 404)

        attributes = (event.data or {}).get("attributes") or []
        snapshot = get_event_snapshot(event) if attributes else None
        saved = False
        if snapshot is not None:
            box = attributes[0]["box"]
            detect = request.app.frigate_config.cameras[event.camera].detect
            x1, y1 = int(box[0] * detect.width) + 2, int(box[1] * detect.height) + 2
            x2 = x1 + int(box[2] * detect.width) - 4
            y2 = y1 + int(box[3] * detect.height) - 4
            face = snapshot[y1:y2, x1:x2]
            if face.size > 0:
                try:
                    saved = cv2.imwrite(os.path.join(new_folder, new_name), face)
                except cv2.error:
                    logger.exception("Failed to save face image for %s", event_id)
        if not saved:
            return api_error("Invalid face box or no face exists", 404)

    request.app.embeddings.clear_face_classifier()
    return api_ok(f"Successfully saved {training_file_name} as {new_name}.")


@router.post(
    "/faces/{name}/create",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Create a new face name",
    description="""Creates a new folder for a face name in the faces directory.
    This is used to organize face training images. The face name is sanitized and
    spaces are replaced with underscores. Returns a success message or an error if
    face recognition is not enabled.""",
)
async def create_face(request: Request, name: str):
    if err := _require_face_recognition(request):
        return err

    face_folder = safe_join(FACE_DIR, name.replace(" ", "_"))
    if face_folder is None:
        return invalid_name_response(name)

    os.makedirs(face_folder, exist_ok=True)
    return JSONResponse(
        status_code=200,
        content={"success": False, "message": "Successfully created face folder."},
    )


@router.post(
    "/faces/{name}/register",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Register a face image",
    description="""Registers a face image for a specific face name by uploading an image file.
    The uploaded image is processed and added to the face recognition system. Returns a
    success response with details about the registration, or an error if face recognition
    is not enabled or the image cannot be processed.""",
)
def register_face(request: Request, name: str, file: UploadFile):
    if err := _require_face_recognition(request):
        return err
    if sanitize_path_component(name) is None:
        return invalid_name_response(name)

    context = request.app.embeddings
    result = None if context is None else context.register_face(name, file.file.read())
    return _embeddings_dict_response(result)


@router.post(
    "/faces/recognize",
    response_model=FaceRecognitionResponse,
    summary="Recognize a face from an uploaded image",
    description="""Recognizes a face from an uploaded image file by comparing it against
    registered faces in the system. Returns the recognized face name and confidence score,
    or an error if face recognition is not enabled or the image cannot be processed.""",
)
def recognize_face(request: Request, file: UploadFile):
    if err := _require_face_recognition(request):
        return err
    return _embeddings_dict_response(
        request.app.embeddings.recognize_face(file.file.read())
    )


@router.post(
    "/faces/{name}/reclassify",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Reclassify a face image to a different name",
    description="""Moves a single face image from one person's folder to another.
    The image is moved and renamed, and the face classifier is cleared to
    incorporate the change. Returns a success message or an error if the
    image or target name is invalid.""",
)
def reclassify_face_image(request: Request, name: str, body: dict = None):
    if err := _require_face_recognition(request):
        return err

    payload: dict[str, Any] = body or {}
    image_id = sanitize_path_component(payload.get("id", ""))
    new_name = sanitize_path_component(payload.get("new_name", ""))
    if not image_id or not new_name:
        return api_error("Both 'id' and 'new_name' are required.")
    if new_name == name:
        return api_error("New name must differ from the current name.")

    source_folder = safe_join(FACE_DIR, name)
    target_folder = safe_join(FACE_DIR, new_name)
    if source_folder is None or target_folder is None:
        return invalid_name_response(name)

    source_file = os.path.join(source_folder, image_id)
    if not os.path.isfile(source_file):
        return api_error(f"Image not found: {image_id}", 404)

    target_filename = f"{new_name}-{datetime.datetime.now().timestamp()}.webp"
    os.makedirs(target_folder, exist_ok=True)
    shutil.move(source_file, os.path.join(target_folder, target_filename))
    if os.path.exists(source_folder) and not os.listdir(source_folder):
        os.rmdir(source_folder)

    request.app.embeddings.clear_face_classifier()
    return api_ok("Successfully reclassified face.")


@router.post(
    "/faces/{name}/delete",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete face images",
    description="""Deletes specific face images for a given face name. The image IDs must belong
    to the specified face folder. To delete an entire face folder, all image IDs in that
    folder must be sent. Returns a success message or an error if face recognition is not enabled.""",
)
def deregister_faces(request: Request, name: str, body: DeleteFaceImagesBody):
    if err := _require_face_recognition(request):
        return err
    if (sanitized_name := sanitize_path_component(name)) is None:
        return invalid_name_response(name)

    sanitized_ids = [c for c in map(sanitize_path_component, body.ids) if c is not None]
    request.app.embeddings.delete_face_ids(sanitized_name, sanitized_ids)
    return api_ok("Successfully deleted faces.")


@router.put(
    "/faces/{old_name}/rename",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Rename a face name",
    description="""Renames a face name in the system. The old name must exist and the new
    name must be valid. Returns a success message or an error if face recognition is not enabled.""",
)
def rename_face(request: Request, old_name: str, body: RenameFaceBody):
    if err := _require_face_recognition(request):
        return err
    try:
        request.app.embeddings.rename_face(old_name, body.new_name)
        return api_ok(f"Successfully renamed face to {body.new_name}.")
    except ValueError as e:
        logger.error(e)
        return JSONResponse(
            status_code=400,
            content={
                "message": "Error renaming face. Check Frigate logs.",
                "success": False,
            },
        )
