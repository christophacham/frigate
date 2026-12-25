"""Custom classification model dataset, training, and example generation APIs."""

import asyncio
import datetime
import logging
import os
import random
import string
from typing import Any

import cv2
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from frigate.api.api_util import GenericResponse, api_error, api_ok
from frigate.api.auth import require_full_camera_access, require_role
from frigate.api.classification_faces import (
    invalid_name_response,
    list_category_images,
    list_images,
)
from frigate.api.defs.request.classification_body import (
    GenerateObjectExamplesBody,
    GenerateStateExamplesBody,
)
from frigate.api.defs.tags import Tags
from frigate.config.classification import ObjectClassificationType
from frigate.const import CLIPS_DIR
from frigate.util.classification import (
    collect_object_classification_examples,
    collect_state_classification_examples,
    get_dataset_image_count,
    read_training_metadata,
    write_training_metadata,
)
from frigate.util.path import safe_join, sanitize_path_component

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.classification])

# Concurrent collections for one model share its temp and train directories.
example_collection_lock = asyncio.Lock()


def _require_custom_model(request: Request, name: str) -> JSONResponse | None:
    if name not in request.app.frigate_config.classification.custom:
        return api_error(f"{name} is not a known classification model.", 404)
    return None


def _save_as_png_and_remove(
    source_file: str, target_folder: str, category: str
) -> None:
    rand_id = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    new_name = f"{category}-{datetime.datetime.now().timestamp()}-{rand_id}.png"
    os.makedirs(target_folder, exist_ok=True)
    # Use OpenCV because webp images cannot be used for training.
    cv2.imwrite(os.path.join(target_folder, new_name), cv2.imread(source_file))
    os.unlink(source_file)


def _delete_files_in_dir(folder: str, ids: Any) -> int:
    deleted = 0
    for item_id in ids:
        file_path = safe_join(folder, item_id)
        if file_path and os.path.isfile(file_path):
            os.unlink(file_path)
            deleted += 1
    return deleted


@router.get(
    "/classification/{name}/dataset",
    summary="Get classification dataset",
    description="""Gets the dataset for a specific classification model.
    The name must exist in the classification models. Returns a success message or an error if the name is invalid.""",
)
def get_classification_dataset(name: str):
    sanitized_name = sanitize_path_component(name)
    dataset_dir = safe_join(CLIPS_DIR, name, "dataset")
    if sanitized_name is None or dataset_dir is None:
        return invalid_name_response(name)
    if not os.path.exists(dataset_dir):
        return JSONResponse(
            status_code=200, content={"categories": {}, "training_metadata": None}
        )

    dataset_dict = list_category_images(dataset_dir)
    metadata = read_training_metadata(sanitized_name)
    current_count = get_dataset_image_count(sanitized_name)
    has_trained = metadata is not None
    last_count = metadata.get("last_training_image_count", 0) if metadata else 0

    return JSONResponse(
        status_code=200,
        content={
            "categories": dataset_dict,
            "training_metadata": {
                "has_trained": has_trained,
                "last_training_date": metadata.get("last_training_date")
                if metadata
                else None,
                "last_training_image_count": last_count,
                "current_image_count": current_count,
                "new_images_count": max(0, current_count - last_count)
                if has_trained
                else current_count,
                "dataset_changed": (current_count != last_count)
                if has_trained
                else current_count > 0,
            },
        },
    )


@router.get(
    "/classification/attributes",
    dependencies=[Depends(require_full_camera_access)],
    summary="Get custom classification attributes",
    description="""Returns custom classification attributes for a given object type.
    Only includes models with classification_type set to 'attribute'.
    By default returns a flat sorted list of all attribute labels.
    If group_by_model is true, returns attributes grouped by model name.""",
)
def get_custom_attributes(
    request: Request, object_type: str = None, group_by_model: bool = False
):
    models_with_attributes: dict[str, list[str]] = {}
    for model_key, cfg in request.app.frigate_config.classification.custom.items():
        if (
            not cfg.enabled
            or not cfg.object_config
            or cfg.object_config.classification_type
            != ObjectClassificationType.attribute
        ):
            continue
        if object_type is not None and object_type not in (
            cfg.object_config.objects or []
        ):
            continue
        dataset_dir = safe_join(CLIPS_DIR, model_key, "dataset")
        if dataset_dir is None or not os.path.exists(dataset_dir):
            continue
        attrs = sorted(
            cat
            for cat in os.listdir(dataset_dir)
            if cat != "none" and os.path.isdir(os.path.join(dataset_dir, cat))
        )
        if attrs:
            models_with_attributes[cfg.name or model_key] = attrs

    if group_by_model:
        return JSONResponse(content=models_with_attributes)
    return JSONResponse(
        content=sorted({a for attrs in models_with_attributes.values() for a in attrs})
    )


@router.get(
    "/classification/{name}/train",
    summary="Get classification train images",
    description="""Gets the train images for a specific classification model.
    The name must exist in the classification models. Returns a success message or an error if the name is invalid.""",
)
def get_classification_images(name: str):
    train_dir = safe_join(CLIPS_DIR, name, "train")
    if train_dir is None:
        return invalid_name_response(name)
    if not os.path.exists(train_dir):
        return JSONResponse(status_code=200, content=[])
    return JSONResponse(status_code=200, content=list_images(train_dir))


@router.post(
    "/classification/{name}/train",
    response_model=GenericResponse,
    summary="Train a classification model",
    description="""Trains a specific classification model.
    The name must exist in the classification models. Returns a success message or an error if the name is invalid.""",
)
async def train_configured_model(request: Request, name: str):
    if err := _require_custom_model(request, name):
        return err
    request.app.embeddings.start_classification_training(name)
    return api_ok("Started classification model training.")


@router.post(
    "/classification/{name}/dataset/{category}/delete",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete classification dataset images",
    description="""Deletes specific dataset images for a given classification model and category.
    The image IDs must belong to the specified category. Returns a success message or an error if the name or category is invalid.""",
)
def delete_classification_dataset_images(
    request: Request, name: str, category: str, body: dict = None
):
    if err := _require_custom_model(request, name):
        return err

    sanitized_name = sanitize_path_component(name)
    folder = safe_join(CLIPS_DIR, name, "dataset", category)
    if sanitized_name is None or folder is None:
        return invalid_name_response(name)

    deleted_count = _delete_files_in_dir(folder, (body or {}).get("ids", ""))
    if os.path.exists(folder) and not os.listdir(folder) and category.lower() != "none":
        os.rmdir(folder)

    if deleted_count > 0:
        if metadata := read_training_metadata(sanitized_name):
            write_training_metadata(
                sanitized_name,
                max(0, metadata.get("last_training_image_count", 0) - deleted_count),
            )
    return api_ok("Successfully deleted images.")


@router.post(
    "/classification/{name}/dataset/{category}/reclassify",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Reclassify a dataset image to a different category",
    description="""Moves a single dataset image from one category to another.
    The image is re-saved as PNG in the target category and removed from the source.""",
)
def reclassify_classification_image(
    request: Request, name: str, category: str, body: dict = None
):
    if err := _require_custom_model(request, name):
        return err

    payload: dict[str, Any] = body or {}
    image_id = sanitize_path_component(payload.get("id", ""))
    new_category = sanitize_path_component(payload.get("new_category", ""))
    if not image_id or not new_category:
        return api_error("Both 'id' and 'new_category' are required.")
    if new_category == category:
        return api_error("New category must differ from the current category.")

    sanitized_name = sanitize_path_component(name)
    source_folder = safe_join(CLIPS_DIR, name, "dataset", category)
    target_folder = safe_join(CLIPS_DIR, name, "dataset", new_category)
    if sanitized_name is None or source_folder is None or target_folder is None:
        return invalid_name_response(name)

    source_file = os.path.join(source_folder, image_id)
    if not os.path.isfile(source_file):
        return api_error(f"Image not found: {image_id}", 404)

    _save_as_png_and_remove(source_file, target_folder, new_category)
    if (
        os.path.exists(source_folder)
        and not os.listdir(source_folder)
        and category.lower() != "none"
    ):
        os.rmdir(source_folder)

    write_training_metadata(sanitized_name, 0)
    return api_ok("Successfully reclassified image.")


@router.put(
    "/classification/{name}/dataset/{old_category}/rename",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Rename a classification category",
    description="""Renames a classification category for a given classification model.
    The old category must exist and the new name must be valid. Returns a success message or an error if the name is invalid.""",
)
def rename_classification_category(
    request: Request, name: str, old_category: str, body: dict = None
):
    if err := _require_custom_model(request, name):
        return err

    new_category = sanitize_path_component((body or {}).get("new_category", ""))
    if not new_category:
        return api_error("New category name is required.")

    sanitized_name = sanitize_path_component(name)
    old_folder = safe_join(CLIPS_DIR, name, "dataset", old_category)
    new_folder = safe_join(CLIPS_DIR, name, "dataset", new_category)
    if sanitized_name is None or old_folder is None or new_folder is None:
        return invalid_name_response(name)
    if not os.path.exists(old_folder):
        return api_error(f"Category {old_category} does not exist.", 404)
    if os.path.exists(new_folder):
        return api_error(f"Category {new_category} already exists.")

    try:
        os.rename(old_folder, new_folder)
        write_training_metadata(sanitized_name, 0)
        return api_ok(f"Successfully renamed category to {new_category}.")
    except Exception as e:
        logger.error("Error renaming category: %s", e)
        return api_error("Failed to rename category", 500)


@router.post(
    "/classification/{name}/dataset/categorize",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Categorize a classification image",
    description="""Categorizes a specific classification image for a given classification model and category.
    The image must exist in the specified category. Returns a success message or an error if the name or category is invalid.""",
)
def categorize_classification_image(request: Request, name: str, body: dict = None):
    if err := _require_custom_model(request, name):
        return err

    payload: dict[str, Any] = body or {}
    category = sanitize_path_component(payload.get("category", ""))
    if category is None:
        return invalid_name_response(payload.get("category", ""))

    training_file_name = payload.get("training_file", "")
    training_file = (
        safe_join(CLIPS_DIR, name, "train", training_file_name)
        if training_file_name
        else None
    )
    if training_file_name and (
        training_file is None or not os.path.isfile(training_file)
    ):
        return api_error(
            f"Invalid filename or no file exists: {training_file_name}", 404
        )

    new_folder = safe_join(CLIPS_DIR, name, "dataset", category)
    if new_folder is None:
        return invalid_name_response(name)

    assert training_file is not None
    _save_as_png_and_remove(training_file, new_folder, category)
    return api_ok("Successfully categorized image.")


@router.post(
    "/classification/{name}/dataset/{category}/create",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Create an empty classification category folder",
    description="""Creates an empty folder for a classification category.
    This is used to create folders for categories that don't have images yet.
    Returns a success message or an error if the name is invalid.""",
)
def create_classification_category(request: Request, name: str, category: str):
    if err := _require_custom_model(request, name):
        return err
    category_folder = safe_join(CLIPS_DIR, name, "dataset", category)
    if category_folder is None:
        return invalid_name_response(category)
    os.makedirs(category_folder, exist_ok=True)
    return api_ok(f"Successfully created category folder: {category}")


@router.post(
    "/classification/{name}/train/delete",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete classification train images",
    description="""Deletes specific train images for a given classification model.
    The image IDs must belong to the specified train folder. Returns a success message or an error if the name is invalid.""",
)
def delete_classification_train_images(request: Request, name: str, body: dict = None):
    if err := _require_custom_model(request, name):
        return err
    folder = safe_join(CLIPS_DIR, name, "train")
    if folder is None:
        return invalid_name_response(name)
    _delete_files_in_dir(folder, (body or {}).get("ids", ""))
    return api_ok("Successfully deleted images.")


@router.post(
    "/classification/generate_examples/state",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Generate state classification examples",
)
async def generate_state_examples(request: Request, body: GenerateStateExamplesBody):
    """Generate examples for state classification."""
    if (model_name := sanitize_path_component(body.model_name)) is None:
        return invalid_name_response(body.model_name)

    cameras_normalized = {
        cam: tuple(crop)
        for cam, crop in body.cameras.items()
        if cam in request.app.frigate_config.cameras
    }
    async with example_collection_lock:
        await asyncio.to_thread(
            collect_state_classification_examples, model_name, cameras_normalized
        )
    return api_ok("Example generation completed")


@router.post(
    "/classification/generate_examples/object",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Generate object classification examples",
)
async def generate_object_examples(request: Request, body: GenerateObjectExamplesBody):
    """Generate examples for object classification."""
    if (model_name := sanitize_path_component(body.model_name)) is None:
        return invalid_name_response(body.model_name)

    async with example_collection_lock:
        await asyncio.to_thread(
            collect_object_classification_examples, model_name, body.label
        )
    return api_ok("Example generation completed")
