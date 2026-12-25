"""Export case CRUD and zip download APIs."""

import datetime
import random
import string
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pathvalidate import sanitize_filename
from peewee import DoesNotExist, fn
from playhouse.shortcuts import model_to_dict

from frigate.api.api_util import GenericResponse, api_error, api_ok
from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    require_role,
)
from frigate.api.defs.request.export_body import (
    ExportCaseCreateBody,
    ExportCaseUpdateBody,
)
from frigate.api.defs.response.export_response import (
    ExportCaseModel,
    ExportCasesResponse,
)
from frigate.api.defs.tags import Tags
from frigate.api.export_archive import _content_disposition, _stream_case_archive
from frigate.jobs.export import cancel_queued_export_jobs_for_case
from frigate.models import Export, ExportCase

router = APIRouter(tags=[Tags.export])


def generate_id(length: int = 12) -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=length))


def create_export_case_record(name: str, description: str | None) -> ExportCase:
    now = datetime.datetime.fromtimestamp(time.time())
    return ExportCase.create(
        id=generate_id(),
        name=name,
        description=description,
        created_at=now,
        updated_at=now,
    )


def get_export_case_or_404(
    case_id: str, message: str = "Export case not found"
) -> tuple[ExportCase | None, JSONResponse | None]:
    try:
        return ExportCase.get(ExportCase.id == case_id), None
    except DoesNotExist:
        return None, api_error(message, 404)


def unlink_export_files(export: Export) -> None:
    Path(export.video_path).unlink(missing_ok=True)
    if export.thumb_path:
        Path(export.thumb_path).unlink(missing_ok=True)


def _export_case_to_dict(case: ExportCase) -> dict[str, Any]:
    case_dict = model_to_dict(case)
    for key in ("created_at", "updated_at"):
        if isinstance(value := case_dict.get(key), datetime.datetime):
            case_dict[key] = value.timestamp()
    return case_dict


def _visible_export_cases(request: Request, allowed_cameras: list[str]):
    query = ExportCase.select()
    if set(request.app.frigate_config.cameras).issubset(allowed_cameras):
        return query
    return query.where(
        fn.EXISTS(
            Export.select(Export.id).where(
                Export.export_case == ExportCase.id,
                Export.camera << allowed_cameras,
            )
        )
    )


@router.get(
    "/cases",
    response_model=ExportCasesResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get export cases",
    description="Gets all export cases from the database.",
)
def get_export_cases(
    request: Request,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    cases = (
        _visible_export_cases(request, allowed_cameras)
        .order_by(ExportCase.created_at.desc())
        .iterator()
    )
    return JSONResponse(content=[_export_case_to_dict(c) for c in cases])


@router.post(
    "/cases",
    response_model=ExportCaseModel,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Create export case",
    description="Creates a new export case.",
)
def create_export_case(body: ExportCaseCreateBody):
    return JSONResponse(
        content=_export_case_to_dict(
            create_export_case_record(body.name, body.description)
        )
    )


@router.get(
    "/cases/{case_id}",
    response_model=ExportCaseModel,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get a single export case",
    description="Gets a specific export case by ID.",
)
def get_export_case(
    request: Request,
    case_id: str,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    try:
        case = (
            _visible_export_cases(request, allowed_cameras)
            .where(ExportCase.id == case_id)
            .get()
        )
        return JSONResponse(content=_export_case_to_dict(case))
    except DoesNotExist:
        return api_error("Export case not found", 404)


@router.get(
    "/cases/{case_id}/download",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Download export case as zip",
    description="Streams a zip archive containing every completed export's mp4 for the given case.",
)
def download_export_case(
    request: Request,
    case_id: str,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    case, err = get_export_case_or_404(case_id)
    if err is not None or case is None:
        return err

    exports = list(
        Export.select()
        .where(
            Export.export_case == case_id,
            ~Export.in_progress,
            Export.camera << allowed_cameras,
        )
        .order_by(Export.date.asc())
    )
    if not exports:
        return api_error("No exports available to download.", 404)

    archive_base = (sanitize_filename(case.name) if case.name else "") or case_id
    return StreamingResponse(
        _stream_case_archive(exports, request.app.frigate_config.ui.timezone),
        media_type="application/zip",
        headers={
            "Content-Disposition": _content_disposition(
                f"{archive_base}.zip", f"{case_id}.zip"
            )
        },
    )


@router.patch(
    "/cases/{case_id}",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Update export case",
    description="Updates an existing export case.",
)
def update_export_case(case_id: str, body: ExportCaseUpdateBody):
    case, err = get_export_case_or_404(case_id)
    if err is not None or case is None:
        return err

    if body.name is not None:
        case.name = body.name
    if body.description is not None:
        case.description = body.description
    case.updated_at = datetime.datetime.fromtimestamp(time.time())
    case.save()
    return api_ok("Successfully updated export case.")


@router.delete(
    "/cases/{case_id}",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete export case",
    description="""Deletes an export case.
    Exports that reference this case will have their export_case set to null.
    """,
)
def delete_export_case(case_id: str, request: Request, delete_exports: bool = False):
    case, err = get_export_case_or_404(case_id)
    if err is not None or case is None:
        return err

    if delete_exports:
        cancel_queued_export_jobs_for_case(request.app.frigate_config, case_id)
        for export in list(Export.select().where(Export.export_case == case_id)):
            unlink_export_files(export)
            export.delete_instance()
    else:
        Export.update(export_case=None).where(Export.export_case == case_id).execute()

    case.delete_instance()
    return api_ok("Successfully deleted export case.")
