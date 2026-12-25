"""Export APIs."""

import contextlib
import logging
import os
import time as time  # preserved for test patch targets on frigate.api.export.time.time
from typing import Any
from urllib.parse import quote

import psutil
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from peewee import DatabaseError, DoesNotExist, IntegrityError
from playhouse.shortcuts import model_to_dict

from frigate.api import export_cases
from frigate.api.api_util import (
    GenericResponse,
    api_error,
    api_ok,
    filter_allowed_cameras,
    preview_overlap,
)
from frigate.api.auth import (
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    get_current_user,
    require_camera_access,
    require_role,
)
from frigate.api.defs.request.export_body import (
    BatchExportBody,
    BatchExportItem,
    ExportBulkDeleteBody,
    ExportBulkReassignBody,
    ExportRecordingsBody,
    ExportRecordingsCustomBody,
    ExportRenameBody,
)
from frigate.api.defs.response.export_response import (
    BatchExportResponse,
    ExportJobModel,
    ExportJobsResponse,
    ExportModel,
    ExportsResponse,
    StartExportResponse,
)
from frigate.api.defs.tags import Tags
from frigate.api.export_archive import (
    _archive_entry as _archive_entry,
)
from frigate.api.export_archive import (
    _unique_archive_name as _unique_archive_name,
)
from frigate.api.export_cases import (
    create_export_case_record,
    generate_id,
    get_export_case_or_404,
    unlink_export_files,
)
from frigate.api.media_auth import deny_response_for_media_uri
from frigate.const import CLIPS_DIR, EXPORT_DIR
from frigate.jobs.export import (
    ExportJob,
    ExportQueueFullError,
    available_export_queue_slots,
    get_export_job,
    list_active_export_jobs,
    start_export_job,
)
from frigate.models import Export, Previews, Recordings
from frigate.record.export import (
    DEFAULT_TIME_LAPSE_FFMPEG_ARGS,
    DEFAULT_TIME_LAPSE_FFMPEG_INPUT_ARGS,
    ChaptersEnum,
    ExportStreamEnum,
    PlaybackSourceEnum,
    export_video_path,
    validate_ffmpeg_args,
)
from frigate.util.path import sanitize_contained_path
from frigate.util.recording_coverage import recording_overlap
from frigate.util.time import is_current_hour

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.export])


def _queue_full_response() -> JSONResponse:
    return api_error(
        "Export queue is full. Try again once current exports finish.", 503
    )


def _validate_case_attachment(
    export_case_id: str | None, is_admin: bool
) -> JSONResponse | None:
    if export_case_id is None:
        return None
    if not is_admin:
        return api_error("Only admins can attach exports to an existing case.", 403)
    _, err = get_export_case_or_404(export_case_id)
    return err


def _sanitize_existing_image(
    request: Request, image_path: str | None
) -> tuple[str | None, JSONResponse | None]:
    if not image_path:
        return None, None
    existing = sanitize_contained_path(image_path, CLIPS_DIR)
    if existing is not None and deny_response_for_media_uri(
        f"/clips/{quote(os.path.relpath(existing, CLIPS_DIR))}",
        request.headers.get("remote-role"),
        request.app.frigate_config,
    ):
        existing = None
    if existing is None:
        return None, api_error("Invalid image path")
    return existing, None


def _no_recordings_message(stream: ExportStreamEnum) -> str:
    if stream == ExportStreamEnum.auto:
        return "No recordings found for time range"
    return f"No {stream.value} stream recordings found for time range"


def _validate_export_source(
    camera_name: str,
    start_time: float,
    end_time: float,
    playback_source: PlaybackSourceEnum,
    stream: ExportStreamEnum = ExportStreamEnum.auto,
) -> str | None:
    if playback_source == PlaybackSourceEnum.recordings:
        query = Recordings.select().where(
            recording_overlap(start_time, end_time) & (Recordings.camera == camera_name)
        )
        if stream != ExportStreamEnum.auto:
            query = query.where(Recordings.stream_type == stream.value)
        return _no_recordings_message(stream) if query.count() <= 0 else None

    previews_count = (
        Previews.select()
        .where(preview_overlap(start_time, end_time))
        .where(Previews.camera == camera_name)
        .count()
    )
    if not is_current_hour(start_time) and previews_count <= 0:
        return "No previews found for time range"
    return None


def _get_item_recording_export_errors(
    request: Request,
    items: list[BatchExportItem],
    stream: ExportStreamEnum = ExportStreamEnum.auto,
) -> dict[int, str]:
    configured = request.app.frigate_config.cameras
    errors: dict[int, str] = {}
    ranges_by_cam: dict[str, list[tuple[int, float, float]]] = {}

    for idx, item in enumerate(items):
        if not configured.get(item.camera):
            errors[idx] = f"{item.camera} is not a valid camera."
        else:
            ranges_by_cam.setdefault(item.camera, []).append(
                (idx, item.start_time, item.end_time)
            )

    for camera_name, indexed_ranges in ranges_by_cam.items():
        min_start = min(r[1] for r in indexed_ranges)
        max_end = max(r[2] for r in indexed_ranges)
        query = Recordings.select(Recordings.start_time, Recordings.end_time).where(
            Recordings.camera == camera_name, recording_overlap(min_start, max_end)
        )
        if stream != ExportStreamEnum.auto:
            query = query.where(Recordings.stream_type == stream.value)
        recs = list(query.iterator())
        for idx, start_t, end_t in indexed_ranges:
            if not any(
                start_t <= rec.start_time <= end_t
                or start_t <= rec.end_time <= end_t
                or (start_t > rec.start_time and end_t < rec.end_time)
                for rec in recs
            ):
                errors[idx] = _no_recordings_message(stream)
    return errors


def _build_export_job(
    camera_name: str,
    start_time: float,
    end_time: float,
    friendly_name: str | None,
    existing_image: str | None,
    playback_source: PlaybackSourceEnum,
    export_case_id: str | None,
    ffmpeg_input_args: str | None = None,
    ffmpeg_output_args: str | None = None,
    cpu_fallback: bool = False,
    chapters: ChaptersEnum | None = None,
    stream: ExportStreamEnum = ExportStreamEnum.auto,
) -> ExportJob:
    return ExportJob(
        id=f"{camera_name}_{generate_id(6)}",
        camera=camera_name,
        name=friendly_name,
        image_path=existing_image,
        export_case_id=export_case_id,
        request_start_time=int(start_time),
        request_end_time=int(end_time),
        playback_source=playback_source.value,
        ffmpeg_input_args=ffmpeg_input_args,
        ffmpeg_output_args=ffmpeg_output_args,
        cpu_fallback=cpu_fallback,
        chapters=chapters,
        stream=stream,
    )


def _batch_result(
    item: BatchExportItem,
    index: int,
    *,
    export_id: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    ok = export_id is not None
    return {
        "camera": item.camera,
        "export_id": export_id,
        "success": ok,
        "status": "queued" if ok else None,
        "error": error,
        "item_index": index,
        "client_item_id": item.client_item_id,
    }


def _start_single_export(
    request: Request,
    camera_name: str,
    start_time: float,
    end_time: float,
    *,
    body: ExportRecordingsBody | ExportRecordingsCustomBody,
    is_admin: bool,
    chapters: ChaptersEnum | None = None,
    stream: ExportStreamEnum = ExportStreamEnum.auto,
    ffmpeg_input_args: str | None = None,
    ffmpeg_output_args: str | None = None,
    cpu_fallback: bool = False,
    custom_ffmpeg: bool = False,
) -> JSONResponse:
    if not (camera_name and request.app.frigate_config.cameras.get(camera_name)):
        return api_error(f"{camera_name} is not a valid camera.", 404)

    existing_image, img_err = _sanitize_existing_image(request, body.image_path)
    if img_err is not None:
        return img_err

    if err := _validate_case_attachment(body.export_case_id, is_admin):
        return err

    if source_err := _validate_export_source(
        camera_name, start_time, end_time, body.source, stream
    ):
        return api_error(source_err)

    if custom_ffmpeg:
        if not is_admin:
            for label, val in (
                ("input", ffmpeg_input_args),
                ("output", ffmpeg_output_args),
            ):
                if val is not None:
                    valid, msg = validate_ffmpeg_args(val)
                    if not valid:
                        return api_error(f"Invalid ffmpeg {label} arguments: {msg}")
        if ffmpeg_input_args is None:
            ffmpeg_input_args = DEFAULT_TIME_LAPSE_FFMPEG_INPUT_ARGS
        if ffmpeg_output_args is None:
            ffmpeg_output_args = DEFAULT_TIME_LAPSE_FFMPEG_ARGS

    job = _build_export_job(
        camera_name,
        start_time,
        end_time,
        body.name,
        existing_image,
        body.source,
        body.export_case_id,
        ffmpeg_input_args=ffmpeg_input_args,
        ffmpeg_output_args=ffmpeg_output_args,
        cpu_fallback=cpu_fallback,
        chapters=chapters,
        stream=stream,
    )
    try:
        start_export_job(request.app.frigate_config, job)
    except ExportQueueFullError:
        logger.warning("Export queue is full; rejecting %s", job.id)
        return _queue_full_response()

    return api_ok("Export queued.", 202, export_id=job.id, status="queued")


@router.get(
    "/exports",
    response_model=ExportsResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get exports",
    description="""Gets all exports from the database for cameras the user has access to.
    Returns a list of exports ordered by date (most recent first).""",
)
def get_exports(
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
    export_case_id: str | None = None,
    cameras: str | None = Query(default="all"),
    start_date: float | None = None,
    end_date: float | None = None,
):
    query = Export.select().where(Export.camera << allowed_cameras)
    if export_case_id is not None:
        query = query.where(
            Export.export_case.is_null(True)
            if export_case_id == "unassigned"
            else Export.export_case == export_case_id
        )
    if cameras and cameras != "all":
        filtered = filter_allowed_cameras(cameras, allowed_cameras)
        if not filtered:
            return JSONResponse(content=[])
        query = query.where(Export.camera << filtered)
    if start_date is not None:
        query = query.where(Export.date >= start_date)
    if end_date is not None:
        query = query.where(Export.date <= end_date)
    return JSONResponse(
        content=list(query.order_by(Export.date.desc()).dicts().iterator())
    )


router.routes.extend(export_cases.router.routes)


@router.get(
    "/jobs/export",
    response_model=ExportJobsResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get active export jobs",
    description="Gets queued and running export jobs.",
)
def get_active_export_jobs(
    request: Request,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    jobs = list_active_export_jobs(request.app.frigate_config)
    return JSONResponse(
        content=[job.to_dict() for job in jobs if job.camera in allowed_cameras]
    )


@router.get(
    "/jobs/export/{export_id}",
    response_model=ExportJobModel,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get export job status",
    description="Gets queued, running, or completed status for a specific export job.",
)
async def get_export_job_status(export_id: str, request: Request):
    job = get_export_job(request.app.frigate_config, export_id)
    if job is None:
        return api_error("Job not found", 404)
    await require_camera_access(job.camera, request=request)
    return JSONResponse(content=job.to_dict())


@router.post(
    "/exports/batch",
    response_model=BatchExportResponse,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Start recording export batch",
    description=(
        "Starts recording exports for a batch of items, each with its own camera "
        "and time range, and assigns them to a single export case. Attaching to "
        "an existing case is temporarily admin-only until case-level ACLs exist."
    ),
)
def export_recordings_batch(
    request: Request,
    body: BatchExportBody,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
    current_user: dict = Depends(get_current_user),
):
    if isinstance(current_user, JSONResponse):
        return current_user
    if err := _validate_case_attachment(
        body.export_case_id, current_user["role"] == "admin"
    ):
        return err

    allowed_set = set(allowed_cameras)
    for item in body.items:
        if item.camera not in allowed_set:
            return api_error(f"Cannot export from {item.camera}: access denied", 403)

    sanitized_images: list[str | None] = []
    for item in body.items:
        img, img_err = _sanitize_existing_image(request, item.image_path)
        if img_err is not None:
            return img_err
        sanitized_images.append(img)

    item_errors = _get_item_recording_export_errors(request, body.items, body.stream)
    queueable = [i for i in range(len(body.items)) if i not in item_errors]
    if not queueable:
        return api_error(
            "No exports could be queued: no recordings found for the requested ranges."
        )
    if available_export_queue_slots(request.app.frigate_config) < len(queueable):
        return _queue_full_response()

    export_case = None
    export_case_id = body.export_case_id
    if export_case_id is None and body.new_case_name:
        export_case = create_export_case_record(
            body.new_case_name, body.new_case_description
        )
        export_case_id = export_case.id

    export_ids: list[str] = []
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(body.items):
        if idx in item_errors:
            results.append(_batch_result(item, idx, error=item_errors[idx]))
            continue
        job = _build_export_job(
            item.camera,
            item.start_time,
            item.end_time,
            item.friendly_name,
            sanitized_images[idx],
            PlaybackSourceEnum.recordings,
            export_case_id,
            chapters=request.app.frigate_config.cameras[
                item.camera
            ].record.export.chapters,
            stream=body.stream,
        )
        try:
            start_export_job(request.app.frigate_config, job)
        except Exception:
            logger.exception("Failed to queue export job %s", job.id)
            results.append(_batch_result(item, idx, error="Failed to queue export job"))
            continue
        export_ids.append(job.id)
        results.append(_batch_result(item, idx, export_id=job.id))

    if export_case is not None and not export_ids:
        export_case.delete_instance()
        export_case_id = None

    return JSONResponse(
        content={
            "export_case_id": export_case_id,
            "export_ids": export_ids,
            "results": results,
        },
        status_code=202,
    )


@router.post(
    "/export/{camera_name}/start/{start_time}/end/{end_time}",
    response_model=StartExportResponse,
    dependencies=[Depends(require_camera_access)],
    summary="Start recording export",
    description="""Starts an export of a recording for the specified time range.
    The export can be from recordings or preview footage. Returns the export ID if
    successful, or an error message if the camera is invalid or no recordings/previews
    are found for the time range.""",
)
def export_recording(
    request: Request,
    camera_name: str,
    start_time: float,
    end_time: float,
    body: ExportRecordingsBody,
    current_user: dict = Depends(get_current_user),
):
    if isinstance(current_user, JSONResponse):
        return current_user
    camera_cfg = request.app.frigate_config.cameras.get(camera_name)
    chapters = (
        body.chapters
        if body.chapters is not None
        else (camera_cfg.record.export.chapters if camera_cfg else None)
    )
    return _start_single_export(
        request,
        camera_name,
        start_time,
        end_time,
        body=body,
        is_admin=current_user["role"] == "admin",
        chapters=chapters,
        stream=body.stream,
    )


@router.patch(
    "/export/{event_id}/rename",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Rename export",
    description="""Renames an export.
    NOTE: This changes the friendly name of the export, not the filename.
    """,
)
async def export_rename(event_id: str, body: ExportRenameBody, request: Request):
    try:
        export: Export = Export.get(Export.id == event_id)
        await require_camera_access(export.camera, request=request)
    except DoesNotExist:
        return api_error("Export not found.", 404)

    if export.in_progress:
        return api_error("Export is still being written and can't be renamed yet.")

    new_path = export_video_path(body.name, export.id)
    old_path = export.video_path
    moved = new_path != old_path
    if moved:
        try:
            os.rename(old_path, new_path)
        except OSError:
            logger.exception("Failed to rename export file for %s", event_id)
            return api_error("Failed to rename export.", 500)

    export.name = body.name
    export.video_path = new_path
    try:
        export.save()
    except DatabaseError as err:
        if moved:
            with contextlib.suppress(OSError):
                os.rename(new_path, old_path)
        if isinstance(err, IntegrityError):
            logger.warning(
                "Export %s cannot be renamed, %s is taken", event_id, new_path
            )
            return api_error("Another export already uses that name.", 409)
        logger.exception("Failed to save renamed export %s", event_id)
        return api_error("Failed to rename export.", 500)

    return api_ok("Successfully renamed export.")


@router.post(
    "/export/custom/{camera_name}/start/{start_time}/end/{end_time}",
    response_model=StartExportResponse,
    dependencies=[Depends(require_camera_access)],
    summary="Start custom recording export",
    description="""Starts an export of a recording for the specified time range using custom FFmpeg arguments.
    The export can be from recordings or preview footage. Returns the export ID if
    successful, or an error message if the camera is invalid or no recordings/previews
    are found for the time range. If ffmpeg_input_args and ffmpeg_output_args are not provided,
    defaults to timelapse export settings.""",
)
def export_recording_custom(
    request: Request,
    camera_name: str,
    start_time: float,
    end_time: float,
    body: ExportRecordingsCustomBody,
):
    return _start_single_export(
        request,
        camera_name,
        start_time,
        end_time,
        body=body,
        is_admin=request.headers.get("remote-role", "") == "admin",
        ffmpeg_input_args=body.ffmpeg_input_args,
        ffmpeg_output_args=body.ffmpeg_output_args,
        cpu_fallback=body.cpu_fallback,
        custom_ffmpeg=True,
    )


@router.get(
    "/exports/{export_id}",
    response_model=ExportModel,
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get a single export",
    description="""Gets a specific export by ID. The user must have access to the camera
    associated with the export.""",
)
async def get_export(export_id: str, request: Request):
    try:
        export = Export.get(Export.id == export_id)
        await require_camera_access(export.camera, request=request)
        return JSONResponse(content=model_to_dict(export))
    except DoesNotExist:
        return api_error("Export not found", 404)


def _get_files_in_use() -> set[str]:
    files_in_use: set[str] = set()
    for process in psutil.process_iter():
        try:
            if process.name() != "ffmpeg":
                continue
            for nt in process.open_files() or ():
                if nt.path.startswith(EXPORT_DIR):
                    files_in_use.add(nt.path.split("/")[-1])
        except psutil.Error:
            continue
    return files_in_use


def _get_exports_by_ids(
    ids: list[str],
) -> tuple[list[Export] | None, JSONResponse | None]:
    exports = list(Export.select().where(Export.id << ids))
    if len(exports) != len(ids):
        return None, api_error("One or more exports not found.", 404)
    return exports, None


@router.post(
    "/exports/delete",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Bulk delete exports",
    description="Deletes one or more exports by ID. All IDs must exist and none can be in-progress.",
)
def bulk_delete_exports(body: ExportBulkDeleteBody):
    exports, err = _get_exports_by_ids(body.ids)
    if err is not None or exports is None:
        return err

    files_in_use = _get_files_in_use()
    if any(
        e.in_progress or e.video_path.split("/")[-1] in files_in_use for e in exports
    ):
        return api_error("Can not delete in-progress export.")

    for export in exports:
        unlink_export_files(export)
    Export.delete().where(Export.id << body.ids).execute()
    return api_ok(f"Successfully deleted {len(exports)} export(s).")


@router.post(
    "/exports/reassign",
    response_model=GenericResponse,
    dependencies=[Depends(require_role(["admin"]))],
    summary="Bulk reassign exports to a case",
    description="Assigns or unassigns one or more exports to/from a case. All IDs must exist.",
)
def bulk_reassign_exports(body: ExportBulkReassignBody):
    exports, err = _get_exports_by_ids(body.ids)
    if err is not None or exports is None:
        return err

    if body.export_case_id is not None:
        _, case_err = get_export_case_or_404(
            body.export_case_id, "Export case not found."
        )
        if case_err is not None:
            return case_err

    Export.update(export_case=body.export_case_id).where(
        Export.id << body.ids
    ).execute()
    return api_ok(f"Successfully updated {len(exports)} export(s).")
