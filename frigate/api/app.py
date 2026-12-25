"""Main api runner."""

import asyncio
import logging
from datetime import datetime, timedelta
from functools import reduce
from typing import Any

import aiofiles
from fastapi import APIRouter, Body, Path, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.params import Depends
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from peewee import SQL, fn, operator
from pydantic import BaseModel, ValidationError

from frigate.api import app_config
from frigate.api.api_util import api_error, api_ok, plus_rate_limited_response
from frigate.api.auth import (
    allow_any_authenticated,
    allow_public,
    get_allowed_cameras_for_filter,
    require_role,
)
from frigate.api.defs.request.app_body import GenAIProbeBody, MediaSyncBody
from frigate.api.defs.tags import Tags
from frigate.config import FrigateConfig, GenAIConfig, GenAIProviderEnum
from frigate.const import REDACTED_CREDENTIAL_SENTINEL
from frigate.ffmpeg_presets import FFMPEG_HWACCEL_VAAPI, _gpu_selector
from frigate.genai import PROVIDERS, load_providers
from frigate.jobs.media_sync import (
    get_current_media_sync_job,
    get_media_sync_job_by_id,
    start_media_sync_job,
)
from frigate.models import Event, Timeline
from frigate.plus import PlusKeyStatus, PlusRateLimitError
from frigate.stats.prometheus import get_metrics, update_metrics
from frigate.types import JobStatusTypesEnum
from frigate.util.builtin import load_labels, scope_stats_for_non_admin
from frigate.util.config import find_config_file  # noqa: F401
from frigate.util.live_streams import sync_transcode_streams  # noqa: F401
from frigate.util.object_names import get_categorized_object_names
from frigate.util.schema import get_config_schema
from frigate.util.services import (
    get_nvidia_driver_info,
    process_logs,
    restart_frigate,
    vainfo_hwaccel,
)
from frigate.util.time import get_tz_modifiers
from frigate.version import VERSION

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.app])

_PROBE_TIMEOUT_SECONDS = 10
_PROBE_OUTER_TIMEOUT_SECONDS = 15

_LOG_LOCATIONS = {
    "frigate": "/dev/shm/logs/frigate/current",
    "go2rtc": "/dev/shm/logs/go2rtc/current",
    "nginx": "/dev/shm/logs/nginx/current",
}


@router.get(
    "/", response_class=PlainTextResponse, dependencies=[Depends(allow_public())]
)
def is_healthy():
    return "Frigate is running. Alive and healthy!"


@router.get("/config/schema.json", dependencies=[Depends(allow_public())])
def config_schema(request: Request):
    return JSONResponse(content=get_config_schema(FrigateConfig))


@router.get(
    "/version", response_class=PlainTextResponse, dependencies=[Depends(allow_public())]
)
def version():
    return VERSION


@router.get("/stats", dependencies=[Depends(allow_any_authenticated())])
def stats(
    request: Request,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    stats_data = request.app.stats_emitter.get_latest_stats()
    if request.headers.get("remote-role") == "admin":
        return JSONResponse(content=stats_data)
    return JSONResponse(
        content=scope_stats_for_non_admin(stats_data, set(allowed_cameras))
    )


@router.get("/stats/history", dependencies=[Depends(require_role(["admin"]))])
def stats_history(request: Request, keys: str = None):
    return JSONResponse(
        content=request.app.stats_emitter.get_stats_history(
            keys.split(",") if keys else None
        )
    )


@router.get("/metrics", dependencies=[Depends(require_role(["admin"]))])
def metrics(request: Request):
    """Expose Prometheus metrics endpoint and update metrics with latest stats"""
    stats_data = request.app.stats_emitter.get_latest_stats()
    event_counts: list[dict[str, Any]] = list(
        Event.select(Event.camera, Event.label, fn.Count())
        .group_by(Event.camera, Event.label)
        .dicts()
    )
    update_metrics(stats=stats_data, event_counts=event_counts)
    content, content_type = get_metrics()
    return Response(content=content, media_type=content_type)


@router.get(
    "/genai/models",
    dependencies=[Depends(allow_any_authenticated())],
    summary="List available GenAI models",
    description="Returns available models for each configured GenAI provider.",
)
def genai_models(request: Request):
    return JSONResponse(content=request.app.genai_manager.list_models())


@router.get(
    "/genai/roles",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get the model assigned to each GenAI role",
    description=(
        "Returns the selected model and its context size for each configured "
        "GenAI role. Reads only what the client saved when it initialized, so "
        "the provider is not queried for its model list."
    ),
)
def genai_roles(request: Request):
    return JSONResponse(content=request.app.genai_manager.role_info())


@router.post(
    "/genai/probe",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Probe a GenAI provider without saving config",
    description=(
        "Builds a transient client from the request body and returns its "
        "available models. Used to validate provider credentials in the UI "
        "before saving the configuration."
    ),
)
async def genai_probe(request: Request, body: GenAIProbeBody):
    load_providers()
    provider_cls = PROVIDERS.get(body.provider)
    if not provider_cls:
        return api_error("Unknown provider")

    api_key = body.api_key
    if api_key == REDACTED_CREDENTIAL_SENTINEL:
        saved_cfg = (
            request.app.frigate_config.genai.get(body.name) if body.name else None
        )
        api_key = saved_cfg.api_key if saved_cfg else None

    probe_provider_options: dict[str, Any] = dict(body.provider_options or {})
    if body.provider in (GenAIProviderEnum.openai, GenAIProviderEnum.azure_openai):
        probe_provider_options.setdefault("timeout", _PROBE_TIMEOUT_SECONDS)

    try:
        transient_cfg = GenAIConfig(
            provider=body.provider,
            api_key=api_key,
            base_url=body.base_url,
            provider_options=probe_provider_options,
            model="probe",
            roles=[],
        )
    except ValidationError:
        logger.exception("GenAI probe: invalid configuration")
        return api_error("Invalid provider configuration")

    try:
        client = provider_cls(
            transient_cfg, timeout=_PROBE_TIMEOUT_SECONDS, validate_model=False
        )
    except Exception:
        logger.exception("GenAI probe: failed to construct client")
        return api_error("Failed to connect to provider", status_code=200)

    try:
        models = await asyncio.wait_for(
            asyncio.to_thread(client.list_models),
            timeout=_PROBE_OUTER_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        return api_error("Probe timed out", status_code=200)
    except Exception:
        logger.exception("GenAI probe: list_models failed")
        return api_error("Provider returned no models", status_code=200)

    if not models:
        return api_error(
            "No models returned. Check the API key, base URL, and "
            "that the provider is reachable.",
            status_code=200,
        )
    return api_ok(models=models)


# Mount config, profile, and preset routes in exact OpenAPI order.
router.routes.extend(app_config.router.routes)


@router.get("/vainfo", dependencies=[Depends(allow_any_authenticated())])
def vainfo():
    try:
        selected_gpu = _gpu_selector.get_gpu_arg(FFMPEG_HWACCEL_VAAPI, 0) or ""
    except Exception:
        selected_gpu = ""

    result = vainfo_hwaccel(device_name=selected_gpu or None)
    return JSONResponse(
        content={
            "return_code": result.returncode,
            "stderr": (
                result.stderr.decode("unicode_escape").strip()
                if result.returncode != 0
                else ""
            ),
            "stdout": (
                result.stdout.decode("unicode_escape").strip()
                if result.returncode == 0
                else ""
            ),
        }
    )


@router.get("/nvinfo", dependencies=[Depends(allow_any_authenticated())])
def nvinfo():
    return JSONResponse(content=get_nvidia_driver_info())


@router.get(
    "/logs/{service}",
    tags=[Tags.logs],
    dependencies=[Depends(require_role(["admin"]))],
)
async def logs(
    service: str = Path(json_schema_extra={"enum": ["frigate", "nginx", "go2rtc"]}),
    download: str | None = None,
    stream: bool | None = False,
    start: int | None = 0,
    end: int | None = None,
):
    """Get logs for the requested service (frigate/nginx/go2rtc)"""
    service_location = _LOG_LOCATIONS.get(service)
    if not service_location:
        return api_error("Not a valid service", 404)

    if stream:

        async def stream_logs():
            buffer = ""
            try:
                async with aiofiles.open(service_location) as file:
                    await file.seek(0, 2)
                    while True:
                        line = await file.readline()
                        if line:
                            buffer += line
                            if "\n" in buffer:
                                _, processed = process_logs(buffer, service)
                                buffer = ""
                                for processed_line in processed:
                                    yield f"{processed_line}\n"
                        else:
                            await asyncio.sleep(0.1)
            except FileNotFoundError:
                yield "Log file not found.\n"

        return StreamingResponse(
            stream_logs(),
            media_type="text/plain",
            headers={"X-Accel-Buffering": "no"},
        )

    try:
        async with aiofiles.open(service_location) as file:
            contents = await file.read()
    except FileNotFoundError as e:
        logger.error(e)
        return api_error("Could not find log file", 500)

    if download:
        return JSONResponse(jsonable_encoder(contents))

    total_lines, log_lines = process_logs(contents, service, start, end)
    return JSONResponse(content={"totalLines": total_lines, "lines": log_lines})


@router.post("/restart", dependencies=[Depends(require_role(["admin"]))])
def restart():
    try:
        restart_frigate()
    except Exception as e:
        logging.error("Error restarting Frigate: %s", e)
        return api_error("Unable to restart Frigate.", 500)
    return api_ok("Restarting (this can take up to one minute)...")


@router.post(
    "/media/sync",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Start media sync job",
    description="""Start an asynchronous media sync job to find and (optionally) remove orphaned media files.
    Returns 202 with job details when queued, or 409 if a job is already running.""",
)
def sync_media(body: MediaSyncBody = Body(...)):
    job_id = start_media_sync_job(
        dry_run=body.dry_run,
        media_types=body.media_types,
        force=body.force,
        verbose=body.verbose,
    )
    if job_id is None:
        current = get_current_media_sync_job()
        return JSONResponse(
            content={
                "error": "A media sync job is already running",
                "current_job_id": current.id if current else None,
            },
            status_code=409,
        )
    return JSONResponse(
        content={
            "job": {
                "job_type": "media_sync",
                "status": JobStatusTypesEnum.queued,
                "id": job_id,
            }
        },
        status_code=202,
    )


@router.get(
    "/media/sync/current",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Get current media sync job",
    description="""Retrieve the current running media sync job, if any. Returns the job details
    or null when no job is active.""",
)
def get_media_sync_current():
    job = get_current_media_sync_job()
    return JSONResponse(content={"job": job.to_dict() if job else None})


@router.get(
    "/media/sync/status/{job_id}",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Get media sync job status",
    description="""Get status and results for the specified media sync job id. Returns 200 with
    job details including results, or 404 if the job is not found.""",
)
def get_media_sync_status(job_id: str):
    job = get_media_sync_job_by_id(job_id)
    if job is None:
        return JSONResponse(content={"error": "Job not found"}, status_code=404)
    return JSONResponse(content={"job": job.to_dict()})


def _finalize_label_list(
    values: list[str | None], split_joined: int | None
) -> list[str]:
    """Deduplicate, optionally split comma-joined values, and sort."""
    result: set[str] = set()
    for item in values:
        if item is None:
            continue
        if split_joined and "," in item:
            result.update(part.strip() for part in item.split(","))
        else:
            result.add(item)
    return sorted(result)


@router.get("/labels", dependencies=[Depends(allow_any_authenticated())])
def get_labels(
    camera: str = "",
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    try:
        if camera:
            if camera not in allowed_cameras:
                return api_error(f"Access denied to camera '{camera}'", 403)
            events = Event.select(Event.label).where(Event.camera == camera).distinct()
        else:
            events = (
                Event.select(Event.label)
                .where(Event.camera << allowed_cameras)
                .distinct()
            )
    except Exception as e:
        logger.error(e)
        return api_error("Failed to get labels", 404)

    return JSONResponse(content=sorted(e.label for e in events))


@router.get("/sub_labels", dependencies=[Depends(allow_any_authenticated())])
def get_sub_labels(
    split_joined: int | None = None,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    try:
        events = (
            Event.select(Event.sub_label)
            .where(Event.camera << allowed_cameras)
            .distinct()
        )
    except Exception:
        return api_error("Failed to get sub_labels", 404)

    return JSONResponse(
        content=_finalize_label_list([e.sub_label for e in events], split_joined)
    )


@router.get(
    "/categorized_object_names",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get known object names by object type",
    description="""Returns the sub labels and attributes this install can attach,
    grouped by object type. Unlike /sub_labels, which reflects what has already been
    detected, this reads the config and model files, so it covers recognized face
    names, named license plates, custom object classification categories, and the
    detector attributes of tracked objects.""",
)
def categorized_object_names(
    request: Request,
    object_type: str | None = None,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    return JSONResponse(
        content=get_categorized_object_names(
            request.app.frigate_config, allowed_cameras, object_type
        )
    )


@router.get("/audio_labels", dependencies=[Depends(allow_any_authenticated())])
def get_audio_labels(request: Request):
    labels = load_labels("/audio-labelmap.txt", prefill=521)
    cfg: FrigateConfig = request.app.frigate_config
    labels.update(cfg.audio.labelmap)
    for camera in cfg.cameras.values():
        labels.update(camera.audio.labelmap)
    return JSONResponse(content=labels)


@router.get("/plus/models", dependencies=[Depends(allow_any_authenticated())])
def plusModels(request: Request, filterByCurrentModelDetector: bool = False):
    if not request.app.frigate_config.plus_api.is_active():
        return api_error("Frigate+ is not enabled")

    try:
        models: dict[Any, Any] = request.app.frigate_config.plus_api.get_models()
    except PlusRateLimitError as err:
        return plus_rate_limited_response(err)

    if not models["list"]:
        return api_error("No models found")

    cfg: FrigateConfig = request.app.frigate_config
    primary_model = cfg.primary_model
    model_type = primary_model.model_type
    detector_type = cfg.devices_for_model(primary_model)[0].detector

    valid_models = sorted(
        (
            m
            for m in models["list"]
            if not filterByCurrentModelDetector
            or (detector_type in m["supportedDetectors"] and model_type in m["type"])
        ),
        key=lambda m: m["trainDate"],
        reverse=True,
    )
    return JSONResponse(content=valid_models)


@router.post("/plus/validate", dependencies=[Depends(require_role(["admin"]))])
async def validate_plus_key(request: Request):
    """Validate the configured Frigate+ API key with the Frigate+ server."""
    plus_api = request.app.frigate_config.plus_api
    status = await plus_api.validate_key()
    content: dict[str, Any] = {
        "success": status == PlusKeyStatus.valid,
        "status": status.value,
    }
    if status == PlusKeyStatus.rate_limited:
        content["retry_after"] = plus_api.rate_limit_remaining()
    return JSONResponse(content=content)


@router.get(
    "/recognized_license_plates", dependencies=[Depends(allow_any_authenticated())]
)
def get_recognized_license_plates(
    split_joined: int | None = None,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    try:
        query = (
            Event.select(
                SQL("json_extract(data, '$.recognized_license_plate') AS plate")
            )
            .where(
                SQL("json_extract(data, '$.recognized_license_plate') IS NOT NULL")
                & (Event.camera << allowed_cameras)
            )
            .distinct()
        )
        plates = [row[0] for row in query.tuples()]
    except Exception:
        return api_error("Failed to get recognized license plates", 404)

    return JSONResponse(content=_finalize_label_list(plates, split_joined))


@router.get("/timeline", dependencies=[Depends(allow_any_authenticated())])
def timeline(
    camera: str = "all",
    limit: int = 100,
    source_id: str | None = None,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    clauses = [Timeline.camera << allowed_cameras]
    if camera != "all":
        clauses.append(Timeline.camera == camera)
    if source_id:
        source_ids = [sid.strip() for sid in source_id.split(",")]
        clauses.append(
            Timeline.source_id == source_ids[0]
            if len(source_ids) == 1
            else Timeline.source_id.in_(source_ids)
        )

    rows = (
        Timeline.select(
            Timeline.timestamp,
            Timeline.camera,
            Timeline.source,
            Timeline.source_id,
            Timeline.class_type,
            Timeline.data,
        )
        .where(reduce(operator.and_, clauses))
        .order_by(Timeline.timestamp.asc())
        .limit(limit)
        .dicts()
    )
    return JSONResponse(content=list(rows))


class AppTimelineHourlyQueryParameters(BaseModel):
    cameras: str | None = "all"
    labels: str | None = "all"
    after: float | None = None
    before: float | None = None
    limit: int | None = 200
    timezone: str | None = "UTC"


@router.get("/timeline/hourly", dependencies=[Depends(allow_any_authenticated())])
def hourly_timeline(
    params: AppTimelineHourlyQueryParameters = Depends(),
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Get hourly summary for timeline."""
    _, minute_modifier, _ = get_tz_modifiers(params.timezone)
    minute_offset = int(minute_modifier.split(" ")[0])

    clauses = [Timeline.camera << allowed_cameras]
    if params.cameras != "all":
        clauses.append(Timeline.camera << params.cameras.split(","))
    if params.labels != "all":
        clauses.append(Timeline.data["label"] << params.labels.split(","))
    if params.before:
        clauses.append(Timeline.timestamp < params.before)
    if params.after:
        clauses.append(Timeline.timestamp > params.after)

    rows = (
        Timeline.select(
            Timeline.camera,
            Timeline.timestamp,
            Timeline.data,
            Timeline.class_type,
            Timeline.source_id,
            Timeline.source,
        )
        .where(reduce(operator.and_, clauses))
        .order_by(Timeline.timestamp.desc())
        .limit(params.limit)
        .dicts()
        .iterator()
    )

    count = 0
    start = 0
    end = 0
    hours: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        if count == 0:
            start = row["timestamp"]
        else:
            end = row["timestamp"]
        count += 1
        hour = (
            datetime.fromtimestamp(row["timestamp"]).replace(
                minute=0, second=0, microsecond=0
            )
            + timedelta(minutes=minute_offset)
        ).timestamp()
        hours.setdefault(hour, []).insert(0, row)

    return JSONResponse(
        content={"start": start, "end": end, "count": count, "hours": hours}
    )
