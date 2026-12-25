"""Preview GIF, MP4, and cached preview thumbnail APIs."""

import asyncio
import logging
import os
import subprocess as sp
from datetime import datetime

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pathvalidate import sanitize_filename
from peewee import DoesNotExist

from frigate.api.api_util import api_error, preview_overlap
from frigate.api.auth import allow_any_authenticated, require_camera_access
from frigate.api.defs.tags import Tags
from frigate.const import CACHE_DIR, PREVIEW_FRAME_TYPE
from frigate.models import Previews, ReviewSegment
from frigate.output.preview import is_camera_preview_frame

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.media])


def _resolve_cache_age(max_cache_age: int) -> int:
    """Resolve max_cache_age when a handler is called directly (not via FastAPI)."""
    return max_cache_age if isinstance(max_cache_age, int) else max_cache_age.default


async def _render_preview_media(
    request: Request,
    camera_name: str,
    start_ts: float,
    end_ts: float,
    *,
    output_args: list[str],
    extra_input_args: list[str] = (),
) -> tuple[bytes | None, JSONResponse | None]:
    """Render preview frames or stored preview MP4 via ffmpeg."""
    ffmpeg_path = request.app.frigate_config.ffmpeg.ffmpeg_path
    base_cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "warning"]

    if datetime.fromtimestamp(start_ts) < datetime.now().replace(minute=0, second=0):
        try:
            preview: Previews = (
                Previews.select(
                    Previews.camera,
                    Previews.path,
                    Previews.start_time,
                    Previews.end_time,
                )
                .where(preview_overlap(start_ts, end_ts))
                .where(Previews.camera == camera_name)
                .order_by(Previews.start_time.asc())
                .limit(1)
                .get()
            )
        except DoesNotExist:
            return None, api_error("Preview not found", 404)

        clip_start = max(start_ts, preview.start_time)
        diff = clip_start - preview.start_time
        cmd = [
            *base_cmd,
            *extra_input_args,
            "-ss",
            f"00:{int(diff / 60)}:{int(diff % 60)}",
            "-t",
            f"{end_ts - clip_start}",
            "-i",
            preview.path,
            "-r",
            "8",
            "-vf",
            "setpts=0.12*PTS",
            *output_args,
        ]
        process = await asyncio.to_thread(sp.run, cmd, capture_output=True)
    else:
        preview_dir = os.path.join(CACHE_DIR, "preview_frames")
        if not os.path.isdir(preview_dir):
            return None, api_error("Preview not found", 404)

        prefix = f"preview_{camera_name}-"
        start_file = f"{prefix}{start_ts}.{PREVIEW_FRAME_TYPE}"
        end_file = f"{prefix}{end_ts}.{PREVIEW_FRAME_TYPE}"
        camera_files = sorted(
            entry.name
            for entry in os.scandir(preview_dir)
            if is_camera_preview_frame(entry.name, camera_name)
        )
        selected = [
            line
            for f in camera_files
            if start_file <= f <= end_file
            for line in (f"file '{os.path.join(preview_dir, f)}'", "duration 0.12")
        ]
        if not selected:
            return None, api_error("Preview not found", 404)
        selected.append(selected[-2])

        cmd = [
            *base_cmd,
            "-f",
            "concat",
            "-y",
            "-protocol_whitelist",
            "pipe,file",
            "-safe",
            "0",
            "-i",
            "/dev/stdin",
            *output_args,
        ]
        process = await asyncio.to_thread(
            sp.run,
            cmd,
            input="\n".join(selected).encode(),
            capture_output=True,
        )

    if process.returncode != 0:
        logger.error(process.stderr)
        return None, api_error("Unable to create preview gif", 500)

    return process.stdout, None


@router.get(
    "/{camera_name}/start/{start_ts}/end/{end_ts}/preview.gif",
    dependencies=[Depends(require_camera_access)],
)
async def preview_gif(
    request: Request,
    camera_name: str,
    start_ts: float,
    end_ts: float,
    max_cache_age: int = Query(
        2592000, description="Max cache age in seconds. Default 30 days in seconds."
    ),
):
    gif_bytes, err = await _render_preview_media(
        request,
        camera_name,
        start_ts,
        end_ts,
        output_args=["-loop", "0", "-c:v", "gif", "-f", "gif", "-"],
    )
    if err is not None:
        return err

    return Response(
        gif_bytes,
        media_type="image/gif",
        headers={
            "Cache-Control": f"private, max-age={_resolve_cache_age(max_cache_age)}",
        },
    )


@router.get(
    "/{camera_name}/start/{start_ts}/end/{end_ts}/preview.mp4",
    dependencies=[Depends(require_camera_access)],
)
async def preview_mp4(
    request: Request,
    camera_name: str,
    start_ts: float,
    end_ts: float,
    max_cache_age: int = Query(
        604800, description="Max cache age in seconds. Default 7 days in seconds."
    ),
):
    file_name = sanitize_filename(f"preview_{camera_name}_{start_ts}-{end_ts}.mp4")
    if len(file_name) > 1000:
        return api_error("Filename exceeded max length of 1000 characters.", 403)

    path = os.path.join(CACHE_DIR, file_name)
    _, err = await _render_preview_media(
        request,
        camera_name,
        start_ts,
        end_ts,
        extra_input_args=["-y"],
        output_args=["-c:v", "libx264", "-movflags", "+faststart", path],
    )
    if err is not None:
        return err

    return FileResponse(
        path,
        media_type="video/mp4",
        filename=file_name,
        headers={
            "Content-Description": "File Transfer",
            "Cache-Control": f"private, max-age={_resolve_cache_age(max_cache_age)}",
            "Content-Length": str(os.path.getsize(path)),
            "X-Accel-Redirect": f"/cache/{file_name}",
        },
    )


@router.get("/review/{event_id}/preview")
async def review_preview(
    request: Request,
    event_id: str,
    format: str = Query(default="gif", json_schema_extra={"enum": ["gif", "mp4"]}),
):
    try:
        review: ReviewSegment = ReviewSegment.get(ReviewSegment.id == event_id)
    except DoesNotExist:
        return api_error("Review segment not found", 404)

    await require_camera_access(review.camera, request=request)
    start_ts = review.start_time - 8
    end_ts = review.end_time + 8 if review.end_time else datetime.now().timestamp()
    if format == "gif":
        return await preview_gif(request, review.camera, start_ts, end_ts)
    return await preview_mp4(request, review.camera, start_ts, end_ts)


@router.get(
    "/preview/{file_name}/thumbnail.jpg",
    dependencies=[Depends(allow_any_authenticated())],
)
@router.get(
    "/preview/{file_name}/thumbnail.webp",
    dependencies=[Depends(allow_any_authenticated())],
)
async def preview_thumbnail(request: Request, file_name: str):
    """Get a thumbnail from the cached preview frames."""
    if len(file_name) > 1000:
        return api_error("Filename exceeded max length of 1000", 403)
    if not file_name.startswith("preview_"):
        return api_error("Invalid preview filename")

    camera_name = file_name[len("preview_") :].rsplit(".", 1)[0].rsplit("-", 1)[0]
    await require_camera_access(camera_name, request=request)

    safe_name = sanitize_filename(file_name)
    file_path = os.path.join(CACHE_DIR, "preview_frames", safe_name)
    if not os.path.isfile(file_path):
        return api_error("Image file not found", 404)

    return FileResponse(
        file_path,
        media_type="image/webp",
        headers={
            "Cache-Control": "private, max-age=31536000",
            "X-Accel-Redirect": f"/cache/preview_frames/{safe_name}",
        },
    )
