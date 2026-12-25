"""URI-aware authorization for nginx-served static media."""

from __future__ import annotations

import logging
import os
import re
from enum import Enum
from urllib.parse import unquote

from peewee import DoesNotExist, Field

from frigate.config import FrigateConfig
from frigate.const import CLIPS_DIR, EXPORT_DIR, SUB_CACHE_TAG
from frigate.models import Export, User

logger = logging.getLogger(__name__)

_URI_SCHEME_AND_AUTHORITY = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^/?]*")
_MEDIA_ROOTS = frozenset({"clips", "recordings", "exports"})
_ADMIN_CLIP_DIRS = frozenset({"faces", "genai-requests", "preview_restart_cache"})
_CAMERA_CLIP_DIRS = frozenset({"thumbs", "previews", "triggers"})


class MediaAuthResolution(str, Enum):
    """Classification of an `X-Original-URL` path for media-auth purposes."""

    CAMERA = "camera"
    ADMIN_ONLY = "admin_only"
    LISTING_MULTI_CAMERA = "listing_multi_camera"
    LISTING_NEUTRAL = "listing_neutral"
    UNRESOLVED_MEDIA = "unresolved_media"
    UNKNOWN = "unknown"


def split_request_uri(request_uri: str) -> tuple[str, str]:
    """Split a raw request URI into (path, query), stripping any fragment."""
    uri = _URI_SCHEME_AND_AUTHORITY.sub("", request_uri, count=1)
    path, _, query = uri.partition("#")[0].partition("?")
    return path, query


def normalize_request_path(path: str) -> str:
    """Normalize a raw request path the way nginx does before matching locations."""
    segments: list[str] = []
    for segment in unquote(path).split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    return "/" + "/".join(segments)


def extract_path(original_url: str | None) -> str | None:
    """Return the decoded path from X-Original-URL, rejecting '.' or '..' segments."""
    if not original_url:
        return None
    path, _ = split_request_uri(original_url)
    decoded = re.sub(r"/{2,}", "/", unquote(path))
    if not decoded:
        return None
    if not decoded.startswith("/"):
        decoded = "/" + decoded
    segments = decoded.split("/")
    if ".." in segments or "." in segments:
        return None
    return decoded


def resolve_media_uri(
    uri: str, frigate_config: FrigateConfig | None = None
) -> tuple[MediaAuthResolution, str | None]:
    """Classify a media URI and return (resolution, owning_camera)."""
    parts = [p for p in (uri or "").split("/") if p]
    if not parts:
        return MediaAuthResolution.UNKNOWN, None

    root = parts[0]
    if root == "recordings":
        if len(parts) <= 2:
            return MediaAuthResolution.LISTING_NEUTRAL, None
        if len(parts) == 3:
            return MediaAuthResolution.LISTING_MULTI_CAMERA, None
        return MediaAuthResolution.CAMERA, parts[3].removesuffix(SUB_CACHE_TAG)
    if root == "clips":
        return _resolve_clip(parts, frigate_config)
    if root == "exports":
        if len(parts) == 1:
            return MediaAuthResolution.LISTING_MULTI_CAMERA, None
        if len(parts) == 2:
            return _export_camera(Export.video_path, os.path.join(EXPORT_DIR, parts[1]))
        return MediaAuthResolution.UNRESOLVED_MEDIA, None
    return MediaAuthResolution.UNKNOWN, None


def _camera_result(camera: str | None) -> tuple[MediaAuthResolution, str | None]:
    return (
        (MediaAuthResolution.CAMERA, camera)
        if camera
        else (MediaAuthResolution.UNRESOLVED_MEDIA, None)
    )


def _camera_from_filename(
    filename: str, frigate_config: FrigateConfig | None, *, prefix: str = ""
) -> str | None:
    if frigate_config is None or (prefix and not filename.startswith(prefix)):
        return None
    rest = filename[len(prefix) :]
    dot = rest.rfind(".")
    stem = rest[:dot] if dot > 0 else rest
    for cam in sorted(frigate_config.cameras, key=len, reverse=True):
        if stem.startswith(cam + "-"):
            return cam
    return None


def _resolve_clip(
    parts: list[str], frigate_config: FrigateConfig | None
) -> tuple[MediaAuthResolution, str | None]:
    if len(parts) == 1:
        return MediaAuthResolution.LISTING_MULTI_CAMERA, None

    second = parts[1]
    if second in _CAMERA_CLIP_DIRS:
        return (
            (MediaAuthResolution.LISTING_MULTI_CAMERA, None)
            if len(parts) == 2
            else (MediaAuthResolution.CAMERA, parts[2])
        )
    if second == "review":
        return (
            (MediaAuthResolution.LISTING_MULTI_CAMERA, None)
            if len(parts) == 2
            else _camera_result(
                _camera_from_filename(parts[2], frigate_config, prefix="thumb-")
            )
        )
    if second == "export" and len(parts) == 3:
        return _export_camera(
            Export.thumb_path, os.path.join(CLIPS_DIR, "export", parts[2])
        )
    if second in _ADMIN_CLIP_DIRS or (
        len(parts) >= 3 and parts[2] in ("train", "dataset")
    ):
        return MediaAuthResolution.ADMIN_ONLY, None
    if len(parts) == 2:
        return _camera_result(_camera_from_filename(second, frigate_config))
    return MediaAuthResolution.UNRESOLVED_MEDIA, None


def _export_camera(
    field: Field, full_path: str
) -> tuple[MediaAuthResolution, str | None]:
    try:
        return MediaAuthResolution.CAMERA, Export.get(field == full_path).camera
    except DoesNotExist:
        return MediaAuthResolution.UNRESOLVED_MEDIA, None
    except Exception as e:
        logger.warning("Export DB lookup failed for %s: %s", full_path, e)
        return MediaAuthResolution.UNRESOLVED_MEDIA, None


def get_allowed_cameras(role: str, frigate_config: FrigateConfig) -> list[str]:
    """Return cameras accessible by `role` under `frigate_config`."""
    return User.get_allowed_cameras(
        role, frigate_config.auth.roles, set(frigate_config.cameras)
    )


def is_role_restricted(role: str, frigate_config: FrigateConfig) -> bool:
    """True if `role` has a non-empty allow-list (not full-access)."""
    return role != "admin" and bool(frigate_config.auth.roles.get(role))


def check_camera_access(role: str, camera: str, frigate_config: FrigateConfig) -> bool:
    """Return True iff `role` may access `camera`."""
    if not is_role_restricted(role, frigate_config):
        return True
    return camera in get_allowed_cameras(role, frigate_config)


def deny_response_for_media_uri(
    original_url: str | None, role: str | None, frigate_config: FrigateConfig
) -> int | None:
    """Return 403 if `role` is denied `original_url`, or None when allowed."""
    if not original_url:
        return None

    path = extract_path(original_url)
    if path is None:
        first = (
            normalize_request_path(split_request_uri(original_url)[0])
            .lstrip("/")
            .split("/", 1)[0]
        )
        return 403 if first in _MEDIA_ROOTS else None

    resolution, camera = resolve_media_uri(path, frigate_config)
    if resolution == MediaAuthResolution.UNKNOWN or not role or role == "admin":
        return None
    if resolution == MediaAuthResolution.ADMIN_ONLY:
        return 403
    if (
        not is_role_restricted(role, frigate_config)
        or resolution == MediaAuthResolution.LISTING_NEUTRAL
    ):
        return None
    if (
        resolution == MediaAuthResolution.CAMERA
        and camera
        and check_camera_access(role, camera, frigate_config)
    ):
        return None
    return 403
