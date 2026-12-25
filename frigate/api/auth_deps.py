"""FastAPI authorization dependencies and proxy role resolution."""

import json
import logging

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from frigate.api.media_auth import (
    check_camera_access,
    get_allowed_cameras,
    is_role_restricted,
)
from frigate.config import ProxyConfig

logger = logging.getLogger("frigate.api.auth")


def require_admin_by_default():
    """Global default admin dependency; exempt paths carry their own route auth."""
    # Kept as closure locals so generate_api_auth_spec.py can introspect them.
    EXEMPT_PATHS = {
        "/auth",
        "/auth/first_time_login",
        "/login",
        "/logout",
        "/profile",
        "/profiles",
        "/",
        "/version",
        "/config/schema.json",
        "/metrics",
        "/stats/history",
        "/stats",
        "/config",
        "/vainfo",
        "/nvinfo",
        "/labels",
        "/sub_labels",
        "/categorized_object_names",
        "/plus/models",
        "/recognized_license_plates",
        "/classification/attributes",
        "/timeline",
        "/timeline/hourly",
        "/recordings/storage",
        "/recordings/summary",
        "/recordings/unavailable",
        "/go2rtc/streams",
        "/event_ids",
        "/events",
        "/cases",
        "/exports",
        "/jobs/export",
    }
    EXEMPT_PREFIXES = (
        "/logs/",
        "/review",
        "/reviews/",
        "/events/",
        "/export/",
        "/go2rtc/streams/",
        "/users/",
        "/preview/",
        "/cases/",
        "/exports/",
        "/jobs/export/",
        "/vod/",
        "/notifications/",
    )

    async def admin_checker(request: Request):
        path = request.url.path
        if path in EXEMPT_PATHS or path.startswith(EXEMPT_PREFIXES):
            return

        route = request.scope.get("route")
        if (
            route is not None
            and route.path.startswith("/{camera_name}")
            and request.path_params.get("camera_name")
            in request.app.frigate_config.cameras
        ):
            return

        if request.headers.get("remote-role") == "admin":
            return

        raise HTTPException(
            status_code=403,
            detail="Access denied. A user with the admin role is required.",
        )

    return admin_checker


def allow_public():
    """Override dependency allowing unauthenticated access."""

    async def public_checker(request: Request):
        return

    return public_checker


def allow_any_authenticated():
    """Override dependency allowing any authenticated or internal-port request."""

    async def auth_checker(request: Request):
        username = request.headers.get("remote-user")
        if request.headers.get("remote-role") != "admin" and (
            username is None or username == "anonymous"
        ):
            raise HTTPException(status_code=401, detail="Authentication required")

    return auth_checker


async def get_current_user(request: Request):
    username = request.headers.get("remote-user")
    role = request.headers.get("remote-role")
    if not username or not role:
        return JSONResponse(
            content={"message": "No authorization headers."}, status_code=401
        )
    return {"username": username, "role": role}


async def _require_current_user(request: Request) -> dict[str, str]:
    current_user = await get_current_user(request)
    if isinstance(current_user, JSONResponse):
        detail = "Authentication required"
        try:
            payload = json.loads(current_user.body)
            detail = payload.get("message") or payload.get("detail") or detail
        except Exception:
            pass
        raise HTTPException(status_code=current_user.status_code, detail=detail)
    return current_user


def require_role(required_roles: list[str]):
    async def role_checker(request: Request):
        sep = request.app.frigate_config.proxy.separator
        config_roles = list(request.app.frigate_config.auth.roles)
        role_header = request.headers.get("remote-role")
        roles = [r.strip() for r in role_header.split(sep)] if role_header else []
        if not roles:
            raise HTTPException(status_code=403, detail="Role not provided")

        valid_roles = [r for r in roles if r in config_roles]
        if not valid_roles:
            raise HTTPException(
                status_code=403,
                detail=f"No valid roles found in {roles}. Required: {', '.join(required_roles)}. Available: {', '.join(config_roles)}",
            )
        if not any(r in required_roles for r in valid_roles):
            raise HTTPException(
                status_code=403,
                detail=f"Role {', '.join(valid_roles)} not authorized. Required: {', '.join(required_roles)}",
            )
        return next((r for r in valid_roles if r in required_roles), valid_roles[0])

    return role_checker


def resolve_role(
    headers: dict, proxy_config: ProxyConfig, config_roles: set[str]
) -> str:
    """Resolve effective role from proxy headers, role_map, and validated default."""
    roles_by_lower = {r.lower(): r for r in config_roles}
    validated_default = roles_by_lower.get(
        (proxy_config.default_role or "").lower(), "none"
    )
    role_header = proxy_config.header_map.role
    raw_value = headers.get(role_header, "") if role_header else ""
    if not raw_value:
        return validated_default

    tokens = [t.strip() for t in raw_value.split(proxy_config.separator) if t.strip()]
    if proxy_config.header_map.role_map:
        matched = {
            role_name.lower()
            for role_name, req_groups in proxy_config.header_map.role_map.items()
            if any(g in tokens for g in req_groups)
        }
        if "admin" in matched and "admin" in config_roles:
            return "admin"
        if matched:
            return next((r for r in config_roles if r.lower() in matched), "none")
        return validated_default

    lowered = {t.lower() for t in tokens}
    return next((r for r in config_roles if r.lower() in lowered), validated_default)


def _get_stream_owner_cameras(request: Request, stream_name: str) -> set[str]:
    return {
        cam_name
        for cam_name, cam in request.app.frigate_config.cameras.items()
        if stream_name == cam_name or stream_name in cam.live.streams.values()
    }


async def require_camera_access(
    camera_name: str | None = None,
    request: Request = None,
):
    """Dependency to enforce per-camera access based on user role."""
    if camera_name is None:
        return
    current_user = await _require_current_user(request)
    role = current_user["role"]
    config = request.app.frigate_config
    if check_camera_access(role, camera_name, config):
        return
    allowed = get_allowed_cameras(role, config)
    raise HTTPException(
        status_code=403,
        detail=f"Access denied to camera '{camera_name}'. Allowed: {allowed}",
    )


async def require_go2rtc_stream_access(
    stream_name: str | None = None,
    request: Request = None,
):
    """Dependency to enforce go2rtc stream access via its owning cameras."""
    if stream_name is None:
        return
    current_user = await _require_current_user(request)
    role = current_user["role"]
    config = request.app.frigate_config
    if not is_role_restricted(role, config):
        return
    allowed = get_allowed_cameras(role, config)
    if _get_stream_owner_cameras(request, stream_name) & set(allowed):
        return
    raise HTTPException(
        status_code=403,
        detail=f"Access denied to camera '{stream_name}'. Allowed: {allowed}",
    )


async def get_allowed_cameras_for_filter(request: Request) -> list[str]:
    """Dependency returning cameras visible to the caller for list filtering."""
    current_user = await get_current_user(request)
    if isinstance(current_user, JSONResponse):
        return []
    return get_allowed_cameras(current_user["role"], request.app.frigate_config)


async def require_full_camera_access(
    request: Request,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    """Dependency for endpoints whose response spans every configured camera."""
    if not set(request.app.frigate_config.cameras).issubset(allowed_cameras):
        raise HTTPException(
            status_code=403,
            detail="Access to all cameras is required for this endpoint",
        )
