"""Authentication, user CRUD, and go2rtc stream-proxy auth endpoints."""

import hashlib
import logging
import re
import threading
import time
from datetime import datetime
from urllib.parse import parse_qs

import requests
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from joserfc import jwt
from peewee import DoesNotExist

from frigate.api.auth_crypto import (
    RateLimiter as RateLimiter,
)
from frigate.api.auth_crypto import (
    create_encoded_jwt as create_encoded_jwt,
)
from frigate.api.auth_crypto import (
    get_jwt_secret as get_jwt_secret,
)
from frigate.api.auth_crypto import (
    get_remote_addr,
    issue_jwt_cookie,
    limiter,
    rateLimiter,
    refresh_user_session,
    validate_password_strength,
    verify_password,
)
from frigate.api.auth_crypto import (
    hash_password as hash_password,
)
from frigate.api.auth_crypto import (
    is_secure_request as is_secure_request,
)
from frigate.api.auth_crypto import (
    load_user_sessions as load_user_sessions,
)
from frigate.api.auth_crypto import (
    set_jwt_cookie as set_jwt_cookie,
)
from frigate.api.auth_deps import (
    _get_stream_owner_cameras,
    allow_any_authenticated,
    allow_public,
    get_current_user,
    require_role,
    resolve_role,
)
from frigate.api.auth_deps import (
    get_allowed_cameras_for_filter as get_allowed_cameras_for_filter,
)
from frigate.api.auth_deps import (
    require_admin_by_default as require_admin_by_default,
)
from frigate.api.auth_deps import (
    require_camera_access as require_camera_access,
)
from frigate.api.auth_deps import (
    require_full_camera_access as require_full_camera_access,
)
from frigate.api.auth_deps import (
    require_go2rtc_stream_access as require_go2rtc_stream_access,
)
from frigate.api.defs.request.app_body import (
    AppPostLoginBody,
    AppPostUsersBody,
    AppPutPasswordBody,
    AppPutRoleBody,
)
from frigate.api.defs.tags import Tags
from frigate.api.media_auth import (
    deny_response_for_media_uri,
    get_allowed_cameras,
    is_role_restricted,
    normalize_request_path,
    split_request_uri,
)
from frigate.const import REPLAY_CAMERA_PREFIX
from frigate.models import User
from frigate.notices import raise_notice
from frigate.util.live_streams import GO2RTC_API, is_transcode_stream_name
from frigate.util.origin import origin_allowed

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.auth])

FIRST_LOAD_TTL_SECONDS = 60 * 60 * 24 * 7
_first_load_seen: dict[str, float] = {}

FAILED_LOGIN_BURST_GAP_S = 300
MAX_NOTICE_USERNAME = 64
MAX_OPEN_BURSTS = 100

GO2RTC_STREAM_PROXY_PATHS = frozenset(
    {"/live/mse/api/ws", "/live/webrtc/api/ws", "/api/go2rtc/webrtc"}
)


class FailedLoginTracker:
    """Groups each user's failed logins into bursts, one notice per burst."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bursts: dict[str, tuple[int, float]] = {}

    def record(self, user: str, now: float, *, known: bool = False) -> None:
        user = user[:MAX_NOTICE_USERNAME]
        with self._lock:
            while self._bursts:
                stalest = next(iter(self._bursts))
                if now - self._bursts[stalest][1] < FAILED_LOGIN_BURST_GAP_S:
                    break
                del self._bursts[stalest]

            if (
                not known
                and user not in self._bursts
                and len(self._bursts) >= MAX_OPEN_BURSTS
            ):
                return

            start, _ = self._bursts.pop(user, (int(now), now))
            self._bursts[user] = (start, now)

        raise_notice("failed_login", scope=f"{user}:{start}", params={"user": user})


failed_logins = FailedLoginTracker()


def _msg_response(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(content={"message": message}, status_code=status_code)


def _publish_user_change(request: Request, username: str) -> None:
    refresh_user_session(request, username)
    request.app.config_publisher.publisher.publish("config/auth", None)


def _validate_role(request: Request, role: str) -> JSONResponse | None:
    config_roles = list(request.app.frigate_config.auth.roles)
    if role not in config_roles:
        return _msg_response(f"Role must be one of: {', '.join(config_roles)}")
    return None


def _is_existing_go2rtc_stream(request: Request, stream_name: str) -> bool:
    config = request.app.frigate_config
    if any(
        stream_name == cam or is_transcode_stream_name(cam, stream_name)
        for cam in config.cameras
    ):
        return True
    if stream_name in (getattr(config.go2rtc, "streams", None) or {}):
        return True
    try:
        r = requests.get(f"{GO2RTC_API}/streams", timeout=2)
    except requests.RequestException:
        logger.warning("Unable to fetch streams from go2rtc to authorize request")
        return False
    if not r.ok:
        return False
    try:
        return stream_name in r.json()
    except ValueError:
        return False


def _is_go2rtc_stream_proxy_request(path: str, request: Request) -> bool:
    if request.headers.get("x-go2rtc-stream-proxy") == "1":
        return True
    normalized = normalize_request_path(path)
    return any(normalized.startswith(p) for p in GO2RTC_STREAM_PROXY_PATHS)


def _is_cross_origin_stream_request(original_url: str | None, request: Request) -> bool:
    upgrade = request.headers.get("x-original-upgrade", "").lower()
    path = split_request_uri(original_url or "")[0]
    if upgrade != "websocket" and not _is_go2rtc_stream_proxy_request(path, request):
        return False
    return not origin_allowed(
        request.headers.get("origin"),
        request.headers.get("x-original-host"),
        request.headers.get("x-forwarded-host"),
    )


def deny_response_for_go2rtc_stream(
    original_url: str | None, role: str | None, request: Request
) -> int | None:
    """Block go2rtc live-stream proxy requests the caller may not make."""
    if not original_url:
        return None
    path, query = split_request_uri(original_url)
    if not _is_go2rtc_stream_proxy_request(path, request):
        return None

    config = request.app.frigate_config
    sources = parse_qs(query, keep_blank_values=True).get("src", [])
    if any(not _is_existing_go2rtc_stream(request, src) for src in sources):
        return 403
    if not role or not is_role_restricted(role, config):
        return None
    if not sources:
        return 403

    allowed = set(get_allowed_cameras(role, config))
    if any(not (_get_stream_owner_cameras(request, src) & allowed) for src in sources):
        return 403
    return None


@router.get("/auth/first_time_login", dependencies=[Depends(allow_public())])
def first_time_login(request: Request):
    """Return whether the admin first-time login help flag is set in config.

    This endpoint is intentionally unauthenticated so the login page can
    query it before a user is authenticated.
    """
    auth_config = request.app.frigate_config.auth
    return JSONResponse(
        content={
            "admin_first_time_login": auth_config.admin_first_time_login
            or auth_config.reset_admin_password
        }
    )


def _finalize_auth_response(
    request: Request,
    response: Response,
    user: str,
    role: str,
    original_url: str | None,
) -> Response:
    response.headers["remote-user"] = user
    response.headers["remote-role"] = role
    deny_status = deny_response_for_media_uri(
        original_url, role, request.app.frigate_config
    ) or deny_response_for_go2rtc_stream(original_url, role, request)
    return (
        Response("", status_code=deny_status) if deny_status is not None else response
    )


@router.get(
    "/auth",
    dependencies=[Depends(allow_public())],
    summary="Authenticate request",
    description=(
        "Authenticates the current request based on proxy headers or JWT token. "
        "This endpoint verifies authentication credentials and manages JWT token refresh. "
        "On success, no JSON body is returned; authentication state is communicated via response headers and cookies."
    ),
    status_code=202,
    responses={
        202: {
            "description": "Authentication Accepted (no response body)",
            "headers": {
                "remote-user": {
                    "description": 'Authenticated username or "viewer" in proxy-only mode',
                    "schema": {"type": "string"},
                },
                "remote-role": {
                    "description": "Resolved role (e.g., admin, viewer, or custom)",
                    "schema": {"type": "string"},
                },
                "Set-Cookie": {
                    "description": "May include refreshed JWT cookie when applicable",
                    "schema": {"type": "string"},
                },
            },
        },
        401: {"description": "Authentication Failed"},
        403: {
            "description": "Access Denied (proxy user resolved to a default role of 'none')"
        },
    },
)
def auth(request: Request):
    config = request.app.frigate_config
    auth_config, proxy_config = config.auth, config.proxy
    success_response = Response("", status_code=202)
    original_url = request.headers.get("x-original-url")

    if _is_cross_origin_stream_request(original_url, request):
        logger.warning(
            "Rejected cross-origin request: origin=%s, host=%s, x-forwarded-host=%s",
            request.headers.get("origin"),
            request.headers.get("x-original-host"),
            request.headers.get("x-forwarded-host"),
        )
        return Response("", status_code=403)

    if (
        int(request.headers.get("x-server-port", default=0))
        == request.app.auth_internal_port
    ):
        deny_status = deny_response_for_go2rtc_stream(original_url, None, request)
        if deny_status is not None:
            return Response("", status_code=deny_status)
        success_response.headers["remote-user"] = "anonymous"
        success_response.headers["remote-role"] = "admin"
        return success_response

    fail_response = Response("", status_code=401)
    if (
        proxy_config.auth_secret is not None
        and request.headers.get("x-proxy-secret", "") != proxy_config.auth_secret
    ):
        return fail_response

    if not auth_config.enabled:
        user_header = proxy_config.header_map.user
        user = request.headers.get(user_header, "viewer") if user_header else "viewer"
        role = resolve_role(request.headers, proxy_config, set(auth_config.roles))
        if role == "none":
            return Response("", status_code=403)
        return _finalize_auth_response(
            request, success_response, user, role, original_url
        )

    fail_response.headers["location"] = "/login"
    jwt_source = None
    encoded_token = None
    auth_header = request.headers.get("authorization", "")
    if auth_header.startswith("Bearer "):
        jwt_source, encoded_token = "authorization", auth_header.removeprefix("Bearer ")
    elif auth_config.cookie_name in request.cookies:
        jwt_source, encoded_token = "cookie", request.cookies[auth_config.cookie_name]

    if encoded_token is None:
        return fail_response

    try:
        token = jwt.decode(encoded_token, request.app.jwt_token)
        if "sub" not in token.claims or "exp" not in token.claims:
            return fail_response

        user = token.claims["sub"]
        session = request.app.user_sessions.get(user)
        if session is None:
            return fail_response

        role, password_changed_at = session
        if (
            password_changed_at is not None
            and int(token.claims.get("iat", 0)) < password_changed_at
        ):
            return fail_response
        if role not in auth_config.roles:
            return fail_response

        now = int(time.time())
        expiration = int(token.claims["exp"])
        if expiration <= now:
            return fail_response

        if jwt_source == "cookie" and expiration - auth_config.refresh_time <= now:
            issue_jwt_cookie(request, success_response, user, role, now=now)

        return _finalize_auth_response(
            request, success_response, user, role, original_url
        )
    except Exception as e:
        logger.error("Error parsing jwt: %s", e)
        return fail_response


@router.get(
    "/profile",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Get user profile",
    description="Returns the current authenticated user's profile including username, role, allowed cameras, and whether the user can access every enabled camera. This endpoint requires authentication and returns information about the user's permissions.",
)
def profile(request: Request):
    username = request.headers.get("remote-user", "viewer")
    role = request.headers.get("remote-role", "viewer")
    config = request.app.frigate_config
    allowed_cameras = get_allowed_cameras(role, config)
    enabled_cameras = {
        name
        for name, cam in config.cameras.items()
        if cam.enabled_in_config and not name.startswith(REPLAY_CAMERA_PREFIX)
    }

    if username == "anonymous":
        try:
            remote_addr = get_remote_addr(request)
        except Exception:
            remote_addr = (
                request.client.host if hasattr(request, "client") else "unknown"
            )
        ua = request.headers.get("user-agent", "")
        cache_key = hashlib.sha256(f"{remote_addr}|{ua}".encode()).hexdigest()
        now = time.time()
        for k in [k for k, exp in _first_load_seen.items() if exp <= now]:
            del _first_load_seen[k]
        if cache_key not in _first_load_seen:
            _first_load_seen[cache_key] = now + FIRST_LOAD_TTL_SECONDS
            logger.info("Anonymous user access from %s ua=%s", remote_addr, ua[:200])

    return JSONResponse(
        content={
            "username": username,
            "role": role,
            "allowed_cameras": allowed_cameras,
            "full_camera_access": bool(enabled_cameras)
            and enabled_cameras.issubset(allowed_cameras),
        }
    )


@router.get(
    "/logout",
    dependencies=[Depends(allow_public())],
    summary="Logout user",
    description="Logs out the current user by clearing the session cookie. After logout, subsequent requests will require re-authentication.",
)
def logout(request: Request):
    base_path = request.headers.get("x-ingress-path", "").rstrip("/")
    response = RedirectResponse(f"{base_path}/login", status_code=303)
    response.delete_cookie(request.app.frigate_config.auth.cookie_name)
    return response


@router.post(
    "/login",
    dependencies=[Depends(allow_public())],
    summary="Login with credentials",
    description='Authenticates a user with username and password. Returns a JWT token as a secure HTTP-only cookie that can be used for subsequent API requests. The JWT token can also be retrieved from the response and used as a Bearer token in the Authorization header.\n\nExample using Bearer token:\n```\ncurl -H "Authorization: Bearer <token_value>" https://frigate_ip:8971/api/profile\n```',
)
@limiter.limit(limit_value=rateLimiter.get_limit)
def login(request: Request, body: AppPostLoginBody):
    auth_config = request.app.frigate_config.auth
    if not auth_config.enabled:
        return _msg_response("Authentication is disabled", 404)

    user, password = body.user, body.password
    remote_addr = get_remote_addr(request)
    try:
        db_user: User = User.get_by_id(user)
    except DoesNotExist:
        hash_password(password, iterations=auth_config.hash_iterations)
        logger.warning("Login failed for unknown user '%s' from %s", user, remote_addr)
        failed_logins.record(user, time.time())
        return _msg_response("Login failed", 401)

    if verify_password(password, db_user.password_hash):
        role = db_user.role
        if role not in auth_config.roles:
            logger.warning(
                "Login refused for user '%s' with role '%s', which is not in the config",
                user,
                role,
            )
            failed_logins.record(user, time.time(), known=True)
            return _msg_response("Login failed", 401)

        response = Response("", 200)
        issue_jwt_cookie(request, response, user, role)
        if role == "admin":
            auth_config.admin_first_time_login = False
        return response

    logger.warning(
        "Login failed for user '%s' (invalid password) from %s", user, remote_addr
    )
    failed_logins.record(user, time.time(), known=True)
    return _msg_response("Login failed", 401)


@router.get(
    "/users",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Get all users",
    description="Returns a list of all users with their usernames and roles. Requires admin role. Each user object contains the username and assigned role.",
)
def get_users():
    return JSONResponse(
        list(
            User.select(User.username, User.role)
            .order_by(User.username)
            .dicts()
            .iterator()
        )
    )


@router.post(
    "/users",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Create new user",
    description="Creates a new user with the specified username, password, and role. Requires admin role. Password must be at least 12 characters long.",
)
def create_user(request: Request, body: AppPostUsersBody):
    if not re.match(r"^(?!\.+$)[A-Za-z0-9._]+$", body.username):
        return _msg_response("Invalid username")
    if err := _validate_role(request, body.role):
        return err

    is_valid, error_message = validate_password_strength(body.password)
    if not is_valid:
        return _msg_response(error_message or "Invalid password")

    User.insert(
        {
            User.username: body.username,
            User.password_hash: hash_password(
                body.password,
                iterations=request.app.frigate_config.auth.hash_iterations,
            ),
            User.role: body.role,
            User.password_changed_at: datetime.now(),
            User.notification_tokens: [],
        }
    ).execute()
    _publish_user_change(request, body.username)
    return JSONResponse(content={"username": body.username})


@router.delete(
    "/users/{username}",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Delete user",
    description="Deletes a user by username. The built-in admin user cannot be deleted. Requires admin role. Returns success message or error if user not found.",
)
def delete_user(request: Request, username: str):
    if username == "admin":
        return _msg_response("Cannot delete admin user", 403)
    User.delete_by_id(username)
    _publish_user_change(request, username)
    return JSONResponse(content={"success": True})


@router.put(
    "/users/{username}/password",
    dependencies=[Depends(allow_any_authenticated())],
    summary="Update user password",
    description="Updates a user's password. Users can only change their own password unless they have admin role. Requires the current password to verify identity for non-admin users. Password must be at least 12 characters long. If user changes their own password, a new JWT cookie is automatically issued.",
)
@limiter.limit(limit_value=rateLimiter.get_limit)
async def update_password(request: Request, username: str, body: AppPutPasswordBody):
    current_user = await get_current_user(request)
    if isinstance(current_user, JSONResponse):
        return current_user

    current_username, current_role = (
        current_user.get("username"),
        current_user.get("role"),
    )
    if current_role != "admin" and current_username != username:
        raise HTTPException(
            status_code=403, detail="Users can only update their own password"
        )

    try:
        user = User.get_by_id(username)
    except DoesNotExist:
        return _msg_response("User not found", 404)

    if current_role != "admin":
        if not body.old_password:
            return _msg_response("Current password is required")
        if not verify_password(body.old_password, user.password_hash):
            return _msg_response("Current password is incorrect", 401)

    is_valid, error_message = validate_password_strength(body.password)
    if not is_valid:
        return _msg_response(error_message or "Invalid password")

    User.update(
        {
            User.password_hash: hash_password(
                body.password,
                iterations=request.app.frigate_config.auth.hash_iterations,
            ),
            User.password_changed_at: datetime.now(),
        }
    ).where(User.username == username).execute()
    refresh_user_session(request, username)

    response = JSONResponse(content={"success": True})
    if current_username == username:
        issue_jwt_cookie(request, response, username, current_role)
    return response


@router.put(
    "/users/{username}/role",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Update user role",
    description="Updates a user's role. The built-in admin user's role cannot be modified. Requires admin role. Valid roles are defined in the configuration.",
)
async def update_role(request: Request, username: str, body: AppPutRoleBody):
    current_user = await get_current_user(request)
    if isinstance(current_user, JSONResponse):
        return current_user
    if current_user.get("role") == "viewer":
        raise HTTPException(
            status_code=403, detail="Admin role is required to change user roles"
        )
    if username == "admin":
        return _msg_response("Cannot modify admin user's role", 403)
    if err := _validate_role(request, body.role):
        return err

    User.set_by_id(username, {User.role: body.role})
    _publish_user_change(request, username)
    return JSONResponse(content={"success": True})
