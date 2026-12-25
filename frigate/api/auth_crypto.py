"""JWT, password hashing, session cache, and client IP helpers for auth."""

import base64
import hashlib
import ipaddress
import json
import logging
import os
import secrets
import time
from pathlib import Path

from fastapi import Request, Response
from joserfc import jwt
from slowapi import Limiter

from frigate.const import CONFIG_DIR, JWT_SECRET_ENV_VAR, PASSWORD_HASH_ALGORITHM
from frigate.models import User

logger = logging.getLogger("frigate.api.auth")


class RateLimiter:
    _limit = ""

    def set_limit(self, limit: str) -> None:
        self._limit = limit

    def get_limit(self) -> str:
        return self._limit


rateLimiter = RateLimiter()


def get_remote_addr(request: Request) -> str:
    """Resolve the first untrusted client IP from X-Forwarded-For or peer host."""
    fallback = (request.client.host if request.client else None) or "127.0.0.1"
    forwarded_for = request.headers.get("x-forwarded-for")
    if not forwarded_for:
        return fallback

    trusted_proxies = [
        ipaddress.ip_network(proxy, strict=False)
        for proxy in request.app.frigate_config.auth.trusted_proxies
    ]
    for addr in reversed(forwarded_for.split(",")):
        try:
            ip = ipaddress.ip_address(addr.strip())
        except ValueError:
            return fallback

        def _is_trusted(net: ipaddress.IPv4Network | ipaddress.IPv6Network) -> bool:
            if net.version == 4:
                candidate = ip.ipv4_mapped if ip.version == 6 else ip
                return candidate is not None and candidate in net
            return ip.version == 6 and ip in net

        if not any(_is_trusted(proxy) for proxy in trusted_proxies):
            return str(ip)
    return fallback


limiter = Limiter(key_func=get_remote_addr)


def get_jwt_secret() -> str:
    """Load or generate the HMAC secret used to sign JWT session cookies."""
    jwt_secret: str | None = None
    docker_secret = Path("/run/secrets") / JWT_SECRET_ENV_VAR
    addon_options = Path("/data/options.json")

    if JWT_SECRET_ENV_VAR in os.environ:
        jwt_secret = os.environ.get(JWT_SECRET_ENV_VAR)
    elif docker_secret.is_file():
        jwt_secret = docker_secret.read_text().strip()
    elif addon_options.is_file():
        jwt_secret = json.loads(addon_options.read_text()).get("jwt_secret")

    if jwt_secret is None:
        secret_file = Path(CONFIG_DIR) / ".jwt_secret"
        if not secret_file.is_file():
            jwt_secret = secrets.token_hex(64)
            try:
                fd = os.open(secret_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(jwt_secret)
            except Exception:
                logger.warning(
                    "Unable to write jwt token file to config directory. A new jwt token will be created at each startup."
                )
        else:
            try:
                with secret_file.open() as f:
                    jwt_secret = f.readline().strip()
            except Exception:
                logger.warning(
                    "Unable to read jwt token from .jwt_secret file in config directory. A new jwt token will be created at each startup."
                )
                jwt_secret = secrets.token_hex(64)

    if len(jwt_secret) < 64:
        logger.warning("JWT Secret is recommended to be 64 characters or more")
    return jwt_secret


def hash_password(
    password: str, salt: str | None = None, iterations: int = 600000
) -> str:
    if salt is None:
        salt = secrets.token_hex(16)
    assert salt and isinstance(salt, str) and "$" not in salt
    assert isinstance(password, str)
    pw_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations
    )
    b64_hash = base64.b64encode(pw_hash).decode("ascii").strip()
    return f"{PASSWORD_HASH_ALGORITHM}${iterations}${salt}${b64_hash}"


def verify_password(password: str, password_hash: str) -> bool:
    if (password_hash or "").count("$") != 3:
        return False
    algorithm, iterations, salt, _ = password_hash.split("$", 3)
    assert algorithm == PASSWORD_HASH_ALGORITHM
    return secrets.compare_digest(
        password_hash, hash_password(password, salt, int(iterations))
    )


def validate_password_strength(password: str) -> tuple[bool, str | None]:
    if not password:
        return False, "Password cannot be empty"
    if len(password) < 12:
        return False, "Password must be at least 12 characters long"
    return True, None


def create_encoded_jwt(user: str, role: str, expiration: int, secret) -> str:
    return jwt.encode(
        {"alg": "HS256"},
        {"sub": user, "role": role, "exp": expiration, "iat": int(time.time())},
        secret,
    )


def _user_session(user: User) -> tuple[str, int | None]:
    changed_at = user.password_changed_at
    return user.role, int(changed_at.timestamp()) if changed_at else None


def load_user_sessions() -> dict[str, tuple[str, int | None]]:
    """Map each username to (role, password_changed_at) for /auth."""
    return {user.username: _user_session(user) for user in User.select()}


def refresh_user_session(request: Request, username: str) -> None:
    """Sync the in-memory /auth session cache after user CRUD changes."""
    user = User.get_or_none(User.username == username)
    if user is None:
        request.app.user_sessions.pop(username, None)
    else:
        request.app.user_sessions[username] = _user_session(user)


def is_secure_request(request: Request) -> bool:
    return (
        request.app.frigate_config.auth.cookie_secure
        or request.headers.get("x-forwarded-proto") == "https"
    )


def set_jwt_cookie(
    response: Response, cookie_name: str, encoded_jwt: str, max_age: int, secure: bool
) -> None:
    response.set_cookie(
        key=cookie_name,
        value=encoded_jwt,
        httponly=True,
        max_age=max_age,
        secure=secure,
    )


def issue_jwt_cookie(
    request: Request, response: Response, user: str, role: str, now: int | None = None
) -> None:
    """Mint a JWT for (user, role) and attach it as the configured session cookie."""
    auth_cfg = request.app.frigate_config.auth
    expiration = (int(time.time()) if now is None else now) + auth_cfg.session_length
    token = create_encoded_jwt(user, role, expiration, request.app.jwt_token)
    set_jwt_cookie(
        response,
        auth_cfg.cookie_name,
        token,
        auth_cfg.session_length,
        is_secure_request(request),
    )
