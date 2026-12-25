"""ONVIF device probing helpers."""

import logging
from collections.abc import Callable
from typing import Any

from onvif import ONVIFCamera
from zeep.transports import AsyncTransport

logger = logging.getLogger("frigate.api.camera")

_FALLBACK_RTSP_PATHS = (
    "/h264",
    "/live.sdp",
    "/media.amp",
    "/Streaming/Channels/101",
    "/Streaming/Channels/1",
    "/stream1",
    "/cam/realmonitor?channel=1&subtype=0",
    "/11",
)


def _get_field(obj: Any, key: str) -> Any:
    """Read an attribute or dict key from a zeep response object."""
    if obj is None:
        return None
    val = getattr(obj, key, None)
    if val is not None:
        return val
    return obj.get(key) if isinstance(obj, dict) else None


def _find_key_recursive(obj: Any, key: str) -> Any:
    """Search nested dicts/objects for the first matching key."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_key_recursive(value, key)
            if found is not None:
                return found
    elif hasattr(obj, key):
        return getattr(obj, key)
    elif hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            found = _find_key_recursive(value, key)
            if found is not None:
                return found
    return None


def _supports_continuous_pan_tilt(nodes: Any) -> bool:
    """Whether any PTZ node advertises continuous pan/tilt velocity."""
    for node in nodes or []:
        spaces = _get_field(node, "SupportedPTZSpaces")
        if _get_field(spaces, "ContinuousPanTiltVelocitySpace"):
            return True
    return False


def _attach_transport(service: Any, transport: AsyncTransport | None) -> Any:
    if transport is not None:
        service.zeep_client.transport = transport
    return service


async def _probe_device_info(
    onvif_camera: ONVIFCamera, transport: AsyncTransport | None
) -> dict[str, str]:
    info = {
        "manufacturer": "Unknown",
        "model": "Unknown",
        "firmware_version": "Unknown",
    }
    try:
        device_service = _attach_transport(
            await onvif_camera.create_devicemgmt_service(), transport
        )
        resp = await device_service.GetDeviceInformation()
        info.update(
            {
                "manufacturer": _get_field(resp, "Manufacturer") or "Unknown",
                "model": _get_field(resp, "Model") or "Unknown",
                "firmware_version": _get_field(resp, "FirmwareVersion") or "Unknown",
            }
        )
    except Exception as e:
        logger.debug("Failed to get device info: %s", e)
    return info


async def _probe_ptz(
    onvif_camera: ONVIFCamera,
    transport: AsyncTransport | None,
    first_profile_token: str | None,
    ptz_config_token: str | None,
) -> tuple[bool, bool, int, bool]:
    """Return (ptz_supported, pan_tilt_supported, presets_count, autotrack_supported)."""
    ptz_supported = False
    pan_tilt_supported = False
    presets_count = 0
    autotrack_supported = False

    try:
        ptz_service = _attach_transport(
            await onvif_camera.create_ptz_service(), transport
        )
        try:
            service_capabilities = await ptz_service.GetServiceCapabilities()
            ptz_supported = True
        except Exception as e:
            logger.debug("PTZ service not available: %s", e)
            return False, False, 0, False

        if first_profile_token:
            try:
                presets = await ptz_service.GetPresets(
                    {"ProfileToken": first_profile_token}
                )
                presets_count = len(presets) if presets else 0
            except Exception as e:
                logger.debug("Failed to get presets: %s", e)

        try:
            pan_tilt_supported = _supports_continuous_pan_tilt(
                await ptz_service.GetNodes()
            )
        except Exception as e:
            logger.debug("Failed to read PTZ nodes for pan/tilt support: %s", e)

        if first_profile_token and ptz_config_token:
            pt_r_fov_supported = False
            try:
                req = ptz_service.create_type("GetConfigurationOptions")
                req.ConfigurationToken = ptz_config_token
                ptz_config = await ptz_service.GetConfigurationOptions(req)
                rel_spaces = (
                    _get_field(
                        _get_field(ptz_config, "Spaces"),
                        "RelativePanTiltTranslationSpace",
                    )
                    or []
                )
                pt_r_fov_supported = any(
                    "TranslationSpaceFov" in (_get_field(space, "URI") or "")
                    for space in rel_spaces
                )
            except Exception as e:
                logger.debug("Failed to check FOV relative movement: %s", e)

            if pt_r_fov_supported:
                move_val = _find_key_recursive(service_capabilities, "MoveStatus")
                move_status_capable = (
                    move_val
                    if isinstance(move_val, bool)
                    else isinstance(move_val, str) and move_val.lower() == "true"
                )
                autotrack_supported = move_status_capable
    except Exception as e:
        logger.debug("Failed to probe PTZ service: %s", e)

    return ptz_supported, pan_tilt_supported, presets_count, autotrack_supported


async def _collect_rtsp_candidates(
    media_service: Any,
    profiles: list[Any],
    host: str,
    username: str,
    password: str,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if media_service is not None:
        for profile in profiles:
            token = _get_field(profile, "token")
            if not token:
                continue
            try:
                resp = await media_service.GetStreamUri(
                    {
                        "ProfileToken": token,
                        "StreamSetup": {
                            "Stream": "RTP-Unicast",
                            "Transport": {"Protocol": "RTSP"},
                        },
                    }
                )
                uri = _get_field(resp, "Uri")
                if not uri:
                    continue
                if (
                    isinstance(uri, str)
                    and uri.startswith("rtsp://")
                    and username
                    and password
                    and "@" not in uri
                ):
                    uri = uri.replace("rtsp://", f"rtsp://{username}:{password}@", 1)
                candidates.append(
                    {"source": "GetStreamUri", "profile_token": token, "uri": uri}
                )
            except Exception:
                logger.debug("GetStreamUri failed for token %s", token, exc_info=True)

    if not candidates:
        auth_str = f"{username}:{password}@" if username and password else ""
        candidates = [
            {"source": "pattern", "uri": f"rtsp://{auth_str}{host}:554{path}"}
            for path in _FALLBACK_RTSP_PATHS
        ]
    return candidates


async def probe_onvif_device(
    onvif_camera: ONVIFCamera,
    host: str,
    port: int,
    username: str,
    password: str,
    digest_transport: AsyncTransport | None,
    test: bool,
    ffmpeg_config: Any,
    ffprobe_fn: Callable[..., Any],
) -> dict[str, Any]:
    """Query device info, media profiles, PTZ capabilities, and RTSP candidates."""
    device_info = await _probe_device_info(onvif_camera, digest_transport)

    profiles: list[Any] = []
    media_service = None
    first_profile_token = None
    ptz_config_token = None
    try:
        media_service = _attach_transport(
            await onvif_camera.create_media_service(), digest_transport
        )
        profiles = await media_service.GetProfiles() or []
        if profiles:
            first_profile_token = _get_field(profiles[0], "token")
            ptz_config_token = _get_field(
                _get_field(profiles[0], "PTZConfiguration"), "token"
            )
    except Exception as e:
        logger.debug("Failed to get media profiles: %s", e)

    (
        ptz_supported,
        pan_tilt_supported,
        presets_count,
        autotrack_supported,
    ) = await _probe_ptz(
        onvif_camera, digest_transport, first_profile_token, ptz_config_token
    )

    try:
        rtsp_candidates = await _collect_rtsp_candidates(
            media_service, profiles, host, username, password
        )
    except Exception:
        logger.debug("Failed to collect RTSP candidates")
        rtsp_candidates = []

    result: dict[str, Any] = {
        "success": True,
        "host": host,
        "port": port,
        **device_info,
        "profiles_count": len(profiles),
        "ptz_supported": ptz_supported,
        "pan_tilt_supported": pan_tilt_supported,
        "presets_count": presets_count,
        "autotrack_supported": autotrack_supported,
        "rtsp_candidates": rtsp_candidates,
    }

    if test:
        tested = []
        for candidate in rtsp_candidates:
            uri = candidate["uri"]
            try:
                probe = ffprobe_fn(ffmpeg_config, uri, detailed=False)
                ok = probe is not None and getattr(probe, "returncode", 1) == 0
            except Exception as e:
                logger.debug("Unable to probe stream: %s", e)
                ok = False
            tested.append(
                {
                    "uri": uri,
                    "source": candidate.get("source"),
                    "ok": ok,
                    "profile_token": candidate.get("profile_token"),
                }
            )
        result["rtsp_tested"] = tested

    return result
