"""Camera apis."""

import asyncio
import json
import logging
import re
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx
import requests
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import JSONResponse
from filelock import FileLock, Timeout
from onvif import ONVIFCamera, ONVIFError
from ruamel.yaml import YAML
from zeep.exceptions import Fault, TransportError
from zeep.transports import AsyncTransport

from frigate.api.api_util import api_error, api_ok
from frigate.api.auth import (
    _get_stream_owner_cameras,
    allow_any_authenticated,
    get_current_user,
    require_go2rtc_stream_access,
    require_role,
)
from frigate.api.config_util import apply_camera_state, swap_runtime_config
from frigate.api.defs.request.app_body import CameraSetBody
from frigate.api.defs.tags import Tags
from frigate.api.media_auth import get_allowed_cameras, is_role_restricted
from frigate.api.onvif_probe import (
    _supports_continuous_pan_tilt,  # noqa: F401
    probe_onvif_device,
)
from frigate.config import FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateTopic,
)
from frigate.util.builtin import (
    clean_camera_user_pass,
    clear_orphaned_comments,
    get_record_segment_time,
)
from frigate.util.camera_cleanup import cleanup_camera_db, cleanup_camera_files
from frigate.util.config import find_config_file
from frigate.util.env import UnknownVariableError, substitute_frigate_vars
from frigate.util.image import run_ffmpeg_snapshot
from frigate.util.live_streams import (
    generated_transcode_streams,
    measure_stream_bitrate,
    sync_transcode_streams,
)
from frigate.util.services import (
    analyze_record_keyframes,
    ffprobe_stream,
    is_restricted_go2rtc_api_source,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=[Tags.camera])

GO2RTC_STREAMS_URL = "http://127.0.0.1:1984/api/streams"


def _is_valid_host(host: str) -> bool:
    """Validate that host is a bare hostname or IP with optional valid port."""
    match = re.fullmatch(r"([a-zA-Z0-9.-]+)(?::([0-9]{1,5}))?", host)
    if not match:
        return False
    port = match.group(2)
    return port is None or 1 <= int(port) <= 65535


def _clean_stream(request: Request, stream: dict[str, Any]) -> dict[str, Any]:
    """Mask producer urls for admins; others get only producer medias."""
    producers = stream.get("producers") or []
    if request.headers.get("remote-role") != "admin":
        return {"producers": [{"medias": p.get("medias")} for p in producers]}
    for producer in producers:
        producer["url"] = clean_camera_user_pass(producer.get("url", ""))
    return stream


def _get_enabled_camera(
    config: FrigateConfig, camera_name: str
) -> tuple[Any, JSONResponse | None]:
    camera_config = config.cameras.get(camera_name)
    if camera_config is None:
        return None, api_error(f"{camera_name} is not a valid camera.", 404)
    if not camera_config.enabled:
        return None, api_error(f"{camera_name} is not enabled.", 404)
    return camera_config, None


@router.get("/go2rtc/streams", dependencies=[Depends(allow_any_authenticated())])
async def go2rtc_streams(request: Request):
    try:
        r = await asyncio.to_thread(requests.get, GO2RTC_STREAMS_URL, timeout=10)
        r.raise_for_status()
    except requests.RequestException as e:
        logger.error("Failed to fetch streams from go2rtc: %s", e)
        return api_error("Error fetching stream data", 500)

    stream_data = r.json()
    current_user = await get_current_user(request)
    if not isinstance(current_user, JSONResponse):
        role = current_user["role"]
        config = request.app.frigate_config
        if is_role_restricted(role, config):
            allowed = set(get_allowed_cameras(role, config))
            stream_data = {
                name: data
                for name, data in stream_data.items()
                if _get_stream_owner_cameras(request, name) & allowed
            }

    return JSONResponse(
        content={
            name: _clean_stream(request, data) for name, data in stream_data.items()
        }
    )


@router.get(
    "/go2rtc/streams/{stream_name}",
    dependencies=[Depends(require_go2rtc_stream_access)],
)
def go2rtc_camera_stream(request: Request, stream_name: str):
    try:
        r = requests.get(
            GO2RTC_STREAMS_URL,
            params={
                "src": stream_name,
                "video": "all",
                "audio": "all",
                "microphone": "",
            },
            timeout=(2, 35),
        )
        r.raise_for_status()
    except requests.RequestException as e:
        cfg = request.app.frigate_config
        if any(
            cfg.cameras[c].enabled
            for c in _get_stream_owner_cameras(request, stream_name)
        ):
            logger.error("Failed to fetch streams from go2rtc: %s", e)
        return api_error("Error fetching stream data", 500)
    return JSONResponse(content=_clean_stream(request, r.json()))


@router.put(
    "/go2rtc/streams/{stream_name}", dependencies=[Depends(require_role(["admin"]))]
)
def go2rtc_add_stream(request: Request, stream_name: str, src: str = ""):
    """Add or update a go2rtc stream configuration."""
    params = {"name": stream_name}
    if src:
        try:
            resolved_src = substitute_frigate_vars(src)
        except UnknownVariableError:
            resolved_src = src

        if is_restricted_go2rtc_api_source(src) or is_restricted_go2rtc_api_source(
            resolved_src
        ):
            logger.warning(
                "Rejected go2rtc stream '%s' with restricted source", stream_name
            )
            return api_error("Restricted stream source type")
        params["src"] = resolved_src

    try:
        r = requests.put(GO2RTC_STREAMS_URL, params=params, timeout=10)
    except requests.RequestException as e:
        logger.error("Error communicating with go2rtc: %s", e)
        return api_error("Error communicating with go2rtc", 500)

    if not r.ok:
        logger.error("Failed to add go2rtc stream %s: %s", stream_name, r.text)
        return api_error(f"Failed to add stream: {r.text}", r.status_code)
    return api_ok("Stream added successfully")


@router.delete(
    "/go2rtc/streams/{stream_name}", dependencies=[Depends(require_role(["admin"]))]
)
def go2rtc_delete_stream(stream_name: str):
    """Delete a go2rtc stream."""
    try:
        r = requests.delete(GO2RTC_STREAMS_URL, params={"src": stream_name}, timeout=10)
    except requests.RequestException as e:
        logger.error("Error communicating with go2rtc: %s", e)
        return api_error("Error communicating with go2rtc", 500)

    if not r.ok:
        logger.error("Failed to delete go2rtc stream %s: %s", stream_name, r.text)
        return api_error(f"Failed to delete stream: {r.text}", r.status_code)
    return api_ok("Stream deleted successfully")


@router.get(
    "/go2rtc/streams/{stream_name}/bitrate",
    dependencies=[Depends(require_role(["admin"]))],
)
async def go2rtc_stream_bitrate(request: Request, stream_name: str):
    """Measure a go2rtc stream's bitrate over a few seconds."""
    config: FrigateConfig = request.app.frigate_config
    known = set(config.go2rtc.model_dump().get("streams") or {}) | set(
        generated_transcode_streams(config)
    )
    if stream_name not in known:
        return api_error("Unknown stream", 404)

    kbps = await asyncio.to_thread(measure_stream_bitrate, stream_name)
    if kbps is None:
        return api_error("Stream sent no data", 502)
    return api_ok(kbps=round(kbps))


def _extract_fps(r_frame_rate: str) -> float | None:
    """Extract FPS from ffprobe frame rate string (e.g., '30/1' -> 30.0)."""
    if not r_frame_rate:
        return None
    try:
        num, den = r_frame_rate.split("/")
        return round(float(num) / float(den), 2)
    except (ValueError, ZeroDivisionError):
        return None


def _extract_ffprobe_metadata(probe_data: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    streams = probe_data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video:
        metadata["video"] = {
            "codec": video.get("codec_name"),
            "width": video.get("width"),
            "height": video.get("height"),
            "fps": _extract_fps(video.get("avg_frame_rate")),
            "pixel_format": video.get("pix_fmt"),
            "profile": video.get("profile"),
            "level": video.get("level"),
        }
        if video.get("width") and video.get("height"):
            metadata["video"]["resolution"] = f"{video['width']}x{video['height']}"

    if audio:
        metadata["audio"] = {
            "codec": audio.get("codec_name"),
            "channels": audio.get("channels"),
            "sample_rate": audio.get("sample_rate"),
            "channel_layout": audio.get("channel_layout"),
        }

    if fmt := probe_data.get("format"):
        metadata["container"] = {
            "format": fmt.get("format_name"),
            "duration": fmt.get("duration"),
            "size": fmt.get("size"),
        }
    return metadata


@router.get("/ffprobe", dependencies=[Depends(require_role(["admin"]))])
def ffprobe(request: Request, paths: str = "", detailed: bool = False):
    if not paths:
        return api_error("Path needs to be provided.", 404)

    if paths.startswith("camera"):
        camera_config, err = _get_enabled_camera(request.app.frigate_config, paths[7:])
        if err is not None:
            return err
        path_list = [inp.path for inp in camera_config.ffmpeg.inputs]
    elif "," in clean_camera_user_pass(paths):
        path_list = paths.split(",")
    else:
        path_list = [paths]

    output = []
    for path in path_list:
        proc = ffprobe_stream(
            request.app.frigate_config.ffmpeg, path.strip(), detailed=detailed
        )
        if proc.returncode != 0:
            try:
                decoded = proc.stderr.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    decoded = proc.stderr.decode("unicode_escape")
                except Exception:
                    decoded = str(proc.stderr)
            result: dict[str, Any] = {
                "return_code": proc.returncode,
                "stderr": [
                    clean_camera_user_pass(line.strip())
                    for line in decoded.split("\n")
                    if line.strip()
                ],
                "stdout": "",
            }
        else:
            result = {
                "return_code": proc.returncode,
                "stderr": [],
                "stdout": json.loads(proc.stdout.decode("unicode_escape").strip()),
            }
            if detailed and result["stdout"]:
                try:
                    result["metadata"] = _extract_ffprobe_metadata(result["stdout"])
                except Exception as e:
                    logger.warning("Failed to extract detailed metadata: %s", e)

        output.append(result)

    return JSONResponse(content=output)


@router.get("/keyframe_analysis", dependencies=[Depends(require_role(["admin"]))])
async def keyframe_analysis(request: Request, camera: str = ""):
    """Probe a camera's record stream and classify its keyframe spacing.

    Detects smart/+ codecs and long/variable GOPs that degrade recording.
    """
    config: FrigateConfig = request.app.frigate_config
    camera_config, err = _get_enabled_camera(config, camera)
    if err is not None:
        return err

    if not camera_config.record.enabled:
        return JSONResponse(content={"severity": "record_disabled"})

    record_index, record_input = next(
        (idx, i)
        for idx, i in enumerate(camera_config.ffmpeg.inputs)
        if "record" in i.roles
    )
    result = await analyze_record_keyframes(
        config.ffmpeg, record_input.path, get_record_segment_time(camera_config)
    )
    result["stream_index"] = record_index
    return JSONResponse(content=result)


@router.get("/ffprobe/snapshot", dependencies=[Depends(require_role(["admin"]))])
def ffprobe_snapshot(request: Request, url: str = "", timeout: int = 10):
    """Get a snapshot from a stream URL using ffmpeg."""
    if not url:
        return api_error("URL parameter is required")

    image_data, error = run_ffmpeg_snapshot(
        request.app.frigate_config.ffmpeg, url, "mjpeg", timeout=timeout
    )
    if image_data:
        return Response(
            image_data, media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )
    if error == "timeout":
        return api_error("Timeout capturing snapshot", 408)
    logger.error("ffmpeg failed: %s", error)
    return api_error("Failed to capture snapshot", 500)


@router.get("/reolink/detect", dependencies=[Depends(require_role(["admin"]))])
def reolink_detect(host: str = "", username: str = "", password: str = ""):
    """
    Detect Reolink camera capabilities and recommend optimal protocol.

    Queries the Reolink camera API to determine the camera's resolution
    and recommends either http-flv (for 5MP and below) or rtsp (for higher resolutions).
    """
    for label, value in (
        ("Host", host),
        ("Username", username),
        ("Password", password),
    ):
        if not value:
            return api_error(f"{label} parameter is required")

    if not _is_valid_host(host):
        return api_error("Invalid host format")

    try:
        api_url = (
            f"http://{host}/api.cgi?cmd=GetEnc"
            f"&user={quote_plus(username)}&password={quote_plus(password)}"
        )
        response = requests.get(api_url, timeout=5, allow_redirects=False)
        if not response.ok or response.is_redirect:
            return api_error(
                f"Failed to connect to camera API: HTTP {response.status_code}",
                status_code=200,
                protocol=None,
            )

        data = response.json()
        enc_data = data[0] if isinstance(data, list) and data else data
        stream_info = (
            enc_data.get("value", {}).get("Enc") or enc_data.get("Enc")
            if isinstance(enc_data, dict)
            else None
        )
        if not stream_info or not stream_info.get("mainStream"):
            return api_error(
                "Could not find stream information in API response",
                status_code=200,
                protocol=None,
            )

        main_stream = stream_info["mainStream"]
        width, height = main_stream.get("width", 0), main_stream.get("height", 0)
        if not width or not height:
            return api_error(
                "Could not determine camera resolution", status_code=200, protocol=None
            )

        megapixels = (width * height) / 1_000_000
        return api_ok(
            protocol="http-flv" if megapixels <= 5.0 else "rtsp",
            resolution=f"{width}x{height}",
            megapixels=round(megapixels, 2),
        )
    except requests.exceptions.Timeout:
        return api_error(
            "Connection timeout - camera did not respond",
            status_code=200,
            protocol=None,
        )
    except requests.exceptions.RequestException:
        return api_error("Failed to connect to camera", status_code=200, protocol=None)
    except Exception:
        logger.exception("Error detecting Reolink camera at %s", host)
        return api_error(
            "Unable to detect camera capabilities", status_code=200, protocol=None
        )


def _build_digest_transport(username: str, password: str) -> AsyncTransport:
    """Build a zeep transport backed by an httpx client using HTTP digest auth."""
    client = httpx.AsyncClient(auth=httpx.DigestAuth(username, password), timeout=10.0)
    return AsyncTransport(client=client)


async def _connect_onvif_camera(
    host: str,
    port: int,
    username: str,
    password: str,
    wsdl_base: str | None,
    auth_type: str,
) -> ONVIFCamera:
    """Connect to an ONVIF device, trying both WS-Security password encodings."""
    first_error: Fault | None = None
    for encrypt in (True, False):
        onvif_camera = ONVIFCamera(
            host,
            port,
            username or "",
            password or "",
            wsdl_dir=wsdl_base,
            encrypt=encrypt,
        )
        try:
            await onvif_camera.update_xaddrs()
        except Fault as e:
            logger.debug(
                "ONVIF connect with %s rejected, trying alternate encoding",
                "PasswordDigest" if encrypt else "PasswordText",
            )
            if first_error is None:
                first_error = e
            continue

        if auth_type == "digest" and username and password:
            transport = _build_digest_transport(username, password)
            for service in ("devicemgmt", "media", "ptz"):
                if hasattr(onvif_camera, service):
                    getattr(onvif_camera, service).zeep_client.transport = transport
        return onvif_camera

    raise first_error


@router.get(
    "/onvif/probe",
    dependencies=[Depends(require_role(["admin"]))],
    summary="Probe ONVIF device",
    description=(
        "Probe an ONVIF device to determine capabilities and optionally test available stream URIs. "
        "Query params: host (required), port (default 80), username, password, test (boolean), "
        "auth_type (basic or digest, default basic)."
    ),
)
async def onvif_probe(
    request: Request,
    host: str = Query(None),
    port: int = Query(80),
    username: str = Query(""),
    password: str = Query(""),
    test: bool = Query(False),
    auth_type: str = Query("basic"),
):
    if not host:
        return api_error("host parameter is required")
    if not _is_valid_host(host):
        return api_error("Invalid host format")
    if auth_type not in ("basic", "digest"):
        return api_error("auth_type must be 'basic' or 'digest'")

    onvif_camera = None
    digest_transport = None
    try:
        wsdl_base = None
        try:
            spec = find_spec("onvif")
            if spec and getattr(spec, "origin", None):
                wsdl_base = str(Path(spec.origin).parent / "wsdl")
        except Exception:
            pass

        onvif_camera = await _connect_onvif_camera(
            host, port, username, password, wsdl_base, auth_type
        )
        if auth_type == "digest" and username and password:
            digest_transport = _build_digest_transport(username, password)

        result = await probe_onvif_device(
            onvif_camera,
            host,
            port,
            username,
            password,
            digest_transport,
            test,
            request.app.frigate_config.ffmpeg,
            ffprobe_stream,
        )
        return JSONResponse(content=result)
    except ONVIFError as e:
        logger.warning("ONVIF error probing %s:%s: %s", host, port, e)
        return api_error("ONVIF error")
    except (Fault, TransportError) as e:
        logger.warning("Connection error probing %s:%s: %s", host, port, e)
        return api_error("Connection error", 503)
    except Exception as e:
        logger.warning("Error probing ONVIF device at %s:%s, %s", host, port, e)
        return api_error("Probe failed", 500)
    finally:
        if digest_transport is not None and hasattr(digest_transport, "aclose"):
            try:
                await digest_transport.aclose()
            except Exception:
                pass
        if onvif_camera is not None and hasattr(onvif_camera, "close"):
            try:
                await onvif_camera.close()
            except Exception as e:
                logger.debug("Error closing ONVIF camera session: %s", e)


@router.delete(
    "/cameras/{camera_name}",
    dependencies=[Depends(require_role(["admin"]))],
)
async def delete_camera(
    request: Request,
    camera_name: str,
    delete_exports: bool = Query(default=False),
):
    """Delete a camera and all its associated data.

    Removes the camera from config, stops processes, and cleans up
    all database entries and media files.

    Args:
        camera_name: Name of the camera to delete
        delete_exports: Whether to also delete exports for this camera
    """
    frigate_config: FrigateConfig = request.app.frigate_config
    if camera_name not in frigate_config.cameras:
        return api_error(f"Camera {camera_name} not found", 404)

    old_camera_config = frigate_config.cameras[camera_name]
    config_file = find_config_file()

    try:
        with FileLock(f"{config_file}.lock", timeout=5):
            with open(config_file) as f:
                old_raw_config = f.read()

            try:
                yaml = YAML()
                yaml.indent(mapping=2, sequence=4, offset=2)
                data = yaml.load(old_raw_config)

                if "cameras" in data and camera_name in data["cameras"]:
                    del data["cameras"][camera_name]
                    clear_orphaned_comments(data["cameras"], data, "cameras")

                roles = (data.get("auth") or {}).get("roles")
                if roles:
                    for role_name in list(roles):
                        cameras_list = roles[role_name]
                        if (
                            isinstance(cameras_list, list)
                            and camera_name in cameras_list
                        ):
                            cameras_list.remove(camera_name)
                            if not cameras_list and role_name not in (
                                "admin",
                                "viewer",
                            ):
                                del roles[role_name]

                with open(config_file, "w") as f:
                    yaml.dump(data, f)
                with open(config_file) as f:
                    new_raw_config = f.read()

                try:
                    config = FrigateConfig.parse(new_raw_config)
                except Exception:
                    with open(config_file, "w") as f:
                        f.write(old_raw_config)
                    logger.exception(
                        "Config error after removing camera %s", camera_name
                    )
                    return api_error("Error parsing config after camera removal")
            except Exception as e:
                logger.error(
                    "Error updating config to remove camera %s: %s", camera_name, e
                )
                return api_error("Error updating config", 500)

            swap_runtime_config(request.app, config)
            if request.app.dispatcher is not None:
                request.app.dispatcher.clear_runtime_state_for_camera(camera_name)
            if request.app.notice_registry is not None:
                request.app.notice_registry.resolve_camera(camera_name)
            request.app.config_publisher.publish_update(
                CameraConfigUpdateTopic(CameraConfigUpdateEnum.remove, camera_name),
                old_camera_config,
            )
    except Timeout:
        return api_error("Another process is currently updating the config", 409)

    counts, export_paths = await asyncio.to_thread(
        cleanup_camera_db, camera_name, delete_exports
    )
    await asyncio.to_thread(
        cleanup_camera_files, camera_name, export_paths if delete_exports else None
    )

    try:
        await asyncio.to_thread(
            requests.delete, GO2RTC_STREAMS_URL, params={"src": camera_name}, timeout=5
        )
    except Exception:
        logger.debug("Failed to remove go2rtc stream for %s", camera_name)

    await asyncio.to_thread(
        sync_transcode_streams,
        generated_transcode_streams(frigate_config),
        generated_transcode_streams(request.app.frigate_config),
    )

    return api_ok(f"Camera {camera_name} has been deleted", cleanup=counts)


@router.put(
    "/camera/{camera_name}/set/{feature}",
    dependencies=[Depends(require_role(["admin"]))],
)
@router.put(
    "/camera/{camera_name}/set/{feature}/{sub_command}",
    dependencies=[Depends(require_role(["admin"]))],
)
def camera_set(
    request: Request,
    camera_name: str,
    feature: str,
    body: CameraSetBody,
    sub_command: str | None = None,
):
    """Set a camera feature state. Use camera_name='*' to target all cameras.

    The value to set is sent in the request body as `{"value": "<value>"}`.

    | Feature | Accepted values |
    | --- | --- |
    | `enabled` | `ON`, `OFF` |
    | `detect` | `ON`, `OFF` |
    | `motion` | `ON`, `OFF` |
    | `recordings` | `ON`, `OFF` |
    | `snapshots` | `ON`, `OFF` |
    | `audio` | `ON`, `OFF` |
    | `audio_transcription` | `ON`, `OFF` |
    | `notifications` | `ON`, `OFF` |
    | `review_alerts` | `ON`, `OFF` |
    | `review_detections` | `ON`, `OFF` |
    | `object_descriptions` | `ON`, `OFF` |
    | `review_descriptions` | `ON`, `OFF` |
    | `improve_contrast` | `ON`, `OFF` |
    | `ptz_autotracker` | `ON`, `OFF` |
    | `birdseye` | `ON`, `OFF` |
    | `birdseye_modes` | `CONTINUOUS`, `MOTION`, `ALL_OBJECTS`, `ALERTS`, `DETECTIONS`, `NONE`, or a comma-separated combination |
    | `motion_contour_area` | integer |
    | `motion_threshold` | integer |
    | `motion_mask` | `ON`, `OFF` |
    | `object_mask` | `ON`, `OFF` |
    | `zone` | `ON`, `OFF` |
    | `profile` | a profile name, or `none` to deactivate |

    `motion_mask`, `object_mask`, and `zone` require the `sub_command` path
    parameter to be set to the name of the mask or zone. All other features
    reject a sub-command.

    `profile` applies globally rather than per camera, so it requires
    `camera_name` to be `*`.

    These features map to the equivalent MQTT topics, which document the
    behavior of each value in more detail.
    """
    ok, status_code, error = apply_camera_state(
        request.app.dispatcher,
        request.app.frigate_config,
        camera_name,
        feature,
        body.value,
        sub_command,
    )
    if not ok:
        return api_error(error or "Error setting camera state", status_code)
    return api_ok()
