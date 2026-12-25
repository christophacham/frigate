"""Configuration, profile, and preset API routes."""

import copy
import logging
import os
import platform
import traceback
import urllib.parse
from io import StringIO
from typing import Any

import ruamel.yaml
from fastapi import APIRouter, Body, Request
from fastapi.params import Depends
from fastapi.responses import JSONResponse
from filelock import FileLock, Timeout
from markupsafe import escape
from pydantic import ValidationError

from frigate.api.api_util import api_error, api_ok
from frigate.api.auth import (
    _get_stream_owner_cameras,
    allow_any_authenticated,
    get_allowed_cameras_for_filter,
    require_role,
)
from frigate.api.config_util import (
    publish_camera_section_updates,
    swap_runtime_config,
)
from frigate.api.defs.request.app_body import AppConfigSetBody
from frigate.api.defs.tags import Tags
from frigate.config import FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateTopic,
)
from frigate.const import REDACTED_CREDENTIAL_SENTINEL, REPLAY_CAMERA_PREFIX
from frigate.plus import load_plus_model_info
from frigate.util.builtin import (
    clean_camera_user_pass,
    deep_merge,
    flatten_config_data,
    is_masked_camera_path,
    process_config_query_string,
    split_config_key_path,
    update_yaml_file_bulk,
)
from frigate.util.config import apply_section_update, redact_credential
from frigate.util.env import candidate_env_vars, substitute_frigate_vars
from frigate.util.live_streams import generated_transcode_streams
from frigate.util.services import (
    Go2rtcStreamIssue,
    find_restricted_go2rtc_exec_changes,
    find_restricted_go2rtc_stream_changes,
    restart_frigate,
)

logger = logging.getLogger("frigate.api.app")

router = APIRouter(tags=[Tags.app])

_ARM64_MACHINES = ("aarch64", "arm64", "armv8", "armv7l")
_ARM64_HWACCEL_PRESETS = [
    "preset-rpi-64-h264",
    "preset-rpi-64-h265",
    "preset-apple-silicon-h264",
    "preset-apple-silicon-h265",
    "preset-jetson-h264",
    "preset-jetson-h265",
    "preset-rkmpp",
    "preset-vaapi",
]
_X86_HWACCEL_PRESETS = [
    "preset-vaapi",
    "preset-intel-qsv-h264",
    "preset-intel-qsv-h265",
    "preset-nvidia",
]
_INPUT_PRESETS = [
    "preset-http-jpeg-generic",
    "preset-http-mjpeg-generic",
    "preset-http-reolink",
    "preset-rtmp-generic",
    "preset-rtsp-generic",
    "preset-rtsp-restream",
    "preset-rtsp-restream-low-latency",
    "preset-rtsp-udp",
    "preset-rtsp-blue-iris",
]
_RECORD_OUTPUT_PRESETS = [
    "preset-record-generic",
    "preset-record-generic-audio-copy",
    "preset-record-generic-audio-aac",
    "preset-record-mjpeg",
    "preset-record-jpeg",
    "preset-record-ubiquiti",
]
_GO2RTC_ISSUE_LABELS = (
    (Go2rtcStreamIssue.restricted, "Restricted go2rtc stream source in"),
    (Go2rtcStreamIssue.unknown_variable, "Unknown variable in go2rtc stream"),
    (
        Go2rtcStreamIssue.invalid_placeholder,
        "Invalid variable placeholder in go2rtc stream",
    ),
    (Go2rtcStreamIssue.invalid_name, "Invalid go2rtc stream name"),
)


def _drop_ffmpeg_args(ffmpeg: dict[str, Any]) -> None:
    for key in ("global_args", "input_args", "output_args"):
        ffmpeg.pop(key, None)


def _redact_go2rtc_credentials(go2rtc: dict[str, Any]) -> None:
    """Redact go2rtc secrets outside of stream URLs, in place."""
    for section in ("rtsp", "api", "mqtt"):
        if isinstance(go2rtc.get(section), dict):
            redact_credential(go2rtc[section], "username")
            redact_credential(go2rtc[section], "password")

    if isinstance(go2rtc.get("ngrok"), dict):
        redact_credential(go2rtc["ngrok"], "command")

    if isinstance(go2rtc.get("homekit"), dict):
        for accessory in go2rtc["homekit"].values():
            if isinstance(accessory, dict):
                for key in ("pin", "device_private", "pairings"):
                    redact_credential(accessory, key)

    if isinstance(go2rtc.get("publish"), dict):
        for name in list(go2rtc["publish"]):
            redact_credential(go2rtc["publish"], name)


@router.get("/config", dependencies=[Depends(allow_any_authenticated())])
def config(
    request: Request,
    allowed_cameras: list[str] = Depends(get_allowed_cameras_for_filter),
):
    config_obj: FrigateConfig = request.app.frigate_config
    cfg: dict[str, Any] = config_obj.model_dump(
        mode="json", warnings="none", exclude_none=True
    )

    allowed_set = set(allowed_cameras)
    full_camera_access = set(config_obj.cameras).issubset(allowed_set)
    cfg["cameras"] = {
        name: cam for name, cam in cfg["cameras"].items() if name in allowed_set
    }

    is_admin = request.headers.get("remote-role") == "admin"
    if not is_admin:
        cfg.pop("environment_vars", None)
        redact_credential(cfg["notifications"], "email")
        _drop_ffmpeg_args(cfg.get("ffmpeg", {}))

    redact_credential(cfg["mqtt"], "password")
    redact_credential(cfg["proxy"], "auth_secret")

    for genai_cfg in cfg.get("genai", {}).values():
        if isinstance(genai_cfg, dict):
            redact_credential(genai_cfg, "api_key")
            if not is_admin:
                genai_cfg.pop("base_url", None)
                genai_cfg.pop("provider_options", None)

    for camera_name, camera in config_obj.cameras.items():
        if camera_name not in allowed_set:
            continue

        camera_dict = cfg["cameras"][camera_name]
        if onvif_dict := camera_dict.get("onvif"):
            redact_credential(onvif_dict, "password")

        for inp in camera_dict.get("ffmpeg", {}).get("inputs", []):
            inp["path"] = clean_camera_user_pass(inp["path"])

        camera_dict["ffmpeg_cmds"] = copy.deepcopy(camera.ffmpeg_cmds)
        for cmd in camera_dict["ffmpeg_cmds"]:
            cmd["cmd"] = clean_camera_user_pass(" ".join(cmd["cmd"]))
        camera_dict["detect_resolution_source"] = camera.detect_resolution_source

        if not is_admin:
            ffmpeg = camera_dict.get("ffmpeg", {})
            _drop_ffmpeg_args(ffmpeg)
            for inp in ffmpeg.get("inputs", []):
                inp["path"] = ""
                _drop_ffmpeg_args(inp)
            camera_dict["ffmpeg_cmds"] = []
            camera_dict.pop("webui_url", None)

        for zone_name, zone in camera.zones.items():
            camera_dict["zones"][zone_name]["color"] = zone.color

        # Re-dump profile overrides with exclude_unset so only explicitly-set
        # fields are returned rather than Pydantic defaults.
        if camera.profiles:
            for profile_name, profile_config in camera.profiles.items():
                profile_dict = profile_config.model_dump(
                    mode="json", warnings="none", exclude_unset=True
                )
                camera_dict.setdefault("profiles", {})[profile_name] = profile_dict
                if not is_admin:
                    redact_credential(profile_dict.get("notifications") or {}, "email")

        if (
            config_obj.active_profile is not None
            and request.app.profile_manager is not None
        ):
            base_sections = request.app.profile_manager.get_base_configs_for_api(
                camera_name
            )
            if base_sections:
                camera_dict["base_config"] = copy.deepcopy(base_sections)

        if not is_admin:
            redact_credential(camera_dict["notifications"], "email")
            redact_credential(
                camera_dict.get("base_config", {}).get("notifications", {}), "email"
            )

    go2rtc_streams = cfg.get("go2rtc", {}).get("streams", {})
    for stream_name, stream in list(go2rtc_streams.items()):
        if (
            not full_camera_access
            and not _get_stream_owner_cameras(request, stream_name) & allowed_set
        ):
            go2rtc_streams.pop(stream_name, None)
            continue
        if stream is None:
            continue
        go2rtc_streams[stream_name] = (
            clean_camera_user_pass(stream)
            if isinstance(stream, str)
            else [clean_camera_user_pass(item) for item in stream]
        )

    _redact_go2rtc_credentials(cfg["go2rtc"])
    if not is_admin:
        cfg["go2rtc"] = {
            "streams": {name: [] for name in cfg["go2rtc"].get("streams", {})},
            "webrtc": cfg["go2rtc"].get("webrtc", {}),
        }

    cfg["plus"] = {"enabled": config_obj.plus_api.is_active()}
    for index, model in enumerate(config_obj.models):
        model_dict = cfg["models"][index]
        model_dict["colormap"] = model.colormap
        model_dict["all_attributes"] = model.all_attributes
        model_dict["non_logo_attributes"] = model.non_logo_attributes
        model_dict["labelmap"] = model.merged_labelmap
        if model.plus_id:
            model_dict["path"] = f"plus://{model.plus_id}"
        if cfg["plus"]["enabled"]:
            model_dict["plus"] = (
                load_plus_model_info(os.path.basename(model.path))
                if model.path
                else None
            )

    return JSONResponse(content=cfg)


@router.get("/profiles", dependencies=[Depends(allow_any_authenticated())])
def get_profiles(request: Request):
    """List all available profiles and the currently active profile."""
    return JSONResponse(content=request.app.profile_manager.get_profile_info())


@router.get("/profile/active", dependencies=[Depends(allow_any_authenticated())])
def get_active_profile(request: Request):
    """Get the currently active profile."""
    return JSONResponse(
        content={"active_profile": request.app.frigate_config.active_profile}
    )


@router.get("/ffmpeg/presets", dependencies=[Depends(allow_any_authenticated())])
def ffmpeg_presets():
    """Return available ffmpeg preset keys for config UI usage."""
    is_arm64 = platform.machine().lower() in _ARM64_MACHINES
    return JSONResponse(
        content={
            "hwaccel_args": (
                _ARM64_HWACCEL_PRESETS if is_arm64 else _X86_HWACCEL_PRESETS
            ),
            "input_args": _INPUT_PRESETS,
            "output_args": {"record": _RECORD_OUTPUT_PRESETS, "detect": []},
        }
    )


@router.get("/config/raw_paths", dependencies=[Depends(require_role(["admin"]))])
def config_raw_paths(request: Request):
    """Admin-only endpoint that returns camera paths and go2rtc streams without credential masking."""
    config_obj: FrigateConfig = request.app.frigate_config
    go2rtc_streams = config_obj.go2rtc.model_dump(
        mode="json", warnings="none", exclude_none=True
    ).get("streams", {})
    return JSONResponse(
        content={
            "cameras": {
                name: {
                    "ffmpeg": {
                        "inputs": [
                            {"path": inp.path, "roles": inp.roles}
                            for inp in camera.ffmpeg.inputs
                        ]
                    }
                }
                for name, camera in config_obj.cameras.items()
            },
            "go2rtc": {
                "streams": {k: v for k, v in go2rtc_streams.items() if v is not None}
            },
        }
    )


@router.get("/config/raw", dependencies=[Depends(require_role(["admin"]))])
def config_raw():
    from frigate.api import app as app_mod

    config_file = app_mod.find_config_file()
    if not os.path.isfile(config_file):
        return api_error("Could not find file", 404)

    with open(config_file) as f:
        return JSONResponse(content=f.read(), media_type="text/plain", status_code=200)


def _go2rtc_config(raw_config: str) -> tuple[dict[str, Any], Any]:
    """Load the go2rtc section and environment_vars with ruamel.yaml."""
    loaded = ruamel.yaml.YAML().load(raw_config)
    if not isinstance(loaded, dict):
        return {}, None
    go2rtc = loaded.get("go2rtc")
    return go2rtc if isinstance(go2rtc, dict) else {}, loaded.get("environment_vars")


def _restricted_go2rtc_response(
    old_raw_config: str, new_raw_config: str
) -> JSONResponse | None:
    """Reject config changes that add restricted go2rtc sources or options."""
    try:
        new_go2rtc, new_env_vars = _go2rtc_config(new_raw_config)
    except ruamel.yaml.YAMLError:
        logger.warning("Rejected config change that could not be parsed")
        return api_error("Unable to parse config")

    try:
        old_go2rtc, _ = _go2rtc_config(old_raw_config)
    except ruamel.yaml.YAMLError:
        old_go2rtc = {}

    issues = find_restricted_go2rtc_stream_changes(
        old_go2rtc.get("streams"), new_go2rtc.get("streams"), new_env_vars
    )
    exec_keys = find_restricted_go2rtc_exec_changes(old_go2rtc, new_go2rtc)
    if not issues and not exec_keys:
        return None

    messages = []
    if exec_keys:
        messages.append(f"Restricted go2rtc option: {', '.join(exec_keys)}")
    for issue, label in _GO2RTC_ISSUE_LABELS:
        if names := [name for name, found in issues.items() if found == issue]:
            messages.append(f"{label}: {', '.join(names)}")

    joined = "; ".join(messages)
    logger.warning("Rejected config change: %s", joined)
    return api_error(joined)


def _format_validation_errors(e: ValidationError, full_config: Any) -> str:
    """Format Pydantic ValidationError with YAML line numbers."""
    lines = []
    for error in e.errors():
        error_path = error["loc"]
        current = full_config
        line_number: Any = "Unknown"
        last_line_number: Any = "Unknown"
        try:
            for i, part in enumerate(error_path):
                key = int(part) if isinstance(part, str) and part.isdigit() else part
                if isinstance(current, (ruamel.yaml.comments.CommentedMap, list)):
                    current = current[key]
                if hasattr(current, "lc"):
                    last_line_number = current.lc.line
                if i == len(error_path) - 1:
                    line_number = (
                        current.lc.line if hasattr(current, "lc") else last_line_number
                    )
        except Exception:
            line_number = "Unable to determine"

        lines.append(
            f"Line {line_number}: {' -> '.join(map(str, error_path))} - "
            f"{error.get('msg', error.get('type', 'Unknown'))}"
        )
    return "\n".join(lines)


@router.post("/config/save", dependencies=[Depends(require_role(["admin"]))])
def config_save(save_option: str, body: Any = Body(media_type="text/plain")):
    from frigate.api import app as app_mod

    new_config = body.decode()
    if not new_config:
        return api_error("Config with body param is required")

    try:
        yaml_config = ruamel.yaml.YAML()
        yaml_config.preserve_quotes = True
        full_config = yaml_config.load(StringIO(new_config))
        FrigateConfig.parse_yaml(new_config)
    except ValidationError as e:
        return api_error(
            "Your configuration is invalid.\nSee the official documentation at docs.frigate.video.\n\n"
            + _format_validation_errors(e, full_config)
        )
    except Exception:
        return api_error(
            f"\nYour configuration is invalid.\nSee the official documentation at docs.frigate.video.\n\n{escape(str(traceback.format_exc()))}"
        )

    config_file = app_mod.find_config_file()
    try:
        with open(config_file) as f:
            old_raw_config = f.read()
    except OSError:
        old_raw_config = ""

    if restricted := _restricted_go2rtc_response(old_raw_config, new_config):
        return restricted

    try:
        with open(config_file, "w") as f:
            f.write(new_config)
    except Exception:
        return api_error(
            "Could not write config file, be sure that Frigate has write permission on the config file."
        )

    if save_option != "restart":
        return api_ok("Config successfully saved.")

    try:
        restart_frigate()
    except Exception as e:
        logging.error("Error restarting Frigate: %s", e)
        return api_ok("Config successfully saved, unable to restart Frigate")

    return api_ok(
        "Config successfully saved, restarting (this can take up to one minute)..."
    )


def _resolve_frigate_vars(value: str) -> str:
    """Resolve {FRIGATE_*} placeholders the way /config shows them."""
    try:
        return substitute_frigate_vars(value)
    except ValueError:
        return value


def _restore_masked_camera_paths(
    config_data: dict, saved: dict, shown_env_vars: dict[str, str]
) -> str | None:
    """Substitute incoming masked camera paths with the saved ones in place."""
    cameras = config_data.get("cameras")
    if not isinstance(cameras, dict):
        return None
    saved_cameras = saved.get("cameras")
    saved_cameras = saved_cameras if isinstance(saved_cameras, dict) else {}

    for camera_name, camera_data in cameras.items():
        if not isinstance(camera_data, dict):
            continue
        inputs = camera_data.get("ffmpeg", {}).get("inputs")
        if not isinstance(inputs, list):
            continue

        saved_cam = saved_cameras.get(camera_name)
        saved_ffmpeg = saved_cam.get("ffmpeg") if isinstance(saved_cam, dict) else None
        raw_saved = (
            saved_ffmpeg.get("inputs") if isinstance(saved_ffmpeg, dict) else None
        )
        saved_inputs = [
            inp
            for inp in raw_saved or []
            if isinstance(inp, dict) and isinstance(inp.get("path"), str)
        ]

        for index, input_obj in enumerate(inputs):
            if not isinstance(input_obj, dict):
                continue
            path = input_obj.get("path")
            if not isinstance(path, str) or not is_masked_camera_path(path):
                continue
            with candidate_env_vars(shown_env_vars):
                candidates = [
                    inp
                    for inp in saved_inputs
                    if clean_camera_user_pass(_resolve_frigate_vars(inp["path"]))
                    == path
                ]
            if len({inp["path"] for inp in candidates}) > 1:
                candidates = [
                    inp
                    for inp in candidates
                    if inp.get("roles") == input_obj.get("roles")
                ]
            real_paths = {inp["path"] for inp in candidates}
            if len(real_paths) != 1:
                return (
                    f"Input {index} of camera {camera_name} has masked credentials "
                    "that could not be matched; resend it with real credentials"
                )
            input_obj["path"] = real_paths.pop()
    return None


def _saved_config_from_memory(config: FrigateConfig) -> dict[str, Any]:
    """Shape in-memory camera inputs like the saved YAML."""
    return {
        "cameras": {
            name: {
                "ffmpeg": {
                    "inputs": [
                        {"path": inp.path, "roles": [role.value for role in inp.roles]}
                        for inp in camera.ffmpeg.inputs
                    ]
                }
            }
            for name, camera in config.cameras.items()
        }
    }


def _holds_masked_value(value: Any) -> bool:
    if isinstance(value, str):
        return REDACTED_CREDENTIAL_SENTINEL in value or is_masked_camera_path(value)
    if isinstance(value, dict):
        return any(_holds_masked_value(v) for v in value.values())
    if isinstance(value, list):
        return any(_holds_masked_value(v) for v in value)
    return False


def _find_masked_update(updates: dict[str, Any]) -> str | None:
    """Return an error naming the first update still holding a masked value."""
    for key, value in updates.items():
        if _holds_masked_value(value):
            return (
                f"{key} contains masked or saved credentials; "
                "resend it with real values"
            )
    return None


def _config_data_to_updates(
    config_data: dict, saved: dict[str, Any], running: FrigateConfig
) -> tuple[dict[str, Any], str | None]:
    """Flatten a /config/set payload after restoring masked credentials."""
    if error := _restore_masked_camera_paths(
        config_data, saved, running.environment_vars
    ):
        return {}, error

    updates = {
        k: ("" if v is None else v)
        for k, v in flatten_config_data(config_data).items()
        if v != REDACTED_CREDENTIAL_SENTINEL
    }
    if error := _find_masked_update(updates):
        return {}, error
    return updates, None


def _config_set_in_memory(request: Request, body: AppConfigSetBody) -> JSONResponse:
    """Apply config changes in-memory only, without writing to YAML."""
    try:
        updates: dict[str, Any] = {}
        if body.config_data:
            updates, error = _config_data_to_updates(
                body.config_data,
                _saved_config_from_memory(request.app.frigate_config),
                request.app.frigate_config,
            )
            if error:
                return api_error(error)

        if not updates:
            return api_error("No configuration data provided")

        cfg: FrigateConfig = request.app.frigate_config
        grouped: dict[str, dict[str, Any]] = {}
        for key_path, value in updates.items():
            parts = key_path.split(".")
            if len(parts) < 3 or parts[0] != "cameras":
                continue
            cam, section = parts[1], parts[2]
            grouped.setdefault(cam, {}).setdefault(section, {})
            if len(parts) > 3:
                target = grouped[cam][section]
                for part in parts[3:-1]:
                    target = target.setdefault(part, {})
                target[parts[-1]] = value
            elif isinstance(value, dict):
                grouped[cam][section] = deep_merge(
                    grouped[cam][section], value, override=True
                )
            else:
                grouped[cam][section] = value

        for cam_name, sections in grouped.items():
            camera_config = cfg.cameras.get(cam_name)
            if not camera_config:
                return api_error(f"Camera '{cam_name}' not found")

            detect_update = sections.get("detect")
            if isinstance(detect_update, dict) and "scene" in detect_update:
                try:
                    cfg._resolve_camera_model(cam_name, detect_update["scene"])
                except (TypeError, ValueError):
                    return api_error("Invalid detect scene")

            for section_name, update in sections.items():
                if err := apply_section_update(camera_config, section_name, update):
                    return api_error(err)

            if "detect" in sections and cam_name.startswith(REPLAY_CAMERA_PREFIX):
                cfg.drop_camera_model(cam_name)

        if body.update_topic and body.update_topic.startswith("config/cameras/"):
            _, _, camera, field = body.update_topic.split("/")
            cam_cfg = cfg.cameras.get(camera)
            settings = getattr(cam_cfg, field, None)
            if settings is not None:
                pub = request.app.config_publisher.publish_update
                pub(
                    CameraConfigUpdateTopic(CameraConfigUpdateEnum[field], camera),
                    settings,
                )
                if field == "detect" and cam_cfg is not None:
                    for extra_enum, extra_val in (
                        (CameraConfigUpdateEnum.motion, cam_cfg.motion),
                        (CameraConfigUpdateEnum.objects, cam_cfg.objects),
                        (CameraConfigUpdateEnum.zones, cam_cfg.zones or None),
                        (CameraConfigUpdateEnum.refresh, cam_cfg),
                    ):
                        if extra_val is not None:
                            pub(CameraConfigUpdateTopic(extra_enum, camera), extra_val)

        return api_ok("Config applied in-memory")
    except Exception as e:
        logger.error("Error applying config in-memory: %s", e)
        return api_error("Error applying config", 500)


def _config_path_exists(data: Any, key_path: str) -> bool:
    """Return whether a dotted config path is present in parsed yaml."""
    for key in split_config_key_path(key_path):
        if not isinstance(data, dict) or key not in data:
            return False
        data = data[key]
    return True


def _publish_config_update_topic(
    request: Request,
    old_config: FrigateConfig,
    config: FrigateConfig,
    update_topic: str,
) -> None:
    """Publish ZMQ updates for a /config/set update_topic."""
    if update_topic.startswith("config/cameras/"):
        _, _, camera, field = update_topic.split("/")
        enum_value = CameraConfigUpdateEnum[field]
        if camera == "*":
            for camera_name in config.cameras:
                settings = config.get_nested_object(
                    f"config/cameras/{camera_name}/{field}"
                )
                request.app.config_publisher.publish_update(
                    CameraConfigUpdateTopic(enum_value, camera_name), settings
                )
            return

        if field == "add":
            settings = config.cameras[camera]
        elif field == "remove":
            settings = old_config.cameras[camera]
        else:
            settings = config.get_nested_object(update_topic)
        request.app.config_publisher.publish_update(
            CameraConfigUpdateTopic(enum_value, camera), settings
        )
        return

    settings = config.get_nested_object(update_topic)
    request.app.config_publisher.publisher.publish(update_topic, settings)
    if update_topic == "config/birdseye":
        publish_camera_section_updates(
            request.app, config, CameraConfigUpdateEnum.birdseye
        )


@router.put("/config/set", dependencies=[Depends(require_role(["admin"]))])
def config_set(request: Request, body: AppConfigSetBody):
    from frigate.api import app as app_mod

    config_file = app_mod.find_config_file()
    if body.skip_save:
        return _config_set_in_memory(request, body)

    try:
        with FileLock(f"{config_file}.lock", timeout=5):
            with open(config_file) as f:
                old_raw_config = f.read()

            def _rollback() -> None:
                with open(config_file, "w") as out:
                    out.write(old_raw_config)

            try:
                parsed_url = urllib.parse.urlparse(str(request.url))
                query_string = {
                    k: v
                    for k, v in urllib.parse.parse_qs(
                        parsed_url.query, keep_blank_values=True
                    ).items()
                    if k
                }

                updates: dict[str, Any] = {}
                error: str | None = None
                saved_yaml: Any = None
                if query_string:
                    updates = process_config_query_string(query_string)
                    error = _find_masked_update(updates)
                elif body.config_data:
                    try:
                        saved_yaml = ruamel.yaml.YAML(typ="safe").load(old_raw_config)
                    except ruamel.yaml.YAMLError:
                        saved_yaml = None
                    updates, error = _config_data_to_updates(
                        body.config_data,
                        saved_yaml if isinstance(saved_yaml, dict) else {},
                        request.app.frigate_config,
                    )

                if error:
                    return api_error(error)
                if not updates:
                    return api_error("No configuration data provided")

                if body.replace_paths:
                    old_yaml = (
                        saved_yaml
                        if saved_yaml is not None
                        else (ruamel.yaml.YAML(typ="safe").load(old_raw_config) or {})
                    )
                    updates = {
                        **{
                            path: ""
                            for path in body.replace_paths
                            if _config_path_exists(old_yaml, path)
                        },
                        **updates,
                    }

                update_yaml_file_bulk(config_file, updates)
                with open(config_file) as f:
                    new_raw_config = f.read()

                try:
                    new_config = FrigateConfig.parse(new_raw_config)
                except ValidationError as e:
                    _rollback()
                    logger.error(
                        "Config Validation Error:\n\n%s", traceback.format_exc()
                    )
                    msgs = [
                        err.get("msg", "").removeprefix("Value error, ")
                        for err in e.errors()
                    ]
                    message = (
                        "; ".join(msgs) if msgs else "Check logs for error message."
                    )
                    return api_error(f"Error saving config: {message}")
                except Exception:
                    _rollback()
                    logger.error("\nConfig Error:\n\n%s", traceback.format_exc())
                    return api_error(
                        "Error parsing config. Check logs for error message."
                    )

                if restricted := _restricted_go2rtc_response(
                    old_raw_config, new_raw_config
                ):
                    _rollback()
                    return restricted
            except Exception as e:
                logging.error("Error updating config: %s", e)
                return api_error("Error updating config", 500)

            if request.app.dispatcher is not None:
                request.app.dispatcher.clear_runtime_state_for_yaml_keys(updates.keys())

            go2rtc_synced = True
            if body.requires_restart == 0 or body.update_topic:
                old_config: FrigateConfig = request.app.frigate_config
                swap_runtime_config(request.app, new_config)
                go2rtc_synced = app_mod.sync_transcode_streams(
                    generated_transcode_streams(old_config),
                    generated_transcode_streams(new_config),
                )
                if body.update_topic:
                    _publish_config_update_topic(
                        request, old_config, new_config, body.update_topic
                    )

            return api_ok(
                (
                    "Config successfully updated"
                    if body.requires_restart == 0
                    else "Config successfully updated, restart to apply"
                ),
                go2rtc_synced=go2rtc_synced,
            )
    except Timeout:
        return api_error(
            "Another process is currently updating the config. Please try again in a few seconds.",
            503,
        )
