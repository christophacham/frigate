"""Cross-section config inheritance, resolution, and validation helpers."""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING, Any

from frigate.util.builtin import deep_merge, get_ffmpeg_arg_list
from frigate.util.live_streams import (
    default_transcode_source,
    is_transcode_stream_name,
    is_valid_go2rtc_stream_name,
    transcode_stream_name,
    transcode_streams,
)

from .camera import CameraConfig
from .camera.audio import AudioConfig, AudioFilterConfig
from .camera.genai import GenAIRoleEnum
from .camera.objects import FilterConfig
from .classification import AudioTranscriptionModelEnum, SemanticSearchModelEnum
from .runtime import (
    normalize_global_object_masks,
    rebuild_motion_config,
    rebuild_object_filters,
    rebuild_zones,
)

if TYPE_CHECKING:
    from frigate.util.config import StreamInfoRetriever

    from .config import FrigateConfig

logger = logging.getLogger("frigate.config.config")

DEFAULT_DETECT_DIMENSIONS = {"width": 1280, "height": 720}
_INHERITABLE_SECTIONS = {
    s: ...
    for s in (
        "audio",
        "audio_transcription",
        "birdseye",
        "face_recognition",
        "lpr",
        "record",
        "snapshots",
        "live",
        "objects",
        "review",
        "motion",
        "notifications",
        "detect",
        "ffmpeg",
        "timestamp_style",
    )
}
_PARTIAL_INHERIT_FIELDS = {
    "face_recognition": ("enabled", "min_area"),
    "lpr": ("enabled", "expire_time", "min_area", "enhancement"),
    "audio_transcription": ("enabled", "live_enabled"),
    "live": ("streams", "height", "quality"),
}


def populate_audio_filters(audio: AudioConfig) -> None:
    """Ensure every listened audio label has a filter entry, sorted by key."""
    filters = audio.filters if audio.filters is not None else {}
    for key in set(audio.listen) - filters.keys():
        filters[key] = AudioFilterConfig()
    audio.filters = dict(sorted(filters.items()))


def build_inheritable_global_config(cfg: FrigateConfig) -> dict[str, Any]:
    """Dump global sections propagated to cameras, trimmed to allowed fields."""
    global_cfg = cfg.model_dump(include=_INHERITABLE_SECTIONS, exclude_unset=True)
    for section, allowed in _PARTIAL_INHERIT_FIELDS.items():
        if section in global_cfg:
            global_cfg[section] = {
                k: v for k, v in global_cfg[section].items() if k in allowed
            }
    return global_cfg


def validate_genai_model_ref(
    cfg: FrigateConfig,
    model: Any,
    builtin_enum: type[Enum],
    required_role: GenAIRoleEnum,
    field_path: str,
    feature: str,
) -> None:
    if not isinstance(model, str) or isinstance(model, builtin_enum):
        return
    if model not in cfg.genai:
        raise ValueError(
            f"{field_path} '{model}' is not a valid GenAI config key. Must match a key in genai config."
        )
    if required_role not in cfg.genai[model].roles:
        raise ValueError(
            f"GenAI provider '{model}' must have '{required_role.value}' in its roles for {feature}."
        )


def validate_genai_configs(cfg: FrigateConfig) -> None:
    """Ensure unique GenAI role assignments and valid semantic search provider."""
    role_to_name: dict[GenAIRoleEnum, str] = {}
    for name, genai_cfg in cfg.genai.items():
        for role in genai_cfg.roles:
            if role in role_to_name:
                raise ValueError(
                    f"GenAI role '{role.value}' is assigned to both '{role_to_name[role]}' and '{name}'; each role must have exactly one provider."
                )
            role_to_name[role] = name
    if cfg.semantic_search.enabled:
        validate_genai_model_ref(
            cfg,
            cfg.semantic_search.model,
            SemanticSearchModelEnum,
            GenAIRoleEnum.embeddings,
            "semantic_search.model",
            "semantic search",
        )


def apply_live_transcode_streams(cfg: FrigateConfig, cam: CameraConfig) -> None:
    """Fold a camera's transcoded streams into its live stream list."""
    live, transcode = cam.live, cam.live.transcode
    go2rtc_streams = cfg.go2rtc.model_dump().get("streams") or {}
    generated: dict[str, str] = {}

    if transcode.enabled:
        if transcode.source is None:
            transcode.source = default_transcode_source(cam.name, live.streams)
        if transcode.source not in go2rtc_streams:
            raise ValueError(
                f"Camera {cam.name} has transcoded streams enabled, but its source {transcode.source} is not a go2rtc stream."
            )
        if not is_valid_go2rtc_stream_name(transcode.source):
            raise ValueError(
                f"Camera {cam.name} transcodes go2rtc stream {transcode.source}, whose name contains '#', whitespace or quotes."
            )
        generated = transcode_streams(
            cam.name,
            transcode.source,
            [q.model_dump() for q in transcode.qualities],
        )
        for name in generated:
            if name in go2rtc_streams:
                raise ValueError(
                    f"Camera {cam.name} generates transcoded stream {name}, which collides with a go2rtc stream of the same name."
                )

    streams = {
        label: name
        for label, name in live.streams.items()
        if name in generated
        or name in go2rtc_streams
        or not is_transcode_stream_name(cam.name, name)
    }
    placed = set(streams.values())
    for q in transcode.qualities if transcode.enabled else ():
        name = transcode_stream_name(cam.name, q.height)
        if name in placed:
            continue
        label = f"{q.height}p"
        if label in streams:
            raise ValueError(
                f"Camera {cam.name} already has a live stream named {label}; rename it or place the transcoded stream under another name."
            )
        streams[label] = name
    live.streams = streams


def _verify_record_segment_time(
    cam_name: str | None, output_args: str | list[str], role: str
) -> None:
    args = get_ffmpeg_arg_list(output_args)
    if args[0].startswith("preset"):
        return
    try:
        idx = args.index("-segment_time")
    except ValueError:
        raise ValueError(
            f"Camera {cam_name} has no segment_time in {role} output args, segment args are required for record."
        ) from None
    if int(args[idx + 1]) > 60:
        raise ValueError(
            f"Camera {cam_name} has invalid segment_time in {role} output args, segment_time must be 60 or less."
        )


def _verify_profile_overrides(cam: CameraConfig) -> None:
    def check(
        pname: str, overrides: Any, base: Any, kind: str, suffix: str = ""
    ) -> None:
        base_set = base or {}
        for key in overrides or {}:
            if key not in base_set:
                raise ValueError(
                    f"Camera '{cam.name}' profile '{pname}' defines {kind} '{key}'{suffix} that does not exist on the base config"
                )

    for pname, profile in cam.profiles.items():
        check(pname, profile.zones, cam.zones, "zone")
        if profile.motion:
            check(pname, profile.motion.mask, cam.motion.mask, "motion mask")
        if profile.objects:
            check(pname, profile.objects.mask, cam.objects.mask, "object mask")
            for label, fcfg in (profile.objects.filters or {}).items():
                base_f = (cam.objects.filters or {}).get(label)
                check(
                    pname,
                    fcfg.mask if fcfg else None,
                    base_f.mask if base_f else None,
                    "object mask",
                    f" for '{label}'",
                )


def _validate_camera(
    cfg: FrigateConfig, cam: CameraConfig, enabled_objects: Any
) -> None:
    name = cam.name
    roles = {r for i in cam.ffmpeg.inputs for r in i.roles}
    if cam.record.enabled and "record" not in roles:
        raise ValueError(
            f"Camera {name} has record enabled, but record is not assigned to an input."
        )
    if cam.record.enabled and cam.record.sub.enabled and "record_sub" not in roles:
        raise ValueError(
            f"Camera {name} has sub stream recording enabled, but record_sub is not assigned to an input."
        )
    if any("record" in i.roles and "record_sub" in i.roles for i in cam.ffmpeg.inputs):
        raise ValueError(
            f"Camera {name} has record and record_sub assigned to the same input, which would record the same stream twice."
        )
    if cam.audio.enabled and "audio" not in roles:
        raise ValueError(
            f"Camera {name} has audio events enabled, but audio is not assigned to an input."
        )

    _verify_record_segment_time(name, cam.ffmpeg.output_args.record, "recording")
    if cam.record.sub.enabled:
        _verify_record_segment_time(
            name, cam.ffmpeg.output_args.effective_record_sub, "sub stream recording"
        )

    for zname, zone in cam.zones.items():
        for obj in zone.objects:
            if obj not in cam.objects.track:
                raise ValueError(
                    f"Zone {zname} is configured to track {obj} but that object type is not added to objects -> track."
                )

    for kind, req in (
        ("detections", cam.review.detections.required_zones),
        ("alerts", cam.review.alerts.required_zones),
    ):
        for rzone in req:
            if rzone not in cam.zones:
                raise ValueError(
                    f"Camera {name} has a required zone for {kind} {rzone} that is not defined."
                )

    _verify_profile_overrides(cam)

    if cam.onvif.autotracking.enabled and not cam.onvif.autotracking.required_zones:
        raise ValueError(
            f"Camera {name} has autotracking enabled, required_zones must be set to at least one of the camera's zones."
        )
    if cam.detect.enabled and not cam.motion.enabled:
        raise ValueError(
            f"Camera {name} has motion detection disabled and object detection enabled but object detection requires motion detection."
        )

    valid = [obj for obj in cam.objects.track if obj in enabled_objects]
    if len(valid) != len(cam.objects.track):
        invalid = set(cam.objects.track) - set(valid)
        logger.warning(
            f"{name} is configured to track {list(invalid)} objects, which are not supported by the current model."
        )
        cam.objects.track = valid
        for label in invalid:
            cam.objects.filters.pop(label, None)

    for feat in ("lpr", "face_recognition"):
        if getattr(cam, feat).enabled and not getattr(cfg, feat).enabled:
            raise ValueError(
                f"Camera {name} has {feat} enabled but {feat} is disabled at the global level of the config. You must enable {feat} at the global level."
            )


def build_camera_config(
    cfg: FrigateConfig,
    name: str,
    camera: CameraConfig,
    base_global: dict[str, Any],
    stream_info_retriever: StreamInfoRetriever,
) -> CameraConfig:
    """Merge global defaults into a camera, build runtime state, and validate."""
    cam = CameraConfig.model_validate(
        {"name": name, **deep_merge(camera.model_dump(exclude_unset=True), base_global)}
    )
    model = cfg._resolve_camera_model(name, cam.detect.scene)
    cfg._camera_models[name] = model
    if cam.detect.scene in cfg._scene_models:
        cam.detect.scene = model.scene

    if cam.ffmpeg.hwaccel_args == "auto":
        cam.ffmpeg.hwaccel_args = cfg.ffmpeg.hwaccel_args
    if cam.record.export.hwaccel_args == "auto":
        cam.record.export.hwaccel_args = cam.ffmpeg.hwaccel_args

    for inp in cam.ffmpeg.inputs:
        if "detect" in inp.roles and (
            cam.detect.height is None or cam.detect.width is None
        ):
            logger.info(
                f"detect.width and detect.height not set for {cam.name}, probing detect stream to determine resolution."
            )
            info: dict[str, Any] = {}
            try:
                info = stream_info_retriever.get_stream_info(cfg.ffmpeg, inp.path)
            except Exception:
                logger.warning(
                    f"Error detecting stream parameters automatically for {inp.path} Applying default values."
                )
            cam.detect.width = info.get("width") or DEFAULT_DETECT_DIMENSIONS["width"]
            cam.detect.height = (
                info.get("height") or DEFAULT_DETECT_DIMENSIONS["height"]
            )
            cam._detect_resolution_source = (
                "probed" if info.get("width") and info.get("height") else "default"
            )

    fps = cam.detect.fps
    if fps > 10 and cam.type != "lpr":
        logger.warning(
            f"{cam.name} detect fps is set to {fps}. This does NOT need to match your camera's frame rate. High values could lead to reduced performance. Recommended value is 5."
        )
    elif fps > 15 and cam.type == "lpr":
        logger.warning(
            f"{cam.name} detect fps is set to {fps}. This does NOT need to match your camera's frame rate. High values could lead to reduced performance. Recommended value for LPR cameras are between 5-15."
        )

    cam.detect.min_initialized = cam.detect.min_initialized or max(int(fps / 2), 2)
    cam.detect.max_disappeared = cam.detect.max_disappeared or fps * 5
    stationary = fps * 10
    if cam.detect.stationary.threshold is None:
        cam.detect.stationary.threshold = stationary
    if cam.detect.stationary.interval is None:
        cam.detect.stationary.interval = stationary

    for toggle in (
        cam,
        cam.audio,
        cam.audio_transcription,
        cam.record,
        cam.notifications,
        cam.onvif.autotracking,
        cam.review.alerts,
        cam.review.detections,
        cam.objects.genai,
        cam.review.genai,
    ):
        toggle.enabled_in_config = toggle.enabled

    populate_audio_filters(cam.audio)
    cam.objects.filters = cam.objects.filters or {}
    for key in set(cam.objects.track) - cam.objects.filters.keys():
        cam.objects.filters[key] = FilterConfig()

    normalize_global_object_masks(cam.objects, cam.frame_shape, name)
    rebuild_object_filters(cam.objects, cam.frame_shape, set_enabled_in_config=True)
    cam.motion = rebuild_motion_config(
        cam.motion, cam.frame_shape, set_enabled_in_config=True
    )
    rebuild_zones(cam.zones, cam.frame_shape, set_enabled_in_config=True)

    if not cam.live.streams:
        cam.live.streams = {name: name}
    apply_live_transcode_streams(cfg, cam)
    cam.create_ffmpeg_cmds()
    _validate_camera(cfg, cam, model.merged_labelmap.values())
    return cam


def validate_post_cameras(cfg: FrigateConfig) -> None:
    """Run global cross-camera validations after all cameras have been built."""
    for cname, cam in cfg.cameras.items():
        for pname in cam.profiles:
            if pname not in cfg.profiles:
                raise ValueError(
                    f"Camera '{cname}' references profile '{pname}' which is not defined in the top-level 'profiles' section"
                )
    for name, custom in cfg.classification.custom.items():
        custom.name = name

    cfg.objects.parse_all_objects(cfg.cameras)
    colored = sorted(set(cfg.objects.all_objects) - set(cfg.all_attributes))
    for model in cfg.models:
        model.create_colormap(colored)

    if cfg.audio_transcription.enabled or any(
        c.audio_transcription.enabled for c in cfg.cameras.values()
    ):
        validate_genai_model_ref(
            cfg,
            cfg.audio_transcription.model,
            AudioTranscriptionModelEnum,
            GenAIRoleEnum.transcribe,
            "audio_transcription.model",
            "audio transcription",
        )

    if cfg.audio_transcription.enabled:
        if not any(c.audio.enabled for c in cfg.cameras.values()):
            raise ValueError(
                "Audio transcription is enabled globally, but no cameras have audio detection enabled. At least one camera must have audio detection enabled."
            )
    else:
        for cam in cfg.cameras.values():
            if cam.audio_transcription.enabled and not cam.audio.enabled:
                raise ValueError(
                    f"Camera {cam.name} has audio transcription enabled, but audio detection is not enabled for this camera. Audio detection must be enabled for cameras with audio transcription when it is disabled globally."
                )

    camera_names = set(cfg.cameras)
    for role, allowed in cfg.auth.roles.items():
        if invalid := [c for c in allowed if c not in camera_names]:
            logger.warning(
                f"Role '{role}' references non-existent cameras: {invalid}. "
            )
