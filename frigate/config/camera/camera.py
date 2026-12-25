import os
from enum import Enum
from typing import Literal

from pydantic import Field, PrivateAttr

from frigate.const import (
    CACHE_DIR,
    CACHE_SEGMENT_FORMAT,
    REGEX_CAMERA_NAME,
    SUB_CACHE_TAG,
)
from frigate.ffmpeg_presets import (
    parse_preset_hardware_acceleration_decode,
    parse_preset_hardware_acceleration_scale,
    parse_preset_input,
    parse_preset_output_record,
)
from frigate.util.builtin import (
    escape_special_characters,
    generate_color_palette,
    get_ffmpeg_arg_list,
)

from ..base import FrigateBaseModel, format_friendly_name
from ..classification import (
    CameraAudioTranscriptionConfig,
    CameraFaceRecognitionConfig,
    CameraLicensePlateRecognitionConfig,
    CameraSemanticSearchConfig,
)
from .audio import AudioConfig
from .birdseye import BirdseyeCameraConfig
from .detect import DetectConfig
from .ffmpeg import CameraFfmpegConfig, CameraInput
from .live import CameraLiveConfig
from .motion import MotionConfig
from .mqtt import CameraMqttConfig
from .notification import NotificationConfig
from .objects import ObjectConfig
from .onvif import OnvifConfig
from .profile import CameraProfileConfig
from .record import RecordConfig
from .review import ReviewConfig
from .snapshots import SnapshotsConfig
from .timestamp import TimestampStyleConfig
from .ui import CameraUiConfig
from .zone import ZoneConfig

__all__ = ["CameraConfig"]


class CameraTypeEnum(str, Enum):
    generic = "generic"
    lpr = "lpr"


class CameraConfig(FrigateBaseModel):
    name: str | None = Field(
        None,
        title="Camera name",
        description="Camera name is required",
        pattern=REGEX_CAMERA_NAME,
    )
    friendly_name: str | None = Field(
        None,
        title="Friendly name",
        description="Camera friendly name used in the Frigate UI",
    )
    enabled: bool = Field(default=True, title="Enabled", description="Enabled")

    # Options with global fallback
    audio: AudioConfig = Field(
        default_factory=AudioConfig,
        title="Audio detection",
        description="Settings for audio-based event detection for this camera.",
    )
    audio_transcription: CameraAudioTranscriptionConfig = Field(
        default_factory=CameraAudioTranscriptionConfig,
        title="Audio transcription",
        description="Settings for live and speech audio transcription used for events and live captions.",
    )
    birdseye: BirdseyeCameraConfig = Field(
        default_factory=BirdseyeCameraConfig,
        title="Birdseye",
        description="Settings for the Birdseye composite view that composes multiple camera feeds into a single layout.",
    )
    detect: DetectConfig = Field(
        default_factory=DetectConfig,
        title="Object Detection",
        description="Settings for the detection/detect role used to run object detection and initialize trackers.",
    )
    face_recognition: CameraFaceRecognitionConfig = Field(
        default_factory=CameraFaceRecognitionConfig,
        title="Face recognition",
        description="Settings for face detection and recognition for this camera.",
    )
    ffmpeg: CameraFfmpegConfig = Field(
        title="Streams (FFmpeg)",
        description="Camera stream inputs and FFmpeg options, including binary path, args, hwaccel, and per-role output args.",
    )
    live: CameraLiveConfig = Field(
        default_factory=CameraLiveConfig,
        title="Live playback",
        description="Settings used by the Web UI to control live stream selection, resolution and quality.",
    )
    lpr: CameraLicensePlateRecognitionConfig = Field(
        default_factory=CameraLicensePlateRecognitionConfig,
        title="License Plate Recognition",
        description="License plate recognition settings including detection thresholds, formatting, and known plates.",
    )
    motion: MotionConfig = Field(
        None,
        title="Motion detection",
        description="Default motion detection settings for this camera.",
    )
    objects: ObjectConfig = Field(
        default_factory=ObjectConfig,
        title="Objects",
        description="Object tracking defaults including which labels to track and per-object filters.",
    )
    record: RecordConfig = Field(
        default_factory=RecordConfig,
        title="Recording",
        description="Recording and retention settings for this camera.",
    )
    review: ReviewConfig = Field(
        default_factory=ReviewConfig,
        title="Review",
        description="Settings that control alerts, detections, and GenAI review summaries used by the UI and storage for this camera.",
    )
    semantic_search: CameraSemanticSearchConfig = Field(
        default_factory=CameraSemanticSearchConfig,
        title="Semantic Search",
        description="Settings for semantic search which builds and queries object embeddings to find similar items.",
    )
    snapshots: SnapshotsConfig = Field(
        default_factory=SnapshotsConfig,
        title="Snapshots",
        description="Settings for API-generated snapshots of tracked objects for this camera.",
    )
    timestamp_style: TimestampStyleConfig = Field(
        default_factory=TimestampStyleConfig,
        title="Timestamp style",
        description="Styling options for timestamps applied to snapshots and Debug view.",
    )

    # Options without global fallback
    best_image_timeout: int = Field(
        default=60,
        title="Best image timeout",
        description="How long to wait for the image with the highest confidence score.",
    )
    mqtt: CameraMqttConfig = Field(
        default_factory=CameraMqttConfig,
        title="MQTT",
        description="MQTT image publishing settings.",
    )
    notifications: NotificationConfig = Field(
        default_factory=NotificationConfig,
        title="Notifications",
        description="Settings to enable and control notifications for this camera.",
    )
    onvif: OnvifConfig = Field(
        default_factory=OnvifConfig,
        title="ONVIF",
        description="ONVIF connection and PTZ autotracking settings for this camera.",
    )
    type: CameraTypeEnum = Field(
        default=CameraTypeEnum.generic,
        title="Camera type",
        description="Camera Type",
    )
    ui: CameraUiConfig = Field(
        default_factory=CameraUiConfig,
        title="Camera UI",
        description="Display ordering and visibility for this camera in the UI. Ordering affects the default dashboard. For more granular control, use camera groups.",
    )
    webui_url: str | None = Field(
        None,
        title="Camera URL",
        description="URL to visit the camera directly from system page",
    )
    profiles: dict[str, CameraProfileConfig] = Field(
        default_factory=dict,
        title="Profiles",
        description="Named config profiles with partial overrides that can be activated at runtime.",
    )
    zones: dict[str, ZoneConfig] = Field(
        default_factory=dict,
        title="Zones",
        description="Zones allow you to define a specific area of the frame so you can determine whether or not an object is within a particular area.",
    )
    enabled_in_config: bool | None = Field(
        default=None,
        title="Original camera state",
        description="Keep track of original state of camera.",
    )

    _ffmpeg_cmds: list[dict[str, list[str]]] = PrivateAttr()
    _detect_resolution_source: Literal["config", "probed", "default"] = PrivateAttr(
        default="config"
    )

    def __init__(self, **config):
        if "zones" in config:
            colors = generate_color_palette(len(config["zones"]))
            config["zones"] = {
                name: {**z, "color": color}
                for (name, z), color in zip(config["zones"].items(), colors)
            }

        if len(config["ffmpeg"]["inputs"]) == 1:
            existing = config["ffmpeg"]["inputs"][0].get("roles", [])
            config["ffmpeg"]["inputs"][0]["roles"] = [
                "record",
                "detect",
                *(r for r in ("audio", "record_sub") if r in existing),
            ]

        super().__init__(**config)

    @property
    def frame_shape(self) -> tuple[int, int]:
        return self.detect.height, self.detect.width

    @property
    def frame_shape_yuv(self) -> tuple[int, int]:
        return self.detect.height * 3 // 2, self.detect.width

    @property
    def ffmpeg_cmds(self) -> list[dict[str, list[str]]]:
        return self._ffmpeg_cmds

    @property
    def detect_resolution_source(self) -> Literal["config", "probed", "default"]:
        return self._detect_resolution_source

    def get_formatted_name(self) -> str:
        """Return friendly_name if set, otherwise a formatted camera name."""
        return format_friendly_name(self.friendly_name, self.name)

    def create_ffmpeg_cmds(self) -> None:
        if "_ffmpeg_cmds" not in self:
            self.recreate_ffmpeg_cmds()

    def recreate_ffmpeg_cmds(self) -> None:
        """Regenerate ffmpeg commands from current config."""
        self._ffmpeg_cmds = [
            {"roles": ffmpeg_input.roles, "cmd": cmd}
            for ffmpeg_input in self.ffmpeg.inputs
            if (cmd := self._get_ffmpeg_cmd(ffmpeg_input)) is not None
        ]

    def _get_ffmpeg_cmd(self, ffmpeg_input: CameraInput) -> list[str] | None:
        output_args: list[str] = []
        if "detect" in ffmpeg_input.roles:
            detect_args = get_ffmpeg_arg_list(self.ffmpeg.output_args.detect)
            scale_args = parse_preset_hardware_acceleration_scale(
                ffmpeg_input.hwaccel_args or self.ffmpeg.hwaccel_args,
                detect_args,
                self.detect.fps,
                self.detect.width,
                self.detect.height,
            )
            output_args = scale_args + output_args + ["pipe:"]

        record_specs = (
            ("record", self.record.enabled, self.ffmpeg.output_args.record, ""),
            (
                "record_sub",
                self.record.enabled and self.record.sub.enabled,
                self.ffmpeg.output_args.effective_record_sub,
                SUB_CACHE_TAG,
            ),
        )
        for role, enabled, raw_output_args, cache_tag in record_specs:
            if role in ffmpeg_input.roles and enabled:
                record_args = get_ffmpeg_arg_list(
                    parse_preset_output_record(
                        raw_output_args, self.ffmpeg.apple_compatibility
                    )
                    or raw_output_args
                )
                seg_path = f"{os.path.join(CACHE_DIR, self.name)}{cache_tag}@{CACHE_SEGMENT_FORMAT}.mp4"
                output_args = record_args + [seg_path] + output_args

        if not output_args:
            return None

        global_args = get_ffmpeg_arg_list(
            ffmpeg_input.global_args or self.ffmpeg.global_args
        )
        raw_hwaccel = ffmpeg_input.hwaccel_args or (
            self.ffmpeg.hwaccel_args if self.ffmpeg.hwaccel_args != "auto" else None
        )
        hwaccel_args = get_ffmpeg_arg_list(
            parse_preset_hardware_acceleration_decode(
                raw_hwaccel,
                self.detect.fps,
                self.detect.width,
                self.detect.height,
                self.ffmpeg.gpu,
            )
            or raw_hwaccel
            or []
        )
        raw_input = ffmpeg_input.input_args or self.ffmpeg.input_args
        input_args = get_ffmpeg_arg_list(
            parse_preset_input(raw_input, self.detect.fps) or raw_input
        )

        cmd = (
            [self.ffmpeg.ffmpeg_path]
            + global_args
            + (hwaccel_args if "detect" in ffmpeg_input.roles else [])
            + input_args
            + ["-i", escape_special_characters(ffmpeg_input.path)]
            + output_args
        )
        return [part for part in cmd if part != ""]
