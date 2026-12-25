from __future__ import annotations

import io
import json
import logging
import os
from collections.abc import Mapping
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from ruamel.yaml import YAML

from frigate.const import REGEX_JSON
from frigate.detectors import ModelConfig
from frigate.detectors.detector_config import DEFAULT_SCENE
from frigate.detectors.device import DeviceSpec
from frigate.plus import PlusApi
from frigate.util.config import (
    CURRENT_CONFIG_VERSION,
    StreamInfoRetriever,
    find_config_file,
    migrate_frigate_config,
)
from frigate.util.env import EnvVars, candidate_env_vars, reload_sources
from frigate.util.services import auto_detect_hwaccel

from .auth import AuthConfig
from .base import FrigateBaseModel
from .camera import CameraConfig, CameraLiveConfig
from .camera.audio import AudioConfig
from .camera.birdseye import BirdseyeConfig
from .camera.detect import DetectConfig
from .camera.ffmpeg import FfmpegConfig
from .camera.genai import GenAIConfig
from .camera.motion import MotionConfig
from .camera.notification import NotificationConfig
from .camera.objects import FilterConfig as FilterConfig
from .camera.objects import ObjectConfig
from .camera.record import RecordConfig
from .camera.review import ReviewConfig
from .camera.snapshots import SnapshotsConfig
from .camera.timestamp import TimestampStyleConfig
from .camera_group import CameraGroupConfig
from .classification import (
    AudioTranscriptionConfig,
    ClassificationConfig,
    FaceRecognitionConfig,
    LicensePlateRecognitionConfig,
    SemanticSearchConfig,
)
from .database import DatabaseConfig
from .logger import LoggerConfig
from .model_loader import (
    DEFAULT_MODEL as DEFAULT_MODEL,
)
from .model_loader import (
    DEFAULT_MODELS as DEFAULT_MODELS,
)
from .model_loader import (
    NEW_CONFIG_MODELS,
    default_models,
    load_models,
    resolve_camera_model,
)
from .mqtt import MqttConfig
from .network import NetworkingConfig
from .profile import ProfileDefinitionConfig
from .proxy import ProxyConfig
from .runtime import RuntimeFilterConfig as RuntimeFilterConfig
from .runtime import RuntimeMotionConfig as RuntimeMotionConfig
from .telemetry import TelemetryConfig
from .tls import TlsConfig
from .ui import UIConfig
from .validation import (
    DEFAULT_DETECT_DIMENSIONS as DEFAULT_DETECT_DIMENSIONS,
)
from .validation import (
    build_camera_config,
    build_inheritable_global_config,
    populate_audio_filters,
    validate_genai_configs,
    validate_post_cameras,
)

__all__ = ["FrigateConfig"]

logger = logging.getLogger(__name__)
yaml = YAML()


def _render_default_yaml(data: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = YAML()
    writer.indent(mapping=2, sequence=4, offset=2)
    writer.dump(data, buf)
    return buf.getvalue()


DEFAULT_CONFIG = f"""
mqtt:
  enabled: False

{_render_default_yaml({"models": NEW_CONFIG_MODELS})}
cameras: {{}}  # No cameras defined, UI wizard should be used
version: {CURRENT_CONFIG_VERSION}
"""

# Singleton probed by camera config setup and patched in tests.
stream_info_retriever = StreamInfoRetriever()


class RestreamConfig(BaseModel):
    model_config = ConfigDict(extra="allow")


class FrigateConfig(FrigateBaseModel):
    version: str | None = Field(
        default=None,
        title="Current config version",
        description="Numeric or string version of the active configuration to help detect migrations or format changes.",
    )
    safe_mode: bool = Field(
        default=False,
        title="Safe mode",
        description="When enabled, start Frigate in safe mode with reduced features for troubleshooting.",
    )

    # Fields that install global state should be defined first, so that their validators run first.
    environment_vars: EnvVars = Field(
        default_factory=dict,
        title="Environment variables",
        description="Key/value pairs of environment variables to set for the Frigate process in Home Assistant OS. Non-HAOS users must use Docker environment variable configuration instead.",
    )
    logger: LoggerConfig = Field(
        default_factory=LoggerConfig,
        title="Logging",
        description="Controls default log verbosity and per-component log level overrides.",
        validate_default=True,
    )

    # Global config
    auth: AuthConfig = Field(
        default_factory=AuthConfig,
        title="Authentication",
        description="Authentication and session-related settings including cookie and rate limit options.",
    )
    database: DatabaseConfig = Field(
        default_factory=DatabaseConfig,
        title="Database",
        description="Settings for the SQLite database used by Frigate to store tracked object and recording metadata.",
    )
    go2rtc: RestreamConfig = Field(
        default_factory=RestreamConfig,
        title="go2rtc",
        description="Settings for the integrated go2rtc restreaming service used for live stream relaying and translation.",
    )
    mqtt: MqttConfig = Field(
        title="MQTT",
        description="Settings for connecting and publishing telemetry, snapshots, and event details to an MQTT broker.",
    )
    notifications: NotificationConfig = Field(
        default_factory=NotificationConfig,
        title="Notifications",
        description="Settings to enable and control notifications for all cameras; can be overridden per-camera.",
    )
    networking: NetworkingConfig = Field(
        default_factory=NetworkingConfig,
        title="Networking",
        description="Network-related settings such as IPv6 enablement for Frigate endpoints.",
    )
    proxy: ProxyConfig = Field(
        default_factory=ProxyConfig,
        title="Proxy",
        description="Settings for integrating Frigate behind a reverse proxy that passes authenticated user headers.",
    )
    telemetry: TelemetryConfig = Field(
        default_factory=TelemetryConfig,
        title="Telemetry",
        description="System telemetry and stats options including GPU and network bandwidth monitoring.",
    )
    tls: TlsConfig = Field(
        default_factory=TlsConfig,
        title="TLS",
        description="TLS settings for Frigate's web endpoints (port 8971).",
    )
    ui: UIConfig = Field(
        default_factory=UIConfig,
        title="UI",
        description="User interface preferences such as timezone, time/date formatting, and units.",
    )

    # Detection model config
    models: list[ModelConfig] = Field(
        default_factory=default_models,
        title="Detection models",
        description="Object detection models and the hardware each one runs on. Cameras pick a model by matching their detect.scene against a model's scene, falling back to the 'default' model.",
    )

    # GenAI config (named provider configs: name -> GenAIConfig)
    genai: dict[str, GenAIConfig] = Field(
        default_factory=dict,
        title="Generative AI configuration",
        description="Settings for integrated generative AI providers used to generate object descriptions and review summaries.",
    )

    # Camera config
    cameras: dict[str, CameraConfig] = Field(title="Cameras", description="Cameras")
    audio: AudioConfig = Field(
        default_factory=AudioConfig,
        title="Audio detection",
        description="Settings for audio-based event detection for all cameras; can be overridden per-camera.",
    )
    birdseye: BirdseyeConfig = Field(
        default_factory=BirdseyeConfig,
        title="Birdseye",
        description="Settings for the Birdseye composite view that composes multiple camera feeds into a single layout.",
    )
    detect: DetectConfig = Field(
        default_factory=DetectConfig,
        title="Object Detection",
        description="Settings for the detection/detect role used to run object detection and initialize trackers.",
    )
    ffmpeg: FfmpegConfig = Field(
        default_factory=FfmpegConfig,
        title="FFmpeg",
        description="FFmpeg settings including binary path, args, hwaccel options, and per-role output args.",
    )
    live: CameraLiveConfig = Field(
        default_factory=CameraLiveConfig,
        title="Live playback",
        description="Settings to control the jsmpeg live stream resolution and quality. This does not affect restreamed cameras that use go2rtc for live view.",
    )
    motion: MotionConfig | None = Field(
        default=None,
        title="Motion detection",
        description="Default motion detection settings applied to cameras unless overridden per-camera.",
    )
    objects: ObjectConfig = Field(
        default_factory=ObjectConfig,
        title="Objects",
        description="Object tracking defaults including which labels to track and per-object filters.",
    )
    record: RecordConfig = Field(
        default_factory=RecordConfig,
        title="Recording",
        description="Recording and retention settings applied to cameras unless overridden per-camera.",
    )
    review: ReviewConfig = Field(
        default_factory=ReviewConfig,
        title="Review",
        description="Settings that control alerts, detections, and GenAI review summaries used by the UI and storage.",
    )
    snapshots: SnapshotsConfig = Field(
        default_factory=SnapshotsConfig,
        title="Snapshots",
        description="Settings for API-generated snapshots of tracked objects for all cameras; can be overridden per-camera.",
    )
    timestamp_style: TimestampStyleConfig = Field(
        default_factory=TimestampStyleConfig,
        title="Timestamp style",
        description="Styling options for in-feed timestamps applied to debug view and snapshots.",
    )

    # Classification Config
    audio_transcription: AudioTranscriptionConfig = Field(
        default_factory=AudioTranscriptionConfig,
        title="Audio transcription",
        description="Settings for live and speech audio transcription used for events and live captions.",
    )
    classification: ClassificationConfig = Field(
        default_factory=ClassificationConfig,
        title="Object classification",
        description="Settings for classification models used to refine object labels or state classification.",
    )
    semantic_search: SemanticSearchConfig = Field(
        default_factory=SemanticSearchConfig,
        title="Semantic Search",
        description="Settings for Semantic Search which builds and queries object embeddings to find similar items.",
    )
    face_recognition: FaceRecognitionConfig = Field(
        default_factory=FaceRecognitionConfig,
        title="Face recognition",
        description="Settings for face detection and recognition for all cameras; can be overridden per-camera.",
    )
    lpr: LicensePlateRecognitionConfig = Field(
        default_factory=LicensePlateRecognitionConfig,
        title="License Plate Recognition",
        description="License plate recognition settings including detection thresholds, formatting, and known plates.",
    )

    camera_groups: dict[str, CameraGroupConfig] = Field(
        default_factory=dict,
        title="Camera groups",
        description="Configuration for named camera groups used to organize cameras in the UI.",
    )

    profiles: dict[str, ProfileDefinitionConfig] = Field(
        default_factory=dict,
        title="Profiles",
        description="Named profile definitions with friendly names. Camera profiles must reference names defined here.",
    )

    active_profile: str | None = Field(
        default=None,
        title="Active profile",
        description="Currently active profile name. Runtime-only, not persisted in YAML.",
        exclude=True,
    )

    _plus_api: PlusApi
    _model_devices: dict[str, list[DeviceSpec]]
    _scene_models: dict[str, ModelConfig]
    _camera_models: dict[str, ModelConfig]
    _all_attributes: list[str]
    _all_attribute_logos: list[str]
    _all_attributes_map: dict[str, list[str]]
    _all_labels: set[str]

    @property
    def plus_api(self) -> PlusApi:
        return self._plus_api

    @property
    def all_attributes(self) -> list[str]:
        """Every attribute label across all configured models."""
        return self._all_attributes

    @property
    def all_attribute_logos(self) -> list[str]:
        """Every logo attribute label across all configured models."""
        return self._all_attribute_logos

    @property
    def all_attributes_map(self) -> dict[str, list[str]]:
        """Object label to attribute labels, merged across all configured models."""
        return self._all_attributes_map

    @property
    def all_labels(self) -> set[str]:
        """Every object label across all configured models."""
        return self._all_labels

    @property
    def primary_model(self) -> ModelConfig:
        """The model used when no specific camera is in play."""
        return next(
            (m for m in self.models if m.scene == DEFAULT_SCENE), self.models[0]
        )

    def _resolve_camera_model(self, name: str, scene: str) -> ModelConfig:
        return resolve_camera_model(self._scene_models, name, scene)

    def model_for_camera(self, camera_name: str) -> ModelConfig:
        """Get the detection model a camera runs on."""
        model = self._camera_models.get(camera_name)
        if model is None:
            camera = self.cameras.get(camera_name)
            scene = camera.detect.scene if camera is not None else DEFAULT_SCENE
            model = self._resolve_camera_model(camera_name, scene)
            self._camera_models[camera_name] = model
        return model

    def drop_camera_model(self, camera_name: str) -> None:
        """Forget the cached model for a camera removed at runtime."""
        self._camera_models.pop(camera_name, None)

    def devices_for_model(self, model: ModelConfig) -> list[DeviceSpec]:
        """Get the parsed hardware devices a model runs on."""
        return self._model_devices[model.scene]

    @model_validator(mode="after")
    def post_validation(self, info: ValidationInfo) -> Self:
        context_api = (
            info.context.get("plus_api") if isinstance(info.context, dict) else None
        )
        self._plus_api = context_api if context_api is not None else PlusApi()
        self.notifications.enabled_in_config = self.notifications.enabled

        default_role = (self.proxy.default_role or "").lower()
        if default_role != "none" and default_role not in {
            r.lower() for r in self.auth.roles
        }:
            logger.warning(
                "proxy.default_role '%s' is not a configured role, so proxy users without a matching role are denied",
                self.proxy.default_role,
            )

        validate_genai_configs(self)

        (
            self.models,
            self._model_devices,
            self._scene_models,
            self._all_attributes,
            self._all_attribute_logos,
            self._all_attributes_map,
            self._all_labels,
        ) = load_models(self.models, self.plus_api)

        for attribute in self.all_attributes:
            existing = self.objects.filters.get(attribute)
            if existing is None:
                self.objects.filters[attribute] = FilterConfig(min_score=0.7)
            elif "min_score" not in existing.model_fields_set:
                existing.min_score = 0.7

        if self.ffmpeg.hwaccel_args == "auto":
            self.ffmpeg.hwaccel_args = auto_detect_hwaccel()
        if self.record.export.hwaccel_args == "auto":
            self.record.export.hwaccel_args = self.ffmpeg.hwaccel_args

        populate_audio_filters(self.audio)

        base_global_config = build_inheritable_global_config(self)
        self._camera_models = {}
        for name, camera in self.cameras.items():
            self.cameras[name] = build_camera_config(
                self, name, camera, base_global_config, stream_info_retriever
            )

        validate_post_cameras(self)
        return self

    @field_validator("cameras")
    @classmethod
    def ensure_zones_and_cameras_have_different_names(cls, v: dict[str, CameraConfig]):
        for camera in v.values():
            for zone in camera.zones:
                if zone in v:
                    raise ValueError("Zones cannot share names with cameras")
        return v

    @classmethod
    def load(cls, **kwargs: Any) -> FrigateConfig:
        """Load the Frigate config file, run migrations, and parse the config."""
        config_path = find_config_file()
        new_config = not os.path.isfile(config_path)
        if new_config:
            logger.info("No config file found, saving default config")
        else:
            migrate_frigate_config(config_path)

        with open(config_path, "a+" if new_config else "r") as f:
            if new_config and f.tell() == 0:
                f.write(DEFAULT_CONFIG)
                logger.info(
                    "Created default config file, see the getting started docs for configuration: https://docs.frigate.video/guides/getting_started"
                )
            f.seek(0)
            return FrigateConfig.parse(f, **kwargs)

    @classmethod
    def parse(
        cls,
        config: Any,
        *,
        is_json: bool | None = None,
        safe_load: bool = False,
        **context: Any,
    ) -> FrigateConfig:
        reload_sources()

        if hasattr(config, "read"):
            fname = getattr(config, "name", None)
            config = config.read()
            if is_json is None and fname:
                ext = os.path.splitext(fname)[1]
                if ext in (".yaml", ".yml"):
                    is_json = False
                elif ext == ".json":
                    is_json = True

        if is_json is None:
            is_json = REGEX_JSON.match(config) is not None

        data = json.loads(config) if is_json else yaml.load(config)

        if safe_load:
            return cls.parse_object(
                {
                    "safe_mode": True,
                    "cameras": {},
                    "mqtt": {"enabled": False},
                    "auth": data.get("auth", {}),
                    "proxy": data.get("proxy", {}),
                    "database": data.get("database", {}),
                },
                **context,
            )
        return cls.parse_object(data, **context)

    @classmethod
    def parse_yaml(cls, config_yaml: Any, **context: Any) -> FrigateConfig:
        return cls.parse(config_yaml, is_json=False, **context)

    @classmethod
    def parse_object(
        cls, obj: Any, *, plus_api: PlusApi | None = None, install: bool = False
    ) -> FrigateConfig:
        context = {"plus_api": plus_api, "install": install}
        if install:
            return cls.model_validate(obj, context=context)

        env_vars = obj.get("environment_vars") if isinstance(obj, Mapping) else None
        with candidate_env_vars(env_vars):
            return cls.model_validate(obj, context=context)
