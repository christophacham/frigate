"""Convenience classes for updating configurations dynamically."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

from frigate.comms.config_updater import ConfigPublisher, ConfigSubscriber
from frigate.config import CameraConfig, FrigateConfig


class CameraConfigUpdateEnum(str, Enum):
    """Supported camera config update types."""

    add = "add"  # for adding a camera
    audio = "audio"
    audio_transcription = "audio_transcription"
    autotracking = "autotracking"  # ptz autotracking only, without an onvif reinit
    birdseye = "birdseye"
    detect = "detect"
    enabled = "enabled"
    ffmpeg = "ffmpeg"
    live = "live"
    motion = "motion"  # includes motion and motion masks
    mqtt = "mqtt"
    notifications = "notifications"
    objects = "objects"
    object_genai = "object_genai"
    onvif = "onvif"
    record = "record"
    refresh = "refresh"  # signals the camera maintainer to recycle the camera process
    remove = "remove"  # for removing a camera
    review = "review"
    review_genai = "review_genai"
    semantic_search = "semantic_search"  # for semantic search triggers
    face_recognition = "face_recognition"
    lpr = "lpr"
    snapshots = "snapshots"
    timestamp_style = "timestamp_style"
    ui = "ui"
    zones = "zones"


# Direct CameraConfig attribute assignments; mqtt, ui, and refresh are intentional no-ops.
_DIRECT_UPDATE_ATTRS: frozenset[CameraConfigUpdateEnum] = frozenset(
    {
        CameraConfigUpdateEnum.audio,
        CameraConfigUpdateEnum.audio_transcription,
        CameraConfigUpdateEnum.birdseye,
        CameraConfigUpdateEnum.detect,
        CameraConfigUpdateEnum.enabled,
        CameraConfigUpdateEnum.face_recognition,
        CameraConfigUpdateEnum.live,
        CameraConfigUpdateEnum.lpr,
        CameraConfigUpdateEnum.motion,
        CameraConfigUpdateEnum.notifications,
        CameraConfigUpdateEnum.objects,
        CameraConfigUpdateEnum.onvif,
        CameraConfigUpdateEnum.review,
        CameraConfigUpdateEnum.semantic_search,
        CameraConfigUpdateEnum.snapshots,
        CameraConfigUpdateEnum.timestamp_style,
        CameraConfigUpdateEnum.zones,
    }
)

_NESTED_UPDATE_PATHS: dict[CameraConfigUpdateEnum, tuple[str, str]] = {
    CameraConfigUpdateEnum.object_genai: ("objects", "genai"),
    CameraConfigUpdateEnum.review_genai: ("review", "genai"),
    CameraConfigUpdateEnum.autotracking: ("onvif", "autotracking"),
}


@dataclass
class CameraConfigUpdateTopic:
    update_type: CameraConfigUpdateEnum
    camera: str

    @property
    def topic(self) -> str:
        return f"config/cameras/{self.camera}/{self.update_type.name}"


class CameraConfigUpdatePublisher:
    def __init__(self) -> None:
        self.publisher = ConfigPublisher()

    def publish_update(self, topic: CameraConfigUpdateTopic, config: Any) -> None:
        self.publisher.publish(topic.topic, config)

    def stop(self) -> None:
        self.publisher.stop()


class CameraConfigUpdateSubscriber:
    def __init__(
        self,
        config: FrigateConfig | None,
        camera_configs: dict[str, CameraConfig],
        topics: list[CameraConfigUpdateEnum],
    ) -> None:
        self.config = config
        self.camera_configs = camera_configs
        self.topics = topics

        base_topic = "config/cameras"
        is_global_subscriber = (
            CameraConfigUpdateEnum.add in self.topics
            or CameraConfigUpdateEnum.remove in self.topics
        )
        if not is_global_subscriber and len(self.camera_configs) == 1:
            base_topic += f"/{next(iter(self.camera_configs))}"

        self.subscriber = ConfigSubscriber(base_topic, exact=False)

    def __update_config(
        self, camera: str, update_type: CameraConfigUpdateEnum, updated_config: Any
    ) -> None:
        if update_type == CameraConfigUpdateEnum.add:
            assert self.config is not None
            self.camera_configs[camera] = self.config.cameras.setdefault(
                camera, updated_config
            )
            return
        if update_type == CameraConfigUpdateEnum.remove:
            assert self.config is not None
            self.config.cameras.pop(camera, None)
            self.config.drop_camera_model(camera)
            self.camera_configs.pop(camera, None)
            return

        config = self.camera_configs.get(camera)
        if not config:
            return

        if update_type in _DIRECT_UPDATE_ATTRS:
            setattr(config, update_type.name, updated_config)
        elif (nested := _NESTED_UPDATE_PATHS.get(update_type)) is not None:
            setattr(getattr(config, nested[0]), nested[1], updated_config)
        elif update_type == CameraConfigUpdateEnum.ffmpeg:
            config.ffmpeg = updated_config
            config.recreate_ffmpeg_cmds()
        elif update_type == CameraConfigUpdateEnum.record:
            recreate = (
                config.record.enabled_in_config != updated_config.enabled_in_config
                or config.record.sub.enabled != updated_config.sub.enabled
            )
            config.record = updated_config
            if recreate:
                config.recreate_ffmpeg_cmds()

    def check_for_updates(self) -> dict[str, list[str]]:
        updated_topics: dict[str, list[str]] = {}
        while True:
            update_topic, update_config = self.subscriber.check_for_update()
            if update_topic is None or update_config is None:
                break

            _, _, camera, raw_type = update_topic.split("/")
            update_type = CameraConfigUpdateEnum[raw_type]
            if update_type in self.topics:
                updated_topics.setdefault(update_type.name, []).append(camera)
                self.__update_config(camera, update_type, update_config)

        return updated_topics

    def stop(self) -> None:
        self.subscriber.stop()
