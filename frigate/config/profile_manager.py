"""Profile manager for activating/deactivating named config profiles."""

import copy
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from frigate.config.camera.birdseye import birdseye_modes_to_mqtt_payload
from frigate.config.camera.profile import CameraProfileConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdatePublisher,
    CameraConfigUpdateTopic,
)
from frigate.config.camera.zone import ZoneConfig
from frigate.const import CONFIG_DIR
from frigate.util.builtin import deep_merge
from frigate.util.config import apply_section_update

logger = logging.getLogger(__name__)

PROFILE_SECTION_UPDATES: dict[str, CameraConfigUpdateEnum] = {
    name: CameraConfigUpdateEnum[name]
    for name in CameraProfileConfig.model_fields
    if name != "enabled"
}
_NON_ZONE_SECTIONS = tuple(s for s in PROFILE_SECTION_UPDATES if s != "zones")


def _on_off(fn: Callable[[Any], bool]) -> Callable[[Any], str]:
    return lambda c: "ON" if fn(c) else "OFF"


SECTION_STATE_TOPICS: dict[str, list[tuple[str, Callable[[Any], Any]]]] = {
    "enabled": [("enabled", _on_off(lambda c: c.enabled))],
    "audio": [("audio", _on_off(lambda c: c.audio.enabled))],
    "birdseye": [
        ("birdseye", _on_off(lambda c: c.birdseye.enabled)),
        (
            "birdseye_modes",
            lambda c: (
                birdseye_modes_to_mqtt_payload(c.birdseye.modes)
                if c.birdseye.enabled
                else "OFF"
            ),
        ),
    ],
    "detect": [("detect", _on_off(lambda c: c.detect.enabled))],
    "motion": [
        ("motion", _on_off(lambda c: c.motion.enabled)),
        ("improve_contrast", _on_off(lambda c: c.motion.improve_contrast)),
        ("motion_threshold", lambda c: c.motion.threshold),
        ("motion_contour_area", lambda c: c.motion.contour_area),
    ],
    "notifications": [("notifications", _on_off(lambda c: c.notifications.enabled))],
    "objects": [("object_descriptions", _on_off(lambda c: c.objects.genai.enabled))],
    "record": [("recordings", _on_off(lambda c: c.record.enabled))],
    "review": [
        ("review_alerts", _on_off(lambda c: c.review.alerts.enabled)),
        ("review_detections", _on_off(lambda c: c.review.detections.enabled)),
        ("review_descriptions", _on_off(lambda c: c.review.genai.enabled)),
    ],
    "snapshots": [("snapshots", _on_off(lambda c: c.snapshots.enabled))],
}

PERSISTENCE_FILE = Path(CONFIG_DIR) / ".profiles"


@dataclass
class _CameraSnapshot:
    enabled: bool
    zones: dict[str, ZoneConfig]
    sections: dict[str, dict[str, Any]] = field(default_factory=dict)
    api_sections: dict[str, dict[str, Any]] = field(default_factory=dict)


class ProfileManager:
    """Manages profile activation, persistence, and config application."""

    def __init__(
        self,
        config: Any,
        config_updater: CameraConfigUpdatePublisher,
        dispatcher: Any = None,
    ) -> None:
        self.config = config
        self.config_updater = config_updater
        self.dispatcher = dispatcher
        self._snapshots: dict[str, _CameraSnapshot] = {}
        self._snapshot_base_configs()

    def _snapshot_base_configs(self) -> None:
        self._snapshots.clear()
        for cam_name, cam in self.config.cameras.items():
            snap = _CameraSnapshot(cam.enabled, copy.deepcopy(cam.zones))
            for section in PROFILE_SECTION_UPDATES:
                val = getattr(cam, section, None)
                if val is None:
                    continue
                if section == "zones":
                    snap.api_sections[section] = {
                        n: {
                            **z.model_dump(
                                mode="json", warnings="none", exclude_none=True
                            ),
                            "color": z.color,
                        }
                        for n, z in val.items()
                    }
                else:
                    snap.sections[section] = val.model_dump()
                    snap.api_sections[section] = val.model_dump(
                        mode="json", warnings="none", exclude_none=True
                    )
            self._snapshots[cam_name] = snap

    def update_config(self, new_config: Any) -> None:
        """Re-snapshot base configs and re-apply any active profile after config/set."""
        active = self.config.active_profile
        self.config = new_config
        self._snapshot_base_configs()
        if active is not None:
            if active in self.config.profiles:
                self._apply_profile_overrides(active, {})
                self.config.active_profile = active
            else:
                self.config.active_profile = None
                self._persist_active_profile(None)

    def _apply_to_config(
        self, profile_name: str | None
    ) -> tuple[dict[str, set[str]], str | None]:
        if profile_name is not None and profile_name not in self.config.profiles:
            return (
                {},
                f"Profile '{profile_name}' is not defined in the profiles section",
            )
        changed: dict[str, set[str]] = {}
        self._reset_to_base(changed)
        if profile_name is not None:
            if err := self._apply_profile_overrides(profile_name, changed):
                return changed, err
        return changed, None

    def apply_profile_to_config(self, profile_name: str | None) -> str | None:
        """Apply a profile to the in-memory config without publishing."""
        return self._apply_to_config(profile_name)[1]

    def _persisted_profile_to_restore(self) -> str | None:
        persisted = self.load_persisted_profile()
        if persisted and any(
            persisted in cam.profiles for cam in self.config.cameras.values()
        ):
            return persisted
        return None

    def restore_persisted_profile_to_config(self) -> None:
        """Restore the persisted profile into the config before workers start."""
        if persisted := self._persisted_profile_to_restore():
            if err := self.apply_profile_to_config(persisted):
                logger.error(
                    "Failed to apply persisted profile '%s': %s", persisted, err
                )

    def restore_persisted_profile(self) -> None:
        """Re-activate and broadcast the persisted profile once subscribers connect."""
        if persisted := self._persisted_profile_to_restore():
            logger.info("Restoring persisted profile '%s'", persisted)
            self.activate_profile(persisted, clear_runtime_overrides=False)

    def activate_profile(
        self, profile_name: str | None, clear_runtime_overrides: bool = True
    ) -> str | None:
        """Activate a profile by name, or deactivate if None."""
        changed, err = self._apply_to_config(profile_name)
        if err:
            return err
        self._publish_updates(changed)
        self.config.active_profile = profile_name
        self._persist_active_profile(profile_name)
        if clear_runtime_overrides and self.dispatcher is not None:
            self.dispatcher.clear_runtime_state()
        logger.info(
            "Profile %s",
            f"'{profile_name}' activated" if profile_name else "deactivated",
        )
        return None

    def _reset_to_base(self, changed: dict[str, set[str]]) -> None:
        for cam_name, cam in self.config.cameras.items():
            if (snap := self._snapshots.get(cam_name)) is None:
                continue
            if cam.enabled != snap.enabled:
                cam.enabled = snap.enabled
                changed.setdefault(cam_name, set()).add("enabled")
            cam.zones = copy.deepcopy(snap.zones)
            changed.setdefault(cam_name, set()).add("zones")
            for section in _NON_ZONE_SECTIONS:
                if (base_data := snap.sections.get(section)) is None:
                    continue
                if err := apply_section_update(cam, section, base_data):
                    logger.error(
                        "Failed to reset section '%s' on camera '%s': %s",
                        section,
                        cam_name,
                        err,
                    )
                else:
                    changed.setdefault(cam_name, set()).add(section)

    def _apply_profile_overrides(
        self, profile_name: str, changed: dict[str, set[str]]
    ) -> str | None:
        for cam_name, cam in self.config.cameras.items():
            if (profile := cam.profiles.get(profile_name)) is None:
                continue
            snap = self._snapshots.get(cam_name)
            if profile.enabled is not None and cam.enabled != profile.enabled:
                cam.enabled = profile.enabled
                changed.setdefault(cam_name, set()).add("enabled")
            if profile.zones is not None:
                base_zones = snap.zones if snap else {}
                merged_zones = {**copy.deepcopy(base_zones), **profile.zones}
                for name, zone in merged_zones.items():
                    if zone.contour.size == 0:
                        zone.generate_contour(cam.frame_shape)
                    if zone.color == (0, 0, 0) and name in base_zones:
                        zone._color = base_zones[name].color
                cam.zones = merged_zones
                changed.setdefault(cam_name, set()).add("zones")

            base_sections = snap.sections if snap else {}
            for section in _NON_ZONE_SECTIONS:
                psec = getattr(profile, section, None)
                if psec is None or not (
                    overrides := psec.model_dump(exclude_unset=True)
                ):
                    continue
                if err := apply_section_update(
                    cam, section, deep_merge(overrides, base_sections.get(section, {}))
                ):
                    return (
                        f"Failed to apply profile '{profile_name}' section "
                        f"'{section}' on camera '{cam_name}': {err}"
                    )
                changed.setdefault(cam_name, set()).add(section)
        return None

    def _publish_updates(self, changed: dict[str, set[str]]) -> None:
        for cam_name, sections in changed.items():
            if (cam := self.config.cameras.get(cam_name)) is None:
                continue
            for section in sections:
                update_enum = (
                    CameraConfigUpdateEnum.enabled
                    if section == "enabled"
                    else PROFILE_SECTION_UPDATES.get(section)
                )
                if update_enum is None:
                    continue
                if (value := getattr(cam, section, None)) is not None:
                    self.config_updater.publish_update(
                        CameraConfigUpdateTopic(update_enum, cam_name), value
                    )
                if self.dispatcher is not None:
                    for suffix, get_payload in SECTION_STATE_TOPICS.get(section, ()):
                        self.dispatcher.publish(
                            f"{cam_name}/{suffix}/state",
                            get_payload(cam),
                            retain=True,
                        )

    def _persist_active_profile(self, profile_name: str | None) -> None:
        try:
            data = self._load_persisted_data()
            data["active"] = profile_name
            if profile_name is not None:
                data.setdefault("last_activated", {})[profile_name] = datetime.now(
                    UTC
                ).timestamp()
            PERSISTENCE_FILE.write_text(json.dumps(data))
        except OSError:
            logger.exception("Failed to persist active profile")

    @staticmethod
    def _load_persisted_data() -> dict[str, Any]:
        try:
            if PERSISTENCE_FILE.exists() and (
                raw := PERSISTENCE_FILE.read_text().strip()
            ):
                return json.loads(raw)
        except (OSError, json.JSONDecodeError):
            logger.exception("Failed to load persisted profile data")
        return {"active": None, "last_activated": {}}

    @staticmethod
    def load_persisted_profile() -> str | None:
        return ProfileManager._load_persisted_data().get("active") or None

    def get_base_configs_for_api(self, camera_name: str) -> dict[str, dict]:
        snap = self._snapshots.get(camera_name)
        return snap.api_sections if snap else {}

    def get_available_profiles(self) -> list[dict[str, str]]:
        return [
            {"name": name, "friendly_name": defn.friendly_name}
            for name, defn in sorted(self.config.profiles.items())
        ]

    def get_profile_info(self) -> dict[str, Any]:
        return {
            "profiles": self.get_available_profiles(),
            "active_profile": self.config.active_profile,
            "last_activated": self._load_persisted_data().get("last_activated", {}),
        }
