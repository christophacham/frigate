"""Shared helpers for applying config and runtime state updates to the app."""

from fastapi import FastAPI

from frigate.config import FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateTopic,
)

SUB_COMMAND_FEATURES = {"motion_mask", "object_mask", "zone"}


def publish_camera_section_updates(
    app: FastAPI, config: FrigateConfig, update_type: CameraConfigUpdateEnum
) -> None:
    """Broadcast every camera's re-resolved value for a global section.

    Global sections are folded into each camera at parse time and the camera
    copies are what workers read, so send them rather than leave a worker to
    guess which cameras were inheriting.
    """
    for camera_name, camera_config in config.cameras.items():
        settings = getattr(camera_config, update_type.name, None)
        if settings is not None:
            app.config_publisher.publish_update(
                CameraConfigUpdateTopic(update_type, camera_name), settings
            )


def swap_runtime_config(app: FastAPI, config: FrigateConfig) -> None:
    """Point every long-lived collaborator at a newly parsed config object.

    Both /api/config/set and camera deletion re-parse yaml into a fresh
    FrigateConfig and must rebind the same set of references, or the API and
    the dispatcher drift onto different objects. Runtime toggle overrides are
    re-layered last so toggles a user changed at runtime stay intact.
    """
    app.frigate_config = config

    if app.replay_manager is not None:
        app.replay_manager.update_config(config)

    if app.config_holder is not None:
        app.config_holder.set(config)

    app.genai_manager.update_config(config)

    if app.profile_manager is not None:
        app.profile_manager.update_config(config)

    if app.stats_emitter is not None:
        app.stats_emitter.config = config
        app.stats_emitter.hardware_stats.set_config(config)

    if app.dispatcher is not None:
        app.dispatcher.config = config
        for comm in app.dispatcher.comms:
            comm.config = config
        # Workers still hold live toggle values, so only update config in-place.
        app.dispatcher.reapply_runtime_state_to_config()


def apply_camera_state(
    dispatcher,
    frigate_config: FrigateConfig,
    camera_name: str,
    feature: str,
    value: str,
    sub_command: str | None = None,
    *,
    allow_sub_commands: bool = True,
    camera_param_label: str = "camera_name",
    trailing_period: bool = False,
) -> tuple[bool, int, str | None]:
    """Validate and dispatch a camera feature state change via the dispatcher.

    Returns (success, status_code, error_message).
    """
    dot = "." if trailing_period else ""

    if feature == "profile":
        if camera_name != "*":
            return (
                False,
                400,
                f"Profile feature requires {camera_param_label}='*'{dot}",
            )
        dispatcher._receive("profile/set", value)
        return True, 200, None

    if feature not in dispatcher._camera_settings_handlers:
        return False, 400, f"Unknown feature: {feature}"

    if allow_sub_commands:
        if sub_command and feature not in SUB_COMMAND_FEATURES:
            return (
                False,
                400,
                f"Feature '{feature}' does not support sub-commands",
            )
        if not sub_command and feature in SUB_COMMAND_FEATURES:
            return (
                False,
                400,
                f"Feature '{feature}' requires a sub-command (e.g. mask or zone name)",
            )

    if camera_name == "*":
        cameras = list(frigate_config.cameras.keys())
    elif camera_name not in frigate_config.cameras:
        return False, 404, f"Camera '{camera_name}' not found{dot}"
    else:
        cameras = [camera_name]

    for cam in cameras:
        topic = (
            f"{cam}/{feature}/{sub_command}/set"
            if sub_command
            else f"{cam}/{feature}/set"
        )
        dispatcher._receive(topic, value)

    return True, 200, None
