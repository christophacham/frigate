"""Mask configuration for motion and object masks."""

from typing import Any

from pydantic import Field, field_serializer

from ..base import FrigateBaseModel, format_friendly_name

__all__ = ["MotionMaskConfig", "ObjectMaskConfig"]


class _BaseMaskConfig(FrigateBaseModel):
    def get_formatted_name(self, mask_id: str) -> str:
        """Return friendly_name if set, otherwise a formatted mask ID."""
        return format_friendly_name(self.friendly_name, mask_id)  # type: ignore[attr-defined]

    @field_serializer("coordinates", when_used="json", check_fields=False)
    def serialize_coordinates(self, value: Any, info: Any) -> Any:
        return self.raw_coordinates if self.raw_coordinates else value  # type: ignore[attr-defined]

    @field_serializer("raw_coordinates", when_used="json", check_fields=False)
    def serialize_raw_coordinates(self, value: Any, info: Any) -> Any:
        return None


class MotionMaskConfig(_BaseMaskConfig):
    """Configuration for a single motion mask."""

    friendly_name: str | None = Field(
        default=None,
        title="Friendly name",
        description="A friendly name for this motion mask used in the Frigate UI",
    )
    enabled: bool = Field(
        default=True,
        title="Enabled",
        description="Enable or disable this motion mask",
    )
    coordinates: str | list[str] = Field(
        default="",
        title="Coordinates",
        description="Ordered x,y coordinates defining the motion mask polygon used to include/exclude areas.",
    )
    raw_coordinates: str | list[str] = ""
    enabled_in_config: bool | None = Field(
        default=None, title="Keep track of original state of motion mask."
    )


class ObjectMaskConfig(_BaseMaskConfig):
    """Configuration for a single object mask."""

    friendly_name: str | None = Field(
        default=None,
        title="Friendly name",
        description="A friendly name for this object mask used in the Frigate UI",
    )
    enabled: bool = Field(
        default=True,
        title="Enabled",
        description="Enable or disable this object mask",
    )
    coordinates: str | list[str] = Field(
        default="",
        title="Coordinates",
        description="Ordered x,y coordinates defining the object mask polygon used to include/exclude areas.",
    )
    raw_coordinates: str | list[str] = ""
    enabled_in_config: bool | None = Field(
        default=None, title="Keep track of original state of object mask."
    )
