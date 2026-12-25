# this uses the base model because the color is an extra attribute
import logging

import numpy as np
from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from ..base import StrOrStrList, format_friendly_name, parse_float_str_list
from .objects import FilterConfig

__all__ = ["ZoneConfig"]

logger = logging.getLogger(__name__)


class ZoneConfig(BaseModel):
    friendly_name: str | None = Field(
        None,
        title="Zone name",
        description="A user-friendly name for the zone, displayed in the Frigate UI. If not set, a formatted version of the zone name will be used.",
    )
    enabled: bool = Field(
        default=True,
        title="Enabled",
        description="Enable or disable this zone. Disabled zones are ignored at runtime.",
    )
    enabled_in_config: bool | None = Field(
        default=None, title="Keep track of original state of zone."
    )
    filters: dict[str, FilterConfig] = Field(
        default_factory=dict,
        title="Zone filters",
        description="Filters to apply to objects within this zone. Used to reduce false positives or restrict which objects are considered present in the zone.",
    )
    coordinates: str | list[str] = Field(
        title="Coordinates",
        description="Polygon coordinates that define the zone area. Can be a comma-separated string or a list of coordinate strings. Coordinates should be relative (0-1) or absolute (legacy).",
    )
    distances: str | list[str] | None = Field(
        default_factory=list,
        title="Real-world distances",
        description="Optional real-world distances for each side of the zone quadrilateral, used for speed or distance calculations. Must have exactly 4 values if set.",
    )
    inertia: int = Field(
        default=3,
        title="Inertia frames",
        gt=0,
        description="Number of consecutive frames an object must be detected in the zone before it is considered present. Helps filter out transient detections.",
    )
    loitering_time: int = Field(
        default=0,
        ge=0,
        title="Loitering seconds",
        description="Number of seconds an object must remain in the zone to be considered as loitering. Set to 0 to disable loitering detection.",
    )
    speed_threshold: float | None = Field(
        default=None,
        ge=0.1,
        title="Minimum speed",
        description="Minimum speed (in real-world units if distances are set) required for an object to be considered present in the zone. Used for speed-based zone triggers.",
    )
    objects: StrOrStrList = Field(
        default_factory=list,
        title="Trigger objects",
        description="List of object types (from labelmap) that can trigger this zone. Can be a string or a list of strings. If empty, all objects are considered.",
    )
    _color: tuple[int, int, int] | None = PrivateAttr()
    _contour: np.ndarray = PrivateAttr()

    @property
    def color(self) -> tuple[int, int, int]:
        return self._color

    @property
    def contour(self) -> np.ndarray:
        return self._contour

    def get_formatted_name(self, zone_name: str) -> str:
        """Return friendly_name if set, otherwise a formatted zone name."""
        return format_friendly_name(self.friendly_name, zone_name)

    @field_validator("distances", mode="before")
    @classmethod
    def validate_distances(cls, v):
        return parse_float_str_list(v, 4, "distances")

    @model_validator(mode="after")
    def check_loitering_time_constraints(self):
        if self.loitering_time > 0 and (
            self.speed_threshold is not None or len(self.distances) > 0
        ):
            logger.warning(
                "loitering_time should not be set on a zone if speed_threshold or distances is set."
            )
        return self

    def __init__(self, **config):
        super().__init__(**config)
        self._color = config.get("color", (0, 0, 0))
        self._contour = config.get("contour", np.array([]))

    def generate_contour(self, frame_shape: tuple[int, int]) -> None:
        coordinates = self.coordinates
        if isinstance(coordinates, list):
            pairs = [tuple(p.split(",")[:2]) for p in coordinates]
        elif isinstance(coordinates, str):
            pts = coordinates.split(",")
            pairs = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
        else:
            self._contour = np.array([])
            return

        h, w = frame_shape
        try:
            explicit = any(float(c) > 1.0 for pair in pairs for c in pair)
            self._contour = np.array(
                [
                    [int(x), int(y)]
                    if explicit
                    else [int(float(x) * w), int(float(y) * h)]
                    for x, y in pairs
                ]
            )
        except ValueError:
            raise ValueError(
                f"Invalid coordinates found in configuration file. Coordinates must be relative (between 0-1): {coordinates}"
            ) from None

        if explicit:
            self.coordinates = ",".join(
                f"{round(int(x) / w, 3)},{round(int(y) / h, 3)}" for x, y in pairs
            )
