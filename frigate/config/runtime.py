"""Runtime config models with rasterized numpy masks and rebuild helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import ConfigDict, Field

from frigate.util.config import convert_area_to_pixels, get_relative_coordinates
from frigate.util.image import create_mask

from .camera.mask import ObjectMaskConfig
from .camera.motion import MotionConfig
from .camera.objects import FilterConfig, ObjectConfig

if TYPE_CHECKING:
    from .camera.zone import ZoneConfig


def _prepare_runtime_masks(
    config: dict[str, Any], frame_shape: tuple[int, int]
) -> None:
    """Normalize any dict-valued `mask` entry in place and mirror it to `raw_mask`."""
    original = config.get("mask")
    if not isinstance(original, dict):
        return
    processed: dict[str, Any] = {}
    for mask_id, cfg in original.items():
        if hasattr(cfg, "model_dump"):
            mask_dict = cfg.model_dump()
        elif isinstance(cfg, dict):
            mask_dict = cfg.copy()
        else:
            processed[mask_id] = cfg
            continue
        coords = mask_dict.get("coordinates", "")
        rel = get_relative_coordinates(coords, frame_shape) or coords
        mask_dict["raw_coordinates"] = mask_dict["coordinates"] = rel
        processed[mask_id] = mask_dict
    config["mask"] = config["raw_mask"] = processed


def _rasterize_enabled_masks(
    masks: Mapping[str, Any], frame_shape: tuple[int, int]
) -> np.ndarray | None:
    """Rasterize enabled mask polygons onto frame_shape, or return None."""
    coords: list[str] = []
    for cfg in masks.values():
        if cfg and cfg.enabled and cfg.coordinates:
            if isinstance(cfg.coordinates, list):
                coords.extend(cfg.coordinates)
            else:
                coords.append(cfg.coordinates)
    return create_mask(frame_shape, coords) if coords else None


class RuntimeMotionConfig(MotionConfig):
    """Runtime version of MotionConfig with rasterized masks."""

    rasterized_mask: np.ndarray = Field(default=None, exclude=True)
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="ignore")

    def __init__(self, **config: Any) -> None:
        frame_shape = config.get("frame_shape", (1, 1))
        _prepare_runtime_masks(config, frame_shape)
        super().__init__(**config)
        rasterized = _rasterize_enabled_masks(self.mask, frame_shape)
        self.rasterized_mask = (
            rasterized
            if rasterized is not None
            else np.full(frame_shape, 255, np.uint8)
        )


class RuntimeFilterConfig(FilterConfig):
    """Runtime version of FilterConfig with rasterized masks."""

    rasterized_mask: np.ndarray | None = Field(default=None, exclude=True)
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="ignore")

    def __init__(self, **config: Any) -> None:
        frame_shape = config.get("frame_shape", (1, 1))
        _prepare_runtime_masks(config, frame_shape)
        for key in ("min_area", "max_area"):
            if key in config:
                config[key] = convert_area_to_pixels(config[key], frame_shape)
        super().__init__(**config)
        self.rasterized_mask = _rasterize_enabled_masks(self.mask, frame_shape)


def normalize_global_object_masks(
    objects: ObjectConfig, frame_shape: tuple[int, int], camera_name: str
) -> None:
    """Normalize camera-level object masks in place and mirror to raw_mask."""
    if not objects.mask:
        return
    processed: dict[str, ObjectMaskConfig | None] = {}
    for mask_id, cfg in objects.mask.items():
        if cfg:
            rel = (
                get_relative_coordinates(
                    cfg.coordinates, frame_shape, camera_name=camera_name
                )
                or cfg.coordinates
            )
            processed[mask_id] = ObjectMaskConfig(
                friendly_name=cfg.friendly_name,
                enabled=cfg.enabled,
                coordinates=rel,
                raw_coordinates=rel,
                enabled_in_config=cfg.enabled,
            )
        else:
            processed[mask_id] = cfg
    objects.mask = objects.raw_mask = processed


def rebuild_object_filters(
    objects: ObjectConfig,
    frame_shape: tuple[int, int],
    *,
    set_enabled_in_config: bool = False,
) -> None:
    """Merge global object masks into each filter and rebuild RuntimeFilterConfig."""
    global_masks = {f"global_{k}": v for k, v in (objects.mask or {}).items()}
    for obj_name, filt in objects.filters.items():
        if set_enabled_in_config:
            for cfg in filt.mask.values():
                if cfg:
                    cfg.enabled_in_config = cfg.enabled
        objects.filters[obj_name] = RuntimeFilterConfig(
            frame_shape=frame_shape,
            mask={**filt.mask, **global_masks},
            **filt.model_dump(exclude_unset=True, exclude={"mask", "raw_mask"}),
        )


def rebuild_motion_config(
    motion: MotionConfig | None,
    frame_shape: tuple[int, int],
    *,
    set_enabled_in_config: bool = False,
) -> RuntimeMotionConfig:
    """Convert MotionConfig (or None) into RuntimeMotionConfig."""
    if motion is None:
        return RuntimeMotionConfig(frame_shape=frame_shape)
    if set_enabled_in_config:
        motion.enabled_in_config = motion.enabled
        for cfg in motion.mask.values():
            if cfg:
                cfg.enabled_in_config = cfg.enabled
    return RuntimeMotionConfig(
        frame_shape=frame_shape, **motion.model_dump(exclude_unset=True)
    )


def rebuild_zones(
    zones: dict[str, ZoneConfig],
    frame_shape: tuple[int, int],
    *,
    set_enabled_in_config: bool = False,
) -> None:
    """Rebuild per-zone RuntimeFilterConfig instances and polygon contours."""
    for zone in zones.values():
        for obj_name, fcfg in zone.filters.items():
            zone.filters[obj_name] = RuntimeFilterConfig(
                frame_shape=frame_shape, **fcfg.model_dump(exclude_unset=True)
            )
        zone.generate_contour(frame_shape)
        if set_enabled_in_config:
            zone.enabled_in_config = zone.enabled
