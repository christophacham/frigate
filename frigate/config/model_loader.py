"""Detection model defaults, loading, deduplication, and scene resolution."""

from __future__ import annotations

import logging
import os

from frigate.detectors import ModelConfig
from frigate.detectors.detector_config import DEFAULT_SCENE
from frigate.detectors.device import DeviceParseError, DeviceSpec, parse_device
from frigate.plus import PlusApi
from frigate.util.runtime_deps import sha256_of

logger = logging.getLogger("frigate.config.config")

DEFAULT_MODELS = [{"devices": ["cpu"]}]
DEFAULT_MODEL = {
    "width": 300,
    "height": 300,
    "input_tensor": "nhwc",
    "input_pixel_format": "bgr",
    "path": "/openvino-model/ssdlite_mobilenet_v2.xml",
    "labelmap_path": "/openvino-model/coco_91cl_bkgr.txt",
}
NEW_CONFIG_MODELS = [{"devices": ["openvino:CPU"], **DEFAULT_MODEL}]


def default_models() -> list[ModelConfig]:
    return [ModelConfig.model_validate(model) for model in DEFAULT_MODELS]


def load_model(model: ModelConfig, detector: str, plus_api: PlusApi) -> ModelConfig:
    """Apply detector defaults to a model and load its weights and labels."""
    cfg = model.model_dump(exclude_unset=True, warnings="none")
    if "path" not in cfg:
        if detector == "cpu" or detector.endswith("_tfl"):
            cfg["path"] = "/cpu_model.tflite"
        elif detector == "edgetpu":
            cfg["path"] = "/edgetpu_model.tflite"
        elif detector == "openvino":
            for k, v in DEFAULT_MODEL.items():
                cfg.setdefault(k, v)
    loaded = ModelConfig.model_validate(cfg)
    loaded.check_and_load_plus_model(plus_api, detector)
    loaded.compute_model_hash()
    return loaded


def _consolidate_duplicate_models(
    models: list[ModelConfig],
    model_devices: dict[str, list[DeviceSpec]],
    scene_models: dict[str, ModelConfig],
) -> list[ModelConfig]:
    kept: list[ModelConfig] = []
    hashes: dict[str, str | None] = {}

    def file_hash(path: str) -> str | None:
        if path not in hashes:
            hashes[path] = sha256_of(path) if os.path.isfile(path) else None
        return hashes[path]

    def same_model(a: ModelConfig, b: ModelConfig) -> bool:
        if (
            model_devices[a.scene][0].detector != model_devices[b.scene][0].detector
            or not a.path
            or not b.path
        ):
            return False
        if os.path.realpath(a.path) == os.path.realpath(b.path):
            return True
        a_hash = file_hash(a.path)
        return a_hash is not None and a_hash == file_hash(b.path)

    for model in models:
        original = next((o for o in kept if same_model(o, model)), None)
        if original is None:
            kept.append(model)
            continue
        if model.scene == DEFAULT_SCENE:
            kept[kept.index(original)] = model
            original, model = model, original
        logger.warning(
            "Models '%s' and '%s' use the same model file, so they have been combined into the '%s' model. Defining one model under several scenes to assign detectors to specific cameras is slower and less efficient than letting every detector serve every camera. Remove the '%s' model and list its devices under the '%s' model instead",
            original.scene,
            model.scene,
            original.scene,
            model.scene,
            original.scene,
        )
        original.devices = [*original.devices, *model.devices]
        model_devices[original.scene] = [
            *model_devices[original.scene],
            *model_devices.pop(model.scene),
        ]
        scene_models[model.scene] = original
        for scene, target in scene_models.items():
            if target is model:
                scene_models[scene] = original
    return kept


def load_models(
    models: list[ModelConfig], plus_api: PlusApi
) -> tuple[
    list[ModelConfig],
    dict[str, list[DeviceSpec]],
    dict[str, ModelConfig],
    list[str],
    list[str],
    dict[str, list[str]],
    set[str],
]:
    """Validate, load, deduplicate models and aggregate label/attribute metadata."""
    if not models:
        raise ValueError("At least one model must be configured under models")

    model_devices: dict[str, list[DeviceSpec]] = {}
    claimed: dict[str, str] = {}
    loaded_models: list[ModelConfig] = []

    for model in models:
        scene = model.scene
        if scene in model_devices:
            raise ValueError(
                f"Multiple models are configured with a scene of '{scene}'. Each model must use a different scene."
            )
        if not model.devices:
            raise ValueError(
                f"Model '{scene}' must list at least one entry under devices."
            )
        try:
            devices = [parse_device(d) for d in model.devices]
        except DeviceParseError as err:
            raise ValueError(f"Model '{scene}' has an invalid device: {err}") from err

        detectors = {d.detector for d in devices}
        if len(detectors) > 1:
            raise ValueError(
                f"Model '{scene}' mixes the {', '.join(sorted(detectors))} detectors. All of a model's devices must use the same detector."
            )
        for device in devices:
            if device.raw in claimed and not device.shareable:
                other = claimed[device.raw]
                where = (
                    f"twice by model '{scene}'"
                    if other == scene
                    else f"by both the '{other}' and '{scene}' models"
                )
                raise ValueError(
                    f"Device '{device.raw}' is used {where}, but it can only run one detection process."
                )
            claimed[device.raw] = scene

        loaded_models.append(load_model(model, devices[0].detector, plus_api))
        model_devices[scene] = devices

    scene_models = {m.scene: m for m in loaded_models}
    consolidated = _consolidate_duplicate_models(
        loaded_models, model_devices, scene_models
    )

    attrs: set[str] = set()
    logos: set[str] = set()
    attrs_map: dict[str, set[str]] = {}
    labels: set[str] = set()
    for m in consolidated:
        attrs.update(m.all_attributes)
        logos.update(m.all_attribute_logos)
        labels.update(m.merged_labelmap.values())
        for label, label_attrs in m.attributes_map.items():
            attrs_map.setdefault(label, set()).update(label_attrs)

    return (
        consolidated,
        model_devices,
        scene_models,
        sorted(attrs),
        sorted(logos),
        {k: sorted(v) for k, v in sorted(attrs_map.items())},
        labels,
    )


def resolve_camera_model(
    scene_models: dict[str, ModelConfig], name: str, scene: str
) -> ModelConfig:
    """Resolve the model for a camera's scene, falling back to DEFAULT_SCENE."""
    if (model := scene_models.get(scene)) is not None:
        return model
    if (default := scene_models.get(DEFAULT_SCENE)) is None:
        raise ValueError(
            f"Camera '{name}' has a detect scene of '{scene}', but no model is configured for that scene or for '{DEFAULT_SCENE}'."
        )
    logger.warning(
        "Camera '%s' has a detect scene of '%s', but no model is configured for that scene, so the '%s' model is used",
        name,
        scene,
        DEFAULT_SCENE,
    )
    return default
