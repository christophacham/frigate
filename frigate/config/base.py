from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, field_serializer


def coerce_single_str_to_list(v: Any) -> Any:
    """Wrap a single non-comma string in a list for list-or-string config fields."""
    if isinstance(v, str) and "," not in v:
        return [v]
    return v


StrOrStrList = Annotated[str | list[str], BeforeValidator(coerce_single_str_to_list)]


def parse_float_str_list(
    v: Any, count: int, field_name: str, count_error: str | None = None
) -> list[str] | None:
    """Validate a comma-separated string or list of floats with exact length."""
    if v is None:
        return None
    if isinstance(v, str):
        values = [str(float(val)) for val in v.split(",")]
    elif isinstance(v, list):
        values = [str(float(val)) for val in v]
    else:
        raise ValueError(f"Invalid type for {field_name}")

    if len(values) != count:
        raise ValueError(
            count_error or f"{field_name} must have exactly {count} values"
        )
    return values


def format_friendly_name(friendly_name: str | None, fallback: str | None) -> str:
    """Return friendly_name if set, otherwise a title-cased version of fallback."""
    if friendly_name:
        return friendly_name
    return fallback.replace("_", " ").title() if fallback else ""


def coerce_enum_or_str(
    v: Any, enum_cls: type[Enum], *, default_when_empty: Enum | None = None
) -> Any:
    """Coerce a string to enum_cls when valid, falling back to the raw string."""
    if default_when_empty is not None and (
        v is None or (isinstance(v, str) and not v.strip())
    ):
        return default_when_empty
    if isinstance(v, str):
        try:
            return enum_cls(v)
        except ValueError:
            return v
    return v


class MaskSerializationMixin:
    """Shared JSON serializers that emit raw_mask in place of mask when present."""

    @field_serializer("mask", when_used="json", check_fields=False)
    def serialize_mask(self, value: Any, info: Any) -> Any:
        return self.raw_mask if self.raw_mask else value  # type: ignore[attr-defined]

    @field_serializer("raw_mask", when_used="json", check_fields=False)
    def serialize_raw_mask(self, value: Any, info: Any) -> Any:
        return None


class FrigateBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    def get_nested_object(self, path: str) -> Any:
        obj: Any = self
        for part in path.split("/"):
            if part == "config":
                continue
            if isinstance(obj, BaseModel):
                obj = getattr(obj, part, None)
            elif isinstance(obj, dict):
                obj = obj.get(part)
            else:
                return None
            if obj is None:
                return None
        return obj
