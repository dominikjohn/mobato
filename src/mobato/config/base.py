"""Base classes for mobato's configuration objects.

A run is described by frozen dataclasses that round-trip to plain dicts, and
so to YAML or JSON. `validate()` checks consistency at construction;
`check_complete()` checks that required fields are set before a run starts,
so a config can be built up section by section.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T", bound="ConfigBase")


class ConfigError(ValueError):
    """Raised when a configuration is invalid; carries the field's dotted path."""

    def __init__(self, message: str, field: str | None = None):
        self.field = field
        super().__init__(f"{field}: {message}" if field else message)


def _is_config(tp: Any) -> bool:
    return isinstance(tp, type) and issubclass(tp, ConfigBase)


def _unwrap_optional(hint: Any) -> tuple[Any, bool]:
    """Reduce `X | None` to `(X, True)`; anything else to `(hint, False)`."""
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
        return typing.Union[tuple(args)], True  # type: ignore[return-value]
    return hint, False


def _to_value(value: Any) -> Any:
    """Convert a config field value into something YAML/JSON can hold."""
    if isinstance(value, ConfigBase):
        return value.to_dict()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_value(v) for v in value]
    if isinstance(value, list):
        return [_to_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_value(v) for k, v in value.items()}
    return value


def _from_value(hint: Any, value: Any, field: str) -> Any:
    """Rebuild a typed config field from a plain YAML/JSON value."""
    hint, optional = _unwrap_optional(hint)
    if value is None:
        if not optional:
            # validate() reports it in context.
            return None
        return None

    if _is_config(hint):
        if not isinstance(value, dict):
            raise ConfigError(f"expected a mapping, got {type(value).__name__}", field)
        return hint.from_dict(value)

    origin = typing.get_origin(hint)
    args = typing.get_args(hint)

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"expected a sequence, got {type(value).__name__}", field)
        # tuple[X, ...] is homogeneous and variable length; anything else is fixed.
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_from_value(args[0], v, field) for v in value)
        if args and len(args) != len(value):
            raise ConfigError(f"expected {len(args)} items, got {len(value)}", field)
        return tuple(_from_value(a, v, field) for a, v in zip(args, value))

    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"expected a sequence, got {type(value).__name__}", field)
        inner = args[0] if args else Any
        return [_from_value(inner, v, field) for v in value]

    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"expected a mapping, got {type(value).__name__}", field)
        return dict(value)

    if typing.get_origin(hint) is typing.Literal:
        if value not in args:
            allowed = ", ".join(repr(a) for a in args)
            raise ConfigError(f"expected one of {allowed}, got {value!r}", field)
        return value

    if hint is Path:
        return Path(value)
    if hint is bool:
        # Accept "true"/"false" strings, e.g. from the command line.
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "yes", "1"):
                return True
            if lowered in ("false", "no", "0"):
                return False
            raise ConfigError(f"expected a boolean, got {value!r}", field)
        return bool(value)
    if hint is int and not isinstance(value, bool):
        return int(value)
    if hint is float:
        return float(value)
    if hint is str:
        return str(value)
    return value


def _coerce(hint: Any, value: Any) -> Any:
    """Convert obvious equivalents, e.g. `str` to `Path` and lists to tuples."""
    hint, _ = _unwrap_optional(hint)
    if value is None:
        return None
    if hint is Path and isinstance(value, str):
        return Path(value)
    if _is_config(hint) and isinstance(value, dict):
        return hint.from_dict(value)
    if typing.get_origin(hint) is tuple and isinstance(value, list):
        return tuple(value)
    return value


@dataclasses.dataclass(frozen=True)
class ConfigBase:
    """Base for every config section.

    `validate()` runs at construction and checks consistency (an inverted ROI,
    an even window). `check_complete()` runs before a run and checks that
    required fields are set.
    """

    def __post_init__(self) -> None:
        hints = typing.get_type_hints(type(self))
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            coerced = _coerce(hints[field.name], value)
            if coerced is not value:
                object.__setattr__(self, field.name, coerced)
        self.validate()

    def validate(self) -> None:
        """Check invariants the type system cannot express. Override as needed."""

    def missing(self) -> list[str]:
        """Dotted names of required fields that are not filled in.

        Override to declare requirements; the default recurses into nested
        config sections so `RunConfig().missing()` reports the whole run.
        """
        found: list[str] = []
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, ConfigBase):
                found.extend(f"{field.name}.{name}" for name in value.missing())
        return found

    def check_complete(self) -> None:
        """Raise `ConfigError` if anything required is still unset."""
        missing = self.missing()
        if missing:
            raise ConfigError(
                f"{type(self).__name__} is incomplete; set: {', '.join(missing)}")

    def replace(self: T, **changes: Any) -> T:
        """A copy with `changes` applied, validated: `cfg.replace(window=5)`."""
        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise ConfigError(
                f"unknown field(s) {sorted(unknown)} for {type(self).__name__}")
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_value(getattr(self, f.name))
                for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        if not isinstance(data, dict):
            raise ConfigError(
                f"expected a mapping for {cls.__name__}, got {type(data).__name__}")

        hints = typing.get_type_hints(cls)
        names = {f.name for f in dataclasses.fields(cls)}

        unknown = set(data) - names
        if unknown:
            # Unknown keys are errors, so a typo cannot fall back to a default.
            raise ConfigError(
                f"unknown key(s) {sorted(unknown)} for {cls.__name__}; "
                f"valid keys are {sorted(names)}")

        kwargs = {key: _from_value(hints[key], value, key)
                  for key, value in data.items()}
        return cls(**kwargs)
