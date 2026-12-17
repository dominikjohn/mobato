"""Finding retrieval backends. See `mobato.plugins` for the discovery routes."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from mobato.plugins import PluginNotFound, PluginRegistry

#: Colon-separated directories scanned for drop-in backend files.
BACKEND_PATH_ENV = "MOBATO_BACKEND_PATH"


class BackendNotFound(PluginNotFound):
    """Raised when no retrieval backend matches a requested name."""


_REGISTRY = PluginRegistry(
    kind="backend",
    env_var=BACKEND_PATH_ENV,
    entry_point_group="mobato.retrieval",
    builtin_module="mobato.retrieval.builtin",
    error_class=BackendNotFound,
)


def register(cls: type | None = None, *, name: str | None = None) -> Callable | type:
    """Register a retrieval backend class."""
    return _REGISTRY.register(cls, name=name)


def load_directory(directory: str | Path) -> list[str]:
    return _REGISTRY.load_directory(directory)


def discover() -> dict[str, type]:
    return _REGISTRY.discover()


def available() -> list[str]:
    """Names of every backend that can currently be resolved."""
    return _REGISTRY.available()


def get_backend_class(name: str) -> type:
    return _REGISTRY.get(name)


def create_backend(name: str, *args, **kwargs):
    """Instantiate a registered backend."""
    return get_backend_class(name)(*args, **kwargs)


def clear() -> None:
    """Forget everything. For tests."""
    _REGISTRY.clear()
