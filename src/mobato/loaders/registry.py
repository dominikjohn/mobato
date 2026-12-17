"""Finding loaders: built in, installed by a third party, or dropped in.

A thin naming layer over `mobato.plugins.PluginRegistry`; see that module for
how the three discovery routes work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from mobato.loaders.base import ScanLoader
from mobato.plugins import PluginNotFound, PluginRegistry

#: Colon-separated directories scanned for drop-in loader files.
LOADER_PATH_ENV = "MOBATO_LOADER_PATH"

class LoaderNotFound(PluginNotFound):
    """Raised when no loader matches a requested name."""


_REGISTRY = PluginRegistry(
    kind="loader",
    env_var=LOADER_PATH_ENV,
    entry_point_group="mobato.loaders",
    builtin_module="mobato.loaders.builtin",
    error_class=LoaderNotFound,
)


def register(cls: type | None = None, *, name: str | None = None) -> Callable | type:
    """Register a loader class. Usable bare or with a name:

        @register
        class MyLoader(ScanLoaderBase):
            name = "my_beamline"

        @register(name="my_beamline")
        class MyLoader: ...
    """
    return _REGISTRY.register(cls, name=name)


def load_directory(directory: str | Path) -> list[str]:
    """Import every top-level `.py` in `directory` so it can self-register."""
    return _REGISTRY.load_directory(directory)


def discover() -> dict[str, type]:
    """Populate the registry from all three routes and return it."""
    return _REGISTRY.discover()


def available() -> list[str]:
    """Names of every loader that can currently be resolved."""
    return _REGISTRY.available()


def get_loader_class(name: str) -> type:
    """The loader class registered under `name`."""
    return _REGISTRY.get(name)


def create_loader(name: str, *args, **kwargs) -> ScanLoader:
    """Instantiate a registered loader."""
    return get_loader_class(name)(*args, **kwargs)


def clear() -> None:
    """Forget everything. For tests."""
    _REGISTRY.clear()
