"""Plugin discovery, shared by loaders and retrieval backends.

Plugins come from three routes: built in, package entry points, and `.py`
files in a directory, which register themselves when imported.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)


class PluginNotFound(KeyError):
    """Raised when no plugin matches a requested name."""

    def __init__(self, kind: str, name: str, available: Iterable[str], env_var: str):
        options = ", ".join(sorted(available)) or "none registered"
        super().__init__(
            f"no {kind} named {name!r}. Available: {options}. "
            f"Add your own by dropping a .py file in ${env_var}.")
        self.name = name
        self.kind = kind

    def __str__(self) -> str:
        # KeyError's repr would quote the whole message.
        return self.args[0]


class PluginRegistry:
    """A named collection of plugin classes, discovered from three routes."""

    def __init__(self, kind: str, env_var: str, entry_point_group: str,
                 builtin_module: str | None = None,
                 error_class: type[PluginNotFound] | None = None):
        self.kind = kind
        self.env_var = env_var
        self.entry_point_group = entry_point_group
        self.builtin_module = builtin_module
        # Each registry raises its own error type, e.g. LoaderNotFound.
        self.error_class = error_class or PluginNotFound
        self._registry: dict[str, type] = {}
        self._entry_points_loaded = False
        self._builtins_loaded = False
        # The built-ins registered on first import, restored after clear():
        # a module's @register calls only run once per process.
        self._builtin_snapshot: dict[str, type] | None = None
        self._scanned_dirs: set[Path] = set()

    # -- registration ------------------------------------------------------ #

    def register(self, cls: type | None = None, *,
                 name: str | None = None) -> Callable[[type], type] | type:
        """Register a plugin class, bare or with an explicit name."""
        def _register(target: type) -> type:
            key = name or getattr(target, "name", "")
            if not key:
                raise ValueError(
                    f"{target.__name__} needs a 'name' attribute (or "
                    f"register(name=...)) so it can be referenced from a config")
            existing = self._registry.get(key)
            if existing is not None and existing is not target:
                # Allowed, e.g. a drop-in file replacing a built-in, but logged.
                logger.warning("%s %r: replacing %s with %s", self.kind, key,
                               existing.__module__, target.__module__)
            self._registry[key] = target
            return target

        return _register(cls) if cls is not None else _register

    # -- discovery --------------------------------------------------------- #

    def _load_builtins(self) -> None:
        if not self.builtin_module or self._builtins_loaded:
            return
        self._builtins_loaded = True

        if self._builtin_snapshot is not None:
            # Already imported; restore the classes directly.
            self._registry.update(self._builtin_snapshot)
            return

        try:
            importlib.import_module(self.builtin_module)
        except ModuleNotFoundError:
            logger.debug("no built-in %s package (%s)", self.kind, self.builtin_module)
            return
        # Taken by module, not as "registered during this import": the package
        # may have been imported, and registered itself, before the first discover().
        prefix = self.builtin_module + "."
        self._builtin_snapshot = {
            name: cls for name, cls in self._registry.items()
            if cls.__module__ == self.builtin_module or cls.__module__.startswith(prefix)}

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        try:
            from importlib.metadata import entry_points
            for entry in entry_points(group=self.entry_point_group):
                try:
                    self.register(entry.load(), name=entry.name)
                except Exception as exc:  # noqa: BLE001
                    # A broken third-party plugin is skipped.
                    logger.warning("could not load %s entry point %r: %s",
                                   self.kind, entry.name, exc)
        except Exception as exc:  # noqa: BLE001
            logger.debug("entry point discovery skipped: %s", exc)

    def load_directory(self, directory: str | Path) -> list[str]:
        """Import every top-level `.py` in `directory` so it can self-register.

        Returns the names that directory added. Files starting with an
        underscore are skipped, so helpers can sit alongside plugins.
        """
        directory = Path(directory).expanduser()
        if not directory.is_dir():
            logger.debug("%s directory %s does not exist", self.kind, directory)
            return []

        before = set(self._registry)
        for path in sorted(directory.glob("*.py")):
            if path.name.startswith("_"):
                continue
            module_name = f"mobato_{self.kind}_{path.stem}"
            try:
                spec = importlib.util.spec_from_file_location(module_name, path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"could not build an import spec for {path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
                logger.info("loaded drop-in %s file %s", self.kind, path)
            except Exception as exc:  # noqa: BLE001
                sys.modules.pop(module_name, None)
                # Logged as an error so a broken drop-in file is noticed.
                logger.error("failed to load %s: %s: %s", path, type(exc).__name__, exc)
        return sorted(set(self._registry) - before)

    def _load_path_env(self) -> None:
        for part in os.environ.get(self.env_var, "").split(os.pathsep):
            if not part.strip():
                continue
            directory = Path(part).expanduser()
            if directory in self._scanned_dirs:
                continue
            self._scanned_dirs.add(directory)
            self.load_directory(directory)

    def discover(self) -> dict[str, type]:
        """Populate from all three routes and return the registry."""
        self._load_builtins()
        self._load_entry_points()
        self._load_path_env()
        return dict(self._registry)

    # -- lookup ------------------------------------------------------------ #

    def available(self) -> list[str]:
        return sorted(self.discover())

    def get(self, name: str) -> type:
        registry = self.discover()
        try:
            return registry[name]
        except KeyError:
            raise self.error_class(self.kind, name, registry, self.env_var) from None

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self.get(name)(*args, **kwargs)

    def clear(self) -> None:
        """Forget every registration, for tests. Built-ins return on the next
        `discover()`; other plugins must be registered again."""
        self._registry.clear()
        self._scanned_dirs.clear()
        self._entry_points_loaded = False
        self._builtins_loaded = False
