"""The reconstruction backend contract.

`cil_fbp` is the built-in implementation; CIL is imported only when used.
"""

from __future__ import annotations

from typing import Any, ClassVar, Protocol, runtime_checkable

from numpy.typing import NDArray

from mobato.plugins import PluginNotFound, PluginRegistry
from mobato.recon.geometry import ReconGeometry

BACKEND_PATH_ENV = "MOBATO_RECON_PATH"


class ReconBackendNotFound(PluginNotFound):
    """Raised when no reconstruction backend matches a requested name."""


_REGISTRY = PluginRegistry(
    kind="recon backend",
    env_var=BACKEND_PATH_ENV,
    entry_point_group="mobato.recon",
    builtin_module="mobato.recon.builtin",
    error_class=ReconBackendNotFound,
)


def register(cls=None, *, name: str | None = None):
    return _REGISTRY.register(cls, name=name)


def available() -> list[str]:
    return _REGISTRY.available()


def get_backend_class(name: str) -> type:
    return _REGISTRY.get(name)


def create_backend(name: str, *args, **kwargs):
    return _REGISTRY.get(name)(*args, **kwargs)


@runtime_checkable
class ReconBackend(Protocol):
    """Turns a stack of projections into a volume."""

    name: ClassVar[str]

    def __call__(self, projections: NDArray, geometry: ReconGeometry,
                 **params: Any) -> NDArray:
        """`projections` is (n_angles, n_rows, n_cols). Returns (z, y, x)."""


class ReconBackendBase:
    """Convenience base: the checks every backend wants."""

    name: ClassVar[str] = ""

    def check_inputs(self, projections: NDArray, geometry: ReconGeometry) -> None:
        if projections.ndim != 3:
            raise ValueError(
                f"projections must be (n_angles, n_rows, n_cols), got shape "
                f"{projections.shape}")
        if projections.shape[0] != geometry.n_angles:
            # Usually a mismatch between the projection subset and the angles.
            raise ValueError(
                f"{projections.shape[0]} projections but {geometry.n_angles} "
                f"angles; the geometry and the data disagree about how many "
                f"projections this scan has")
