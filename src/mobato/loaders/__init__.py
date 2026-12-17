"""Beamline plugins: pure I/O for one scan.

    from mobato.loaders import ScanLoaderBase, register

    @register
    class MyBeamline(ScanLoaderBase):
        name = "my_beamline"
        ...

See `mobato.loaders.base.ScanLoader` for the full contract, and
`mobato.loaders.registry` for how a loader is found.
"""

from mobato.loaders.base import (
    LoaderCorrections,
    ScanLoader,
    ScanLoaderBase,
    ScanMetadata,
    clean_number,
)
from mobato.loaders.registry import (
    LoaderNotFound,
    available,
    create_loader,
    discover,
    get_loader_class,
    load_directory,
    register,
)

__all__ = [
    "LoaderCorrections",
    "LoaderNotFound",
    "ScanLoader",
    "ScanLoaderBase",
    "ScanMetadata",
    "available",
    "clean_number",
    "create_loader",
    "discover",
    "get_loader_class",
    "load_directory",
    "register",
]
