"""Loaders shipped with mobato. Importing this package registers them all."""

from mobato.loaders.builtin import (  # noqa: F401
    desy,
    desy_interlaced,
    monash,
    p10,
)

__all__ = ["desy", "desy_interlaced", "monash", "p10"]
