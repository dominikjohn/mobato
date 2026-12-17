"""Retrieval backends shipped with mobato. Importing this registers them all."""

from mobato.retrieval.builtin import lcs  # noqa: F401  (registers on import)
from mobato.retrieval.builtin import mist  # noqa: F401  (registers on import)
from mobato.retrieval.builtin import umpa  # noqa: F401  (registers on import)
from mobato.retrieval.builtin import umpa3  # noqa: F401  (registers on import)

__all__ = ["lcs", "mist", "umpa", "umpa3"]
