"""Logging setup for the command line and for notebooks.

The stages report progress through `logging`, which shows nothing until
configured:

    from mobato import setup_logging
    setup_logging()
"""

from __future__ import annotations

import logging

#: Libraries whose debug logging is not shown below verbosity 2.
NOISY_LIBRARIES = (
    "matplotlib", "h5py", "PIL", "fontTools", "asyncio", "urllib3", "numba",
    "rasterio", "fiona",
)


def setup_logging(verbosity: int = 0) -> None:
    """Send mobato's log to the console.

    `verbosity`: -1 warnings only, 0 info (the default), 1 adds mobato's debug
    output, 2 adds the libraries' as well.
    """
    level = logging.WARNING if verbosity < 0 else (
        logging.INFO if verbosity == 0 else logging.DEBUG)
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S")
    # basicConfig does nothing if the root logger already has a handler (e.g.
    # in a notebook), so set the level directly too.
    logging.getLogger().setLevel(level)

    # Keep the noisy libraries at INFO unless verbosity is 2; set every time,
    # since logger levels are process-wide.
    library_level = level if verbosity >= 2 else max(level, logging.INFO)
    for name in NOISY_LIBRARIES:
        logging.getLogger(name).setLevel(library_level)
