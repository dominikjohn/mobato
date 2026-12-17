"""UMPA retrieval backends.

``umpa`` calls the compiled UMPA package (https://github.com/optimato/UMPA;
De Marco et al., Opt. Express 31, 635 (2023)) through
`UMPA.match_unbiased`. ``umpa_reference`` is a pure-Python implementation
for machines where the package cannot be built; it is much slower and its
border handling differs slightly. Requesting ``umpa`` without the package
installed is an error.
"""

from __future__ import annotations

import logging
from typing import Any

from numpy.typing import NDArray

from mobato.retrieval.base import RetrievalBackendBase
from mobato.retrieval.registry import register

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "Install it from https://github.com/optimato/UMPA:\n"
    "    pip install Cython==0.29.37 --force-reinstall\n"
    "    pip install git+https://github.com/optimato/UMPA\n"
    "  (Linux is the supported platform; Windows needs the setup.py edits the "
    "README describes, and macOS is documented as not building. On a machine "
    "where it cannot be installed, the 'umpa_reference' backend runs the "
    "original pure-Python implementation instead - far slower, and only "
    "intended for development and small previews.)"
)


#: Installs UMPA into an environment, as docs/INSTALL.md explains: Cython
#: 0.29 pinned, no build isolation, joblib added.
INSTALL_SCRIPT = """\
PREFIX={prefix}
PY="$PREFIX/bin/python"
module load maxwell gcc/12.2 2>/dev/null || true
"$PY" -m pip install Cython==0.29.37 --force-reinstall
"$PY" -m pip install --no-build-isolation git+https://github.com/optimato/UMPA
"$PY" -m pip install joblib
"$PY" -c "import UMPA; print('installed', UMPA.__file__)"
"""


@register
class UmpaBackend(RetrievalBackendBase):
    """Unified Modulated Pattern Analysis (optimato/UMPA, C++/Cython)."""

    name = "umpa"
    signals = ("dx", "dy", "T", "df", "f")

    @classmethod
    def missing(cls, environment: str | None = None) -> str | None:
        import glob
        import importlib.util
        import sys
        from pathlib import Path

        if environment and Path(environment).resolve() != Path(sys.prefix).resolve():
            found = glob.glob(f"{environment}/lib/python3*/site-packages/UMPA*")
        else:
            found = importlib.util.find_spec("UMPA") is not None
        return None if found else (
            f"the UMPA package is not installed in {environment or sys.prefix}")

    @classmethod
    def install_script(cls, environment: str) -> str:
        import shlex
        return INSTALL_SCRIPT.format(prefix=shlex.quote(environment))

    def __call__(self, sample: NDArray, reference: NDArray, *, window: int = 3,
                 darkfield: bool = True, step: int = 1,
                 **params: Any) -> dict[str, NDArray]:
        self.check_inputs(sample, reference)
        match = _load_umpa()

        half_width = _half_width(window)
        if half_width == 0 and darkfield:
            # The darkfield term is undefined for a 1x1 window.
            logger.warning("window=1 has no darkfield term; disabling it")
            darkfield = False

        return match(sample.astype("float64"), reference.astype("float64"),
                     half_width, step=step, df=darkfield, **params)


def _load_umpa():
    """Return `UMPA.match_unbiased`, or raise explaining what is missing."""
    try:
        import UMPA
    except ImportError as exc:
        raise ImportError(
            f"the 'umpa' backend needs the UMPA package, which is not installed "
            f"in this environment ({exc}).\n  {INSTALL_HINT}") from exc

    match = getattr(UMPA, "match_unbiased", None)
    if match is None:
        # Installed, but a version without `match_unbiased`.
        available = ", ".join(n for n in dir(UMPA) if not n.startswith("_")) or "nothing"
        raise ImportError(
            f"UMPA is installed at {getattr(UMPA, '__file__', 'an unknown path')} "
            f"but does not provide 'match_unbiased', which mobato calls (as both "
            f"desy-processing and monash-processing do). It exposes: {available}. "
            f"You may have a build with a different API.\n  {INSTALL_HINT}")
    return match


@register
class UmpaReferenceBackend(RetrievalBackendBase):
    """Pure-Python UMPA, for machines where the UMPA package cannot be built."""

    name = "umpa_reference"
    signals = ("dx", "dy", "T", "df", "f")

    def __call__(self, sample: NDArray, reference: NDArray, *, window: int = 3,
                 darkfield: bool = True, step: int = 1, max_shift: int = 4,
                 **params: Any) -> dict[str, NDArray]:
        self.check_inputs(sample, reference)
        if params:
            raise TypeError(
                f"umpa_reference got unexpected parameters {sorted(params)}")

        from mobato.retrieval import _reference

        half_width = _half_width(window)
        if half_width == 0 and darkfield:
            logger.warning("window=1 has no darkfield term; disabling it")
            darkfield = False

        pixels = sample.shape[1] * sample.shape[2]
        if pixels > 500_000:
            logger.warning(
                "umpa_reference loops in Python and will take a very long time "
                "on %d pixels. It exists for development where the compiled "
                "UMPA cannot be built; use the 'umpa' backend for real work.",
                pixels)

        return _reference.match_speckles(
            sample, reference, half_width,
            step=step, max_shift=max_shift, df=darkfield)


def _half_width(window: int) -> int:
    """Full odd window -> the half-width UMPA's API takes."""
    if window < 1 or window % 2 == 0:
        raise ValueError(
            f"window must be an odd full window size (1, 3, 5, ...), got {window}. "
            f"This is the full window, not the half-width: pass 3 where the legacy "
            f"code took w=1.")
    return (window - 1) // 2
