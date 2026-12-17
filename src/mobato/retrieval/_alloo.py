"""Loading the published MIST script (Alloo et al., Opt. Express 2025).

`vendor/Alloo2024_EvolvingDevolving.py` is the reference implementation for
Alloo et al., Opt. Express (2025), with one patch described in
`vendor/README.md`: three tuning constants are keyword arguments, defaulting to
the published values. `vendor/Alloo2024_EvolvingDevolving.published.py` is the
unpatched original, used only by the test that the two agree.

The file ends in a driver that reads the author's data, and imports packages
the algorithms do not use, so it is parsed rather than imported: the imports
and function definitions are executed, other top-level statements are dropped,
and failing imports are recorded. Tracebacks point at the vendored file's own
lines.

The multiple-exposure algorithms read the frame size from the module globals
`rows` and `columns`, and every algorithm changes directory to write TIFFs.
Both are process-wide, so calls are serialised by `LOCK`.
"""

from __future__ import annotations

import ast
import contextlib
import logging
import threading
import types
import warnings
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The script with the parameter patch applied.
VENDORED = Path(__file__).parent / "vendor" / "Alloo2024_EvolvingDevolving.py"

#: The original as published, for the comparison test only.
PUBLISHED = Path(__file__).parent / "vendor" / "Alloo2024_EvolvingDevolving.published.py"

#: Names the algorithms need. The script's other imports belong to its driver.
REQUIRED_NAMES = ("np", "math", "scipy", "ndimage", "Image", "os")

#: The published algorithms, by the names the script gives them.
ALGORITHMS = ("Single_Evolving", "Single_Devolving",
              "Multiple_Evolving", "Multiple_Devolving", "TIE_Speckle")

#: Held across a call: the frame size and working directory are process-wide.
LOCK = threading.RLock()

_modules: dict[Path, types.ModuleType] = {}


def load(path: Path | None = None) -> types.ModuleType:
    """The vendored script's functions, as a module, cached per file.

    `path` selects the published original, for the comparison test.
    """
    path = VENDORED if path is None else Path(path)
    with LOCK:
        if path not in _modules:
            _modules[path] = _build(path)
        return _modules[path]


def _build(path: Path) -> types.ModuleType:
    if not path.exists():
        raise FileNotFoundError(
            f"the vendored MIST script is missing from {path}. It ships "
            f"with mobato; reinstall the package.")

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    module = types.ModuleType("mobato.retrieval.vendor.alloo2024")
    module.__file__ = str(path)
    namespace = module.__dict__

    skipped: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            try:
                _exec(node, namespace, path)
            except ImportError as exc:
                # Recorded, not raised: REQUIRED_NAMES checks what is needed.
                skipped.append(f"{ast.unparse(node)} ({exc.__class__.__name__})")
        elif isinstance(node, ast.FunctionDef):
            _exec(node, namespace, path)
        # Other top-level statements belong to the script's driver.

    if skipped:
        logger.debug("MIST script: skipped unused imports: %s", "; ".join(skipped))

    missing = [name for name in REQUIRED_NAMES if name not in namespace]
    if missing:
        raise ImportError(
            f"the MIST backend cannot run: the vendored script needs "
            f"{', '.join(missing)}, which could not be imported. It requires "
            f"numpy, scipy and Pillow; install them with "
            f"'pip install mobato[mist]'.")

    absent = [name for name in ALGORITHMS if name not in namespace]
    if absent:
        raise ImportError(
            f"{path.name} does not define {', '.join(absent)}. It defines: "
            f"{', '.join(sorted(n for n in namespace if not n.startswith('_')))}. "
            f"A replacement script must keep the published function names.")
    return module


def _exec(node: ast.stmt, namespace: dict[str, Any], path: Path) -> None:
    """Run one top-level node, keeping its line numbers."""
    wrapper = ast.Module(body=[node], type_ignores=[])
    with quiet():
        exec(compile(wrapper, str(path), "exec"), namespace)  # noqa: S102


@contextlib.contextmanager
def quiet():
    """Suppress deprecation warnings raised inside the vendored script.

    mobato's tests turn DeprecationWarnings into errors; the script imports
    `scipy.misc`, deprecated since SciPy 1.10. Callers hold `LOCK`, since the
    warnings filter is global.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        yield


def set_frame_shape(module: types.ModuleType, rows: int, columns: int) -> None:
    """Set the module globals `rows` and `columns` the multiple-exposure
    algorithms size their arrays from."""
    module.rows = int(rows)
    module.columns = int(columns)
