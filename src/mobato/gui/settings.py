"""The config fields the GUI offers for editing, by dotted key. No Qt here.

A field is added by adding a `Setting` to `SETTINGS`; the form is built from
the list. Values are written as `mobato config-set` writes them: into the
config's dict, rebuilt with `RunConfig.from_dict`, so invalid values are
refused before anything is saved.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping, Sequence

#: `Setting.kind` values.
KINDS = ("choice", "int", "float", "bool", "bound", "text")


@dataclasses.dataclass(frozen=True)
class Setting:
    key: str
    label: str
    section: str
    kind: str
    help: str = ""
    #: (value, label) pairs for a choice, or a callable returning them.
    choices: Sequence[tuple[Any, str]] | Callable[[], Sequence[tuple[Any, str]]] = ()
    minimum: float | None = None
    maximum: float | None = None
    #: An empty field means None, e.g. "from the metadata".
    optional: bool = False
    #: Shown in an empty optional field.
    placeholder: str = ""

    def options(self) -> list[tuple[Any, str]]:
        choices = self.choices() if callable(self.choices) else self.choices
        return list(choices)


def _integrators() -> list[tuple[Any, str]]:
    labels = {"fourier": "Fourier (conventional)",
              "least_squares": "Least squares (experimental)"}
    try:
        from mobato.post.integrate import available
        names = available()
    except Exception:  # noqa: BLE001 - the registry failed to load
        names = list(labels)
    return ([(name, labels.get(name, name)) for name in names]
            + [(None, "None (skip integration)")])


#: Retrieval backends as listed, in this order; others follow by name.
BACKEND_LABELS = {
    "umpa": "UMPA",
    "umpa3": "UMPA3 (GPU)",
    "lcs": "LCS",
    "mist_devolving": "MIST, devolving",
    "mist_evolving": "MIST, evolving",
    "mist_single_devolving": "MIST single exposure, devolving",
    "mist_single_evolving": "MIST single exposure, evolving",
    "umpa_reference": "UMPA reference (pure Python, slow)",
}

#: Backends not offered for a new choice: the pure-Python UMPA is for
#: machines where UMPA cannot be built, far too slow for a beamtime. A
#: config that uses one still shows it.
HIDDEN_BACKENDS = frozenset({"umpa_reference"})


def choice_label(key: str, value) -> str:
    """How a choice's value is shown."""
    if key == "retrieval.backend":
        return BACKEND_LABELS.get(value, str(value))
    return str(value)


def _backends() -> list[tuple[Any, str]]:
    try:
        from mobato.retrieval import available
        names = [n for n in available() if n not in HIDDEN_BACKENDS]
    except Exception:  # noqa: BLE001
        names = ["umpa"]
    order = list(BACKEND_LABELS)
    names.sort(key=lambda n: (order.index(n) if n in order else len(order), n))
    return [(name, BACKEND_LABELS.get(name, name)) for name in names]


SETTINGS: tuple[Setting, ...] = (
    Setting("retrieval.backend", "Backend", "Retrieval", "choice",
            "Retrieval algorithm. Changing it writes to another run "
            "directory.", choices=_backends),
    Setting("retrieval.window", "Window", "Retrieval", "int",
            "Full UMPA window, odd; 3 is UMPA's half-width w=1.", minimum=1,
            maximum=99),
    Setting("retrieval.darkfield", "Dark-field", "Retrieval", "bool"),
    Setting("prep.use_eigenflats", "Eigenflats", "Flats", "bool",
            "Fit eigenflats to each projection. Off: each projection is "
            "divided by its flat group's mean flat, and the eigenflats step "
            "is skipped."),
    Setting("prep.background_min_flat_over_dark", "Least flat over dark",
            "Background", "float",
            "Background pixels whose flat is less than this many times the "
            "dark are left out of the flat fit; 1 or less keeps all.",
            minimum=0),
    Setting("prep.n_components", "Eigenflat components", "Flats", "int",
            "Components per flat group.", minimum=1, maximum=200),
    Setting("prep.beam_current_correction", "Beam-current correction",
            "Flats", "bool",
            "Scale projections and flats alike by the ring current recorded "
            "with each frame. Off leaves both unscaled. Changing it builds "
            "new eigenflats."),
    Setting("prep.background.y", "Rows", "Background", "bound",
            "Rows of the background areas, start:stop; negative counts "
            "from the bottom."),
    Setting("prep.background.left_x", "Left columns", "Background", "bound",
            "Sample-free columns on the left, start:stop.", optional=True),
    Setting("prep.background.right_x", "Right columns", "Background",
            "bound", "Sample-free columns on the right, start:stop; negative "
            "counts from the right.", optional=True),
    Setting("post.integration", "Method", "Integration", "choice",
            "How dx/dy become the phase.", choices=_integrators),
    Setting("post.ramp_order", "Ramp order", "Integration", "int",
            "Polynomial order of the background ramp removed from dx/dy.",
            minimum=0, maximum=5),
    Setting("geometry.energy_ev", "Energy (eV)", "Geometry", "float",
            optional=True, placeholder="from the metadata", minimum=0),
    Setting("geometry.pixel_size_m", "Pixel size (m)", "Geometry", "float",
            optional=True, placeholder="from the metadata", minimum=0),
    Setting("geometry.propagation_distance_m", "Distance (m)", "Geometry",
            "float", "Sample to detector.", optional=True,
            placeholder="from the metadata", minimum=0),
    Setting("stitch.offset_px", "Stitch offset (px)", "Stitching", "float",
            "Double FOV: displacement between the two halves, twice the "
            "axis shift.", optional=True, placeholder="unset", minimum=0),
    Setting("stitch.axis_side", "Axis side", "Stitching", "choice",
            "Double FOV: the side of the frame the rotation axis is near, "
            "where the sample runs off the frame.",
            choices=(("left", "left"), ("right", "right"))),
    Setting("recon.binning", "Binning", "Reconstruction", "int",
            minimum=1, maximum=16),
    Setting("recon.axis_shift_px", "Axis shift (px)", "Reconstruction",
            "float", "Set by the axis search."),
    Setting("recon.chunk_rows", "Rows per block", "Reconstruction", "int",
            "Rows read and reconstructed at a time; unset, as many as fit "
            "about 32 GB. Lower it if a job runs out of memory.",
            optional=True, placeholder="auto", minimum=1),
    Setting("recon.ring_removal", "Ring removal (CIL)", "Reconstruction", "bool",
            help="CIL's RingRemover, a wavelet-Fourier filter on the "
                    "sinograms (Münch et al. 2009)"),
    Setting("recon.ring_filter_jm", "Ring filter (Moosmann)", "Reconstruction", "bool",
            help="The Moosmann ring filter on the projections, as in the "
                    "DESY scripts: the stationary pattern of the mean "
                    "projection, median kernels 3, 5, 13, at most 3 %"),
    Setting("execution.executor", "Executor", "Execution", "choice",
            "Parallelism within each SLURM task. serial: one projection at a "
            "time. process: one worker per core; each holds its own copy of "
            "the eigenflat bases during retrieval, so memory grows with the "
            "workers. With serial, the GUI still runs integration and "
            "stitching with 16 process workers.",
            choices=(("serial", "Serial (one at a time)"),
                     ("process", "Process (one worker per core)"),
                     ("ray", "Ray"))),
    Setting("execution.workers", "Workers", "Execution", "int",
            "Process workers per task.", optional=True,
            placeholder="all allocated cores", minimum=1),
)


def sections(settings: Sequence[Setting] = SETTINGS) -> list[str]:
    """Section names in order of first appearance."""
    seen: list[str] = []
    for setting in settings:
        if setting.section not in seen:
            seen.append(setting.section)
    return seen


def get_value(config, key: str):
    """The value at a dotted key, as plain data."""
    from mobato.cli.__main__ import _get_in
    return _get_in(config.to_dict(), key)


def values(config, settings: Sequence[Setting] = SETTINGS) -> dict[str, Any]:
    data = config.to_dict()
    from mobato.cli.__main__ import _get_in
    return {setting.key: _get_in(data, setting.key) for setting in settings}


def has_darkfield(backend: str | None) -> bool:
    """Whether a retrieval backend writes a dark-field signal (`df` among its
    signals). An unknown backend is given the benefit of the doubt."""
    try:
        from mobato.retrieval import get_backend_class
        return "df" in getattr(get_backend_class(backend), "signals", ("df",))
    except Exception:  # noqa: BLE001 - unregistered here
        return True


def apply(config, changes: Mapping[str, Any]):
    """`config` with `changes` (dotted key to value) applied. Raises
    ConfigError for an invalid value. A backend without a dark-field signal
    gets `retrieval.darkfield: false`."""
    from mobato.cli.__main__ import _set_in
    from mobato.config import RunConfig

    data = config.to_dict()
    for key, value in changes.items():
        if isinstance(value, tuple):
            value = list(value)
        _set_in(data, key, value)
    result = RunConfig.from_dict(data)
    if result.retrieval.darkfield and not has_darkfield(result.retrieval.backend):
        result = result.replace(retrieval=result.retrieval.replace(darkfield=False))
    return result


def parse_bound(text: str):
    """`start:stop` as [start, stop], either end open; empty is None."""
    text = text.strip()
    if not text:
        return None
    start, colon, stop = text.partition(":")
    if not colon:
        raise ValueError(f"expected start:stop, got {text!r}")

    def end(part: str):
        part = part.strip()
        return int(part) if part else None

    return [end(start), end(stop)]


def format_bound(value) -> str:
    if value is None:
        return ""
    start, stop = value
    return f"{'' if start is None else start}:{'' if stop is None else stop}"


def changed(before: Mapping[str, Any], after: Mapping[str, Any]
            ) -> dict[str, Any]:
    """The entries of `after` that differ from `before`."""
    def norm(value):
        return list(value) if isinstance(value, tuple) else value
    return {key: value for key, value in after.items()
            if norm(before.get(key)) != norm(value)}
