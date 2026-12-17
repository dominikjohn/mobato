"""The beamline plugin contract.

A loader does the I/O for one scan: given a projection index it returns the
raw frames for every modulator step. Corrections, caching and writing are done
by mobato core.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, ClassVar, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

#: Values that beamline metadata uses to mean "not recorded".
PLACEHOLDERS = ("set_manually", "", "none", "nan", "unknown")


def clean_number(value: Any) -> float | None:
    """Normalise a metadata number, mapping placeholders to None.

    Returns None for the string placeholders, for non-finite values and for
    zero, which no real energy, pixel size or distance can be.
    """
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() in PLACEHOLDERS:
            return None
        try:
            value = float(value)
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number == 0.0:
        return None
    return number


@dataclasses.dataclass(frozen=True)
class ScanMetadata:
    """What the scan's own files record about the acquisition.

    Every field is optional; `GeometryConfig` fills in or overrides the rest.
    `source` names the reader that produced it.
    """

    energy_ev: float | None = None
    pixel_size_m: float | None = None
    propagation_distance_m: float | None = None
    #: Exposure time as the file records it, unit unspecified (milliseconds at
    #: P05/P07). Not used in any computation.
    exposure: float | None = None
    max_angle_deg: float | None = None
    angles: NDArray | None = None
    detector: str | None = None
    source: str | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    def missing(self) -> list[str]:
        """Geometry fields with no usable value, which the config must supply."""
        return [name for name in
                ("energy_ev", "pixel_size_m", "propagation_distance_m")
                if getattr(self, name) is None]

    def overridden_by(self, geometry: Any) -> "ScanMetadata":
        """Apply a `GeometryConfig`'s explicit values over the recorded ones."""
        changes: dict[str, Any] = {}
        for name in ("energy_ev", "pixel_size_m", "propagation_distance_m",
                     "max_angle_deg"):
            value = getattr(geometry, name, None)
            if value is not None:
                changes[name] = value

        angles = self._angles_from(geometry, changes)
        if angles is not None:
            changes["angles"] = angles
        return dataclasses.replace(self, **changes) if changes else self

    def _angles_from(self, geometry: Any, changes: dict) -> NDArray | None:
        """Build the angles from the config when the scan records none.

        Equally spaced from 0 to `max_angle_deg`, endpoint included.
        """
        if self.angles is not None:
            return None
        maximum = changes.get("max_angle_deg", self.max_angle_deg)
        count = getattr(geometry, "n_projections", None)
        if maximum is None or count is None:
            return None
        return np.linspace(0.0, float(maximum), int(count))

    def describe(self) -> str:
        def fmt(value: float | None, unit: str) -> str:
            return "unset" if value is None else f"{value:g} {unit}"
        return (f"energy {fmt(self.energy_ev, 'eV')}, "
                f"pixel {fmt(self.pixel_size_m, 'm')}, "
                f"distance {fmt(self.propagation_distance_m, 'm')}"
                + (f" (from {self.source})" if self.source else ""))


@dataclasses.dataclass(frozen=True)
class LoaderCorrections:
    """Per-projection corrections the loader knows and the pixels do not show."""

    #: Multiplicative per-frame normalisation for one projection, shape
    #: (n_steps,), e.g. the ring current at each frame. None for none.
    intensity_scale: NDArray | None = None
    #: Detector orientation fixes, applied to every frame.
    flip_vertical: bool = False
    flip_horizontal: bool = False
    #: Step indices known to be unusable (a broken NeXus file, a dead frame).
    bad_steps: tuple[int, ...] = ()


@runtime_checkable
class ScanLoader(Protocol):
    """I/O for one scan.

    Implement this, or subclass `ScanLoaderBase`, and register it (see
    `mobato.loaders.registry`). All `read_*` methods return float32 arrays of
    raw counts.
    """

    name: ClassVar[str]

    @property
    def n_projections(self) -> int:
        """Number of projection angles in the scan."""

    @property
    def n_steps(self) -> int:
        """Number of modulator positions, typically 9-20."""

    @property
    def frame_shape(self) -> tuple[int, int]:
        """(height, width) of a single raw frame."""

    def read_projection(self, index: int,
                        steps: Sequence[int] | None = None) -> NDArray:
        """One projection across modulator steps: (n_steps, Y, X)."""

    def read_flats(self, step: int | None = None) -> NDArray:
        """Flats for one group (n_flats, Y, X), or all groups
        (n_flat_groups, n_flats, Y, X) when `step` is None."""

    def read_darks(self) -> NDArray:
        """Dark frames, (n_darks, Y, X). Zeros when the detector has none."""

    def metadata(self) -> ScanMetadata:
        """Acquisition parameters as recorded by the scan's own files."""

    def corrections(self, index: int) -> LoaderCorrections:
        """Per-projection corrections mobato should apply."""


class ScanLoaderBase:
    """Base class for loaders, with defaults for everything optional.

    Subclasses provide `n_projections`, `n_steps`, `frame_shape`,
    `read_projection`, `read_flats` and `read_darks`.
    """

    name: ClassVar[str] = ""

    @classmethod
    def discover(cls, path: str | Path) -> list[str]:
        """Scan names this loader can read under `path`, without opening them.

        The default finds none; such a loader is still usable by naming the
        scan.
        """
        del path
        return []

    @classmethod
    def scan_paths(cls, path: str | Path, scan: str) -> list[Path]:
        """The files and directories holding `scan`'s raw data, without
        opening it. The default is `path/scan` if it exists."""
        candidate = Path(path) / scan
        return [candidate] if candidate.exists() else []

    def metadata(self) -> ScanMetadata:
        """No metadata by default; the config must supply the geometry."""
        return ScanMetadata(source=f"{type(self).__name__} (no metadata reader)")

    def corrections(self, index: int) -> LoaderCorrections:
        del index
        return LoaderCorrections()

    def flat_intensity_scale(self, group: int) -> NDArray | None:
        """Per-flat normalisation for one flat group, in `read_flats(group)`
        order, on the same scale as `corrections().intensity_scale`. None for
        none."""
        del group
        return None

    def read_flats_sample(self, step: int, count: int):
        """`count` flats of one group, evenly spread, as (indices, frames).

        The default reads the whole group; loaders that read frames one by
        one read only those.
        """
        flats = np.asarray(self.read_flats(step))
        indices = spread(flats.shape[0], count)
        return indices, flats[indices]

    @property
    def n_flat_groups(self) -> int:
        """The number of distinct flat groups.

        Normally one per modulator step. An interlaced scan whose modulator
        sweeps forward and back has one set per direction; `flat_steps_for`
        says which a projection uses.
        """
        return self.n_steps

    def flat_steps_for(self, index: int) -> Sequence[int]:
        """The flat group for each frame of projection `index`, in order.

        By default step `s` uses group `s`.
        """
        del index
        return range(self.n_steps)

    def flat_split_index(self) -> int | None:
        """The number of flats taken before the scan in each group's stack.

        Eigenflats are decomposed separately for the flats before and after
        the scan, since the beam drifts in between. Return 0 or the stack
        length for a single block; None assumes the midpoint.
        """
        return None

    def zero_darks(self) -> NDArray:
        """A single zero dark frame, for detectors with no dark current."""
        return np.zeros((1,) + tuple(self.frame_shape), dtype=np.float32)

    def check_index(self, index: int) -> int:
        """Validate a projection index, allowing Python's negative indexing."""
        total = self.n_projections
        if index < 0:
            index += total
        if not 0 <= index < total:
            raise IndexError(
                f"projection {index} out of range for {type(self).__name__} "
                f"with {total} projections")
        return index

    def describe(self) -> str:
        height, width = self.frame_shape
        return (f"{self.name or type(self).__name__}: {self.n_projections} projections "
                f"x {self.n_steps} steps, {width}x{height} px")

    # Subclasses override these.
    @property
    def n_projections(self) -> int:
        raise NotImplementedError

    @property
    def n_steps(self) -> int:
        raise NotImplementedError

    @property
    def frame_shape(self) -> tuple[int, int]:
        raise NotImplementedError

    def read_projection(self, index: int,
                        steps: Sequence[int] | None = None) -> NDArray:
        raise NotImplementedError

    def read_flats(self, step: int | None = None) -> NDArray:
        raise NotImplementedError

    def read_darks(self) -> NDArray:
        raise NotImplementedError


def spread(total: int, count: int) -> NDArray:
    """`count` indices evenly spread over `range(total)`, ends included."""
    if total <= 0:
        return np.zeros(0, dtype=int)
    return np.unique(np.linspace(0, total - 1, max(1, min(count, total)))
                     .round().astype(int))
