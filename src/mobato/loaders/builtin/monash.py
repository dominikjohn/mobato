"""Monash MCT (IMBL) scans, stored as HDF5.

Two layouts are detected automatically:

* **one file per modulator step**, `<scan>_1.h5`, `<scan>_2.h5`, ..., each
  holding every projection angle for one modulator position with its own
  flats and darks;
* **one file**, where `SAMPLE/DATA` is 4D with the step on the leading axis.

`describe()` reports which was found.

Energy is stored in keV and pixel size in micrometres, and both are converted.
The propagation distance is not recorded and must be set under `geometry:`;
`DETECTOR/POSITION - SAMPLE/POSITION` is reported in `extra` for reference
only.

Flats come in named blocks under `FLAT_FIELD`, `BEFORE` and optionally
`AFTER`. They are read in acquisition order, and `flat_split_index` reports
the boundary for the eigenflat decomposition.
"""

from __future__ import annotations

import dataclasses
import glob
import logging
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from mobato.loaders.base import ScanLoaderBase, ScanMetadata, clean_number
from mobato.loaders.registry import register

logger = logging.getLogger(__name__)

#: Dataset paths inside the file.
SCANS = "EXPERIMENT/SCANS"
DETECTOR = "EXPERIMENT/INSTRUMENT/DETECTOR"
SOURCE = "EXPERIMENT/INSTRUMENT/SOURCE"

#: Plausible ranges, to check the unit conversions.
PLAUSIBLE_ENERGY_EV = (1e3, 1e6)
PLAUSIBLE_PIXEL_M = (1e-8, 1e-3)

#: Flat and dark blocks in acquisition order.
BLOCK_ORDER = ("BEFORE", "AFTER")


def _block_key(name: str):
    """Order block names by when they were taken, unknown ones last."""
    upper = name.upper()
    return (BLOCK_ORDER.index(upper) if upper in BLOCK_ORDER
            else len(BLOCK_ORDER), name)


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


@register(name="monash_imbl")
@register
class MonashMctLoader(ScanLoaderBase):
    """Loader for Monash MCT / IMBL HDF5 scans.

    Parameters
    ----------
    path
        Directory holding the scan's `.h5` file(s).
    scan
        Scan name; the filename stem.
    group
        Scan group inside the file. `00_00` unless the scan is tiled, in
        which case each tile is its own group.
    """

    name = "monash_mct"

    @classmethod
    def discover(cls, path: str | Path) -> list[str]:
        """Scan names from the `.h5` files in `path`, one per stepped set."""
        path = Path(path)
        if not path.is_dir():
            return []
        names = set()
        for file in path.glob("*.h5"):
            names.add(re.sub(r"[_-]?\d+$", "", file.stem) or file.stem)
        return sorted(names)

    @classmethod
    def scan_paths(cls, path: str | Path, scan: str) -> list[Path]:
        """The scan's `.h5` files."""
        path = Path(path)
        return sorted(f for f in path.glob(f"{glob.escape(scan)}*.h5")
                      if (re.sub(r"[_-]?\d+$", "", f.stem) or f.stem) == scan)

    def __init__(self, path: str | Path, scan: str, *, group: str = "00_00"):
        self.path = Path(path)
        self.scan = scan
        self.group = group

        self.files = self._find_files()
        if not self.files:
            raise FileNotFoundError(
                f"no HDF5 file for scan {scan!r} in {self.path}")

        self._shape = self._sample_shape()
        # Several files: one per step. One file: a 4D dataset has the steps on
        # its leading axis, a 3D one is a single step.
        self.per_file_steps = len(self.files) > 1
        self._steps_in_file = self._shape[0] if (
            not self.per_file_steps and len(self._shape) == 4) else 1

        self._metadata: ScanMetadata | None = None
        self._flat_blocks: tuple[tuple[str, int], ...] | None = None
        logger.info("%s", self.describe())

    # -- discovery --------------------------------------------------------- #

    def _find_files(self) -> list[Path]:
        exact = self.path / f"{self.scan}.h5"
        indexed = sorted(
            (f for f in self.path.glob(f"{self.scan}*.h5")
             if f != exact and re.search(r"\d\.h5$", f.name)),
            key=_natural_key)
        # Prefer the indexed set over a bare <scan>.h5.
        if indexed:
            return indexed
        return [exact] if exact.exists() else []

    def _open(self, file: Path):
        import h5py
        return h5py.File(file, "r")

    def _sample_path(self) -> str:
        return f"{SCANS}/{self.group}/SAMPLE/DATA"

    def _sample_shape(self) -> tuple[int, ...]:
        with self._open(self.files[0]) as handle:
            try:
                return tuple(handle[self._sample_path()].shape)
            except KeyError:
                groups = list(handle.get(SCANS, {}))
                raise KeyError(
                    f"{self.files[0].name} has no {self._sample_path()}. "
                    f"Scan groups present: {groups or 'none'} - pass group= to "
                    f"pick one.") from None

    # -- shape ------------------------------------------------------------- #

    @property
    def n_projections(self) -> int:
        return int(self._shape[1] if len(self._shape) == 4 else self._shape[0])

    @property
    def n_steps(self) -> int:
        return len(self.files) if self.per_file_steps else self._steps_in_file

    @property
    def frame_shape(self) -> tuple[int, int]:
        return (int(self._shape[-2]), int(self._shape[-1]))

    def flat_blocks(self) -> tuple[tuple[str, int], ...]:
        """The flat blocks as (name, frame count), in acquisition order.

        `(("BEFORE", n),)` or `(("BEFORE", n), ("AFTER", m))`.
        """
        if self._flat_blocks is None:
            self._flat_blocks = self._blocks("FLAT_FIELD")
        return self._flat_blocks

    @property
    def n_flat_blocks(self) -> int:
        """How many flat blocks the file holds."""
        return len(self.flat_blocks())

    def flat_split_index(self) -> int | None:
        """Frames in the before-scan block; 0 when there is none.

        With a single block, 0 or the full length, so the flats are not split.
        """
        blocks = self.flat_blocks()
        if not blocks:
            return None
        # Everything before the first block taken after the scan.
        before = 0
        for name, count in blocks:
            if name.upper() == "AFTER":
                break
            before += count
        return before

    def _blocks(self, kind: str) -> tuple[tuple[str, int], ...]:
        """Block names and frame counts for one field kind, in order."""
        file = self.files[0]
        with self._open(file) as handle:
            root = handle.get(f"{SCANS}/{self.group}/{kind}")
            if root is None:
                return ()
            found = []
            for name in sorted(root, key=_block_key):
                data = root[name]["DATA"]
                # A 4D block has the steps on its leading axis.
                per_step = (not self.per_file_steps and data.ndim == 4)
                found.append((name, int(data.shape[1] if per_step
                                        else data.shape[0])))
        return tuple(found)

    # -- reading ----------------------------------------------------------- #

    def read_projection(self, index: int,
                        steps: Sequence[int] | None = None) -> NDArray:
        index = self.check_index(index)
        wanted = range(self.n_steps) if steps is None else list(steps)

        frames = []
        if self.per_file_steps:
            for step in wanted:
                with self._open(self.files[step]) as handle:
                    frames.append(handle[self._sample_path()][index])
        else:
            with self._open(self.files[0]) as handle:
                dataset = handle[self._sample_path()]
                for step in wanted:
                    frames.append(dataset[step, index] if dataset.ndim == 4
                                  else dataset[index])
        return np.stack(frames).astype(np.float32)

    def _field(self, kind: str, step: int) -> NDArray:
        """Every frame of one flat or dark block set, for one step."""
        file = self.files[step] if self.per_file_steps else self.files[0]
        blocks = []
        with self._open(file) as handle:
            root = handle.get(f"{SCANS}/{self.group}/{kind}")
            if root is None:
                raise KeyError(
                    f"{file.name} has no {kind} under {SCANS}/{self.group}")
            for name in sorted(root, key=_block_key):   # BEFORE, then AFTER
                data = root[name]["DATA"]
                # A 4D block has the steps on its leading axis.
                blocks.append(np.asarray(
                    data[step] if (not self.per_file_steps and data.ndim == 4)
                    else data[()]))
        return np.concatenate(blocks).astype(np.float32)

    def read_flats(self, step: int | None = None) -> NDArray:
        if step is not None:
            return self._field("FLAT_FIELD", step)
        return np.stack([self._field("FLAT_FIELD", s)
                         for s in range(self.n_steps)])

    def read_darks(self) -> NDArray:
        # Darks do not depend on the modulator; the first step's serve for all.
        return self._field("DARK_FIELD", 0)

    # -- metadata ---------------------------------------------------------- #

    def metadata(self) -> ScanMetadata:
        if self._metadata is not None:
            return self._metadata

        with self._open(self.files[0]) as handle:
            def value(path):
                try:
                    return np.asarray(handle[path][()]).ravel()
                except KeyError:
                    return np.array([])

            raw_energy = clean_number(next(iter(value(f"{SOURCE}/ENERGY")), None))
            raw_pixel = next(iter(value(f"{DETECTOR}/PIXEL_SIZE")), None)
            raw_pixel = clean_number(raw_pixel)

            detector = value(f"{DETECTOR}/POSITION")
            sample = value(f"{SCANS}/{self.group}/SAMPLE/POSITION")
            angles = value(f"{SCANS}/{self.group}/SAMPLE/ANGLES")
            exposure = clean_number(
                next(iter(value(f"{SCANS}/{self.group}/SAMPLE/EXPOSURE_TIME")), None))
            beam = handle.get(f"{SOURCE}/BEAM_MODE")
            beam_mode = beam[()] if beam is not None else None
            if isinstance(beam_mode, bytes):
                beam_mode = beam_mode.decode()

        # keV -> eV and micrometres -> metres, with a plausibility check.
        energy_ev = None if raw_energy is None else raw_energy * 1e3
        pixel_size_m = None if raw_pixel is None else raw_pixel * 1e-6
        _check_plausible("energy", energy_ev, PLAUSIBLE_ENERGY_EV, "eV",
                         raw_energy, "keV")
        _check_plausible("pixel size", pixel_size_m, PLAUSIBLE_PIXEL_M, "m",
                         raw_pixel, "um")

        # The propagation distance is not recorded. The stage gap is kept in
        # `extra` for reference only.
        gap = None
        if detector.size >= 3 and sample.size >= 3:
            gap = abs(float(detector[2]) - float(sample[2])) or None
        if gap is not None:
            logger.info(
                "propagation distance is not recorded by this format; the "
                "detector/sample stage gap reads %g m. Set "
                "geometry.propagation_distance_m explicitly.", gap)

        self._metadata = ScanMetadata(
            energy_ev=energy_ev,
            pixel_size_m=pixel_size_m,
            propagation_distance_m=None,
            exposure=exposure,
            angles=angles if angles.size else None,
            max_angle_deg=float(angles.max()) if angles.size else None,
            detector=str(beam_mode) if beam_mode else None,
            source=f"monash:{SCANS}/{self.group}",
            extra={"file": str(self.files[0]),
                   "flat_blocks": self.flat_blocks(),
                   "raw_energy_kev": raw_energy,
                   "raw_pixel_size_um": raw_pixel,
                   "stage_gap_m": gap},
        )
        return self._metadata

    def describe(self) -> str:
        height, width = self.frame_shape
        layout = (f"{len(self.files)} files, one per step" if self.per_file_steps
                  else (f"one file, {self._steps_in_file} step(s) on axis 0"
                        if self._steps_in_file > 1 else "one file, single step"))
        blocks = ", ".join(f"{name} {count}" for name, count in self.flat_blocks())
        return (f"{self.name} {self.scan}: {self.n_projections} projections x "
                f"{self.n_steps} steps, {width}x{height} px ({layout}), "
                f"flats: {blocks or 'none'}")


def _check_plausible(label, converted, bounds, unit, raw, raw_unit) -> None:
    if converted is None:
        return
    low, high = bounds
    if not low <= converted <= high:
        logger.warning(
            "%s reads %g %s, which converts to %g %s - outside the plausible "
            "range %g to %g. The file may record it in different units than "
            "this loader assumes; set it explicitly under 'geometry:'.",
            label, raw, raw_unit, converted, unit, low, high)
