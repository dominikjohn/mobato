"""DESY interlaced scans: one folder, the modulator cycling frame by frame.

The modulator cycles through its positions frame by frame while the stage
rotates continuously, so every frame is in one folder and a projection is a
block of `period` consecutive frames. A block spans a small angular range;
the loader reports its mean angle and warns when the spread is large.

The period is not recorded in the files and must be given. A modulator that
sweeps forward and back presents its positions in opposite order on
consecutive projections, so each direction has its own flat set;
`flat_cycle` describes this and `flat_steps_for` applies it.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from mobato.loaders.base import (LoaderCorrections, ScanLoaderBase,
                                 ScanMetadata, spread)
from mobato.loaders.builtin import desy_nexus as nx
from mobato.loaders.builtin.desy import STEP_PATTERN, read_frame
from mobato.loaders.orientation import Orientation, check_against_tag, read_orientation_tag
from mobato.loaders.registry import register

logger = logging.getLogger(__name__)

#: Angular spread within one projection, in degrees, above which a warning is
#: given.
ANGLE_SPREAD_WARNING_DEG = 0.5


@register
class DesyInterlacedLoader(ScanLoaderBase):
    """Loader for DESY interlaced DPC scans.

    Parameters
    ----------
    path
        The beamtime's `raw` directory.
    scan
        Scan name; the folder holding every frame.
    period
        Modulator positions per projection. Required: it is not recorded, and
        a wrong value regroups the frames without an error.
    flat_cycle
        Projections after which the modulator repeats its positions in the
        same order: 2 for a forward-and-back sweep, 1 for a one-way cycle.
    orientation
        As for the conventional loader: 'tag' honours the TIFF Orientation
        tag.
    missing_ok
        Tolerate frames the NeXus lists but that are absent from disk.
    """

    name = "desy_interlaced"

    @classmethod
    def discover(cls, path: str | Path) -> list[str]:
        """Folders holding a NeXus file and `*_img.tif` frames directly.

        `<scan>_dpc_NNN` folders are steps of a stepped scan (desy_dpc), also
        when their frames sit directly in them, and are not listed.
        """
        path = Path(path)
        if not path.is_dir():
            return []
        names = []
        for entry in sorted(path.iterdir()):
            if not entry.is_dir() or STEP_PATTERN.search(entry.name):
                continue
            if any(entry.glob("*_nexus.h5")) and any(entry.glob("*_img.tif")):
                names.append(entry.name)
        return names

    def __init__(self, path: str | Path, scan: str, *, period: int,
                 flat_cycle: int = 2, orientation: str = "tag",
                 missing_ok: bool = False):
        if period < 2:
            raise ValueError(
                f"period must be at least 2 (the modulator positions per "
                f"projection), got {period}")
        if flat_cycle < 1:
            raise ValueError(f"flat_cycle must be at least 1, got {flat_cycle}")

        self.path = Path(path)
        self.scan = scan.rstrip("/")
        self.period = period
        self.flat_cycle = flat_cycle
        self.missing_ok = missing_ok
        self.orientation = Orientation(orientation)

        self.folder = self.path / self.scan
        if not self.folder.is_dir():
            raise FileNotFoundError(
                f"no scan folder {self.folder}. An interlaced scan is a single "
                f"folder, not the '<scan>_dpc_NNN' set the 'desy_dpc' loader "
                f"expects - check which kind of scan this is.")

        self.nexus_file = self._find_nexus()
        self.log = nx.read_scan_log(self.nexus_file)

        self._projection_files = self.log.files_of(nx.KEY_PROJECTION)
        self._flat_files = self.log.files_of(nx.KEY_FLAT)
        self._dark_files = self.log.files_of(nx.KEY_DARK)
        self._check_period()

        self._frame_shape: tuple[int, int] | None = None
        self._metadata: ScanMetadata | None = None
        self._beam_current = None
        self._beam_current_read = False
        self._tag_checked = False
        self._orientation_tag: int | None = None
        self._missing_warned: set[str] = set()

    # -- discovery --------------------------------------------------------- #

    def _find_nexus(self) -> Path:
        candidates = sorted(self.folder.glob("*_nexus.h5"))
        if not candidates:
            raise FileNotFoundError(f"no *_nexus.h5 in {self.folder}")
        if len(candidates) > 1:
            logger.warning("%s holds %d nexus files; using %s",
                           self.folder, len(candidates), candidates[0].name)
        return candidates[0]

    def _check_period(self) -> None:
        total = self._projection_files.size
        if total < self.period:
            raise ValueError(
                f"the scan holds {total} projection frame(s), fewer than one "
                f"period of {self.period}")
        remainder = total % self.period
        if remainder:
            # A scan can be cut short, but this is also what a wrong period
            # looks like.
            logger.warning(
                "%d projection frames do not divide evenly by period %d "
                "(%d left over); the last partial group is dropped. If that is "
                "unexpected, the period is probably wrong.",
                total, self.period, remainder)

    # -- shape ------------------------------------------------------------- #

    @property
    def n_projections(self) -> int:
        return int(self._projection_files.size // self.period)

    @property
    def n_steps(self) -> int:
        return self.period

    @property
    def n_flat_groups(self) -> int:
        return self.period * self.flat_cycle

    def flat_steps_for(self, index: int) -> Sequence[int]:
        """Flat groups for projection `index`, one per frame.

        Projection i uses the `period` groups of cycle position
        `i % flat_cycle`; with `flat_cycle=2`, groups 0..P-1 for even
        projections and P..2P-1 for odd ones.
        """
        index = self.check_index(index)
        start = (index % self.flat_cycle) * self.period
        return range(start, start + self.period)

    @property
    def frame_shape(self) -> tuple[int, int]:
        if self._frame_shape is None:
            for name in self._projection_files:
                path = self.folder / name
                if path.exists():
                    self._frame_shape = tuple(read_frame(path).shape)
                    break
            else:
                raise FileNotFoundError(
                    f"no readable projection frames in {self.folder}")
        return self._frame_shape

    # -- reading ----------------------------------------------------------- #

    def _resolve(self, relative: str) -> Path:
        direct = self.folder / relative
        if direct.exists():
            return direct
        matches = sorted(self.folder.rglob(Path(relative).name))
        return matches[0] if matches else direct

    def _check_orientation(self, path: Path) -> int | None:
        if not self._tag_checked:
            self._orientation_tag = read_orientation_tag(path)
            check_against_tag(self.orientation, self._orientation_tag, path)
            logger.info("orientation: %s",
                        self.orientation.describe(self._orientation_tag))
            self._tag_checked = True
        return self._orientation_tag

    def _stack(self, names: Sequence[str]) -> NDArray:
        paths = [self._resolve(name) for name in names]
        tag = self._check_orientation(paths[0]) if paths else None
        stack = np.stack([read_frame(p) for p in paths]).astype(np.float32)
        return np.ascontiguousarray(self.orientation.apply(stack, tag))

    def _present(self, names, label: str):
        """Filter to frames actually on disk, honouring `missing_ok`."""
        paths = [self._resolve(name) for name in names]
        present = [p for p in paths if p.exists()]
        if len(present) == len(paths):
            return [p.name for p in paths]
        if not self.missing_ok:
            example = next(p for p in paths if not p.exists())
            raise FileNotFoundError(
                f"{len(paths) - len(present)} of {len(paths)} {label} frames "
                f"are missing (e.g. {example}). Pass missing_ok=True to use "
                f"the {len(present)} present.")
        if not present:
            raise FileNotFoundError(f"no {label} frames found on disk")
        if label not in self._missing_warned:
            self._missing_warned.add(label)
            logger.warning("using %d of %d %s frames present on disk",
                           len(present), len(paths), label)
        return [p.name for p in present]

    def read_projection(self, index: int,
                        steps: Sequence[int] | None = None) -> NDArray:
        index = self.check_index(index)
        start = index * self.period
        names = self._projection_files[start:start + self.period]
        if steps is not None:
            names = names[list(steps)]

        missing = [n for n in names if not self._resolve(n).exists()]
        if missing:
            raise FileNotFoundError(
                f"projection {index} is missing {len(missing)} of {len(names)} "
                f"frames (e.g. {self._resolve(missing[0])})")
        return self._stack(names)

    def read_flats_sample(self, step: int, count: int):
        """`count` flats of one group, evenly spread; only those are read."""
        if not 0 <= step < self.n_flat_groups:
            raise IndexError(f"flat group {step} out of range")
        names = self._present(self._flat_group_names()[step],
                              f"flat group {step}")
        indices = spread(len(names), count)
        return indices, self._stack([names[i] for i in indices])

    def read_flats(self, step: int | None = None) -> NDArray:
        """Flats grouped by modulator position and sweep direction.

        Flat frame `j` belongs to group `j % (period * flat_cycle)`.
        """
        groups = self._flat_group_names()
        if step is not None:
            if not 0 <= step < self.n_flat_groups:
                raise IndexError(
                    f"flat group {step} out of range for {self.n_flat_groups} "
                    f"groups (period {self.period} x flat_cycle "
                    f"{self.flat_cycle})")
            return self._stack(self._present(groups[step], f"flat group {step}"))

        stacks = [self._stack(self._present(groups[g], f"flat group {g}"))
                  for g in range(self.n_flat_groups)]
        counts = {s.shape[0] for s in stacks}
        if len(counts) > 1:
            raise ValueError(
                f"flat groups hold differing numbers of frames {sorted(counts)}; "
                f"the scan does not divide evenly into {self.n_flat_groups} "
                f"groups, so the period or flat_cycle is probably wrong")
        return np.stack(stacks)

    def _flat_group_names(self) -> list[list[str]]:
        size = self.n_flat_groups
        groups: list[list[str]] = [[] for _ in range(size)]
        for position, name in enumerate(self._flat_files):
            groups[position % size].append(name)
        empty = [g for g, names in enumerate(groups) if not names]
        if empty:
            raise ValueError(
                f"flat group(s) {empty[:5]} have no frames: {len(self._flat_files)} "
                f"flats do not cover {size} groups (period {self.period} x "
                f"flat_cycle {self.flat_cycle})")
        return groups

    def read_darks(self) -> NDArray:
        return self._stack(self._present(self._dark_files, "dark"))

    def flat_intensity_scale(self, group: int) -> NDArray | None:
        """Ring-current normalisation for each flat of one group, at the
        flat's own timestamp."""
        names = self._flat_group_names()[group]
        stamps = self.log.timestamps[self.log.image_key == nx.KEY_FLAT]
        stamps = stamps[group::self.n_flat_groups]
        if self.missing_ok:
            # `read_flats` returns only the flats on disk.
            present = [self._resolve(name).exists() for name in names]
            stamps = stamps[np.asarray(present, dtype=bool)]
        return nx.intensity_scale(self._current(), stamps)

    # -- metadata ---------------------------------------------------------- #

    def _group_angles(self) -> NDArray:
        """Mean angle of each projection group; warns about wide groups."""
        angles = self.log.rotation[self.log.image_key == nx.KEY_PROJECTION]
        usable = angles[:self.n_projections * self.period]
        grouped = usable.reshape(self.n_projections, self.period)

        spread = float(np.max(grouped.max(axis=1) - grouped.min(axis=1)))
        if spread > ANGLE_SPREAD_WARNING_DEG:
            # Each group is reconstructed at a single angle.
            logger.warning(
                "projection groups span up to %.3f deg of rotation, which is "
                "treated as a single angle; the reconstruction will smear. "
                "A smaller period, or more projections, would reduce this.",
                spread)
        else:
            logger.debug("projection groups span up to %.4f deg", spread)
        return grouped.mean(axis=1)

    def metadata(self) -> ScanMetadata:
        if self._metadata is not None:
            return self._metadata
        metadata = nx.read_metadata(self.nexus_file)
        angles = self._group_angles()
        self._metadata = dataclasses.replace(
            metadata, angles=angles,
            max_angle_deg=float(angles.max()) if angles.size else None)
        return self._metadata

    def _current(self):
        if not self._beam_current_read:
            self._beam_current = nx.read_beam_current(self.nexus_file)
            self._beam_current_read = True
        return self._beam_current

    def corrections(self, index: int) -> LoaderCorrections:
        index = self.check_index(index)
        stamps = self.log.timestamps[self.log.image_key == nx.KEY_PROJECTION]
        start = index * self.period
        scale = nx.intensity_scale(self._current(),
                                   stamps[start:start + self.period])

        transform = self.orientation.transform_for(self._orientation_tag)
        return LoaderCorrections(
            intensity_scale=(np.ones(self.period) if scale is None else scale),
            flip_vertical=transform in ("flip_vertical", "rotate_180"),
            flip_horizontal=transform in ("flip_horizontal", "rotate_180"),
        )

    def describe(self) -> str:
        height, width = self.frame_shape
        return (f"{self.name} {self.scan}: {self.n_projections} projections x "
                f"{self.period} interlaced steps ({self._projection_files.size} "
                f"frames), {len(self._flat_files)} flats in "
                f"{self.n_flat_groups} groups, {len(self._dark_files)} darks, "
                f"{width}x{height} px")
