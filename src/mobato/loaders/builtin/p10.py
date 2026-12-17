"""DESY P10 modulator-stepped scans, on the Eiger.

The Eiger writes **one HDF5 file per frame**, named with two numbers::

    <raw>/<scan>/
        <prefix>_00001_data_000001.h5      group 00001, frame 1
        <prefix>_00001_data_000002.h5
        ...
        <prefix>_00002_data_000001.h5      group 00002

The five-digit group is one modulator position; the files inside it are that
position's frames, in acquisition order:

    [ flats | projections | flats ]
      count   count         count

The files do not record these boundaries, so `flats` and `projections` are
counts the config must give, from the beamtime log.

Nor do they record any geometry - energy, pixel size, distance or angles - so
all of it comes from `geometry:`; `metadata().missing()` lists what is unset.

The Eiger has no dark current, so the darks are zeros. Frames are usually
bitshuffle/LZ4 compressed, which needs `hdf5plugin`.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from mobato.loaders.base import ScanLoaderBase, ScanMetadata
from mobato.loaders.registry import register

logger = logging.getLogger(__name__)

#: Where the frames live inside each file.
DATA_PATH = "entry/data/data"

#: `<prefix>_00001_data_000001.h5`: the group, then the frame.
FILE_PATTERN = re.compile(r"_(\d{4,6})_data_(\d+)\.h5$")

#: Groups with fewer files than this are not modulator steps (e.g. alignment
#: acquisitions in the same directory).
MIN_GROUP_FILES = 200


@register(name="p10_eiger")
@register
class P10Loader(ScanLoaderBase):
    """Loader for DESY P10 Eiger scans, one HDF5 file per frame.

    Parameters
    ----------
    path
        Directory holding the scan directories. At P10 the raw tree carries
        a date and detector level, so this is typically
        `<beamtime>/raw/20250405/detectors/eiger`.
    scan
        Scan directory name.
    flats
        Flat frames at each end of a group. Required.
    projections
        Projection frames between them. Required.
    skip_groups
        Leading groups to ignore. Set to 1 to reproduce the output of the
        earlier P10 scripts, which dropped the first group.
    min_group_files
        Groups smaller than this are not modulator steps.
    """

    name = "p10"

    @classmethod
    def discover(cls, path: str | Path) -> list[str]:
        """Scan directories under `path` that contain per-frame HDF5 files."""
        path = Path(path)
        if not path.is_dir():
            return []
        found = []
        for entry in sorted(path.iterdir()):
            if entry.is_dir() and any(
                    FILE_PATTERN.search(file.name) for file in entry.glob("*.h5")):
                found.append(entry.name)
        return found

    def __init__(self, path: str | Path, scan: str, *,
                 flats: int | None = None, projections: int | None = None,
                 skip_groups: int = 0,
                 min_group_files: int = MIN_GROUP_FILES):
        self.path = Path(path)
        self.scan = scan
        self.base = self.path / scan
        if not self.base.is_dir():
            raise FileNotFoundError(f"no scan directory {self.base}")

        self.groups = self._find_groups(min_group_files, skip_groups)
        if not self.groups:
            raise FileNotFoundError(
                f"no modulator step groups in {self.base}. Files must be named "
                f"'<prefix>_<group>_data_<frame>.h5', and a group needs at "
                f"least {min_group_files} files (min_group_files lowers that).")

        self.flats, self.projections = self._require_counts(flats, projections)
        self._shape: tuple[int, int] | None = None
        logger.info("%s", self.describe())

    # -- the file table ---------------------------------------------------- #

    def _find_groups(self, minimum: int, skip: int) -> list[list[Path]]:
        grouped: dict[str, list[tuple[int, Path]]] = defaultdict(list)
        for file in self.base.glob("*.h5"):
            match = FILE_PATTERN.search(file.name)
            if match:
                grouped[match.group(1)].append((int(match.group(2)), file))

        # Sort by frame number, not lexically.
        kept = []
        for group_id in sorted(grouped):
            files = [file for _, file in sorted(grouped[group_id])]
            if len(files) >= minimum:
                kept.append(files)
            else:
                logger.info("group %s has %d file(s), below the %d needed for a "
                            "modulator step; ignored", group_id, len(files), minimum)
        if skip:
            logger.warning("skipping the first %d of %d group(s) as asked; "
                           "each group is a modulator position",
                           skip, len(kept))
            kept = kept[skip:]
        return kept

    def _require_counts(self, flats: int | None,
                        projections: int | None) -> tuple[int, int]:
        """The frame layout inside a group, which the files do not record."""
        if flats is None or projections is None:
            raise ValueError(
                f"the P10 loader needs 'flats' and 'projections': the number of "
                f"flat frames at each end of a group and the number of "
                f"projections between them. Nothing in the files records where "
                f"those boundaries fall. Each group here holds "
                f"{len(self.groups[0])} files, so flats and projections must "
                f"satisfy 2 * flats + projections <= {len(self.groups[0])}. Set "
                f"them under scan.options.")

        expected = 2 * flats + projections
        for index, group in enumerate(self.groups):
            if len(group) < flats + projections:
                raise ValueError(
                    f"group {index} holds {len(group)} files, too few for "
                    f"{flats} flats plus {projections} projections")
            if len(group) != expected:
                # Often a short trailing flat block, but also what a wrong
                # count looks like.
                logger.warning(
                    "group %d holds %d files, not the %d that %d flats either "
                    "side of %d projections implies",
                    index, len(group), expected, flats, projections)
        return flats, projections

    # -- shape ------------------------------------------------------------- #

    @property
    def n_projections(self) -> int:
        return self.projections

    @property
    def n_steps(self) -> int:
        return len(self.groups)

    @property
    def frame_shape(self) -> tuple[int, int]:
        if self._shape is None:
            self._shape = tuple(self._read(self.groups[0][0]).shape[-2:])
        return self._shape  # type: ignore[return-value]

    # -- reading ----------------------------------------------------------- #

    def _read(self, file: Path) -> NDArray:
        import h5py
        try:
            import hdf5plugin  # noqa: F401 - registers the codecs as a side effect
        except ImportError:
            # h5py reports compressed frames it cannot read as a filter error.
            logger.debug("hdf5plugin is not installed; compressed frames will fail")

        with h5py.File(file, "r") as handle:
            try:
                data = handle[DATA_PATH][()]
            except KeyError:
                raise KeyError(
                    f"{file.name} has no {DATA_PATH}; this does not look like a "
                    f"P10 Eiger frame file") from None
            except OSError as exc:
                raise OSError(
                    f"could not read {file.name}: {exc}. Eiger frames are "
                    f"usually bitshuffle/LZ4 compressed - install hdf5plugin "
                    f"('pip install mobato[p10]') if that is the filter it is "
                    f"missing.") from exc
        return np.squeeze(np.asarray(data, dtype=np.float32))

    def read_projection(self, index: int,
                        steps: Sequence[int] | None = None) -> NDArray:
        index = self.check_index(index)
        wanted = range(self.n_steps) if steps is None else list(steps)
        # Projections come after the leading flat block.
        return np.stack([self._read(self.groups[step][self.flats + index])
                         for step in wanted])

    def read_flats(self, step: int | None = None) -> NDArray:
        if step is not None:
            return np.stack([self._read(file) for file in self._flat_files(step)])
        return np.stack([self.read_flats(s) for s in range(self.n_steps)])

    def _flat_files(self, step: int) -> list[Path]:
        """One group's flats: the leading block, then the trailing one."""
        group = self.groups[step]
        before = group[:self.flats]
        after = group[self.flats + self.projections:
                      2 * self.flats + self.projections]
        return before + after

    def flat_split_index(self) -> int | None:
        """The length of the leading flat block."""
        return self.flats

    def read_darks(self) -> NDArray:
        # The Eiger has no dark current.
        return self.zero_darks()

    # -- metadata ---------------------------------------------------------- #

    def metadata(self) -> ScanMetadata:
        """Empty: the files hold only frames, so `missing()` names every
        geometry field the config must supply."""
        return ScanMetadata(
            source=f"p10:{self.base.name} (frames only; set geometry in the config)",
            detector="eiger",
            extra={"groups": self.n_steps,
                   "files_per_group": len(self.groups[0]),
                   "flats": self.flats, "projections": self.projections},
        )

    def describe(self) -> str:
        height, width = self.frame_shape
        return (f"{self.name} {self.scan}: {self.n_projections} projections x "
                f"{self.n_steps} steps, {width}x{height} px "
                f"({len(self.groups[0])} files per group: {self.flats} flats, "
                f"{self.projections} projections, {self.flats} flats)")
