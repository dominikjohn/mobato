"""DESY P05/P07 modulator-stepped tomography scans.

Layout::

    <raw>/<scan>_dpc_000/            one folder per modulator step
        <scan>_dpc_000_nexus.h5      frame table + acquisition metadata
        tiff0000/                    frames, sometimes directly in the folder
            ..._000000_dar.tif       darks    (image_key 2)
            ..._000040_ref.tif       flats    (image_key 1)
            ..._000140_img.tif       projections (image_key 0)

The NeXus scan log identifies each frame and carries the timestamps for the
ring-current normalisation. Frames are located through it, not by globbing.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from mobato.loaders.base import (LoaderCorrections, ScanLoaderBase,
                                 ScanMetadata, spread)
from mobato.loaders.builtin import desy_nexus as nx
from mobato.loaders.orientation import (
    Orientation,
    check_against_tag,
    read_orientation_tag,
)
from mobato.loaders.registry import register

logger = logging.getLogger(__name__)

#: Step folders end in `_DPC_NNN`, in either case.
STEP_PATTERN = re.compile(r"[Dd][Pp][Cc]_(\d+)$")

def read_frame(path: str | Path) -> NDArray:
    """Read one TIFF as float32, with tifffile or else Pillow."""
    try:
        import tifffile
        return np.asarray(tifffile.imread(str(path)), dtype=np.float32)
    except Exception:  # noqa: BLE001 - includes broken tifffile/imagecodecs builds
        from PIL import Image
        with Image.open(str(path)) as image:
            return np.asarray(image, dtype=np.float32)


@register(name="desy_p05")
@register(name="desy_p07")
@register
class DesyDpcLoader(ScanLoaderBase):
    """Loader for P05/P07 DPC scans. Registered as desy_dpc, desy_p05, desy_p07.

    Parameters
    ----------
    path
        The beamtime's `raw` directory.
    scan
        Scan name, i.e. the part before the `_dpc_NNN` marker.
    strict
        Require the marker to follow the scan name immediately, rather than
        allowing extra text between them. Without it, folders where the
        marker follows immediately are still preferred: `P04riS1_e` does not
        take the steps of `P04riS1_e1` when it has steps of its own.
    orientation
        How stored pixels map to mobato's frame. 'tag' (default) applies the
        file's TIFF Orientation tag; 'raw' or a transform name ('rotate_180',
        ...) override it, with a warning if they disagree with the file.
    missing_ok
        Tolerate frames listed in the NeXus file but absent on disk. Off by
        default, since eigenflats from a partial set of flats are subtly
        wrong. Regression fixtures, which are partial, turn it on.
    steps
        Restrict to a subset of modulator steps, for previews and tests.
    """

    name = "desy_dpc"

    @classmethod
    def discover(cls, path: str | Path) -> list[str]:
        """Scan names under `path`, from the `<scan>_dpc_NNN` folders."""
        path = Path(path)
        if not path.is_dir():
            return []
        marker = re.compile(r"^(.*?)_?[Dd][Pp][Cc]_\d+$")
        names = set()
        for entry in path.iterdir():
            if not entry.is_dir():
                continue
            match = marker.match(entry.name)
            if match and match.group(1):
                names.add(match.group(1))
        return sorted(names)

    @classmethod
    def scan_paths(cls, path: str | Path, scan: str) -> list[Path]:
        """The scan's `<scan>_dpc_NNN` folders."""
        path = Path(path)
        if not path.is_dir():
            return []
        marker = re.compile(r"^(.*?)_?[Dd][Pp][Cc]_\d+$")
        return sorted(entry for entry in path.iterdir() if entry.is_dir()
                      and (match := marker.match(entry.name))
                      and match.group(1) == scan)

    def __init__(self, path: str | Path, scan: str, *, strict: bool = False,
                 orientation: str = "tag", missing_ok: bool = False,
                 steps: Sequence[int] | None = None):
        self.path = Path(path)
        self.scan = scan.rstrip("/")
        self.strict = strict
        self.missing_ok = missing_ok
        self.orientation = Orientation(orientation)
        self._tag_checked = False

        self.step_folders = self._find_step_folders()
        if not self.step_folders:
            raise FileNotFoundError(
                f"no step folders matching {self.scan!r} + '_dpc_NNN' under {self.path}")
        if steps is not None:
            self.step_folders = [self.step_folders[i] for i in steps]

        self._nexus_files = [self._find_nexus(folder) for folder in self.step_folders]
        self._logs = [nx.read_scan_log(f) for f in self._nexus_files]
        self._check_steps_agree()

        self._frame_shape: tuple[int, int] | None = None
        self._metadata: ScanMetadata | None = None
        self._beam_currents: dict[int, object] = {}
        self._orientation_tag: int | None = None
        # Warn about missing frames once, not once per step.
        self._missing_warned: set[str] = set()

    # -- discovery --------------------------------------------------------- #

    def _find_step_folders(self) -> list[Path]:
        prefix = re.escape(self.scan)
        exact = re.compile(prefix + r"_?[Dd][Pp][Cc]_\d+$")
        loose = re.compile(prefix + r".*[Dd][Pp][Cc]_\d+$")
        directories = [p for p in self.path.iterdir() if p.is_dir()]
        folders = [p for p in directories if exact.match(p.name)]
        if not folders and not self.strict:
            folders = [p for p in directories if loose.match(p.name)]
        # Sort by step number, not lexically.
        def step_number(folder: Path) -> int:
            match = STEP_PATTERN.search(folder.name)
            return int(match.group(1)) if match else -1
        return sorted(folders, key=step_number)

    @staticmethod
    def _find_nexus(folder: Path) -> Path:
        candidates = sorted(folder.glob("*_nexus.h5"))
        if not candidates:
            raise FileNotFoundError(f"no *_nexus.h5 in {folder}")
        if len(candidates) > 1:
            logger.warning("%s holds %d nexus files; using %s",
                           folder, len(candidates), candidates[0].name)
        return candidates[0]

    def _check_steps_agree(self) -> None:
        """Check that every step describes the same scan."""
        counts = {log.n_projections for log in self._logs}
        if len(counts) > 1:
            detail = ", ".join(
                f"{f.name}: {log.n_projections}"
                for f, log in zip(self.step_folders, self._logs))
            raise ValueError(
                f"modulator steps disagree on projection count ({detail}). "
                f"A step may be broken or from a different scan; exclude it with "
                f"the 'steps' option.")

    # -- shape ------------------------------------------------------------- #

    @property
    def n_projections(self) -> int:
        return self._logs[0].n_projections

    @property
    def n_steps(self) -> int:
        return len(self.step_folders)

    @property
    def frame_shape(self) -> tuple[int, int]:
        # Cached on the instance: lru_cache would keep every loader alive.
        if self._frame_shape is None:
            first = self._first_projection()
            if first is None:
                raise FileNotFoundError(
                    f"no readable projection frames under {self.path}")
            self._frame_shape = tuple(read_frame(first).shape)
        return self._frame_shape

    # -- file resolution --------------------------------------------------- #

    def _resolve(self, step: int, relative: str) -> Path:
        """Frame path from the name recorded in the NeXus file.

        Falls back to a search when the recorded name omits the subdirectory.
        """
        folder = self.step_folders[step]
        direct = folder / relative
        if direct.exists():
            return direct
        bare = Path(relative).name
        flat = folder / bare
        if flat.exists():
            return flat
        matches = sorted(folder.rglob(bare))
        if matches:
            return matches[0]
        return direct  # report the expected path in the error

    def _files(self, step: int, key: int) -> list[Path]:
        return [self._resolve(step, name) for name in self._logs[step].files_of(key)]

    def _first_projection(self) -> Path | None:
        """The first projection frame present on disk, over all steps.

        Stops at the first one found: a step holds thousands of frames, and
        checking all of them takes tens of seconds on GPFS.
        """
        for step in range(self.n_steps):
            for name in self._logs[step].files_of(nx.KEY_PROJECTION):
                path = self._resolve(step, name)
                if path.exists():
                    return path
        return None

    def _require(self, step: int, key: int, label: str) -> list[Path]:
        """Frames of one kind, honouring `missing_ok`."""
        paths = self._files(step, key)
        present = [p for p in paths if p.exists()]
        if len(present) == len(paths):
            return paths
        if not self.missing_ok:
            example = next(p for p in paths if not p.exists())
            raise FileNotFoundError(
                f"step {step}: {len(paths) - len(present)} of {len(paths)} {label} "
                f"frames are missing (e.g. {example}). Pass missing_ok=True to use "
                f"the {len(present)} present - note this changes the eigenflats and "
                f"the dark average, so results will not match a full scan.")
        if not present:
            raise FileNotFoundError(f"step {step}: no {label} frames found on disk")
        if label not in self._missing_warned:
            self._missing_warned.add(label)
            logger.warning(
                "using %d of %d %s frames present on disk (the scan is "
                "incomplete; other steps are affected the same way). "
                "Eigenflats and the dark average will differ from a full scan.",
                len(present), len(paths), label)
        else:
            logger.debug("step %d: using %d of %d %s frames",
                         step, len(present), len(paths), label)
        return present

    # -- reading ----------------------------------------------------------- #

    @property
    def orientation_tag(self) -> int | None:
        """The detector's TIFF Orientation tag, read on first access."""
        if not self._tag_checked:
            first = self._first_projection()
            if first is not None:
                self._check_orientation(first)
        return self._orientation_tag

    def _check_orientation(self, path: Path) -> int | None:
        """Read the file's orientation tag, reporting any disagreement once."""
        if not self._tag_checked:
            self._orientation_tag = read_orientation_tag(path)
            check_against_tag(self.orientation, self._orientation_tag, path)
            logger.info("orientation: %s",
                        self.orientation.describe(self._orientation_tag))
            self._tag_checked = True
        return self._orientation_tag

    def _stack(self, paths: Sequence[Path]) -> NDArray:
        tag = self._check_orientation(paths[0]) if paths else None
        frames = [read_frame(p) for p in paths]
        stack = np.stack(frames).astype(np.float32)
        # Applied to projections, flats and darks alike, which are combined
        # pixel by pixel.
        return np.ascontiguousarray(self.orientation.apply(stack, tag))

    def read_projection(self, index: int,
                        steps: Sequence[int] | None = None) -> NDArray:
        index = self.check_index(index)
        wanted = range(self.n_steps) if steps is None else steps
        paths = []
        for step in wanted:
            files = self._logs[step].files_of(nx.KEY_PROJECTION)
            paths.append(self._resolve(step, files[index]))
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"projection {index} is missing {len(missing)} of {len(paths)} "
                f"step frames (e.g. {missing[0]})")
        return self._stack(paths)

    def read_flats(self, step: int | None = None) -> NDArray:
        if step is not None:
            return self._stack(self._require(step, nx.KEY_FLAT, "flat"))
        per_step = [self._stack(self._require(s, nx.KEY_FLAT, "flat"))
                    for s in range(self.n_steps)]
        counts = {a.shape[0] for a in per_step}
        if len(counts) > 1:
            # Only reachable with missing_ok.
            raise ValueError(
                f"steps have differing flat counts {sorted(counts)}; the scan is "
                f"incomplete in a way that cannot be stacked")
        return np.stack(per_step)

    def read_flats_sample(self, step: int, count: int):
        """`count` flats of one step, evenly spread; only those are read."""
        paths = self._require(step, nx.KEY_FLAT, "flat")
        indices = spread(len(paths), count)
        return indices, self._stack([paths[i] for i in indices])

    def read_darks(self) -> NDArray:
        # Step 0's darks serve for every step.
        return self._stack(self._require(0, nx.KEY_DARK, "dark"))

    def flat_split_index(self) -> int | None:
        """Flats taken before the first projection, counted from the scan log."""
        log = self._logs[0]
        flats = log.indices_of(nx.KEY_FLAT)
        projections = log.indices_of(nx.KEY_PROJECTION)
        if flats.size == 0 or projections.size == 0:
            return None
        if self.missing_ok:
            # Count among the frames present on disk.
            names = log.files_of(nx.KEY_FLAT)
            flats = np.array([index for index, name in zip(flats, names)
                              if self._resolve(0, name).exists()], dtype=int)
            if flats.size == 0:
                return None
        return int((flats < projections[0]).sum())

    # -- metadata ---------------------------------------------------------- #

    def metadata(self) -> ScanMetadata:
        if self._metadata is not None:
            return self._metadata
        metadata = nx.read_metadata(self._nexus_files[0])
        log = self._logs[0]
        angles = log.rotation[log.image_key == nx.KEY_PROJECTION]
        self._metadata = dataclasses.replace(
            metadata,
            angles=angles,
            max_angle_deg=float(angles.max()) if angles.size else None)
        return self._metadata

    def corrections(self, index: int) -> LoaderCorrections:
        """Ring-current normalisation for one projection's frames."""
        index = self.check_index(index)
        scales = []
        for step in range(self.n_steps):
            log = self._logs[step]
            stamps = log.timestamps[log.image_key == nx.KEY_PROJECTION]
            scale = nx.intensity_scale(self._beam_current(step), [stamps[index]])
            scales.append(1.0 if scale is None else float(scale[0]))
        transform = self.orientation.transform_for(self.orientation_tag)
        return LoaderCorrections(
            intensity_scale=np.asarray(scales, dtype=float),
            flip_vertical=transform in ("flip_vertical", "rotate_180"),
            flip_horizontal=transform in ("flip_horizontal", "rotate_180"),
        )

    def flat_intensity_scale(self, group: int) -> NDArray | None:
        """Ring-current normalisation for each flat of one step, at the flat's
        own timestamp."""
        log = self._logs[group]
        stamps = log.timestamps[log.image_key == nx.KEY_FLAT]
        if self.missing_ok:
            # `read_flats` returns only the flats on disk.
            present = [self._resolve(group, name).exists()
                       for name in log.files_of(nx.KEY_FLAT)]
            stamps = stamps[np.asarray(present, dtype=bool)]
        return nx.intensity_scale(self._beam_current(group), stamps)

    def _beam_current(self, step: int):
        if step not in self._beam_currents:
            self._beam_currents[step] = nx.read_beam_current(self._nexus_files[step])
        return self._beam_currents[step]

    def describe(self) -> str:
        log = self._logs[0]
        height, width = self.frame_shape
        return (f"{self.name} {self.scan}: {self.n_projections} projections x "
                f"{self.n_steps} steps, {log.n_flats} flats, {log.n_darks} darks, "
                f"{width}x{height} px, "
                f"orientation={self.orientation.describe(self.orientation_tag)}")
