"""The eigenflat bases on disk, one file set per flat group.

Decomposing the flats is the most expensive part of preparing a scan, and the
result is the same for every projection, backend and process. Each flat group
is stored separately, so groups can be decomposed in parallel jobs and are
read back by later runs instead of being recomputed.

The cache directory is keyed by the settings that change the decomposition -
component count, block split, crop - and by the shape of the flats, so a
config that would decompose differently gets a directory of its own.
Components are stored as `.npy`, read into memory or optionally
memory-mapped.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from mobato.config import PrepConfig, RunConfig
from mobato.io.layout import Layout
from mobato.prep.eigenflats import EigenflatBasis

logger = logging.getLogger(__name__)

#: Version of the stored layout; part of the cache key.
FORMAT_VERSION = 1

#: The marker file, written last. A group without it counts as absent.
MARKER_SUFFIX = ".json"


def basis_key(config: PrepConfig, *, frame_shape: Sequence[int],
              n_flats: int, n_groups: int) -> str:
    """A short digest of the settings that change the decomposition.

    Excludes the backend, window and execution settings, so every backend
    over a scan shares one basis.
    """
    material = {
        "version": FORMAT_VERSION,
        "n_components": config.n_components,
        "split_flats": config.split_flats,
        "clip": repr(config.clip),
        "flat_bad_pixel_threshold": config.flat_bad_pixel_threshold,
        "flat_saturation": config.flat_saturation,
        "beam_current_correction": config.beam_current_correction,
        # Changes if the flats on disk change.
        "frame_shape": list(frame_shape),
        "n_flats": int(n_flats),
        "n_groups": int(n_groups),
    }
    blob = json.dumps(material, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


@dataclasses.dataclass(frozen=True)
class EigenflatCache:
    """Per-group eigenflat bases under one directory, which includes the key."""

    directory: Path
    #: Read the components memory-mapped instead of into memory. Every
    #: projection reads the whole component stack, so a memory-mapped basis
    #: is re-read from disk per projection unless the page cache holds it.
    #: For bases that do not fit in memory.
    mmap: bool = False

    # ----------------------------------------------------------------- paths

    def _stem(self, group: int) -> Path:
        return self.directory / f"group_{group:03d}"

    def marker_path(self, group: int) -> Path:
        return self._stem(group).with_suffix(MARKER_SUFFIX)

    def _array_path(self, group: int, name: str) -> Path:
        return self.directory / f"group_{group:03d}.{name}.npy"

    def preview_paths(self, group: int) -> tuple[Path, Path]:
        """The group's mean flat and component stack as TIFFs, for viewing."""
        return (self.directory / f"group_{group:03d}_mean.tif",
                self.directory / f"group_{group:03d}_components.tif")

    # ---------------------------------------------------------------- states

    def has(self, group: int) -> bool:
        """Whether this group is on disk and complete."""
        return self.marker_path(group).is_file()

    def missing(self, groups: Iterable[int]) -> list[int]:
        return [group for group in groups if not self.has(group)]

    def present(self, groups: Iterable[int]) -> list[int]:
        return [group for group in groups if self.has(group)]

    # ------------------------------------------------------------------- io

    def write(self, group: int, basis: EigenflatBasis) -> None:
        """Store one group's basis atomically.

        Each file is written under a temporary name and renamed into place,
        and the marker is written last.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        arrays = {
            "components": np.asarray(basis.components),
            "mean": np.asarray(basis.mean),
            "eigenvalues": np.asarray(basis.eigenvalues),
        }
        for name, array in arrays.items():
            final = self._array_path(group, name)
            temporary = final.with_name(f"{final.name}.tmp-{os.getpid()}")
            with open(temporary, "wb") as handle:
                np.save(handle, array, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, final)

        marker = {
            "group": int(group),
            "split": bool(basis.split),
            "n_components": int(basis.n_components),
            "frame_shape": [int(size) for size in basis.frame_shape],
            "dtype": str(arrays["components"].dtype),
        }
        final = self.marker_path(group)
        temporary = final.with_name(f"{final.name}.tmp-{os.getpid()}")
        temporary.write_text(json.dumps(marker, indent=2))
        os.replace(temporary, final)
        logger.debug("cached eigenflats for group %d in %s", group, self.directory)

    def write_preview(self, group: int, basis: EigenflatBasis) -> None:
        """Write the mean flat and the components as TIFFs beside the cache.

        The components go into one multi-page stack, which ImageJ/Fiji opens
        as a stack. Never raises: a failure is logged, and the cache stands.
        """
        mean_path, components_path = self.preview_paths(group)
        try:
            import tifffile

            self.directory.mkdir(parents=True, exist_ok=True)
            for path, data in ((mean_path, basis.mean),
                               (components_path, basis.components)):
                temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
                tifffile.imwrite(temporary, np.asarray(data, dtype=np.float32),
                                 imagej=True)
                os.replace(temporary, path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not write the eigenflat preview for group %d: %s",
                           group, exc)
            return
        logger.info("eigenflat preview: %s, %s (%d components)",
                    mean_path.name, components_path.name, basis.n_components)

    def has_preview(self, group: int) -> bool:
        return all(path.is_file() for path in self.preview_paths(group))

    def read(self, group: int) -> EigenflatBasis:
        """Read one group's basis back."""
        marker_path = self.marker_path(group)
        if not marker_path.is_file():
            raise FileNotFoundError(
                f"no cached eigenflats for group {group} in {self.directory}")
        marker = json.loads(marker_path.read_text())

        mode = "r" if self.mmap else None
        components = np.load(self._array_path(group, "components"), mmap_mode=mode)
        # Small; never memory-mapped.
        mean = np.load(self._array_path(group, "mean"))
        eigenvalues = np.load(self._array_path(group, "eigenvalues"))

        return EigenflatBasis(components=components, mean=mean,
                              eigenvalues=eigenvalues,
                              split=bool(marker.get("split", True)))

    def read_all(self, n_groups: int) -> list[EigenflatBasis]:
        """Every group's basis, in order. Raises if any is absent."""
        return [self.read(group) for group in range(n_groups)]

    # --------------------------------------------------------------- reporting

    def describe(self, n_groups: int) -> str:
        present = len(self.present(range(n_groups)))
        return (f"{present}/{n_groups} group(s) cached in {self.directory}")


def cache_for(config: RunConfig, loader) -> EigenflatCache | None:
    """The eigenflat cache for a config, or None if caching is off.

    Placed under the scan rather than the run directory, so that every
    backend over the scan shares it.
    """
    if not (config.prep.cache_eigenflats and config.prep.use_eigenflats):
        return None

    root = config.output.root or config.scan.path.parent
    layout = Layout(root=root, scan=config.scan.name,
                    subdir=config.results_subdir)
    key = basis_key(config.prep,
                    frame_shape=loader.frame_shape,
                    n_flats=flats_per_group(loader),
                    n_groups=loader.n_flat_groups)
    return EigenflatCache(directory=layout.scan_dir("eigenflats") / key)


def flats_per_group(loader) -> int:
    """The number of flats in one group, without reading them; 0 if unknown.

    Part of the cache key, so a changed flat set is not matched to an old
    basis.
    """
    for attribute in ("n_flats", "n_flats_per_group"):
        value = getattr(loader, attribute, None)
        if isinstance(value, int):
            return value
    return 0
