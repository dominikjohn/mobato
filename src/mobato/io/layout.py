"""Where results go on disk.

Results for a run go to `<root>/processed/<scan>/<run>/<channel>/`, where the
run directory names the backend and the full window, e.g. `umpa_w3`. Bulky
intermediates (`dx`, `dy`, `f`) go to the `scratch_cc` tree instead.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

#: Channels written to scratch_cc rather than processed.
SCRATCH_CHANNELS = frozenset({"dx", "dy", "f"})

#: Filename stems that differ from the channel name.
LEGACY_PREFIXES = {"Int_q": "IP", "attenuation": "att"}

#: Channels the legacy layout keeps beside the per-run directories rather than
#: inside one, e.g. `attenuation/` next to `w3/`.
SHARED_CHANNELS = frozenset({"attenuation"})


@dataclasses.dataclass(frozen=True)
class Layout:
    """Resolves channel/index pairs to paths.

    Parameters
    ----------
    root
        Results root. For DESY this is the beamtime directory holding
        `processed/` and `scratch_cc/`.
    scan
        Scan name.
    subdir
        Per-run directory, e.g. `umpa_w3`.
    split_scratch
        Route the bulky intermediate channels to `scratch_cc`.
    """

    root: Path
    scan: str
    subdir: str
    split_scratch: bool = True
    scratch_name: str = "scratch_cc"
    processed_name: str = "processed"
    #: Channels written beside the per-run directory instead of inside it.
    #: Empty by default; `SHARED_CHANNELS` gives the legacy arrangement.
    shared_channels: frozenset[str] = frozenset()

    def tree_for(self, channel: str) -> Path:
        if self.split_scratch and channel in SCRATCH_CHANNELS:
            return self.root / self.scratch_name / self.scan
        return self.root / self.processed_name / self.scan

    def channel_dir(self, channel: str) -> Path:
        if channel in self.shared_channels:
            return self.tree_for(channel) / channel
        return self.tree_for(channel) / self.subdir / channel

    def path(self, channel: str, index: int, suffix: str = ".tif") -> Path:
        prefix = LEGACY_PREFIXES.get(channel, channel)
        return self.channel_dir(channel) / f"{prefix}_{index:04d}{suffix}"

    def ensure(self, channels: list[str]) -> None:
        for channel in channels:
            self.channel_dir(channel).mkdir(parents=True, exist_ok=True)

    def run_dir(self) -> Path:
        """Where this run's provenance record lives."""
        return self.root / self.processed_name / self.scan / self.subdir

    def scan_trees(self) -> list[Path]:
        """The per-scan directories, one per tree this layout writes to."""
        trees = [self.root / self.processed_name / self.scan]
        if self.split_scratch:
            trees.append(self.root / self.scratch_name / self.scan)
        return trees

    def run_dirs(self) -> list[Path]:
        """Every directory belonging to this run, across both trees.

        Excludes the shared channels, which belong to the scan.
        """
        return [tree / self.subdir for tree in self.scan_trees()]

    def shared_dirs(self) -> list[Path]:
        """Directories for channels belonging to the scan, not to one run."""
        return [self.channel_dir(channel)
                for channel in sorted(self.shared_channels)]

    def scan_dir(self, name: str) -> Path:
        """A scan-level directory in the scratch tree, e.g. for the eigenflat
        cache, which every run over the scan shares."""
        tree = self.scratch_name if self.split_scratch else self.processed_name
        return self.root / tree / self.scan / name
