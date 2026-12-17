"""What a beamtime holds, and how far each scan has been processed.

Judged from the files on disk, so the listing stays correct when jobs die.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from pathlib import Path
from typing import Iterable

from mobato.io.layout import Layout

logger = logging.getLogger(__name__)

#: Processing stages, furthest first, and the channel whose presence marks
#: each; a scan reports the furthest stage it reached.
STAGE_MARKERS: tuple[tuple[str, str], ...] = (
    ("reconstructed", "reco"),
    ("integrated", "Int_q"),
    ("stitched", "dx_stitched"),
    ("retrieved", "dx"),
    # MIST writes no dx.
    ("retrieved", "df_pos"),
    ("retrieved", "df"),
)

#: Shown against each stage, so a listing reads at a glance.
STAGE_SYMBOLS = {
    "raw": "·",
    "retrieved": "▸",
    "stitched": "▸▸",
    "integrated": "▪",
    "reconstructed": "■",
}

#: Channels that measure progress, furthest first (`dx` for UMPA, `df` for
#: MIST).
PROGRESS_CHANNELS = ("reco", "Int_q", "dx", "df", "df_pos")

#: Channels worth counting for a progress figure.
COUNTED_CHANNELS = ("dx", "dy", "T", "df", "df_pos", "df_neg", "phase",
                    "dx_stitched", "T_stitched", "df_stitched",
                    "df_pos_stitched", "Int_q", "reco", "reco_T", "reco_df",
                    "attenuation")


@dataclasses.dataclass(frozen=True)
class ChannelCount:
    """How many projections of one channel are on disk."""

    channel: str
    present: int
    expected: int | None = None

    @property
    def complete(self) -> bool:
        return self.expected is not None and self.present >= self.expected

    def __str__(self) -> str:
        if self.expected is None:
            return f"{self.channel} {self.present}"
        return f"{self.channel} {self.present}/{self.expected}"


@dataclasses.dataclass(frozen=True)
class ScanStatus:
    """One scan, and how far it has got."""

    name: str
    loader: str
    stage: str
    counts: tuple[ChannelCount, ...] = ()
    n_projections: int | None = None
    subdir: str | None = None
    note: str | None = None

    @property
    def symbol(self) -> str:
        return STAGE_SYMBOLS.get(self.stage, "?")

    @property
    def progress(self) -> float:
        """Fraction of the furthest-reached channel present, 0 to 1. Empty
        channels are skipped."""
        by_channel = {count.channel: count for count in self.counts}
        for channel in PROGRESS_CHANNELS:
            count = by_channel.get(channel)
            if count is not None and count.expected and count.present:
                return min(1.0, count.present / count.expected)
        return 0.0

    def to_dict(self) -> dict:
        """Plain data, for `mobato scans --json`."""
        return {
            "name": self.name, "loader": self.loader, "stage": self.stage,
            "subdir": self.subdir, "n_projections": self.n_projections,
            "progress": round(self.progress, 4), "note": self.note,
            "counts": {count.channel: {"present": count.present,
                                       "expected": count.expected}
                       for count in self.counts},
        }

    def describe(self) -> str:
        counts = ", ".join(str(count) for count in self.counts) or "nothing yet"
        note = f"  [{self.note}]" if self.note else ""
        return f"{self.symbol} {self.name:<44} {self.stage:<14} {counts}{note}"


def _count(layout: Layout, channel: str, expected: int | None,
           limit: int = 100_000) -> ChannelCount:
    """Count the files in a channel directory with one listing."""
    directory = layout.channel_dir(channel)
    if not directory.is_dir():
        return ChannelCount(channel, 0, expected)
    present = 0
    for present, _ in enumerate(directory.glob("*.tif"), start=1):
        if present >= limit:
            break
    return ChannelCount(channel, present, expected)


def scan_status(root: Path, scan: str, subdir: str, *, loader: str = "",
                n_projections: int | None = None,
                channels: Iterable[str] = COUNTED_CHANNELS) -> ScanStatus:
    """How far `scan` has been processed, judged from what is on disk."""
    layout = Layout(root=root, scan=scan, subdir=subdir)

    counts = []
    for channel in channels:
        expected = None
        if channel in ("dx", "dy", "T", "df", "df_pos", "df_neg", "phase"):
            expected = n_projections
        counts.append(_count(layout, channel, expected))
    by_channel = {count.channel: count for count in counts}

    stage = "raw"
    for candidate, marker in STAGE_MARKERS:
        if by_channel.get(marker) and by_channel[marker].present > 0:
            stage = candidate
            break

    return ScanStatus(
        name=scan, loader=loader, stage=stage, subdir=subdir,
        n_projections=n_projections,
        counts=tuple(count for count in counts if count.present or count.expected),
    )


def last_activity(paths: Iterable[Path]) -> float | None:
    """When raw data last changed: the newest modification time of `paths`,
    their immediate subdirectories and the HDF5 files directly in them.

    A new frame changes its directory's time; a NeXus file written in place
    changes only its own. Only those entries are stat'ed, not the frames, so
    a folder of thousands of frames costs one directory read.
    """
    times = []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
            if not path.is_dir():
                continue
            with os.scandir(path) as entries:
                for entry in entries:
                    try:
                        if entry.name.endswith(".h5") or entry.is_dir():
                            times.append(entry.stat().st_mtime)
                    except OSError:
                        continue
        except OSError:
            continue
    return max(times, default=None)


def discover_scans(raw_dir: Path) -> list[tuple[str, str]]:
    """Every scan under `raw_dir`, as (scan name, loader name), from every
    registered loader."""
    from mobato.loaders import discover as discover_loaders

    found: dict[str, str] = {}
    for name, cls in sorted(discover_loaders().items()):
        try:
            names = cls.discover(raw_dir)
        except Exception as exc:  # noqa: BLE001
            logger.debug("loader %s could not list scans: %s", name, exc)
            continue
        for scan in names:
            # The first loader to claim a scan keeps it.
            found.setdefault(scan, name)
    return sorted(found.items())


def beamtime_status(beamtime: Path, *, subdir: str = "umpa_w3",
                    n_projections: int | None = None,
                    open_scans: bool = False) -> list[ScanStatus]:
    """Every scan in a beamtime and how far each has got.

    With `open_scans`, each scan's metadata is read for its projection count,
    which gives exact progress at the cost of one NeXus read per scan.
    """
    beamtime = Path(beamtime)
    raw = beamtime / "raw" if (beamtime / "raw").is_dir() else beamtime

    statuses = []
    for scan, loader_name in discover_scans(raw):
        expected = n_projections
        note = None
        if open_scans and expected is None:
            try:
                from mobato.loaders import create_loader
                expected = create_loader(loader_name, raw, scan).n_projections
            except Exception as exc:  # noqa: BLE001
                # e.g. a scan still being written, or one needing loader options.
                note = f"could not open: {type(exc).__name__}"
        statuses.append(scan_status(beamtime, scan, subdir, loader=loader_name,
                                    n_projections=expected))
        if note:
            statuses[-1] = dataclasses.replace(statuses[-1], note=note)
    return statuses


def format_table(statuses: list[ScanStatus]) -> str:
    """The listing as text, for the CLI."""
    if not statuses:
        return "No scans found."
    lines = [f"{len(statuses)} scan(s):"]
    lines.extend("  " + status.describe() for status in statuses)
    lines.append("")
    lines.append("  " + "   ".join(
        f"{symbol} {stage}" for stage, symbol in STAGE_SYMBOLS.items()))
    return "\n".join(lines)
