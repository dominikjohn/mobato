"""What the preview window shows for a step: the items it has written
(projections, flat groups, slices), the newest of them, and the images of
one. Without Qt, so it can be tested without a display."""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path

import numpy as np

from mobato.io.layout import LEGACY_PREFIXES, Layout

#: Channels shown per step, the first present of each preference in order.
CHANNELS = {
    "retrieve": ("dx", "dy", "T", "df", "df_pos"),
    "stitch": ("dx_stitched", "dy_stitched", "T_stitched", "df_stitched"),
    "integrate": ("Int_q",),
}

#: Steps with a preview, and how many images one item shows at most.
PANELS = {"prepare": 3, "retrieve": 3, "stitch": 3, "integrate": 1,
          "reconstruct": 1}

#: Seconds between looks for newer output while live.
POLL_S = 3.0


@dataclasses.dataclass(frozen=True)
class Item:
    """One thing a step wrote: a projection index, a flat group, a slice."""

    key: int
    label: str
    mtime: float


@dataclasses.dataclass(frozen=True)
class Panel:
    title: str
    image: np.ndarray | None
    path: Path | None = None
    #: Unit of the values, and what they are, shown on a colour bar beside
    #: the image.
    unit: str = ""
    quantity: str = ""


def _numbered(directory: Path, prefix: str, suffix: str) -> dict[int, float]:
    """`<prefix>_<n><suffix>` files in a directory: n to modification time."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(suffix)}$")
    found = {}
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                match = pattern.match(entry.name)
                if match:
                    try:
                        found[int(match.group(1))] = entry.stat().st_mtime
                    except OSError:
                        continue
    except OSError:
        return {}
    return found


class Source:
    """A step's output, as items to step through and images per item."""

    step: str = ""
    #: Whether the window follows the newest item. Otherwise it lists the
    #: items once and starts at the first.
    live: bool = True

    def items(self) -> list[Item]:
        raise NotImplementedError

    def load(self, item: Item) -> list[Panel]:
        raise NotImplementedError

    def choices(self) -> list[str]:
        """What else the source can show, e.g. the volumes; [] for nothing."""
        return []

    #: The choice shown, one of `choices()`.
    chosen: str = ""

    def choose(self, name: str) -> None:
        self.chosen = name

    @staticmethod
    def newest(items: list[Item]) -> Item | None:
        return max(items, key=lambda item: (item.mtime, item.key)) if items else None


class ProjectionSource(Source):
    """Retrieved, stitched or integrated projections: one image per channel,
    the same projection index in each."""

    def __init__(self, layout: Layout, step: str, channels: tuple[str, ...] | None = None):
        self.layout = layout
        self.step = step
        self.preferred = tuple(channels or CHANNELS[step])
        self.channels = self._present()

    def _present(self) -> tuple[str, ...]:
        """The preferred channels written so far, all of them before any."""
        present = [c for c in self.preferred
                   if self.layout.channel_dir(c).is_dir()]
        return tuple((present or list(self.preferred))[:PANELS[self.step]])

    def items(self) -> list[Item]:
        # Channels can appear after the window opens.
        self.channels = self._present()
        # The first channel decides what exists; the others follow it.
        channel = self.channels[0]
        prefix = LEGACY_PREFIXES.get(channel, channel)
        found = _numbered(self.layout.channel_dir(channel), prefix, ".tif")
        return [Item(index, f"projection {index}", mtime)
                for index, mtime in sorted(found.items())]

    def load(self, item: Item) -> list[Panel]:
        from mobato.io.writers import read_tiff
        panels = []
        for channel in self.channels:
            path = self.layout.path(channel, item.key)
            try:
                image = read_tiff(path)
            except Exception:  # noqa: BLE001 - not written yet, or partial
                image = None
            panels.append(Panel(channel, image, path))
        return panels


class EigenflatSource(Source):
    """A flat group's mean flat and its first components, from the cache.
    Browsed, not followed: groups are prepared all at once."""

    step = "prepare"
    live = False

    def __init__(self, directory: Path, components: int = 2):
        self.directory = Path(directory)
        self.components = components

    def items(self) -> list[Item]:
        found = _numbered(self.directory, "group", ".json")
        return [Item(group, f"flat group {group}", mtime)
                for group, mtime in sorted(found.items())]

    def load(self, item: Item) -> list[Panel]:
        from mobato.prep.cache import EigenflatCache
        basis = EigenflatCache(self.directory, mmap=True).read(item.key)
        panels = [Panel("mean flat", np.asarray(basis.mean, dtype=np.float32))]
        for k in range(min(self.components, basis.components.shape[0])):
            panels.append(Panel(f"component {k + 1}",
                                np.asarray(basis.components[k], dtype=np.float32)))
        return panels


#: Volumes of a run by label: their signal (`mobato.pipeline.reconstruct.VOLUMES`).
VOLUME_LABELS = {"Phase": "phase", "Attenuation": "attenuation",
                 "Dark field": "darkfield"}


class SliceSource(Source):
    """Reconstructed slices: `reco/` of a run, or of each half-turn
    `tNNN/reco` of an interlaced scan. With `volumes`, label to (directories,
    (quantity, unit)), each volume can be chosen, the first one shown.
    `live` while slices are being written: the window follows the newest;
    otherwise it is browsed."""

    step = "reconstruct"

    def __init__(self, directories: list[Path] | None = None,
                 quantity: tuple[str, str] = ("", ""), *,
                 volumes: dict[str, tuple[list[Path], tuple[str, str]]] | None = None,
                 chosen: str | None = None, live: bool = True):
        self.live = live
        self.volumes = volumes or {"Phase": (list(directories or []), quantity)}
        self.choose(chosen if chosen in self.volumes else next(iter(self.volumes)))

    def choices(self) -> list[str]:
        return list(self.volumes) if len(self.volumes) > 1 else []

    def choose(self, name: str) -> None:
        self.chosen = name
        directories, (self.quantity, self.unit) = self.volumes[name]
        self.directories = [Path(d) for d in directories]

    def items(self) -> list[Item]:
        items = []
        for number, directory in enumerate(self.directories):
            try:
                with os.scandir(directory) as entries:
                    files = sorted((e.name, e.stat().st_mtime) for e in entries
                                   if e.name.endswith(".tif"))
            except OSError:
                continue
            prefix = (f"{directory.parent.name} " if len(self.directories) > 1
                      else "")
            for position, (name, mtime) in enumerate(files):
                items.append(Item(number * 1_000_000 + position,
                                  f"{prefix}slice {position}, {name}", mtime))
        return items

    def path(self, item: Item) -> Path:
        directory = self.directories[item.key // 1_000_000]
        return directory / item.label.rsplit(", ", 1)[-1]

    def load(self, item: Item) -> list[Panel]:
        from mobato.io.writers import read_tiff
        path = self.path(item)
        title = (path.parent.parent.name if len(self.directories) > 1
                 else self.chosen.lower())
        return [Panel(title, read_tiff(path), path, self.unit, self.quantity)]


def source_for(facts, step: str) -> Source | None:
    """The preview of a step's output for a scan, or None if it has none."""
    wanted = step
    if step.startswith(("filter:", "bin:")):
        step = "reconstruct"
    if facts.config is None or step.split("_")[0] not in PANELS:
        return None
    layout = Layout(root=facts.root, scan=facts.name, subdir=facts.subdir)
    if step == "prepare":
        base = facts.root / "scratch_cc" / facts.name / "eigenflats"
        try:
            directories = [d for d in base.iterdir() if d.is_dir()]
        except OSError:
            return None
        if not directories:
            return None
        return EigenflatSource(max(directories, key=lambda d: d.stat().st_mtime))
    if step.startswith("reconstruct"):
        from mobato.pipeline.reconstruct import VOLUMES, volume_quantity
        # Followed while a job writes slices, browsed once they are done.
        writing = any(record.active for key, record in facts.jobs.items()
                      if key.startswith(("reconstruct", "filter:", "bin:")))
        if facts.scan_type == "interlaced":
            directories = sorted(layout.run_dir().glob("t[0-9][0-9][0-9]/reco"))
            return SliceSource(directories, volume_quantity(facts.config, "phase"),
                               live=writing)
        from mobato.gui.workflow import binned_states
        volumes = {}
        for label, signal in VOLUME_LABELS.items():
            directory = layout.channel_dir(VOLUMES[signal])
            if directory.is_dir():
                volumes[label] = ([directory], volume_quantity(facts.config, signal))
        for variant in facts.filters:
            run = Layout(root=facts.root, scan=facts.name, subdir=variant.name)
            if run.channel_dir("reco_T").is_dir():
                volumes[variant.title] = ([run.channel_dir("reco_T")],
                                          volume_quantity(variant.config,
                                                          "attenuation"))
        # Volumes binned after the fact, under their rows' titles.
        signals = {channel: signal for signal, channel in VOLUMES.items()}
        binned_titles = {}
        for state in binned_states(facts):
            if state.state != "done":
                continue
            _, run_name, channel = state.step.split(":", 2)
            variant = next((v for v in facts.filters if v.name == run_name),
                           None)
            run = Layout(root=facts.root, scan=facts.name, subdir=run_name)
            signal = signals.get(channel.rpartition("_b")[0], "phase")
            volumes[state.label] = ([run.channel_dir(channel)], volume_quantity(
                variant.config if variant is not None else facts.config,
                signal))
            binned_titles[state.step] = state.label
        signal = step.removeprefix("reconstruct_")
        chosen = next((label for label, s in VOLUME_LABELS.items()
                       if s == signal), None)
        if wanted.startswith("filter:"):
            chosen = next((v.title for v in facts.filters
                           if v.name == wanted.split(":")[1]), None)
        if wanted.startswith("bin:"):
            chosen = binned_titles.get(wanted)
        if not volumes:
            return None
        return SliceSource(volumes=volumes, chosen=chosen, live=writing)
    return ProjectionSource(layout, step)


def display_limits(image: np.ndarray, low: float = 1, high: float = 99
                   ) -> tuple[float, float]:
    """Grey levels from `low` to `high` percentile of the finite values, on a
    subsample so a large frame is quick."""
    flat = np.asarray(image, dtype=np.float32).ravel()
    if flat.size > 400_000:
        flat = flat[:: flat.size // 400_000]
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, (low, high))
    return float(lo), float(hi if hi > lo else lo + 1)
