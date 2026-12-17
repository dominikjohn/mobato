"""Removing what a run wrote.

Targets are listed first and deleted only on request. Only directories the
layout itself writes are eligible, checked against resolved paths, and a
results root that contains the raw data is refused.
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
from pathlib import Path

from mobato.io.layout import Layout

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Target:
    """One directory that could be removed, and what is in it."""

    path: Path
    label: str
    files: int = 0
    bytes: int = 0

    @property
    def exists(self) -> bool:
        return self.path.is_dir()

    def describe(self) -> str:
        if not self.exists:
            return f"  {self.label:<16} {self.path}  (absent)"
        return (f"  {self.label:<16} {self.path}\n"
                f"  {'':<16} {self.files} file(s), {self.bytes / 1e9:.2f} GB")


class UnsafeTarget(Exception):
    """A path was proposed for deletion that this layout would never write."""


#: Sizes read at once while measuring; on a network filesystem each is a
#: round trip to the metadata server.
STAT_THREADS = 16


def measure(path: Path, label: str) -> Target:
    """Count what is under `path`, without following symlinks out of it.

    The directory listings give the file types; only the sizes take a call
    per file, made `STAT_THREADS` at a time.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    if not path.is_dir():
        return Target(path=path, label=label)
    entries, pending = [], [str(path)]
    while pending:
        try:
            with os.scandir(pending.pop()) as listing:
                for entry in listing:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        entries.append(entry)
        except OSError:          # removed while walking
            continue

    def size(entry) -> int:
        try:
            return entry.stat(follow_symlinks=False).st_size
        except OSError:          # removed while walking
            return 0

    with ThreadPoolExecutor(STAT_THREADS) as pool:
        total = sum(pool.map(size, entries, chunksize=256))
    return Target(path=path, label=label, files=len(entries), bytes=total)


def check_within(path: Path, permitted: list[Path]) -> None:
    """Raise unless `path` lies inside one of `permitted`, after resolving
    symlinks and `..` on both sides."""
    resolved = path.resolve()
    for root in permitted:
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        if resolved != root.resolve():
            return
    raise UnsafeTarget(
        f"{path} is not inside this scan's results ({', '.join(str(p) for p in permitted)}); "
        f"refusing to remove it")


def targets_for(layout: Layout, *, raw: Path | None = None,
                attenuation: bool = False,
                eigenflats: Path | None = None) -> list[Target]:
    """The directories removing this run would delete.

    `attenuation` adds the scan-level attenuation channel and `eigenflats`
    the cached bases; both are shared with other runs and excluded by
    default.
    """
    trees = layout.scan_trees()

    if raw is not None:
        # Refuse outright if the raw directory is inside the results tree.
        raw_resolved = raw.resolve()
        for tree in trees:
            try:
                raw_resolved.relative_to(tree.resolve())
            except ValueError:
                continue
            raise UnsafeTarget(
                f"the raw directory {raw} lies inside the results tree {tree}; "
                f"refusing to remove anything")

    found: list[Target] = []
    for path in layout.run_dirs():
        check_within(path, trees)
        found.append(measure(path, "run"))

    if attenuation:
        for path in layout.shared_dirs():
            check_within(path, trees)
            found.append(measure(path, "shared"))

    if eigenflats is not None:
        check_within(eigenflats, trees)
        found.append(measure(eigenflats, "eigenflats"))

    return found


def remove(targets: list[Target]) -> int:
    """Delete the targets that exist. Returns how many were removed."""
    removed = 0
    for target in targets:
        if not target.exists:
            continue
        shutil.rmtree(target.path)
        logger.info("removed %s (%d files, %.2f GB)",
                    target.path, target.files, target.bytes / 1e9)
        removed += 1
    return removed
