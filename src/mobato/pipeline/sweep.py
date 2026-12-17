"""Sweeping a reconstruction parameter to choose it by eye.

Reconstructs one preview slice at each candidate value of the rotation-axis
shift or the stitch offset, and collects the previews in one directory, named
by value.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from pathlib import Path

import numpy as np

from mobato.config import RunConfig
from mobato.io.layout import Layout

logger = logging.getLogger(__name__)

#: Parameters a sweep can vary, and what has to be redone for each value.
SWEEPABLE = {
    # Only the reconstruction is redone.
    "axis_shift": ("recon", "axis_shift_px"),
    # The preview rows are stitched in memory and reconstructed
    # (mobato.pipeline.stitch_search).
    "stitch_offset": ("stitch", "offset_px"),
}


@dataclasses.dataclass(frozen=True)
class SweepResult:
    """One candidate value and where its preview was written."""

    value: float
    subdir: str
    directory: Path
    #: The collected preview image; None if the candidate failed.
    preview: Path | None = None
    ok: bool = True
    error: str | None = None


def sweep_subdir(config: RunConfig, parameter: str, value: float) -> str:
    """The working directory for one candidate, named by its value.

    Removed after its preview is collected, unless `keep_slices` is set.
    """
    return f"{config.results_subdir}/sweep_{parameter}/{value:.2f}"


def preview_dir(config: RunConfig, parameter: str) -> Path:
    """The directory the previews are collected in, named by the parameter."""
    root = config.output.root or config.scan.path.parent
    return Layout(root=root, scan=config.scan.name,
                  subdir=f"{config.results_subdir}/sweep_{parameter}").run_dir()


def preview_path(config: RunConfig, parameter: str, value: float) -> Path:
    """One candidate's preview file, named by its signed, zero-padded value.

    Alphabetical order puts positive values first; sort numerically if the
    order matters.
    """
    return preview_dir(config, parameter) / f"{parameter}_{value:+08.2f}.tif"


def run_sweep(config: RunConfig, parameter: str, values, *,
              rows: tuple[int, int] | None = None,
              binning: int = 4, indices=None,
              keep_slices: bool = False,
              stack_cache: dict | None = None) -> list[SweepResult]:
    """Reconstruct a preview at each candidate value.

    Parameters
    ----------
    parameter
        'axis_shift' or 'stitch_offset'.
    values
        Candidates to try.
    rows
        Detector rows to reconstruct, as (start, stop). A few are enough.
    binning
        Binning of the previews.
    keep_slices
        Keep each candidate's working directory as well as the collected
        preview.
    stack_cache
        For an axis-shift sweep, the projection stack is read once and kept
        here; pass the same dict to further sweeps over the same rows to
        reuse it.
    """
    if parameter not in SWEEPABLE:
        raise ValueError(
            f"cannot sweep {parameter!r}; expected one of "
            f"{', '.join(SWEEPABLE)}")

    values = [float(v) for v in values]
    if not values:
        raise ValueError("a sweep needs at least one value")

    started = time.monotonic()
    logger.info("sweeping %s over %d value(s): %.2f to %.2f",
                parameter, len(values), min(values), max(values))

    if parameter == "stitch_offset":
        return _sweep_stitch_offsets(config, values, rows=rows, binning=binning)

    cache = {} if stack_cache is None else stack_cache
    runner = functools.partial(_sweep_axis_shift, stack_cache=cache)
    results = []
    for value in values:
        subdir = sweep_subdir(config, parameter, value)
        root = config.output.root or config.scan.path.parent
        directory = Layout(root=root, scan=config.scan.name,
                           subdir=subdir).channel_dir("reco")
        try:
            runner(config, value, subdir, rows=rows, binning=binning,
                   indices=indices)
            preview = _collect_preview(config, parameter, value, directory,
                                       keep_slices=keep_slices)
            results.append(SweepResult(value, subdir, directory,
                                       preview=preview))
        except Exception as exc:  # noqa: BLE001
            # A failed candidate does not stop the sweep.
            message = f"{type(exc).__name__}: {exc}"
            logger.warning("%s=%.2f failed: %s", parameter, value, exc)
            results.append(SweepResult(value, subdir, directory, ok=False,
                                       error=message))

            # Two consecutive identical failures mean a setup problem; stop.
            failures = [r.error for r in results if not r.ok]
            if len(failures) >= 2 and failures[-1] == failures[-2]:
                raise RuntimeError(
                    f"every candidate is failing the same way, so this is not "
                    f"about the {parameter} value: {message}") from exc

    logger.info("sweep finished in %.1fs, %d of %d candidates usable",
                time.monotonic() - started,
                sum(r.ok for r in results), len(results))
    return results


def _collect_preview(config: RunConfig, parameter: str, value: float,
                     directory: Path, *, keep_slices: bool) -> Path | None:
    """Move this candidate's middle slice into the preview directory."""
    import shutil

    slices = sorted(directory.glob("reco_*.tif")) if directory.is_dir() else []
    if not slices:
        return None

    destination = preview_path(config, parameter, value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(slices[len(slices) // 2], destination)

    if not keep_slices:
        # Delete only the candidate's own directory, inside the sweep's.
        sweep_root = preview_dir(config, parameter).resolve()
        candidate = directory.resolve()
        if sweep_root in candidate.parents:
            shutil.rmtree(candidate.parent, ignore_errors=True)
        else:
            logger.warning("not removing %s: it is not inside %s",
                           candidate, sweep_root)
    return destination


def _preview_config(config: RunConfig, rows, binning: int) -> RunConfig:
    changes = {"binning": binning}
    if rows is not None:
        changes["rows"] = rows
    return config.replace(recon=config.recon.replace(enabled=True, **changes))


def _sweep_axis_shift(config: RunConfig, value: float, subdir: str, *,
                      rows, binning: int, indices, stack_cache: dict) -> None:
    """Reconstruct at one candidate axis shift. Nothing else is redone."""
    from mobato.pipeline.reconstruct import run_reconstruction

    run_reconstruction(_preview_config(config, rows, binning), indices=indices,
                       subdir=subdir, axis_shift_px=value,
                       stack_cache=stack_cache)


def _sweep_stitch_offsets(config: RunConfig, values, *, rows,
                          binning: int) -> list[SweepResult]:
    """The stitch-offset sweep of `stitch_search`, from the first of `rows`,
    in the channel the config reconstructs (the transmission unless it is the
    integrated phase)."""
    from mobato.pipeline.stitch_search import (
        preview_path as stitch_preview, run_stitch_sweep, sweep_dir)

    channel = "Int_q" if config.recon.channel == "Int_q" else "T"
    row = rows[0] if rows is not None else None
    entries = run_stitch_sweep(config, values, row=row, channel=channel,
                               binning=binning)
    directory = sweep_dir(config, channel, entries[0]["row"])
    return [SweepResult(entry["offset"], directory.name, directory,
                        preview=stitch_preview(directory, entry["offset"])
                        if "error" not in entry else None,
                        ok="error" not in entry, error=entry.get("error"))
            for entry in entries]


def load_previews(results: list[SweepResult]) -> dict[float, np.ndarray]:
    """Read back each candidate's preview slice, for display side by side."""
    from mobato.io.writers import read_tiff

    previews: dict[float, np.ndarray] = {}
    for result in results:
        if not result.ok:
            continue
        if result.preview is not None and result.preview.is_file():
            previews[result.value] = read_tiff(result.preview)
            continue
        # No collected preview: read the candidate's own directory.
        if result.directory.is_dir():
            slices = sorted(result.directory.glob("reco_*.tif"))
            if slices:
                previews[result.value] = read_tiff(slices[len(slices) // 2])
    return previews
