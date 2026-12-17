"""The bin stage: binned copies of results, written beside the originals.

Separate from `recon.binning`, which bins projections only on their way into
the reconstruction. Either or both can be binned:

`bin.projections`
    The retrieved channels on disk, whatever the backend.
`bin.volume`
    The reconstructed slices, along all three axes so voxels stay cubic.

Output goes to `<subdir>_bin<N>` beside the source directory, so layout,
status and provenance treat it like any other run.

`bin_reconstruction` bins a finished volume after the fact, into
`reco_b<N>` (`reco_T_b<N>`, `reco_df_b<N>`) beside it in the same run, the
channel a reconstruction at binning N writes. With `delete_source`, the
full-resolution slices are deleted once every binned slice is written.
Each binned volume is recorded in `binned_volumes.json` in the run
directory, which says whether its source was deleted.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mobato.config import RunConfig
from mobato.execution import get_executor
from mobato.io.layout import Layout
from mobato.io.writers import get_writer, read_tiff
from mobato.pipeline.retrieve import (
    StageReport,
    _check_provenance,
    _open_task_db,
    _record_provenance,
    _run_passes,
)

logger = logging.getLogger(__name__)

#: The reconstruction's channel, binned along three axes.
VOLUME_CHANNEL = "reco"


def bin_image(image: NDArray, factor: int, method: str = "mean") -> NDArray:
    """Combine `factor` x `factor` blocks of the last two axes.

    Rows and columns that do not fill a block are dropped from the top and
    left.
    """
    if factor == 1:
        return image
    height, width = image.shape[-2:]
    trim_y, trim_x = height % factor, width % factor
    trimmed = image[..., trim_y:, trim_x:]
    new_height = (height - trim_y) // factor
    new_width = (width - trim_x) // factor
    blocks = trimmed.reshape(*trimmed.shape[:-2], new_height, factor,
                             new_width, factor)
    return _combine(blocks, (-3, -1), method)


def bin_volume(slices: NDArray, factor: int, method: str = "mean") -> NDArray:
    """Bin a block of up to `factor` slices (n, Y, X) into one slice, along all
    three axes. A short final block is binned rather than dropped."""
    binned = bin_image(np.asarray(slices, dtype=np.float64), factor, method)
    return _combine(binned, 0, method)


def _combine(data: NDArray, axis, method: str) -> NDArray:
    if method == "mean":
        return data.mean(axis=axis)
    if method == "sum":
        return data.sum(axis=axis)
    raise ValueError(f"bin.method must be 'mean' or 'sum', got {method!r}")


def binned_subdir(subdir: str, factor: int) -> str:
    """`umpa_w3` binned by 2 becomes `umpa_w3_bin2`."""
    return f"{subdir}_bin{factor}"


def _bin_one(index: int, *, source, writer, channels, factor, method) -> dict:
    """Bin every channel of one projection. Module-level so a pool can pickle it."""
    written = []
    for channel in channels:
        path = source.path(channel, index)
        if not path.exists():
            continue
        if path == writer.layout.path(channel, index):
            # Refuse to overwrite the full-resolution original.
            raise ValueError(
                f"binning {channel} would overwrite its own source at {path}")
        writer.write(channel, index, bin_image(read_tiff(path), factor, method))
        written.append(channel)
    if not written:
        raise FileNotFoundError(
            f"projection {index} has none of {', '.join(channels)} to bin")
    return {"index": index, "channels": written}


def _bin_slices(first: int, *, source, writer, factor, method, total) -> dict:
    """Bin slices `first` .. `first + factor` into one output slice."""
    block = []
    for offset in range(factor):
        index = first + offset
        if index >= total:
            break
        path = source.path(VOLUME_CHANNEL, index)
        if path.exists():
            block.append(read_tiff(path))
    if not block:
        raise FileNotFoundError(f"no {VOLUME_CHANNEL} slices at {first}")
    writer.write(VOLUME_CHANNEL, first // factor,
                 bin_volume(np.stack(block), factor, method))
    return {"index": first, "slices": len(block)}


def present_channels(layout: Layout, wanted: tuple[str, ...]) -> list[str]:
    """The channels that have files, in a stable order."""
    if wanted:
        return list(wanted)
    from mobato.status import COUNTED_CHANNELS

    found = []
    for channel in (*COUNTED_CHANNELS, "attenuation"):
        if channel == VOLUME_CHANNEL:
            continue                      # binned as a volume
        directory = layout.channel_dir(channel)
        if directory.is_dir() and any(directory.glob("*.tif")):
            found.append(channel)
    return found


def run_binning(config: RunConfig, indices=None) -> StageReport:
    """Write binned copies of the projections, the volume, or both.

    Does nothing when neither factor is set.
    """
    started = time.monotonic()
    config.check_complete_for("bin")

    report = StageReport(stage="bin")
    if not config.bin.enabled:
        logger.info("binning is off (bin.projections and bin.volume are 1)")
        return report

    root = Path(config.output.root or config.scan.path.parent)
    if config.bin.projections > 1:
        _bin_projections(config, root, report, indices)
    if config.bin.volume > 1:
        _bin_volume(config, root, report)

    report.duration_s = time.monotonic() - started
    logger.info("%s", report.summary())
    return report


def _layouts(config: RunConfig, root: Path, factor: int) -> tuple[Layout, Layout]:
    source = Layout(root=root, scan=config.scan.name,
                    subdir=config.results_subdir)
    target = Layout(root=root, scan=config.scan.name,
                    subdir=binned_subdir(config.results_subdir, factor))
    return source, target


def _bin_projections(config: RunConfig, root: Path, report: StageReport,
                     indices) -> None:
    factor = config.bin.projections
    source, target = _layouts(config, root, factor)

    channels = present_channels(source, config.bin.channels)
    if not channels:
        raise FileNotFoundError(
            f"nothing to bin in {source.run_dir()}: no channel there holds any "
            f"tiffs. Run the retrieval stage first, or set bin.channels if the "
            f"channels have unusual names.")
    logger.info("binning %s by %d into %s",
                ", ".join(channels), factor, target.run_dir().name)

    if indices is None:
        indices = _indices_present(source, channels[0])
    indices = list(indices)
    report.attempted += len(indices)

    writer = get_writer(config.output.writer, target,
                        clip=config.output.clip or None,
                        min_valid_bytes=config.output.min_valid_bytes)
    target.ensure(channels)
    _check_provenance(config, target, "bin")

    todo = writer.missing(channels, indices)
    report.skipped += len(indices) - len(todo)
    if todo:
        executor = get_executor(config.execution.executor, config.execution.workers)
        shared = {"source": source, "writer": writer, "channels": channels,
                  "factor": factor, "method": config.bin.method}
        database = _open_task_db(config, target, "bin", todo)
        _run_passes(config, executor, _bin_one, shared, todo, report, database,
                    "binning")
        executor.close()
    _record_provenance(config, target, "bin", report)


def _bin_volume(config: RunConfig, root: Path, report: StageReport) -> None:
    factor = config.bin.volume
    source, target = _layouts(config, root, factor)

    total = len(_indices_present(source, VOLUME_CHANNEL))
    if not total:
        raise FileNotFoundError(
            f"no {VOLUME_CHANNEL} slices in {source.channel_dir(VOLUME_CHANNEL)} "
            f"to bin. Run the reconstruction stage first.")

    # One task per output slice, each reading its own block of inputs.
    starts = list(range(0, total, factor))
    logger.info("binning %d slices by %d into %d, in %s",
                total, factor, len(starts), target.run_dir().name)
    report.attempted += len(starts)

    writer = get_writer(config.output.writer, target,
                        clip=config.output.clip or None,
                        min_valid_bytes=config.output.min_valid_bytes)
    target.ensure([VOLUME_CHANNEL])

    todo = [start for start in starts
            if not writer.exists(VOLUME_CHANNEL, start // factor)]
    report.skipped += len(starts) - len(todo)
    if not todo:
        return

    executor = get_executor(config.execution.executor, config.execution.workers)
    shared = {"source": source, "writer": writer, "factor": factor,
              "method": config.bin.method, "total": total}
    _run_passes(config, executor, _bin_slices, shared, todo, report, None,
                "volume binning")
    executor.close()


#: Binned volumes of a run and their sources, in the run directory.
BINNED_RECORD = "binned_volumes.json"


def read_binned(run_dir: Path) -> dict[str, dict]:
    """{binned channel: entry} from `binned_volumes.json`, for the binned
    channels whose directory exists. Empty without a record."""
    path = Path(run_dir) / BINNED_RECORD
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {channel: entry for channel, entry in data.items()
            if isinstance(entry, dict) and (Path(run_dir) / channel).is_dir()}


def _write_binned(run_dir: Path, channel: str, entry: dict) -> None:
    path = Path(run_dir) / BINNED_RECORD
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data[channel] = entry
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    temporary.replace(path)


def forget_binned(run_dir: Path, channel: str) -> None:
    """Drop `channel` from `binned_volumes.json`."""
    path = Path(run_dir) / BINNED_RECORD
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(data, dict) and channel in data:
        del data[channel]
        temporary = path.with_name(path.name + ".partial")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temporary.replace(path)


def _bin_block(paths: list[Path], index: int, *, writer, channel, factor,
               method) -> int:
    writer.write(channel, index,
                 bin_volume(np.stack([read_tiff(p) for p in paths]), factor,
                            method))
    return index


def bin_reconstruction(config: RunConfig, *, signal: str = "phase",
                       factor: int = 2, method: str = "mean",
                       delete_source: bool = False,
                       workers: int | None = None) -> StageReport:
    """Bin the reconstructed volume of `signal` by `factor` along all three
    axes, into `binned_volume_channel(factor, signal)` beside it.

    Consecutive slices in file order are combined, `factor` at a time; a
    short last block is binned rather than dropped. Slices already written
    are kept, so a rerun resumes. With `delete_source` the full-resolution
    slices are deleted, only once every binned slice exists.
    """
    from mobato.pipeline.reconstruct import VOLUMES, binned_volume_channel

    started = time.monotonic()
    if signal not in VOLUMES:
        raise ValueError(f"signal must be one of {', '.join(VOLUMES)}, "
                         f"got {signal!r}")
    if factor < 2:
        raise ValueError(f"the binning factor must be 2 or more, got {factor}")
    source_channel = VOLUMES[signal]
    target_channel = binned_volume_channel(factor, signal)
    root = Path(config.output.root or config.scan.path.parent)
    layout = Layout(root=root, scan=config.scan.name,
                    subdir=config.results_subdir)
    source_dir = layout.channel_dir(source_channel)
    indices = _indices_present(layout, source_channel)
    report = StageReport(stage=f"bin-{target_channel}")
    if not indices:
        raise FileNotFoundError(
            f"no {source_channel} slices in {source_dir} to bin. Reconstruct "
            f"first.")
    if indices != list(range(indices[0], indices[0] + len(indices))):
        logger.warning("%s has gaps in its slice numbers; binning the %d "
                       "slices present in order", source_channel, len(indices))

    paths = [layout.path(source_channel, index) for index in indices]
    blocks = [paths[k:k + factor] for k in range(0, len(paths), factor)]
    writer = get_writer(config.output.writer, layout)
    todo = [k for k in range(len(blocks))
            if not writer.exists(target_channel, k)]
    report.attempted = len(blocks)
    report.skipped = len(blocks) - len(todo)
    logger.info("binning %d %s slices by %d into %d %s slices (%d to write), "
                "by %s", len(paths), source_channel, factor, len(blocks),
                target_channel, len(todo), method)

    workers = workers or min(16, max(1, (os.cpu_count() or 2)))
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_bin_block, blocks[k], k, writer=writer,
                               channel=target_channel, factor=factor,
                               method=method): k for k in todo}
        for future in as_completed(futures):
            k = futures[future]
            try:
                future.result()
                report.succeeded += 1
            except Exception as exc:  # noqa: BLE001 - one block, not the volume
                report.failed.append((k, f"{type(exc).__name__}: {exc}"))
                logger.warning("binned slice %d failed: %s", k, exc)
            done += 1
            if done % max(1, len(todo) // 10) == 0 or done == len(todo):
                logger.info("binned %d of %d", done, len(todo))

    complete = not report.failed and all(
        writer.exists(target_channel, k) for k in range(len(blocks)))
    entry = {"source": source_channel, "signal": signal, "factor": factor,
             "method": method, "source_slices": len(paths),
             "slices": len(blocks), "complete": complete,
             "source_deleted": False,
             "time": dt.datetime.now().isoformat(timespec="seconds")}
    if delete_source and not complete:
        logger.warning("not deleting %s: the binned volume is incomplete",
                       source_dir)
    if delete_source and complete:
        # Recorded first, so the step still counts as reconstructed should
        # the deletion be interrupted.
        _write_binned(layout.run_dir(), target_channel,
                      dict(entry, source_deleted=True))
        logger.info("deleting the full-resolution %s (%d slices)",
                    source_dir, len(paths))
        if source_dir.name != source_channel or \
                source_dir.parent != layout.run_dir():
            raise RuntimeError(f"refusing to delete {source_dir}")
        shutil.rmtree(source_dir)
        entry["source_deleted"] = True
    _write_binned(layout.run_dir(), target_channel, entry)
    _record_provenance(config, layout, report.stage, report)
    report.duration_s = time.monotonic() - started
    logger.info("%s", report.summary())
    return report


def _indices_present(layout: Layout, channel: str) -> list[int]:
    """The projection indices a channel actually holds, in order."""
    directory = layout.channel_dir(channel)
    if not directory.is_dir():
        return []
    indices = []
    for path in directory.glob("*.tif"):
        stem = path.stem.rsplit("_", 1)[-1]
        if stem.isdigit():
            indices.append(int(stem))
    return sorted(indices)
