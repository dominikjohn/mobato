"""The Paganin stage: the step-mean transmission, filtered for one material.

Retrieval writes `attenuation`, the mean sample over the mean reference over
all modulator steps, beside its signals. This stage divides each by its mean
over the background areas, filters it with Paganin's single-material filter

    T' = F^-1[ F[T] / (1 + z lambda (delta/beta) k^2 / (4 pi)) ]

(k the angular spatial frequency, z the propagation distance) and writes it
as `T` into the run's own directory, from which the attenuation is stitched
and reconstructed like any other. delta/beta is a material's, or for a stain
in a bulk material the contrast between them (`mobato.optics`).

The source is `paganin.source`, the run directory retrieval wrote to; the
filtered run is `results_subdir`, e.g. `tie_db250`.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
from numpy.typing import NDArray

from mobato.config import RunConfig
from mobato.io.layout import Layout
from mobato.io.writers import get_writer, read_tiff
from mobato.loaders import create_loader
from mobato.optics import wavelength_m
from mobato.pipeline.retrieve import (
    StageReport,
    _check_provenance,
    _open_task_db,
    _record_provenance,
    _run_passes,
)

logger = logging.getLogger(__name__)

#: Channel the step-mean transmission is read from, and the one written.
SOURCE_CHANNEL = "attenuation"
CHANNEL = "T"

#: Fraction of each side padded by reflection, so the filter does not wrap
#: one edge into the other.
PAD = 0.25


def paganin_filter(image: NDArray, *, delta_beta: float, distance_m: float,
                   wavelength: float, pixel_size_m: float,
                   pad: float = PAD) -> NDArray:
    """`image` (a transmission) through Paganin's low-pass filter."""
    from scipy import fft

    image = np.asarray(image, dtype=np.float64)
    if delta_beta <= 0 or distance_m <= 0:
        return image.astype(np.float32)
    height, width = image.shape
    py, px = int(round(height * pad)), int(round(width * pad))
    padded = np.pad(np.nan_to_num(image, nan=1.0), ((py, py), (px, px)),
                    mode="reflect")
    ky = 2 * math.pi * fft.fftfreq(padded.shape[0], d=pixel_size_m)
    kx = 2 * math.pi * fft.rfftfreq(padded.shape[1], d=pixel_size_m)
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    weight = distance_m * wavelength * delta_beta / (4 * math.pi)
    filtered = fft.irfft2(fft.rfft2(padded, workers=-1) / (1 + weight * k2),
                          s=padded.shape, workers=-1)
    return filtered[py:py + height, px:px + width].astype(np.float32)


def normalise(image: NDArray, mask: NDArray | None) -> NDArray:
    """`image` over its mean in the background areas, which sets the free
    beam to 1; as it is without areas or where they hold nothing finite."""
    if mask is None:
        return image
    values = image[mask]
    values = values[np.isfinite(values)]
    if values.size == 0 or not np.mean(values) > 0:
        return image
    return image / np.float32(np.mean(values))


def filter_settings(config: RunConfig, metadata) -> dict:
    """delta/beta, distance, wavelength and pixel size, checked."""
    paganin = config.paganin
    if paganin.delta_beta is None:
        raise ValueError("paganin.delta_beta is unset: the filter needs a "
                         "material's delta/beta")
    missing = [name for name in ("energy_ev", "pixel_size_m",
                                 "propagation_distance_m")
               if getattr(metadata, name) is None]
    if missing:
        raise ValueError(f"the Paganin filter needs geometry.{missing[0]}, "
                         f"which the scan does not record")
    return {"delta_beta": float(paganin.delta_beta),
            "distance_m": float(metadata.propagation_distance_m),
            "wavelength": wavelength_m(metadata.energy_ev),
            "pixel_size_m": float(metadata.pixel_size_m),
            "pad": float(paganin.pad)}


def background_of(config: RunConfig, shape) -> NDArray | None:
    """The mask of the background areas in a frame of `shape`, or None."""
    if not config.paganin.normalise:
        return None
    from mobato.prep.matching import background_mask
    try:
        return background_mask(tuple(shape), config.prep.background)
    except Exception as exc:  # noqa: BLE001 - incomplete or off the frame
        logger.warning("not normalising to the background: %s", exc)
        return None


def _filter_one(index: int, *, source, writer, settings, mask) -> dict:
    image = read_tiff(source.path(SOURCE_CHANNEL, index))
    if mask is not None and mask.shape != image.shape:
        mask = None
    writer.write(CHANNEL, index,
                 paganin_filter(normalise(image, mask), **settings))
    return {"index": index, "channels": [CHANNEL]}


def run_paganin(config: RunConfig, indices=None) -> StageReport:
    """Filter the step-mean transmission of `paganin.source` for every
    projection in `indices` (all present by default) into `T`."""
    from mobato.execution import get_executor

    started = time.monotonic()
    if not config.paganin.enabled:
        raise ValueError("paganin.enabled is false")
    if not config.paganin.source:
        raise ValueError("paganin.source is unset: the run directory whose "
                         "attenuation is filtered")
    loader = create_loader(config.scan.loader, config.scan.path, config.scan.name,
                           **config.scan.options)
    metadata = loader.metadata().overridden_by(config.geometry)
    settings = filter_settings(config, metadata)

    root = config.output.root or config.scan.path.parent
    source = Layout(root=root, scan=config.scan.name, subdir=config.paganin.source)
    layout = Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)
    if source.run_dir() == layout.run_dir():
        raise ValueError("paganin.source is the run's own directory; the "
                         "filtered T would overwrite the source's")
    writer = get_writer(config.output.writer, layout,
                        min_valid_bytes=config.output.min_valid_bytes)
    layout.ensure([CHANNEL])
    _check_provenance(config, layout, "paganin")

    present = sorted(i for i in range(loader.n_projections)
                     if source.path(SOURCE_CHANNEL, i).exists())
    if not present:
        raise FileNotFoundError(
            f"no step-mean transmission in {source.channel_dir(SOURCE_CHANNEL)}; "
            f"retrieval writes it beside its signals")
    indices = present if indices is None else [i for i in indices if i in set(present)]
    report = StageReport(stage="paganin", attempted=len(indices))
    todo = writer.missing([CHANNEL], indices)
    report.skipped = len(indices) - len(todo)
    logger.info("Paganin filter, delta/beta %g, %.3g m, %.4g keV, %.3g um "
                "pixels: %d of %d projection(s) to do", settings["delta_beta"],
                settings["distance_m"], metadata.energy_ev / 1000,
                settings["pixel_size_m"] * 1e6, len(todo), len(indices))
    if todo:
        first = read_tiff(source.path(SOURCE_CHANNEL, todo[0]))
        shared = {"source": source, "writer": writer, "settings": settings,
                  "mask": background_of(config, first.shape)}
        executor = get_executor(config.execution.executor,
                                config.execution.workers)
        database = _open_task_db(config, layout, "paganin", todo)
        _run_passes(config, executor, _filter_one, shared, todo, report,
                    database, "filtering")
        executor.close()
    report.duration_s = time.monotonic() - started
    _record_provenance(config, layout, "paganin", report, metadata)
    logger.info("%s", report.summary())
    return report


# --------------------------------------------------------------------------- #
# previews: a few slices per delta/beta
# --------------------------------------------------------------------------- #

#: Binned rows reconstructed per value, and full-resolution rows read above
#: and below them so the filter has the band's surroundings.
SWEEP_ROWS = 4
MARGIN_ROWS = 96

#: Most projections (or opposing pairs) a preview reconstructs from, evenly
#: spread.
MAX_PROJECTIONS = 2000

SCORES_NAME = "scores.jsonl"


def sweep_dir(config: RunConfig, row: int):
    """Where the previews of a row go, in the source run's directory."""
    root = config.output.root or config.scan.path.parent
    return Layout(root=root, scan=config.scan.name,
                  subdir=f"{config.results_subdir}/sweep_paganin/"
                         f"row{row:04d}").run_dir()


def preview_path(directory, value: float):
    return directory / f"delta_beta_{value:010.2f}.tif"


def read_scores(directory) -> dict[float, dict]:
    """The previews written so far, by delta/beta."""
    import json
    found = {}
    try:
        lines = (directory / SCORES_NAME).read_text().splitlines()
    except OSError:
        return {}
    for line in lines:
        try:
            entry = json.loads(line)
            found[float(entry["delta_beta"])] = entry
        except (ValueError, KeyError, TypeError):
            continue
    return found


def _band(frame_height: int, row: int, binning: int) -> tuple[int, int, slice]:
    """Full-resolution rows to read for `SWEEP_ROWS` binned rows from `row`,
    and those rows' place in the binned band."""
    top = max(0, row - MARGIN_ROWS)
    top -= (row - top) % binning
    top = max(0, top)
    bottom = min(frame_height, row + SWEEP_ROWS * binning + MARGIN_ROWS)
    bottom -= (bottom - top) % binning
    first = (row - top) // binning
    return top, bottom, slice(first, first + SWEEP_ROWS)


def run_paganin_sweep(config: RunConfig, values, *, row: int | None = None,
                      binning: int = 4) -> list[dict]:
    """Reconstruct `SWEEP_ROWS` binned rows from `row` (the middle by
    default) of the attenuation filtered at each delta/beta in `values`,
    from this run's step-mean transmission, in 1/cm. Each preview and its
    entry in `scores.jsonl` is written as soon as it is done.

    A double FOV scan's opposing projections are filtered, then stitched at
    `stitch.offset_px`.
    """
    import json

    import tifffile

    from mobato.io.writers import read_tiff_rows
    from mobato.pipeline.binning import bin_image
    from mobato.pipeline.reconstruct import MIN_RATIO, _frame_shape
    from mobato.pipeline.stitch_search import _stitch_stack, half_turn_pairs, spread
    from mobato.recon import create_backend
    from mobato.recon.geometry import ReconGeometry

    values = [float(v) for v in values]
    if not values:
        raise ValueError("a sweep needs at least one delta/beta")
    loader = create_loader(config.scan.loader, config.scan.path, config.scan.name,
                           **config.scan.options)
    metadata = loader.metadata().overridden_by(config.geometry)
    if metadata.angles is None:
        raise ValueError("the scan records no angles")
    settings = filter_settings(config.replace(paganin=config.paganin.replace(
        delta_beta=values[0])), metadata)
    angles = np.asarray(metadata.angles, dtype=float)
    root = config.output.root or config.scan.path.parent
    layout = Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)
    present = [i for i in range(len(angles))
               if layout.path(SOURCE_CHANNEL, i).exists()]
    if len(present) < 2:
        raise FileNotFoundError(f"fewer than two step-mean transmissions in "
                                f"{layout.channel_dir(SOURCE_CHANNEL)}")
    stitched = config.stitch.enabled
    if stitched:
        if config.stitch.offset_px is None:
            raise ValueError("stitch.offset_px is unset")
        have = set(present)
        pairs = spread([(i, j) for i, j in half_turn_pairs(angles)
                        if i in have and j in have], MAX_PROJECTIONS)
        indices = [i for pair in pairs for i in pair]
        used = [i for i, _ in pairs]
    else:
        indices = used = spread(present, MAX_PROJECTIONS)

    height, width = _frame_shape(layout.path(SOURCE_CHANNEL, present[0]))
    if row is None:
        row = height // 2 - SWEEP_ROWS * binning // 2
    top, bottom, keep = _band(height, row, binning)
    mask = background_of(config, (height, width))
    if mask is not None:
        band_mask = mask[top:bottom]
        if not band_mask.any():
            band_mask = np.broadcast_to(mask.any(axis=0), band_mask.shape)
    logger.info("reading rows %d-%d of %d projection(s)", top, bottom - 1,
                len(indices))

    from concurrent.futures import ThreadPoolExecutor

    def read(index):
        band = read_tiff_rows(layout.path(SOURCE_CHANNEL, index), (top, bottom))
        if mask is not None:
            band = normalise(band, band_mask)
        return bin_image(np.asarray(band, dtype=np.float32), binning)

    with ThreadPoolExecutor(max_workers=16) as pool:
        bands = dict(zip(indices, pool.map(read, indices)))

    backend = create_backend(config.recon.backend)
    geometry = ReconGeometry(
        pixel_size_m=metadata.pixel_size_m * binning,
        angles_deg=angles[used],
        axis_shift_px=0.0 if stitched else config.recon.axis_shift_px / binning,
        detector_distance_m=metadata.propagation_distance_m or 0.0)
    filtered_settings = dict(settings, pixel_size_m=settings["pixel_size_m"] * binning)

    directory = sweep_dir(config, row)
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for value in values:
        started = time.monotonic()
        filtered = {i: paganin_filter(band, **dict(filtered_settings,
                                                   delta_beta=value))
                    for i, band in bands.items()}
        if stitched:
            stack = _stitch_stack(np.stack([filtered[i] for i, _ in pairs]),
                                  np.stack([filtered[j] for _, j in pairs]),
                                  config.stitch.offset_px / binning, "T",
                                  config.stitch)
        else:
            stack = np.stack([filtered[i] for i in used])
        lines = -np.log(np.clip(np.nan_to_num(stack[:, keep, :], nan=1.0),
                                MIN_RATIO, None)).astype(np.float32)
        volume = np.asarray(backend(lines, geometry,
                                    ring_removal=config.recon.ring_removal,
                                    **config.recon.params))
        image = (volume if volume.ndim == 2 else volume[len(volume) // 2]) * 1e-2
        path = preview_path(directory, value)
        tifffile.imwrite(path, np.asarray(image, dtype=np.float32))
        entry = {"delta_beta": value, "row": row, "binning": binning,
                 "preview": path.name, "unit": "1/cm",
                 "seconds": round(time.monotonic() - started, 1)}
        with open(directory / SCORES_NAME, "a") as handle:
            handle.write(json.dumps(entry) + "\n")
        logger.info("delta/beta %g: %s (%.1f s)", value, path.name,
                    entry["seconds"])
        results.append(entry)
    return results
