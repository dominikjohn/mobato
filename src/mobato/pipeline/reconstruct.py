"""The reconstruction stage: projections in, a volume of slices out.

Detector rows are read, reconstructed and written in blocks, so memory holds
one block of projections and its slices at a time: `recon.chunk_rows` rows,
or as many as fit in `BLOCK_BYTES`. Reading and each block are logged.
SLURM array tasks share the blocks through the task database; blocks whose
slices are all written are skipped, so a requeued task does only the rest.

Besides the phase (`recon.channel`) the attenuation and the dark field can
be reconstructed, each into its own directory (`VOLUMES`): -ln T, and the
dark-field signal, -ln df for UMPA and MIST's df_pos as it is. A stitched
scan's are reconstructed from their stitched channels.
"""

from __future__ import annotations

import logging
import time

import numpy as np
from numpy.typing import NDArray

from mobato.config import RunConfig
from mobato.io.layout import Layout
from mobato.io.writers import get_writer, read_tiff_rows
from mobato.loaders import create_loader
from mobato.pipeline.binning import bin_image
from mobato.pipeline.retrieve import (
    StageReport,
    _check_provenance,
    _open_task_db,
    _record_provenance,
)
from mobato.recon.base import create_backend
from mobato.recon.geometry import ReconGeometry

logger = logging.getLogger(__name__)

#: Channel the reconstructed slices are written to.
VOLUME_CHANNEL = "reco"

#: Signals a volume can be reconstructed from, and the channel each writes to.
VOLUMES = {"phase": VOLUME_CHANNEL, "attenuation": "reco_T",
           "darkfield": "reco_df"}


def binned_volume_channel(binning: int, signal: str = "phase") -> str:
    """The channel a reconstruction at `binning` writes to when several
    binnings share a directory: `reco_b2`, `reco_T_b4`, ..."""
    return f"{VOLUMES[signal]}_b{binning}"


def signal_source(config: RunConfig, signal: str) -> tuple[str, bool]:
    """(projection channel, whether -ln is taken) of a signal's volume."""
    if signal == "phase":
        return config.recon.channel, False
    if signal == "attenuation":
        channel, log = "T", True
    elif signal == "darkfield":
        # The backend says which channel holds the dark field and whether it
        # is a ratio of visibilities (-ln taken) or a diffusion coefficient.
        from mobato.retrieval import get_backend_class
        try:
            backend = get_backend_class(config.retrieval.backend)
        except Exception:  # noqa: BLE001 - an unknown backend keeps the defaults
            backend = None
        channel = getattr(backend, "darkfield_channel", "df")
        log = getattr(backend, "darkfield_log", True)
    else:
        raise ValueError(f"unknown signal {signal!r}; expected "
                         f"{', '.join(VOLUMES)}")
    if config.stitch.enabled:
        from mobato.pipeline.stitch import stitched_name
        channel = stitched_name(channel)
    return channel, log


def volume_quantity(config: RunConfig, signal: str) -> tuple[str, str]:
    """(name, unit) of a signal's reconstructed values. The attenuation is
    written in 1/cm; the dark field is not calibrated."""
    if signal == "phase":
        if config.recon.electron_density and config.recon.channel in PHASE_CHANNELS:
            return "Electron density", "1/nm³"
        return "Phase", "1/m"
    if signal == "attenuation":
        return "Linear attenuation coefficient", "1/cm"
    return "Dark field", "a.u."


#: Channels holding a phase in radians, whose reconstruction is k * delta
#: in 1/m and can be given as electron density.
PHASE_CHANNELS = ("Int_q", "phase")


def electron_density_factor(energy_ev: float) -> float:
    """1/nm^3 (electrons) per 1/m of reconstructed phase: rho_e = k delta / (r_e lambda)."""
    import scipy.constants as constants

    wavelength = constants.h * constants.c / (energy_ev * constants.e)
    r_e = constants.physical_constants["classical electron radius"][0]
    return 1.0 / (r_e * wavelength) / 1e27


#: Smallest transmission or visibility ratio taken the logarithm of.
MIN_RATIO = 1e-4

#: Projections read at once. Reading is latency-bound on a cluster file
#: system, so threads help even under the GIL.
READ_THREADS = 16

#: Memory a block of rows may take, its projections and its slices together,
#: when `recon.chunk_rows` is unset; a quarter of a 128 GB job.
BLOCK_BYTES = 32e9


def load_projection_stack(layout: Layout, channel: str, indices: list[int],
                          binning: int = 1,
                          rows: tuple[int | None, int | None] | None = None,
                          *, log: bool = False) -> NDArray:
    """Read the projections to reconstruct from, as (n_angles, rows, cols).

    With `rows`, only those rows are read from each file where its format
    allows; with `log`, -ln of each is returned. Progress is logged every
    tenth for a long read.
    """
    from concurrent.futures import ThreadPoolExecutor

    def read(index: int) -> NDArray:
        image = bin_image(read_tiff_rows(layout.path(channel, index), rows),
                          binning)
        if log:
            image = -np.log(np.clip(image, MIN_RATIO, None))
        return image

    frames: list[NDArray] = []
    step = max(1, len(indices) // 10) if len(indices) >= 100 else len(indices)
    where = f"rows {rows[0]}-{rows[1] - 1}" if rows and None not in rows else "all rows"
    with ThreadPoolExecutor(max_workers=READ_THREADS) as pool:
        for start in range(0, len(indices), step):
            frames += pool.map(read, indices[start:start + step])
            if step < len(indices):
                logger.info("read %d of %d projections, %s", len(frames),
                            len(indices), where)
    return np.stack(frames).astype(np.float32)


def _frame_shape(path) -> tuple[int, int]:
    """(rows, cols) of a TIFF, from its header where tifffile can."""
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as handle:
            return tuple(handle.pages[0].shape[-2:])
    except Exception:  # noqa: BLE001 - no tifffile, or an odd file
        from mobato.io.writers import read_tiff
        return tuple(read_tiff(path).shape[-2:])


def row_blocks(height: int, rows, binning: int, n_angles: int, width: int,
               chunk_rows: int | None, budget: float = BLOCK_BYTES
               ) -> list[tuple[int, int]]:
    """Blocks of detector rows (start, stop), each a whole number of binning
    steps, together the rows binning the whole range would use (it drops
    the leftover at the top). `chunk_rows` binned rows each, or as many as
    `budget` holds of projections (n_angles x width) and slices (width^2)."""
    start, stop, _ = slice(*(rows or (None, None))).indices(height)
    start += (stop - start) % binning
    total = (stop - start) // binning
    if total <= 0:
        return []
    binned_width = max(1, width // binning)
    per_row = 4.0 * (n_angles * binned_width + binned_width ** 2)
    size = chunk_rows or max(1, int(budget // per_row))
    return [(start + b * binning, start + min(b + size, total) * binning)
            for b in range(0, total, size)]


def run_reconstruction(config: RunConfig, indices=None, *,
                       subdir: str | None = None,
                       axis_shift_px: float | None = None,
                       stack_cache: dict | None = None,
                       volume_channel: str | None = None,
                       signal: str = "phase") -> StageReport:
    """Reconstruct a volume of `signal`: the phase from `recon.channel`, the
    attenuation or the dark field (`signal_source`).

    `indices` selects the projections used, not the slices produced.
    `subdir` and `axis_shift_px` override the output directory and the
    rotation axis for one call. `stack_cache` keeps the projection stack
    between calls that read the same projections, rows and binning, as a
    sweep over the axis shift does. `volume_channel` names the directory the
    slices go to, e.g. `binned_volume_channel(2)`; by default the signal's
    own, `VOLUMES`.
    """
    started = time.monotonic()
    config.check_complete_for("reconstruct")

    if not config.recon.enabled:
        raise ValueError(
            "recon.enabled is false. Set it, and recon.channel, to reconstruct.")

    loader = create_loader(config.scan.loader, config.scan.path, config.scan.name,
                           **config.scan.options)
    metadata = loader.metadata().overridden_by(config.geometry)
    if metadata.pixel_size_m is None:
        raise ValueError(
            "reconstruction needs geometry.pixel_size_m, which the scan does "
            "not record and the config does not set")

    root = config.output.root or config.scan.path.parent
    source = Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)
    # Read projections from the run's own directory; write wherever asked.
    layout = source if subdir is None else Layout(
        root=root, scan=config.scan.name, subdir=subdir)
    writer = get_writer(config.output.writer, layout,
                        clip=config.output.clip or None,
                        min_valid_bytes=config.output.min_valid_bytes)
    if volume_channel is None:
        volume_channel = VOLUMES[signal]
    layout.ensure([volume_channel])
    # A per-binning record, so binnings in one directory do not conflict.
    stage = ("reconstruct" if volume_channel == VOLUME_CHANNEL
             else f"reconstruct-{volume_channel}")
    if subdir is None:
        # Only a reconstruction into the run's own directory is checked.
        _check_provenance(config, layout, stage)

    channel, log = signal_source(config, signal)
    angles = metadata.angles
    if angles is None:
        raise ValueError(
            "the scan records no projection angles, so the geometry cannot be "
            "built. Set geometry.max_angle_deg and geometry.n_projections.")

    available = [i for i in range(len(angles)) if source.path(channel, i).exists()]
    if not available:
        hint = ("Run the earlier stages first." if signal == "phase" else
                f"Stitch it first: mobato run --stage stitch --channel "
                f"{channel.removesuffix('_stitched')}."
                if channel.endswith("_stitched") else
                "The retrieval writes it only with its dark field on."
                if signal == "darkfield" else "Run the retrieval first.")
        raise FileNotFoundError(
            f"no {channel} projections to reconstruct (looked in "
            f"{source.channel_dir(channel)}). {hint}")

    if indices is None:
        indices = available
    else:
        indices = [i for i in indices if i in set(available)]
    if len(indices) < 2:
        raise ValueError(
            f"only {len(indices)} projection(s) of {channel} are available; a "
            f"reconstruction needs at least 2")

    logger.info("reconstructing the %s from %d projection(s) of %s%s into %s",
                signal, len(indices), "-ln " if log else "", channel,
                volume_channel)

    scale = 1.0
    if (signal == "phase" and config.recon.electron_density
            and channel in PHASE_CHANNELS):
        if not metadata.energy_ev:
            raise ValueError(
                "writing electron density needs the energy, which the scan "
                "does not record and the config does not set: set "
                "geometry.energy_ev, or recon.electron_density: false for "
                "the phase per metre")
        scale = electron_density_factor(metadata.energy_ev)
        logger.info("writing electron density in 1/nm^3: %.4g per 1/m at "
                    "%.4g keV", scale, metadata.energy_ev / 1000)
    elif signal == "attenuation":
        # The linear attenuation coefficient in 1/cm.
        scale = 1e-2
        logger.info("writing the linear attenuation coefficient in 1/cm")

    binning = config.recon.binning
    geometry = ReconGeometry(
        # Binning scales the pixel size up and the axis shift down.
        pixel_size_m=metadata.pixel_size_m * binning,
        angles_deg=np.asarray(angles)[indices],
        axis_shift_px=(config.recon.axis_shift_px if axis_shift_px is None
                       else axis_shift_px) / binning,
        detector_distance_m=metadata.propagation_distance_m or 0.0,
    )
    backend = create_backend(config.recon.backend)

    def load(rows) -> NDArray:
        """The projections of `rows`, with the Moosmann ring filter if set: on the
        intensities before -ln, else on the line integrals."""
        jm = config.recon.ring_filter_jm
        stack = load_projection_stack(source, channel, indices, binning, rows,
                                      log=log and not jm)
        if jm:
            from mobato.recon.rings import jm_ring_filter
            stack = jm_ring_filter(stack, intensities=log,
                                   kernels=config.recon.ring_filter_kernels,
                                   max_correction=config.recon.ring_filter_max)
            if log:
                stack = -np.log(np.clip(stack, MIN_RATIO, None))
            stack = stack.astype(np.float32, copy=False)
        return stack

    height, width = _frame_shape(source.path(channel, indices[0]))
    if stack_cache is not None:
        # A sweep over a few rows: read once, kept for the next candidate.
        key = (str(source.channel_dir(channel)), tuple(indices), binning,
               config.recon.rows, log, config.recon.ring_filter_jm)
        if key not in stack_cache:
            stack_cache[key] = load(config.recon.rows)
        cached = stack_cache[key]
        blocks = [None]
        total_rows = cached.shape[1]
    else:
        blocks = row_blocks(height, config.recon.rows, binning, len(indices),
                            width, config.recon.chunk_rows)
        total_rows = sum(stop - start for start, stop in blocks) // binning
        logger.info("%d projections of %dx%d, %d slices in %d block(s) of up "
                    "to %d", len(indices), height, width, total_rows,
                    len(blocks), (blocks[0][1] - blocks[0][0]) // binning
                    if blocks else 0)

    report = StageReport(stage="reconstruct", attempted=total_rows)
    written = 0

    def reconstruct(projections: NDArray, start: int, chunk: int) -> int:
        """Reconstruct `projections` in chunks of rows; write the slices from
        index `start`. Returns how many were written."""
        count = 0
        for first in range(0, projections.shape[1], chunk):
            last = min(first + chunk, projections.shape[1])
            volume = backend(projections[:, first:last, :], geometry,
                             ring_removal=config.recon.ring_removal,
                             **config.recon.params)
            # A 2-D result is one slice; add the slice axis in front.
            volume = np.asarray(volume)
            if scale != 1.0:
                volume = volume * np.float32(scale)
            if volume.ndim == 2:
                volume = volume[np.newaxis]
            for offset, slice_image in enumerate(volume):
                writer.write(volume_channel, start + first + offset, slice_image)
                count += 1
        return count

    if blocks == [None]:
        written = reconstruct(cached, 0, config.recon.chunk_rows
                              or cached.shape[1])
    else:
        # Each block's first slice, and the blocks with a slice missing.
        firsts = [(first - blocks[0][0]) // binning for first, _ in blocks]
        sizes = [(stop - first) // binning for first, stop in blocks]
        def missing(k: int) -> bool:
            return any(not layout.path(volume_channel, i).exists()
                       for i in range(firsts[k], firsts[k] + sizes[k]))

        todo = [k for k in range(len(blocks)) if missing(k)]
        if len(todo) < len(blocks):
            logger.info("%d of %d block(s) already written", len(blocks) - len(todo),
                        len(blocks))
        # Array tasks share the blocks through the task database, each taking
        # the next one free; a requeued task finds only what is missing. A
        # block is long work: one held by another task stays with it until
        # its lease runs out, rather than being started twice.
        database = (_open_task_db(config, layout, stage, todo, take_over=False)
                    if todo else None)
        claimed = iter(database) if database is not None else iter(todo)
        for k in claimed:
            if not missing(k):
                # Written by another task since this one looked.
                if database is not None:
                    database.complete(k)
                continue
            first, stop = blocks[k]
            logger.info("block %d of %d: rows %d-%d", k + 1, len(blocks), first,
                        stop - 1)
            try:
                projections = load((first, stop))
                logger.info("projection stack %s, %.1f MB", projections.shape,
                            projections.nbytes / 1e6)
                written += reconstruct(projections, firsts[k], projections.shape[1])
            except Exception as exc:
                if database is not None:
                    database.fail(k, f"{type(exc).__name__}: {exc}")
                raise
            if database is not None:
                database.complete(k)
            logger.info("block %d of %d written (%d slices by this task)",
                        k + 1, len(blocks), written)

    report.succeeded = written
    report.duration_s = time.monotonic() - started
    _record_provenance(config, layout, stage, report, metadata)
    logger.info("%s", report.summary())
    return report
