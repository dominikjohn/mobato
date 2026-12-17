"""The integration stage: dx/dy on disk in, integrated phase on disk out."""

from __future__ import annotations

import logging
import time

import numpy as np

from mobato.config import RunConfig
from mobato.execution import get_executor
from mobato.io.layout import Layout
from mobato.io.writers import get_writer, read_tiff
from mobato.loaders import create_loader
from mobato.pipeline.retrieve import (
    StageReport,
    _check_provenance,
    _open_task_db,
    _record_provenance,
    _run_passes,
)
from mobato.post.integrate import create_integrator, residual_threshold_from
from mobato.prep.matching import background_mask

logger = logging.getLogger(__name__)

#: Channel of the integrated phase; written as `Int_q/IP_XXXX.tif`.
PHASE_CHANNEL = "Int_q"


def _integrate_one(index: int, *, integrator, layout, writer, mask,
                   geometry, options) -> dict:
    """Integrate one projection. Module-level so a process pool can pickle it."""
    dx_channel, dy_channel, f_channel = options["sources"]
    dx = read_tiff(layout.path(dx_channel, index))
    dy = read_tiff(layout.path(dy_channel, index))

    residual = None
    if options["use_residual"]:
        residual_path = layout.path(f_channel, index)
        if residual_path.exists():
            residual = read_tiff(residual_path)

    phase = integrator(
        dx, dy,
        energy_ev=geometry["energy_ev"],
        distance_m=geometry["distance_m"],
        pixel_size_m=geometry["pixel_size_m"],
        mask=mask,
        residual=residual,
        residual_threshold=options["residual_threshold"],
        ramp_order=options["ramp_order"],
        **options["params"])

    writer.write(PHASE_CHANNEL, index, phase)
    return {"index": index}


def _why_no_dx(config: RunConfig) -> str:
    """Why there is no dx: retrieval has not run, or the backend retrieves the
    phase directly."""
    from mobato.retrieval import get_backend_class

    try:
        signals = getattr(get_backend_class(config.retrieval.backend), "signals", ())
    except Exception:  # noqa: BLE001 - an unregistered backend
        signals = ()
    if signals and "dx" not in signals:
        return (f"The '{config.retrieval.backend}' backend retrieves "
                f"{', '.join(signals)} - it produces no displacement fields to "
                f"integrate. Its phase is already retrieved: skip this stage "
                f"(post.integration: null) and reconstruct the 'phase' channel "
                f"directly.")
    return "Run the retrieval stage first."


def run_integration(config: RunConfig, indices=None) -> StageReport:
    """Integrate the phase for `indices` (default: every projection), from the
    dx/dy written by the retrieval stage."""
    started = time.monotonic()
    config.check_complete_for("integrate")

    if config.post.integration is None:
        raise ValueError(
            "post.integration is null, so there is no method to run. Set it to "
            f"one of: {', '.join(_available()) or 'fourier'}")

    loader = create_loader(config.scan.loader, config.scan.path, config.scan.name,
                           **config.scan.options)
    metadata = loader.metadata().overridden_by(config.geometry)
    missing = metadata.missing()
    if missing:
        raise ValueError(
            f"phase integration needs {', '.join(missing)}, which the scan does "
            f"not record. Set geometry.{missing[0]} in the config - an unset "
            f"value would scale the phase to nonsense rather than fail.")

    root = config.output.root or config.scan.path.parent
    layout = Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)
    writer = get_writer(config.output.writer, layout,
                        clip=config.output.clip or None,
                        min_valid_bytes=config.output.min_valid_bytes)
    layout.ensure([PHASE_CHANNEL])
    _check_provenance(config, layout, "integrate")

    integrator = create_integrator(config.post.integration)
    logger.info("integrator: %s", integrator.name)

    # A double field of view is integrated from its stitched projections,
    # one per opposing pair.
    stitched = config.stitch.enabled
    if stitched:
        from mobato.pipeline.stitch import stitchable_count, stitched_name
        missing = [c for c in ("dx", "dy") if c not in config.stitch.channels]
        if missing:
            raise ValueError(
                f"stitch.channels lacks {', '.join(missing)}, so there is no "
                f"stitched {missing[0]} to integrate")
        sources = (stitched_name("dx"), stitched_name("dy"), stitched_name("f"))
        stitched_total = stitchable_count(config, loader.n_projections,
                                          metadata.angles)
        logger.info("integrating the stitched projections, %d of them",
                    stitched_total)
    else:
        sources = ("dx", "dy", "f")
        stitched_total = loader.n_projections

    if indices is None:
        indices = list(range(stitched_total))
    indices = list(indices)

    report = StageReport(stage="integrate", attempted=len(indices))
    todo = writer.missing([PHASE_CHANNEL], indices)
    report.skipped = len(indices) - len(todo)
    if not todo:
        report.duration_s = time.monotonic() - started
        _record_provenance(config, layout, "integrate", report, metadata)
        logger.info("%s", report.summary())
        return report

    # Report missing dx/dy once rather than per projection.
    absent = [i for i in todo if not layout.path(sources[0], i).exists()]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} projection(s) have no {sources[0]} to integrate "
            f"(e.g. {layout.path(sources[0], absent[0])}). "
            + ("Run the stitching stage first." if stitched else _why_no_dx(config)))

    reference = read_tiff(layout.path(sources[0], todo[0]))

    # The background areas refer to the prepared frame; the retrieved channels
    # are smaller by the analysis window's margin, so warn when that shift
    # matters.
    prepared = config.prep.clip.apply(np.empty(loader.frame_shape)).shape \
        if config.prep.clip is not None else tuple(loader.frame_shape)
    if not stitched and tuple(reference.shape) != tuple(prepared):
        trim = tuple((p - r) / 2 for p, r in zip(prepared, reference.shape))
        logger.info(
            "retrieval trimmed the frame from %s to %s (%.1f, %.1f px per "
            "edge); prep.background is written for the former, so its bands "
            "sit that far off here. Widen them if they are narrow",
            tuple(prepared), tuple(reference.shape), trim[0], trim[1])

    if stitched:
        mask = stitched_mask(config, read_tiff(layout.path("dx", todo[0])).shape)
    else:
        mask = background_mask(reference.shape, config.prep.background)

    threshold = 1e6
    use_residual = layout.path(sources[2], todo[0]).exists()
    if use_residual:
        # The 99th percentile of one projection's residual, for the whole scan.
        threshold = residual_threshold_from(
            read_tiff(layout.path(sources[2], todo[0])),
            config.post.residual_percentile)
        logger.info("residual threshold %.4g (%.1fth percentile of f)",
                    threshold, config.post.residual_percentile)
    else:
        logger.info("no f channel found; skipping residual masking")

    executor = get_executor(config.execution.executor, config.execution.workers)
    shared = {
        "integrator": integrator,
        "layout": layout,
        "writer": writer,
        "mask": mask,
        "geometry": {
            "energy_ev": metadata.energy_ev,
            "distance_m": metadata.propagation_distance_m,
            "pixel_size_m": metadata.pixel_size_m,
        },
        "options": {
            "sources": sources,
            "use_residual": use_residual,
            "residual_threshold": threshold,
            "ramp_order": config.post.ramp_order,
            "params": dict(config.post.params),
        },
    }

    database = _open_task_db(config, layout, "integrate", todo)
    _run_passes(config, executor, _integrate_one, shared, todo, report, database,
                "integration")

    executor.close()
    report.duration_s = time.monotonic() - started
    _record_provenance(config, layout, "integrate", report, metadata)
    logger.info("%s", report.summary())
    return report


def stitched_mask(config: RunConfig, half_shape) -> np.ndarray:
    """The background areas of a stitched projection: the half-frame mask
    joined to itself as the projections are, so each half's free strip lands
    at the outer edge it occupies in the joined frame."""
    from mobato.recon.stitch import StitchGeometry, stitch_pair

    half = background_mask(tuple(half_shape), config.prep.background)
    half = half.astype(np.float32)
    joined = stitch_pair(half, half, StitchGeometry(config.stitch.offset_px), "T",
                         mirrored=config.stitch.mirrored,
                         axis_side=config.stitch.axis_side)
    return np.nan_to_num(joined) > 0.5


def _available() -> list[str]:
    from mobato.post.integrate import available
    return available()
