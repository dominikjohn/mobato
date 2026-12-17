"""The stitching stage: half-field projections in, full-field ones out.

For off-axis 360 degree scans, between retrieval and integration. Each output
joins the projections at theta and theta+180, so the result covers the first
half turn over a doubled field of view.
"""

from __future__ import annotations

import logging
import time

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
from mobato.recon.stitch import (
    StitchGeometry,
    max_stitchable_index,
    opposing_index,
    stitch_pair,
)

logger = logging.getLogger(__name__)

#: Suffix of stitched channels, written beside the half-field ones.
STITCHED = "_stitched"


def stitched_name(channel: str) -> str:
    return f"{channel}{STITCHED}"


def _stitch_one(index: int, *, layout, writer, geometry, options) -> dict:
    """Join one projection with its opposing partner, for every channel."""
    partner = opposing_index(index, options["angle_step_deg"])
    written = []
    for channel in options["channels"]:
        first = read_tiff(layout.path(channel, index))
        second = read_tiff(layout.path(channel, partner))
        joined = stitch_pair(first, second, geometry, channel,
                             mirrored=options["mirrored"],
                             blend=options["blend"],
                             axis_side=options["axis_side"],
                             levelling=options["levelling"])
        writer.write(stitched_name(channel), index, joined)
        written.append(channel)
    return {"index": index, "partner": partner, "channels": written}


def angle_step_of(config: RunConfig, angles) -> float:
    """Degrees between projections: `stitch.angle_step_deg`, else from the
    scan's angles."""
    if config.stitch.angle_step_deg is not None:
        return float(config.stitch.angle_step_deg)
    if angles is None or len(angles) < 2:
        raise ValueError(
            "the scan records no angles, so the opposing projection cannot "
            "be located. Set stitch.angle_step_deg in the config.")
    return float(abs(angles[1] - angles[0]))


def stitchable_count(config: RunConfig, n_projections: int, angles) -> int:
    """How many projections have an opposing partner: those the stitching
    stage writes, indices 0 to this less one."""
    return max(0, max_stitchable_index(n_projections,
                                       angle_step_of(config, angles)) + 1)


def run_stitching(config: RunConfig, indices=None, *,
                  channels: tuple[str, ...] | None = None) -> StageReport:
    """Stitch opposing projections for `indices`; by default, every projection
    that has an opposing partner. `channels` replaces `stitch.channels`, as
    its own stage `stitch-<channels>` with its own task database and record,
    e.g. T for the reconstruction of the attenuation."""
    started = time.monotonic()
    config.check_complete_for("stitch")

    if not config.stitch.enabled:
        raise ValueError(
            "stitch.enabled is false, so there is nothing to stitch. Set it, "
            "and stitch.offset_px, for an off-axis 360 degree scan.")

    loader = create_loader(config.scan.loader, config.scan.path, config.scan.name,
                           **config.scan.options)
    metadata = loader.metadata().overridden_by(config.geometry)

    angle_step = angle_step_of(config, metadata.angles)
    logger.info("angle step %.6f deg", angle_step)

    geometry = StitchGeometry(offset_px=config.stitch.offset_px)
    logger.info("stitching at offset %.2f px (axis shift %.2f px)",
                geometry.offset_px, geometry.axis_shift_px)

    root = config.output.root or config.scan.path.parent
    layout = Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)
    writer = get_writer(config.output.writer, layout,
                        clip=config.output.clip or None,
                        min_valid_bytes=config.output.min_valid_bytes)

    stage = "stitch" if channels is None else "stitch-" + "-".join(channels)
    channels = list(config.stitch.channels if channels is None else channels)
    outputs = [stitched_name(channel) for channel in channels]
    layout.ensure(outputs)

    highest = max_stitchable_index(loader.n_projections, angle_step)
    if highest < 0:
        raise ValueError(
            f"no projection has an opposing partner: the scan spans "
            f"{loader.n_projections} projections at {angle_step:g} deg, which is "
            f"less than half a turn")
    if indices is None:
        indices = list(range(highest + 1))
    else:
        indices = list(indices)
        beyond = [i for i in indices if i > highest]
        if beyond:
            raise ValueError(
                f"projection(s) {beyond[:5]} have no opposing partner; the "
                f"highest stitchable index is {highest}")

    _check_provenance(config, layout, stage)
    report = StageReport(stage=stage, attempted=len(indices))
    todo = writer.missing(outputs, indices)
    report.skipped = len(indices) - len(todo)
    if not todo:
        report.duration_s = time.monotonic() - started
        _record_provenance(config, layout, stage, report)
        logger.info("%s", report.summary())
        return report

    absent = [i for i in todo[:1] if not layout.path(channels[0], i).exists()]
    if absent:
        raise FileNotFoundError(
            f"no {channels[0]} to stitch (e.g. {layout.path(channels[0], todo[0])}). "
            f"Run the retrieval stage first.")

    executor = get_executor(config.execution.executor, config.execution.workers)
    shared = {
        "layout": layout,
        "writer": writer,
        "geometry": geometry,
        "options": {
            "channels": channels,
            "angle_step_deg": angle_step,
            "mirrored": config.stitch.mirrored,
            "blend": config.stitch.blend,
            "axis_side": config.stitch.axis_side,
            "levelling": config.stitch.levelling,
        },
    }

    database = _open_task_db(config, layout, stage, todo)
    _run_passes(config, executor, _stitch_one, shared, todo, report, database,
                "stitching")

    executor.close()
    report.duration_s = time.monotonic() - started
    _record_provenance(config, layout, stage, report)
    logger.info("%s", report.summary())
    return report
