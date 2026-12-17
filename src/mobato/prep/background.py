"""Automatic detection of the sample-free background areas.

1. The usable field is where the beam is bright enough: columns whose mean
   flat reaches `min_beam_fraction` of the beam's central level, rows that
   reach `edge_fraction`, as vertical beam motion is largest there. The
   beam's falling edges are part of it while they flat-correct to empty
   beam; see 4.
2. Within it, every column is scored by how far the transmission departs from
   1 in any of several projections spread over the scan. One modulator step
   of each projection is divided by its flat group's mean flat, binned, and
   normalised for beam drift between the flats and the projection by the
   level of its brightest `min_width_px` of columns, as a whole and row by
   row (vertical beam motion); the smaller deviation counts. Deviations in both
   directions count, so edge fringes register as well as absorption.
3. The noise floor is the score of the emptiest `min_width_px` of columns,
   so `min_width_px` of empty beam anywhere in the field is enough to
   measure it; it is at least `MIN_NOISE`. Columns scoring below
   `noise_factor` times the noise floor are empty. The sample's extent is
   the span of the others; the background areas are the empty columns
   outside it, kept `margin_px` away from it. The margin covers
   the faint band at the edge of a rounded sample and the angles between the
   sampled projections.
4. A departing run of columns at an end of the field, mostly where the beam
   is below `edge_fraction` of its centre and with `min_width_px` of empty
   beam between it and the sample, is a beam edge that moved between flats
   and projection. The field ends `margin_px` before it.

Mean flats are read from the eigenflat cache when the `prepare` stage has
filled it, and from the flats otherwise.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
from numpy.typing import NDArray

from mobato.config import BackgroundAreas, RunConfig

logger = logging.getLogger(__name__)

#: Fraction of the beam's central level below which columns and rows are
#: excluded. Flat-corrected transmission stays clean well below it; a narrow
#: beam leaves the empty beam of a wide sample only at these levels.
MIN_BEAM_FRACTION = 0.1

#: A usable row or column has a flat, in counts, at least this many times
#: the dark: below, the counts are mostly dark current and its noise, and
#: the background fit suffers.
MIN_FLAT_OVER_DARK = 2.0

#: Below this fraction of its centre the beam is falling: columns there that
#: depart from empty beam at the field's end, apart from the sample, are the
#: beam's edge, not sample.
EDGE_FRACTION = 0.3

#: Distance kept between the background areas and the detected sample, in
#: full-resolution pixels.
MARGIN_PX = 40

#: A column is empty when its score is below this multiple of the noise floor.
NOISE_FACTOR = 2.0

#: Narrowest background area accepted, in full-resolution pixels.
MIN_WIDTH_PX = 32

#: Projections sampled, evenly spread over the scan.
N_PROJECTIONS = 16

#: The modulator step read from each sampled projection. Flat and projection
#: share the modulator position, so its pattern divides out.
STEP = 0

#: Flats averaged for a group not in the eigenflat cache, evenly spread.
N_FLATS = 5

#: Binning applied before scoring, to reduce noise.
BIN = 4

#: The central fraction of the frame that defines the beam's level.
CENTRE_FRACTION = 0.2

#: Rows used for each column's score: the given percentile of |T - 1| over
#: rows, so a sample covering a few percent of the rows still registers.
ROW_PERCENTILE = 95

#: Binned rows over which the per-row drift level is averaged.
ROW_SMOOTHING = 15

#: Lowest noise floor: empty beam from one modulator step, flat corrected,
#: departs from 1 by a few percent away from the drift reference, even where
#: the window measured is cleaner.
MIN_NOISE = 0.03

#: A noise floor above this suggests the field holds too little empty beam.
#: One modulator step with empty beam gives about 0.03-0.04.
SUSPICIOUS_NOISE = 0.08


@dataclasses.dataclass(frozen=True)
class BackgroundDetection:
    """The detected areas, and the measurements they came from.

    Column and row arrays are at full resolution, in the cropped frame.
    """

    areas: BackgroundAreas | None
    #: Mean flat per column and per row, relative to the beam's central level.
    beam_columns: NDArray
    beam_rows: NDArray
    #: Usable field, as (start, stop) columns and rows.
    illuminated_x: tuple[int, int]
    illuminated_y: tuple[int, int]
    #: Per-column score: largest |T - 1| over the sampled projections, NaN
    #: outside the illuminated field. At binned resolution, repeated to full.
    score: NDArray
    noise: float
    threshold: float
    #: Columns judged to contain sample, as (start, stop), before the margin.
    sample_x: tuple[int, int] | None
    #: Minimum transmission over the sampled projections, binned, for display.
    preview: NDArray
    projections: tuple[int, ...]
    margin_px: int
    #: Binning of `preview` relative to the cropped frame.
    bin_factor: int = BIN
    #: Minimum transmission over the whole frame, beam edges included,
    #: binned by `bin_factor` from the frame's corner; for display.
    frame_preview: NDArray | None = None
    min_beam_fraction: float = MIN_BEAM_FRACTION
    warnings: tuple[str, ...] = ()
    #: Median of the darks, and the mean flat above it, binned from the
    #: frame's corner like `frame_preview`.
    dark_level: float = 0.0
    flat_preview: NDArray | None = None
    min_flat_over_dark: float = MIN_FLAT_OVER_DARK

    @property
    def ok(self) -> bool:
        return self.areas is not None

    def describe(self) -> str:
        x0, x1 = self.illuminated_x
        y0, y1 = self.illuminated_y
        lines = [
            f"illuminated   columns {x0}:{x1}, rows {y0}:{y1} (columns: beam at "
            f"least {self.min_beam_fraction:.0%} of its centre; flat at least "
            f"{self.min_flat_over_dark:g} x the dark of {self.dark_level:.0f})",
            f"noise floor   {self.noise:.4f}, threshold {self.threshold:.4f} "
            f"(|T - 1|, over {len(self.projections)} projections)",
            "sample        " + ("none detected" if self.sample_x is None
                                else f"columns {self.sample_x[0]}:{self.sample_x[1]}"),
            f"margin        {self.margin_px} px",
            f"areas         {self.areas if self.areas is not None else 'none'}",
        ]
        lines.extend(f"WARNING       {warning}" for warning in self.warnings)
        return "\n".join(lines)


def _central_level(profile: NDArray) -> float:
    n = profile.size
    half = max(1, int(n * CENTRE_FRACTION / 2))
    centre = profile[n // 2 - half:n // 2 + half]
    return float(np.median(centre))


def illuminated_range(profile: NDArray, min_fraction: float,
                      floor: float = 0.0) -> tuple[int, int]:
    """The contiguous range around the centre where `profile` stays at or above
    `min_fraction` of its central level and at or above `floor`, as
    (start, stop)."""
    profile = np.asarray(profile, dtype=float)
    level = _central_level(profile)
    if not level > 0:
        raise ValueError("the beam profile has no signal at its centre")
    bright = profile >= max(min_fraction * level, floor)
    centre = profile.size // 2
    if not bright[centre]:
        raise ValueError("the centre of the frame is below the beam threshold")
    start = centre
    while start > 0 and bright[start - 1]:
        start -= 1
    stop = centre + 1
    while stop < profile.size and bright[stop]:
        stop += 1
    return start, stop


def _bin_columns(image: NDArray, factor: int) -> NDArray:
    """Bin the last two axes by `factor`, dropping leftover rows and columns
    at the end."""
    if factor == 1:
        return image
    h, w = image.shape[-2] // factor * factor, image.shape[-1] // factor * factor
    trimmed = image[..., :h, :w]
    shape = trimmed.shape[:-2] + (h // factor, factor, w // factor, factor)
    return trimmed.reshape(shape).mean(axis=(-3, -1))


def _runs(mask: NDArray) -> list[tuple[int, int]]:
    """Contiguous runs of True, as (start, stop)."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def detect_background(loader, config: RunConfig, *,
                      n_projections: int = N_PROJECTIONS,
                      min_beam_fraction: float = MIN_BEAM_FRACTION,
                      edge_fraction: float = EDGE_FRACTION,
                      min_flat_over_dark: float | None = None,
                      margin_px: int = MARGIN_PX,
                      noise_factor: float = NOISE_FACTOR,
                      min_width_px: int = MIN_WIDTH_PX,
                      bin_factor: int = BIN,
                      fov_mode: str | None = None,
                      step: int = STEP,
                      n_flats: int | None = N_FLATS,
                      progress=None) -> BackgroundDetection:
    """Find the sample-free background areas of a scan.

    `fov_mode` is 'single' (both sides must be free) or 'double' (one side);
    by default the config's `prep.background.fov_mode`. Returns a detection
    whose `areas` is None, with warnings, when no valid areas were found.

    One modulator `step` of each sampled projection is read, and divided by
    the mean of `n_flats` flats of its group (all of them with None), or by
    the eigenflat cache's mean flat where the group is cached.

    `progress(done, total, what)` is called as flat groups and projections
    are read; `total` grows if more flat groups are needed than one.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import uniform_filter1d

    from mobato.prep import Preparer
    from mobato.prep.cache import cache_for
    from mobato.prep.frames import average_darks

    prep = config.prep
    mode = fov_mode or prep.background.fov_mode
    warnings: list[str] = []

    dark = average_darks(Preparer._clip(prep, loader.read_darks()))
    cache = cache_for(config, loader)
    means: dict[int, NDArray] = {}

    def mean_flat(group: int) -> NDArray:
        if group not in means:
            if cache is not None and cache.has(group):
                means[group] = np.asarray(cache.read(group).mean, dtype=np.float32)
            else:
                logger.info("flat group %d not in the eigenflat cache; reading "
                            "its flats", group)
                means[group] = Preparer.group_flats(
                    loader, prep, dark, group, count=n_flats).mean(axis=0)
        return means[group]

    count = min(n_projections, loader.n_projections)
    total = [count + 1]
    done = [0]

    def advance(what: str) -> None:
        done[0] += 1
        total[0] = max(total[0], done[0])
        if progress is not None:
            progress(done[0], total[0], what)

    if progress is not None:
        progress(0, total[0], "reading the darks and flats")
    read_flat = mean_flat

    def mean_flat(group: int) -> NDArray:  # noqa: F811 - counts the reads
        known = group in means
        if not known and means:
            total[0] += 1
        result = read_flat(group)
        if not known:
            advance(f"flats of group {group}")
        return result

    reference = mean_flat(loader.flat_steps_for(0)[step])
    beam_columns_raw = np.median(reference, axis=0)
    beam_rows_raw = np.median(reference, axis=1)
    # The flat is dark-subtracted; where it is not min_flat_over_dark times
    # the dark, the counts are mostly dark current.
    dark_level = float(np.median(dark))
    if min_flat_over_dark is None:
        min_flat_over_dark = prep.background_min_flat_over_dark
    floor = max(0.0, min_flat_over_dark - 1.0) * dark_level
    x0, x1 = illuminated_range(beam_columns_raw, min_beam_fraction, floor)
    # Rows stop at the falling edge: vertical beam motion is largest there.
    y0, y1 = illuminated_range(beam_rows_raw,
                               max(min_beam_fraction, edge_fraction), floor)
    logger.info("dark current %.0f; rows and columns need a flat of %g times "
                "it", dark_level, min_flat_over_dark)
    flat_preview = _bin_columns(reference, bin_factor)
    beam_columns = beam_columns_raw / _central_level(beam_columns_raw)
    beam_rows = beam_rows_raw / _central_level(beam_rows_raw)
    logger.info("illuminated field: columns %d:%d, rows %d:%d", x0, x1, y0, y1)

    indices = tuple(int(i) for i in np.unique(
        np.linspace(0, loader.n_projections - 1, count).round().astype(int)))

    width = reference.shape[1]
    # Binned columns in the narrowest area accepted: the drift level and the
    # noise floor are measured on that many columns.
    window = max(3, -(-min_width_px // bin_factor))
    scores, previews, frames_seen = [], [], []
    for index in indices:
        raw = Preparer._clip(prep, np.asarray(
            loader.read_projection(index, steps=[step]), dtype=np.float32))
        frames = np.maximum(raw - dark, 1.0)
        scale = loader.corrections(index).intensity_scale
        if prep.beam_current_correction and scale is not None:
            scale = np.asarray(scale, dtype=np.float32)
            if scale.size > 1:
                scale = scale[[step]]
            frames = frames * scale[:, None, None]
        groups = [loader.flat_steps_for(index)[step]]
        transmission = np.zeros(frames.shape[1:], dtype=np.float32)
        for k, group in enumerate(groups):
            transmission += frames[k] / np.maximum(mean_flat(group), 1.0)
        transmission /= len(groups)
        frames_seen.append(_bin_columns(transmission, bin_factor))

        field = transmission[y0:y1, x0:x1]
        binned = _bin_columns(field, bin_factor)
        # Beam drift between flats and projection scales the whole frame
        # with the ring current, and the rows at the beam's top and bottom
        # with its vertical motion. Both are measured on the brightest
        # `window` of columns, taken as empty beam: one level for the frame,
        # and one per row, smoothed along the rows. A column is as empty as
        # the better of the two makes it.
        medians = np.median(binned, axis=0)
        start = int(np.argmax(sliding_window_view(
            medians, min(window, medians.size)).mean(axis=1)))
        empty = binned[:, start:start + window]
        level = float(np.median(empty))
        rows = uniform_filter1d(np.median(empty, axis=1), ROW_SMOOTHING,
                                mode="nearest")[:, None]
        normalised = binned / np.maximum(rows, 1e-6)
        scores.append(np.minimum(
            np.percentile(np.abs(binned / level - 1.0), ROW_PERCENTILE, axis=0),
            np.percentile(np.abs(normalised - 1.0), ROW_PERCENTILE, axis=0)))
        previews.append(normalised)
        logger.debug("projection %d: drift level %.4f", index, level)
        advance(f"projection {index}")

    score_binned = np.max(scores, axis=0)
    # A short median filter, so single noisy columns do not split a region.
    from scipy.ndimage import median_filter
    score_binned = median_filter(score_binned, size=3, mode="nearest")

    window = min(window, score_binned.size)
    noise = max(MIN_NOISE, float(np.median(
        sliding_window_view(score_binned, window), axis=1).min()))
    threshold = noise_factor * noise
    if noise > SUSPICIOUS_NOISE:
        warnings.append(
            f"the noise floor is {noise:.3f}; the illuminated field may hold too "
            f"little empty beam for the noise to be measured")

    # Back to full-resolution columns of the cropped frame.
    origin = x0

    def full(column: int) -> int:
        return origin + column * bin_factor

    score = np.full(width, np.nan)
    for column, value in enumerate(score_binned):
        score[full(column):full(column) + bin_factor] = value

    # A departing run at an end of the field, mostly where the beam is below
    # `edge_fraction` of its centre and with empty beam between it and the
    # sample, is the beam's edge: its slope moves with the beam, so flat
    # correction fails there. The field ends `margin_px` before it.
    departing = score_binned > threshold
    runs = _runs(departing)
    if len(runs) > 1:
        gap = -(-min_width_px // bin_factor)

        def falling(run) -> bool:
            return bool(np.median(beam_columns[full(run[0]):full(run[1])])
                        < edge_fraction)

        if runs[0][0] == 0 and runs[1][0] - runs[0][1] >= gap and falling(runs[0]):
            departing[:runs[0][1]] = False
            warnings.append(f"columns {x0}:{full(runs[0][1])} at the beam's edge "
                            f"are not corrected to empty beam and are left out")
            x0 = full(runs[0][1]) + margin_px
            runs = runs[1:]
        if (len(runs) > 1 and runs[-1][1] == score_binned.size
                and runs[-1][0] - runs[-2][1] >= gap and falling(runs[-1])):
            departing[runs[-1][0]:] = False
            warnings.append(f"columns {full(runs[-1][0])}:{x1} at the beam's "
                            f"edge are not corrected to empty beam and are left out")
            x1 = full(runs[-1][0]) - margin_px

    occupied = np.flatnonzero(departing)
    preview = np.min(previews, axis=0)
    frame_preview = np.min(frames_seen, axis=0)
    if occupied.size == 0:
        warnings.append("no column departs from empty beam; no sample detected, "
                        "so no areas are proposed")
        return BackgroundDetection(
            areas=None, beam_columns=beam_columns, beam_rows=beam_rows,
            illuminated_x=(int(x0), int(x1)), illuminated_y=(int(y0), int(y1)), score=score,
            noise=noise, threshold=threshold, sample_x=None, preview=preview,
            frame_preview=frame_preview, dark_level=dark_level,
            flat_preview=flat_preview, min_flat_over_dark=min_flat_over_dark,
            projections=indices, margin_px=margin_px, bin_factor=bin_factor,
            min_beam_fraction=min_beam_fraction, warnings=tuple(warnings))

    sample = (full(int(occupied[0])), full(int(occupied[-1]) + 1))
    left = (x0, sample[0] - margin_px)
    right = (sample[1] + margin_px, x1)
    left_ok = left[1] - left[0] >= min_width_px
    right_ok = right[1] - right[0] >= min_width_px

    # Empty columns inside the sample's span are expected (between objects,
    # or a hollow sample); report them, but do not use them.
    inner = [run for run in _runs(score_binned <= threshold)
             if full(run[0]) > sample[0] and full(run[1]) < sample[1]]
    if inner:
        warnings.append(
            f"{len(inner)} empty stretch(es) inside the sample's span are not "
            f"used as background")

    areas = None
    rows = (int(y0), int(y1))
    if mode == "single":
        if left_ok and right_ok:
            areas = BackgroundAreas(fov_mode="single", y=rows,
                                    left_x=tuple(int(v) for v in left),
                                    right_x=tuple(int(v) for v in right))
        else:
            narrow = [side for side, ok in (("left", left_ok), ("right", right_ok))
                      if not ok]
            warnings.append(
                f"the {' and '.join(narrow)} side has less than {min_width_px} px "
                f"of empty beam after the {margin_px} px margin; for an "
                f"off-axis scan use fov_mode 'double'")
    else:
        widths = {"left": left[1] - left[0], "right": right[1] - right[0]}
        side = max(widths, key=widths.get)
        if widths[side] >= min_width_px:
            bound = tuple(int(v) for v in (left if side == "left" else right))
            areas = BackgroundAreas(fov_mode="double", y=rows, free_side=side,
                                    **{f"{side}_x": bound})
        else:
            warnings.append(f"neither side has {min_width_px} px of empty beam "
                            f"after the {margin_px} px margin")

    return BackgroundDetection(
        areas=areas, beam_columns=beam_columns, beam_rows=beam_rows,
        illuminated_x=(int(x0), int(x1)), illuminated_y=(int(y0), int(y1)), score=score,
        noise=noise, threshold=threshold, sample_x=sample, preview=preview,
        frame_preview=frame_preview, dark_level=dark_level,
        flat_preview=flat_preview, min_flat_over_dark=min_flat_over_dark,
        projections=indices, margin_px=margin_px, bin_factor=bin_factor,
            min_beam_fraction=min_beam_fraction, warnings=tuple(warnings))
