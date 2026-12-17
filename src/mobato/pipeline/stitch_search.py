"""Finding the stitch offset of an off-axis 360 degree scan.

1. A guess, from the overlap of opposing projections: near the axis, the
   projection at theta and the mirrored one at theta+180 show the same
   columns. Their correlation is measured for every overlap width, over the
   central rows only (container walls and the top and bottom of the field
   match at the wrong widths too), summed over a few pairs, on both sides
   of the frame; the best width gives the offset and the side of the axis.
2. A sweep, reconstructing a few detector rows at each candidate offset:
   the rows of every half-turn pair are read once, stitched in memory for
   each candidate, and reconstructed with the config's backend. The preview
   slices are written as they are done, the guess first, then by distance
   from it, with a score as the axis search computes it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mobato.config import RunConfig
from mobato.io.layout import Layout

logger = logging.getLogger(__name__)

SIDES = ("left", "right")

#: Opposing pairs whose whole frames the guess reads.
GUESS_PAIRS = 8

#: Share of the frame's rows, around the middle, the guess compares.
GUESS_ROWS = 0.5

#: Rows averaged together for the guess; columns keep full resolution.
GUESS_ROW_BIN = 4

#: Narrowest overlap the guess considers, in pixels: fewer columns correlate
#: by chance.
MIN_OVERLAP_PX = 32

#: Rows reconstructed per candidate, and rows integrated around them for
#: the phase.
SWEEP_ROWS = 4
PHASE_BAND = 64

#: Preview channels: the transmission as retrieved, or the phase integrated
#: from the stitched dx and dy.
CHANNELS = ("T", "Int_q")

SCORES_NAME = "scores.jsonl"

#: Pairs one worker stitches and integrates at a time, and the most pairs a
#: phase preview reconstructs from, evenly spread: each costs a stitch and an
#: integration of the band per candidate.
PHASE_CHUNK = 20
PHASE_MAX_PAIRS = 1000


@dataclasses.dataclass(frozen=True)
class OverlapCurve:
    """Correlation of the overlapping columns for each candidate offset."""

    side: str
    offsets: NDArray
    scores: NDArray

    @property
    def best(self) -> tuple[float, float]:
        """(offset, correlation) at the peak, the offset refined between
        candidates."""
        k = int(np.nanargmax(self.scores))
        offset = float(self.offsets[k])
        if 0 < k < len(self.scores) - 1:
            low, mid, high = self.scores[k - 1:k + 2]
            denominator = low - 2 * mid + high
            if denominator < 0:
                step = float(self.offsets[k + 1] - self.offsets[k])
                offset += step * 0.5 * (low - high) / denominator
        return offset, float(self.scores[k])


@dataclasses.dataclass(frozen=True)
class StitchGuess:
    offset_px: float
    axis_side: str
    correlation: float
    curves: tuple[OverlapCurve, ...]
    pairs: tuple[tuple[int, int], ...]

    def describe(self) -> str:
        other = [c for c in self.curves if c.side != self.axis_side]
        text = (f"offset {self.offset_px:.1f} px, axis on the {self.axis_side} "
                f"(correlation {self.correlation:.2f}")
        if other:
            text += f"; {other[0].best[1]:.2f} on the {other[0].side}"
        return text + f", over {len(self.pairs)} pairs)"


# --------------------------------------------------------------------------- #
# pairs
# --------------------------------------------------------------------------- #

def half_turn_pairs(angles_deg) -> list[tuple[int, int]]:
    """(i, j) for every projection i of the first half-turn whose opposite,
    180 degrees on, exists as projection j, within half an angle step."""
    angles = np.unwrap(np.radians(np.asarray(angles_deg, dtype=float)))
    angles = np.degrees(angles)
    if angles.size < 2:
        return []
    order = np.argsort(angles)
    ordered = angles[order]
    step = float(np.median(np.abs(np.diff(ordered)))) or 1.0
    pairs = []
    for i in range(angles.size):
        target = angles[i] + 180.0
        k = int(np.searchsorted(ordered, target))
        best = None
        for candidate in (k - 1, k):
            if 0 <= candidate < ordered.size:
                if best is None or (abs(ordered[candidate] - target)
                                    < abs(ordered[best] - target)):
                    best = candidate
        if best is not None and abs(ordered[best] - target) <= step / 2:
            pairs.append((i, int(order[best])))
    return pairs


def spread(pairs: list, count: int) -> list:
    """`count` items evenly spread over `pairs`."""
    if len(pairs) <= count:
        return list(pairs)
    picks = np.unique(np.linspace(0, len(pairs) - 1, count).round().astype(int))
    return [pairs[k] for k in picks]


# --------------------------------------------------------------------------- #
# the guess
# --------------------------------------------------------------------------- #

def _overlap_sums(first: NDArray, second: NDArray, widths: NDArray):
    """For each overlap width m, the row-centred cross product and the two
    variances of `first[:, :m]` against `second[:, :m]` reversed, summed over
    rows. The cross products for all widths are one convolution per row."""
    from scipy.signal import fftconvolve

    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    # sum_j first[r, j] * second[r, m - 1 - j] is the convolution at m - 1.
    products = fftconvolve(first, second, axes=1)[:, widths - 1]
    sum_a = np.cumsum(first, axis=1)[:, widths - 1]
    sum_b = np.cumsum(second, axis=1)[:, widths - 1]
    sq_a = np.cumsum(first ** 2, axis=1)[:, widths - 1]
    sq_b = np.cumsum(second ** 2, axis=1)[:, widths - 1]
    cross = (products - sum_a * sum_b / widths).sum(axis=0)
    var_a = (sq_a - sum_a ** 2 / widths).sum(axis=0)
    var_b = (sq_b - sum_b ** 2 / widths).sum(axis=0)
    return cross, var_a, var_b


def overlap_curve(frames: list[tuple[NDArray, NDArray]], side: str, *,
                  min_overlap: int = MIN_OVERLAP_PX,
                  max_overlap: int | None = None) -> OverlapCurve:
    """Correlation of the columns the halves would share, for each overlap
    width from `min_overlap` to `max_overlap` (half the frame by default),
    each row centred, summed over the pairs. The offset is the frame width
    less the overlap."""
    width = frames[0][0].shape[1]
    max_overlap = max_overlap or width // 2
    widths = np.arange(min_overlap, max(min_overlap, max_overlap) + 1)
    cross = np.zeros(widths.size)
    var_a = np.zeros(widths.size)
    var_b = np.zeros(widths.size)
    for first, second in frames:
        if side == "right":
            # Mirrored, the overlap is at the left edge.
            first, second = first[:, ::-1], second[:, ::-1]
        c, a, b = _overlap_sums(first, second, widths)
        cross += c
        var_a += a
        var_b += b
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where((var_a > 0) & (var_b > 0),
                          cross / np.sqrt(var_a * var_b), np.nan)
    # Larger overlap means smaller offset; list by offset.
    offsets = (width - widths)[::-1].astype(float)
    return OverlapCurve(side, offsets, scores[::-1])


def guess_from_frames(frames: list[tuple[NDArray, NDArray]],
                      pairs: list[tuple[int, int]], *,
                      sides=SIDES, rows_fraction: float = GUESS_ROWS,
                      min_overlap: int = MIN_OVERLAP_PX,
                      row_bin: int = 1) -> StitchGuess:
    """The guess from opposing frames, cropped to their central rows and
    averaged over `row_bin` rows."""
    height = frames[0][0].shape[0]
    keep = max(1, int(round(height * rows_fraction)))
    top = (height - keep) // 2

    def prepared(frame):
        band = np.nan_to_num(np.asarray(frame, dtype=np.float64)[top:top + keep])
        if row_bin > 1 and band.shape[0] >= row_bin:
            rows = band.shape[0] // row_bin * row_bin
            band = band[:rows].reshape(-1, row_bin, band.shape[1]).mean(axis=1)
        return band

    cropped = [(prepared(a), prepared(b)) for a, b in frames]
    curves = tuple(overlap_curve(cropped, side, min_overlap=min_overlap)
                   for side in sides)
    best = max(curves, key=lambda curve: curve.best[1])
    offset, correlation = best.best
    return StitchGuess(offset, best.side, correlation, curves, tuple(pairs))


def guess_offset(config: RunConfig, angles_deg, *, channel: str = "T",
                 pairs: int = GUESS_PAIRS, rows_fraction: float = GUESS_ROWS,
                 row_bin: int = GUESS_ROW_BIN, progress=None) -> StitchGuess:
    """Read the central rows of `pairs` opposing frames of `channel` and
    guess the offset. `progress(done, total, what)` follows the reading."""
    import tifffile

    from mobato.io.writers import read_tiff_rows

    layout = _layout(config)
    available = [(i, j) for i, j in half_turn_pairs(angles_deg)
                 if layout.path(channel, i).exists()
                 and layout.path(channel, j).exists()]
    if not available:
        raise FileNotFoundError(
            f"no opposing pair of {channel} projections in "
            f"{layout.channel_dir(channel)}; retrieve them first")
    chosen = spread(available, pairs)
    with tifffile.TiffFile(layout.path(channel, chosen[0][0])) as handle:
        height = int(handle.pages[0].shape[0])
    keep = max(1, int(round(height * rows_fraction)))
    rows = ((height - keep) // 2, (height - keep) // 2 + keep)

    frames = []
    for n, (i, j) in enumerate(chosen):
        if progress is not None:
            progress(n, len(chosen) + 1, f"reading projections {i} and {j}")
        frames.append((read_tiff_rows(layout.path(channel, i), rows),
                       read_tiff_rows(layout.path(channel, j), rows)))
    if progress is not None:
        progress(len(chosen), len(chosen) + 1, "correlating")
    return guess_from_frames(frames, chosen, rows_fraction=1.0,
                             row_bin=row_bin)


# --------------------------------------------------------------------------- #
# the sweep
# --------------------------------------------------------------------------- #

def candidates_around(centre: float, half_range: float, steps: int) -> list[float]:
    """`steps` offsets over centre ± half_range, the centre first, then by
    distance from it."""
    values = set(np.round(np.linspace(centre - half_range, centre + half_range,
                                      max(1, steps)), 2).tolist())
    values.add(round(centre, 2))
    values = [v for v in values if v >= 0]
    return sorted(values, key=lambda v: (abs(v - centre), v))


def sweep_dir(config: RunConfig, channel: str, row: int) -> Path:
    """Where a sweep's previews go: one directory per channel and row, so
    sweeps of different rows do not mix."""
    root = config.output.root or config.scan.path.parent
    return Layout(root=root, scan=config.scan.name,
                  subdir=f"{config.results_subdir}/sweep_stitch_offset/"
                         f"{channel}_row{row:04d}").run_dir()


def preview_path(directory: Path, value: float) -> Path:
    return directory / f"stitch_offset_{value:+08.2f}.tif"


def read_scores(directory: Path) -> dict[float, dict]:
    """The candidates written so far, by offset."""
    found = {}
    try:
        lines = (directory / SCORES_NAME).read_text().splitlines()
    except OSError:
        return {}
    for line in lines:
        try:
            entry = json.loads(line)
            found[float(entry["offset"])] = entry
        except (ValueError, KeyError, TypeError):
            continue
    return found


def _layout(config: RunConfig) -> Layout:
    root = config.output.root or config.scan.path.parent
    return Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)


def _read_bands(layout: Layout, channels, pairs, rows) -> dict[str, tuple[NDArray, NDArray]]:
    """The rows of each channel for both projections of every pair, as two
    stacks (n_pairs, rows, cols). Progress is logged every tenth."""
    from concurrent.futures import ThreadPoolExecutor

    from mobato.io.writers import read_tiff_rows

    def read(index_channel):
        index, channel = index_channel
        return read_tiff_rows(layout.path(channel, index), rows)

    bands = {}
    step = max(1, len(pairs) // 10)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for channel in channels:
            first, second = [], []
            for start in range(0, len(pairs), step):
                chunk = pairs[start:start + step]
                first += pool.map(read, [(i, channel) for i, _ in chunk])
                second += pool.map(read, [(j, channel) for _, j in chunk])
                logger.info("read %s rows %d-%d: %d of %d pairs", channel,
                            rows[0], rows[1] - 1, len(first), len(pairs))
            bands[channel] = (np.stack(first).astype(np.float32),
                              np.stack(second).astype(np.float32))
    return bands


#: Per worker process: the bands, memory-mapped, and the integrator.
_WORKER: dict = {}


def _phase_chunk(item, *, bands_dir: str, offset: float, keep: tuple[int, int],
                 stitch: dict, integration: str, geometry: dict,
                 ramp_order: int, params: dict):
    """Stitch and integrate the pairs [start, stop) at `offset`; the `keep`
    rows of each, (n, rows, cols). Module-level for a process pool."""
    from mobato.post.integrate import create_integrator
    from mobato.recon.stitch import StitchGeometry, stitch_pair

    if _WORKER.get("dir") != bands_dir:
        _WORKER.clear()
        _WORKER["dir"] = bands_dir
        for name in ("dx_a", "dx_b", "dy_a", "dy_b"):
            _WORKER[name] = np.load(Path(bands_dir) / f"{name}.npy", mmap_mode="r")
    if _WORKER.get("integration") != integration:
        _WORKER["integration"] = integration
        _WORKER["integrator"] = create_integrator(integration)
    integrator = _WORKER["integrator"]
    start, stop = item
    joined = StitchGeometry(offset_px=offset)
    rows = []
    for k in range(start, stop):
        dx = stitch_pair(np.asarray(_WORKER["dx_a"][k]), np.asarray(_WORKER["dx_b"][k]),
                         joined, "dx", **stitch)
        dy = stitch_pair(np.asarray(_WORKER["dy_a"][k]), np.asarray(_WORKER["dy_b"][k]),
                         joined, "dy", **stitch)
        phase = integrator(np.nan_to_num(dx), np.nan_to_num(dy), mask=None,
                           residual=None, residual_threshold=1e6,
                           ramp_order=ramp_order, **geometry, **params)
        rows.append(np.asarray(phase, dtype=np.float32)[keep[0]:keep[1]])
    return start, np.stack(rows)


def _phase_stack(executor, n_pairs: int, value: float, shared: dict) -> NDArray:
    """The integrated preview rows of every pair at offset `value`, in pair
    order, from the worker processes. Progress is logged every tenth."""
    chunks = [(start, min(start + PHASE_CHUNK, n_pairs))
              for start in range(0, n_pairs, PHASE_CHUNK)]
    parts, done, reported = {}, 0, 0
    for result in executor.map(_phase_chunk, chunks,
                               shared={**shared, "offset": value}):
        if result.error is not None:
            raise RuntimeError(f"integrating pairs {result.item}: "
                               f"{result.error_type}: {result.error}")
        start, rows = result.value
        parts[start] = rows
        done += rows.shape[0]
        if done - reported >= n_pairs / 10 or done == n_pairs:
            reported = done
            logger.info("offset %.2f: integrated %d of %d pairs", value, done,
                        n_pairs)
    return np.concatenate([parts[start] for start in sorted(parts)])


def _stitch_stack(first: NDArray, second: NDArray, offset: float, channel: str,
                  stitch) -> NDArray:
    from mobato.recon.stitch import StitchGeometry, stitch_pair

    geometry = StitchGeometry(offset_px=offset)
    return np.stack([stitch_pair(a, b, geometry, channel,
                                 mirrored=stitch.mirrored, blend=stitch.blend,
                                 axis_side=stitch.axis_side,
                                 levelling=stitch.levelling)
                     for a, b in zip(first, second)]).astype(np.float32)


def run_stitch_sweep(config: RunConfig, values, *, row: int | None = None,
                     channel: str = "T", binning: int = 4,
                     metric: str = "entropy", guess: float | None = None,
                     max_pairs: int | None = None,
                     workers: int | None = None) -> list[dict]:
    """Reconstruct `SWEEP_ROWS` rows from `row` (the middle of the frame by
    default) at each offset in `values`, in order, writing each preview and
    its score as soon as it is done.

    `channel` is "T", or "Int_q" for the phase integrated from the stitched
    dx and dy over `PHASE_BAND` rows, pair by pair in `workers` processes
    (the usable cores by default), from at most `PHASE_MAX_PAIRS` pairs unless
    `max_pairs` says otherwise. The axis side, mirroring and blending come
    from `config.stitch`.
    """
    import shutil
    import tempfile

    from mobato.loaders import create_loader
    from mobato.recon import create_backend
    from mobato.recon.geometry import ReconGeometry

    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
    values = [float(v) for v in values]
    if not values:
        raise ValueError("a sweep needs at least one offset")

    loader = create_loader(config.scan.loader, config.scan.path,
                           config.scan.name, **config.scan.options)
    metadata = loader.metadata().overridden_by(config.geometry)
    if metadata.angles is None:
        raise ValueError("the scan records no angles; the opposing "
                         "projections cannot be found")
    if metadata.pixel_size_m is None:
        raise ValueError("reconstruction needs geometry.pixel_size_m")
    angles = np.asarray(metadata.angles, dtype=float)

    layout = _layout(config)
    source = "T" if channel == "T" else "dx"
    pairs = [(i, j) for i, j in half_turn_pairs(angles)
             if layout.path(source, i).exists() and layout.path(source, j).exists()]
    if len(pairs) < 2:
        raise FileNotFoundError(
            f"fewer than two opposing pairs of {source} in "
            f"{layout.channel_dir(source)}")
    if max_pairs or channel == "Int_q":
        pairs = spread(pairs, max_pairs or PHASE_MAX_PAIRS)
    if row is None:
        from mobato.io.writers import read_tiff
        row = read_tiff(layout.path(source, pairs[0][0])).shape[0] // 2 \
            - SWEEP_ROWS // 2

    if channel == "T":
        rows = (row, row + SWEEP_ROWS)
        bands = _read_bands(layout, ["T"], pairs, rows)
        keep = slice(0, SWEEP_ROWS)
    else:
        from mobato.execution.local import ProcessExecutor
        top = max(0, row + SWEEP_ROWS // 2 - PHASE_BAND // 2)
        rows = (top, top + PHASE_BAND)
        bands = _read_bands(layout, ["dx", "dy"], pairs, rows)
        keep = slice(0, SWEEP_ROWS)
        # The bands go to node-local files the workers map; only the
        # preview rows come back.
        bands_dir = tempfile.mkdtemp(prefix="mobato_stitch_")
        for name, array in (("dx_a", bands["dx"][0]), ("dx_b", bands["dx"][1]),
                            ("dy_a", bands["dy"][0]), ("dy_b", bands["dy"][1])):
            np.save(Path(bands_dir) / f"{name}.npy", array)
        bands = None
        executor = ProcessExecutor(workers=workers)
        shared = {
            "bands_dir": bands_dir,
            "keep": (row - top, row - top + SWEEP_ROWS),
            "stitch": {"mirrored": config.stitch.mirrored,
                       "blend": config.stitch.blend,
                       "axis_side": config.stitch.axis_side,
                       "levelling": config.stitch.levelling},
            "integration": config.post.integration or "fourier",
            "geometry": {"energy_ev": metadata.energy_ev,
                         "distance_m": metadata.propagation_distance_m,
                         "pixel_size_m": metadata.pixel_size_m},
            "ramp_order": config.post.ramp_order,
            "params": dict(config.post.params),
        }
        logger.info("integrating %d pairs per offset in %d process(es)",
                    len(pairs), executor.workers)
    logger.info("read rows %d-%d of %d opposing pairs", rows[0], rows[1] - 1,
                len(pairs))

    backend = create_backend(config.recon.backend)
    geometry = ReconGeometry(
        pixel_size_m=metadata.pixel_size_m * binning,
        angles_deg=angles[[i for i, _ in pairs]], axis_shift_px=0.0,
        detector_distance_m=metadata.propagation_distance_m or 0.0)

    directory = sweep_dir(config, channel, row)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return _sweep_values(
            values, directory=directory, channel=channel, bands=bands,
            stitch=config.stitch, phase=None if channel == "T" else
            (executor, len(pairs), shared), keep=keep, binning=binning,
            backend=backend, geometry=geometry, recon=config.recon,
            metric=metric, guess=guess, row=row)
    finally:
        if channel != "T":
            shutil.rmtree(shared["bands_dir"], ignore_errors=True)


def _sweep_values(values, *, directory, channel, bands, stitch, phase, keep,
                  binning, backend, geometry, recon, metric, guess, row):
    """Each candidate in turn: stitch (and integrate), reconstruct, write
    the preview and its score."""
    import tifffile

    from mobato.pipeline.autofocus import all_scores
    from mobato.pipeline.binning import bin_image

    results = []
    for value in values:
        started = time.monotonic()
        try:
            if phase is None:
                stack = _stitch_stack(*bands["T"], value, "T", stitch)
            else:
                stack = _phase_stack(*phase[:2], value, phase[2])
            stack = np.nan_to_num(stack[:, keep, :])
            binned = np.stack([bin_image(frame, binning) for frame in stack]) \
                if binning > 1 else stack
            volume = np.asarray(backend(binned, geometry,
                                        ring_removal=recon.ring_removal,
                                        **recon.params))
            image = volume if volume.ndim == 2 else volume[len(volume) // 2]
            path = preview_path(directory, value)
            tifffile.imwrite(path, np.asarray(image, dtype=np.float32))
            every = all_scores(image)
            entry = {"offset": value, "row": row,
                     "score": every[metric], "scores": every,
                     "metric": metric, "guess": guess is not None
                     and abs(value - guess) < 0.005, "preview": path.name,
                     "axis_side": stitch.axis_side,
                     "seconds": round(time.monotonic() - started, 1)}
        except Exception as exc:  # noqa: BLE001 - one candidate, not the sweep
            logger.warning("offset %.2f failed: %s", value, exc)
            entry = {"offset": value, "row": row,
                     "error": f"{type(exc).__name__}: {exc}"}
        with open(directory / SCORES_NAME, "a") as handle:
            handle.write(json.dumps(entry) + "\n")
        logger.info("offset %.2f: %s", value,
                    f"score {entry['score']:.4g}" if "score" in entry
                    else entry["error"])
        results.append(entry)
    return results
