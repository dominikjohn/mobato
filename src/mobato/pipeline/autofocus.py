"""Automatic search for the rotation-axis shift.

Reconstructs a few rows at a range of axis shifts, scores each preview and
narrows the range around the best score over several passes; the final value
is interpolated between samples. The result keeps every score and lists
warnings when the choice is doubtful: a best value at the edge of the range,
a score curve that does not survive smoothing, or more than one maximum.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from mobato.config import RunConfig

logger = logging.getLogger(__name__)


def _gradient(image: NDArray) -> float:
    """Mean squared gradient (Tenengrad)."""
    gy, gx = np.gradient(image)
    return float(np.mean(gx ** 2 + gy ** 2))


def _iso_gradient(image: NDArray) -> float:
    """Mean gradient magnitude (isotropic total variation per pixel)."""
    gy, gx = np.gradient(image)
    return float(np.mean(np.hypot(gx, gy)))


def _l2_norm(image: NDArray) -> float:
    """Root mean square of the slice. Backprojections at the right shift add
    up where the object is; at a wrong one they spread and partly cancel."""
    return float(np.sqrt(np.mean(image ** 2)))


def _laplacian(image: NDArray) -> float:
    """Variance of the Laplacian."""
    from scipy.ndimage import laplace
    return float(np.var(laplace(image)))


def _normalised_variance(image: NDArray) -> float:
    """Variance over mean squared, independent of overall brightness."""
    mean = float(np.mean(image))
    if mean == 0:
        return float(np.var(image))
    return float(np.var(image) / mean ** 2)


def _negative_entropy(image: NDArray, bins: int = 256) -> float:
    """Negative Shannon entropy of the slice's histogram; the default metric.

    A misplaced axis streaks a slice, which spreads its histogram and raises
    its entropy, whereas gradient-based measures score streaks as sharpness.
    The histogram spans the 0.5-99.5 percentile range so that outliers do not
    set the bin width. Negated so that, as for every metric here, larger means
    better aligned.
    """
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 0.0
    low, high = np.percentile(finite, (0.5, 99.5))
    if not high > low:
        return 0.0
    counts, _ = np.histogram(finite, bins=bins, range=(float(low), float(high)))
    total = counts.sum()
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(np.sum(probabilities * np.log(probabilities)))


#: A score curve must keep at least this share of its variance under a
#: three-point average to count as a peak; noise keeps about a third.
SMOOTH_ENOUGH = 0.6

#: With fewer candidates than this, a broad peak cannot be told from noise and
#: the smoothness test is skipped.
ENOUGH_TO_JUDGE = 15


#: Slice scores, each larger at better alignment. The first is the default.
METRICS: dict[str, Callable[[NDArray], float]] = {
    "entropy": _negative_entropy,
    "l2": _l2_norm,
    "iso-gradient": _iso_gradient,
    "gradient": _gradient,
    "laplacian": _laplacian,
    "variance": _normalised_variance,
}


def sharpness(image: NDArray, metric: str = "entropy") -> float:
    """Score one preview slice. Larger is better aligned."""
    try:
        measure = METRICS[metric]
    except KeyError:
        raise ValueError(
            f"unknown sharpness metric {metric!r}; expected one of "
            f"{', '.join(sorted(METRICS))}") from None
    image = np.asarray(image, dtype=float)
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 0.0
    return measure(np.nan_to_num(image, nan=float(finite.mean())))


def all_scores(image: NDArray) -> dict[str, float]:
    """The slice scored by every metric in `METRICS`."""
    return {name: sharpness(image, name) for name in METRICS}


#: Every candidate's scores by every metric, one JSON line per candidate,
#: beside the previews of a sweep.
METRICS_NAME = "metrics.jsonl"


def write_metrics(directory, value: float, scores: Mapping[str, float]) -> None:
    """Append one candidate's scores to `directory/metrics.jsonl`."""
    import json
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / METRICS_NAME, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"value": round(float(value), 4),
                                 "scores": {k: float(v) for k, v in scores.items()}})
                     + "\n")


def read_metrics(directory) -> dict[float, dict[str, float]]:
    """{value: {metric: score}} from `directory/metrics.jsonl`; for a value
    scored twice the later line wins. Empty if there is none."""
    import json
    from pathlib import Path

    path = Path(directory) / METRICS_NAME
    found: dict[float, dict[str, float]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            entry = json.loads(line)
            found[round(float(entry["value"]), 2)] = {
                str(k): float(v) for k, v in entry["scores"].items()}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return dict(sorted(found.items()))


def peaks(metrics: Mapping[float, Mapping[str, float]]) -> dict[str, float]:
    """Each metric's best value over the candidates, refined as in
    `pick_peak`."""
    found = {}
    names = {name for scores in metrics.values() for name in scores}
    for name in [n for n in METRICS if n in names] + sorted(names - set(METRICS)):
        curve = {value: scores[name] for value, scores in metrics.items()
                 if name in scores and np.isfinite(scores[name])}
        if curve:
            found[name] = pick_peak(curve)[0]
    return found


@dataclasses.dataclass(frozen=True)
class FocusResult:
    """The chosen shift, every score, and any warnings."""

    value: float
    metric: str
    #: Every candidate tried, across all passes.
    scores: dict[float, float]
    #: Share of the score curve's variance that survives a three-point
    #: average; None with fewer than `ENOUGH_TO_JUDGE` candidates.
    prominence: float | None
    warnings: tuple[str, ...] = ()

    @property
    def confident(self) -> bool:
        return not self.warnings

    def describe(self) -> str:
        shape = ("too few candidates to judge" if self.prominence is None
                 else f"{self.prominence:.0%} survives smoothing")
        lines = [f"{self.metric}: best {self.value:+.2f} px, {shape}"]
        for value, score in sorted(self.scores.items()):
            mark = " <-" if value == self.value else ""
            lines.append(f"  {value:+8.2f}  {score:12.5g}{mark}")
        lines.extend(f"  WARNING: {warning}" for warning in self.warnings)
        return "\n".join(lines)


def pick_peak(scores: Mapping[float, float]) -> tuple[float, float, list[str]]:
    """The best value, the curve's smoothness, and any warnings.

    The best value is refined to sub-step accuracy by the vertex of a parabola
    through the peak and its two neighbours.
    """
    if not scores:
        raise ValueError("no candidates were scored")
    values = sorted(scores)
    if len(values) == 1:
        return values[0], 0.0, ["only one value was tried"]

    ordered = [scores[value] for value in values]
    index = int(np.argmax(ordered))
    best = values[index]
    warnings: list[str] = []

    low, high = min(ordered), max(ordered)
    spread = high - low
    if spread <= 0:
        return best, 0.0, ["every candidate scored the same; the sweep says "
                           "nothing about the axis shift"]

    prominence = _smoothness(ordered)   # None when there is too little to say

    if index in (0, len(values) - 1):
        warnings.append(
            f"the best value {best:+.2f} is at the edge of the searched range "
            f"({values[0]:+.2f} to {values[-1]:+.2f}), so the real peak is "
            f"probably outside it - widen the range and run again")
    if prominence is not None and prominence < SMOOTH_ENOUGH:
        warnings.append(
            f"smoothing the curve destroys {1 - prominence:.0%} of its "
            f"variation, so it is noise with a maximum in it rather than a "
            f"peak; this choice is close to arbitrary")

    summits = _count_summits(ordered, threshold=low + 0.6 * spread)
    if summits > 1:
        warnings.append(
            f"the score curve has {summits} separate maxima; something other "
            f"than focus is being measured - rings and noise both score as "
            f"sharp. Look at the previews")

    if 0 < index < len(values) - 1:
        refined = _parabolic(values[index - 1:index + 2], ordered[index - 1:index + 2])
        if refined is not None:
            best = refined

    return best, prominence, warnings


def _smoothness(ordered: Sequence[float]) -> float | None:
    """Share of the curve's variance that survives a three-point average.

    Independent of the scores' scale, so it applies to every metric. None
    below `ENOUGH_TO_JUDGE` candidates.
    """
    values = np.asarray(ordered, dtype=float)
    if values.size < ENOUGH_TO_JUDGE:
        return None
    variance = float(values.var())
    if variance <= 0:
        return 0.0
    smoothed = values.copy()
    smoothed[1:-1] = (values[:-2] + values[1:-1] + values[2:]) / 3.0
    return float(smoothed.var() / variance)


def _count_summits(scores: Sequence[float], threshold: float) -> int:
    """Separate runs of candidates scoring above `threshold`."""
    summits, inside = 0, False
    for score in scores:
        if score >= threshold and not inside:
            summits, inside = summits + 1, True
        elif score < threshold:
            inside = False
    return summits


def _parabolic(values: Sequence[float], scores: Sequence[float]) -> float | None:
    """Vertex of the parabola through three points, or None if it is not a
    maximum between them."""
    (x0, x1, x2), (y0, y1, y2) = values, scores
    denominator = (y0 - 2 * y1 + y2)
    if denominator >= 0:          # not a maximum
        return None
    step = x1 - x0
    if not np.isclose(x2 - x1, step):
        return None               # uneven spacing; the formula assumes even
    offset = 0.5 * (y0 - y2) / denominator * step
    if abs(offset) > step:
        return None               # vertex outside the bracket
    return float(x1 + offset)


def find_axis_shift(config: RunConfig, *,
                    search: tuple[float, float] = (-50.0, 50.0),
                    steps: int = 11,
                    refinements: int = 2,
                    rows: tuple[int, int] | None = None,
                    binning: int = 4,
                    indices=None,
                    metric: str = "entropy") -> FocusResult:
    """Find the rotation-axis shift by reconstructing and scoring previews.

    A coarse pass over `search`, then `refinements` passes over two steps
    either side of the best value so far. `indices` restricts the
    reconstruction to a subset of projections, e.g. one turn of a multi-turn
    scan. Every preview is written to disk as in a manual sweep, so the result
    can be checked by eye.
    """
    from mobato.pipeline.sweep import load_previews, preview_dir, run_sweep

    low, high = float(search[0]), float(search[1])
    if high <= low:
        raise ValueError(f"search range {search} is empty or inverted")
    if steps < 3:
        raise ValueError("a sweep needs at least three values to find a peak")

    if metric not in METRICS:
        raise ValueError(f"unknown sharpness metric {metric!r}; expected one "
                         f"of {', '.join(METRICS)}")
    directory = preview_dir(config, "axis_shift")
    scores: dict[float, float] = {}
    best = (low + high) / 2
    # Every pass reconstructs the same rows; read them once.
    stack_cache: dict = {}

    for pass_index in range(refinements + 1):
        candidates = [value for value in np.linspace(low, high, steps)
                      if not any(np.isclose(value, done) for done in scores)]
        if not candidates:
            break

        logger.info("focus pass %d: %d candidate(s) from %+.2f to %+.2f",
                    pass_index, len(candidates), low, high)
        results = run_sweep(config, "axis_shift", candidates, rows=rows,
                            binning=binning, indices=indices,
                            stack_cache=stack_cache)
        previews = load_previews(results)
        for result in results:
            if not result.ok:
                logger.warning("shift %+.2f failed: %s", result.value, result.error)
        for value, image in previews.items():
            every = all_scores(image)
            scores[float(value)] = every[metric]
            try:
                write_metrics(directory, value, every)
            except OSError as exc:
                logger.warning("could not record the metrics: %s", exc)

        if not scores:
            raise RuntimeError(
                "no candidate reconstructed successfully; the sweep has "
                "nothing to choose between")

        best, prominence, warnings = pick_peak(scores)
        logger.info("focus pass %d: best %+.2f (%s)", pass_index, best,
                    "unjudged" if prominence is None
                    else f"{prominence:.0%} survives smoothing")

        # Narrow around the best value, unless it lies at the edge of the range.
        step = (high - low) / (steps - 1)
        if any("edge of the searched range" in warning for warning in warnings):
            break
        low, high = best - 2 * step, best + 2 * step

    best, prominence, warnings = pick_peak(scores)
    every = peaks(read_metrics(directory))
    if every:
        logger.info("peak by metric: %s", ", ".join(
            f"{name} {value:+.2f}" for name, value in every.items()))
    return FocusResult(value=best, metric=metric, scores=scores,
                       prominence=prominence, warnings=tuple(warnings))
