"""Stitching opposing projections into a full field of view.

In an off-axis 360 degree scan each projection covers half the sample. The
projections at theta and theta+180 together cover all of it, mirrored about
the axis, so joining them turns the scan into a 180 degree scan over a
doubled field of view.

`dx` is a derivative along the mirrored axis and changes sign when a
projection is flipped left to right; `dy`, `T` and `df` do not.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

#: Channels that are a derivative along the mirrored axis, and so change sign
#: when a projection is flipped left to right.
ANTISYMMETRIC_CHANNELS = ("dx",)

#: Columns, counted in from each edge, used to level the two halves before
#: joining; away from the overlap, which contains sample.
LEVELLING_MARGIN = (5, 100)

#: Rows over which the per-row difference of the two halves in the overlap is
#: median-filtered (levelling "overlap").
OVERLAP_ROWS = 101

#: How the two halves are levelled before joining.
LEVELLING = ("air", "overlap")


def is_antisymmetric(channel: str) -> bool:
    return any(channel.startswith(name) for name in ANTISYMMETRIC_CHANNELS)


def needs_levelling(channel: str) -> bool:
    """Whether a channel is levelled before joining.

    `dx` and `dy` are gradients defined up to a constant; `T` and `df` are
    absolute.
    """
    return not (channel.startswith("T") or channel.startswith("df"))


@dataclasses.dataclass(frozen=True)
class StitchGeometry:
    """How far apart the two halves sit.

    `offset_px` is the displacement between the two half-projections, in
    detector pixels; a stitched frame is that much wider than one half. The
    legacy DESY pipeline names its output folders by twice this value (see
    `legacy_suffix`).
    """

    #: Displacement between the two halves, in detector pixels.
    offset_px: float

    def __post_init__(self) -> None:
        if self.offset_px < 0:
            # Halves the other way round are expressed by `mirrored`.
            raise ValueError(
                f"offset_px must be non-negative, got {self.offset_px}. "
                f"If the halves are the other way round, set mirrored=True.")

    @classmethod
    def from_axis_shift(cls, axis_shift_px: float) -> "StitchGeometry":
        """Build from the rotation axis's displacement from the frame centre.

        The axis sits halfway between the two halves, so the offset is twice
        the axis shift.
        """
        return cls(offset_px=2.0 * axis_shift_px)

    @property
    def axis_shift_px(self) -> float:
        """Rotation-axis displacement from the centre of one half, in pixels."""
        return self.offset_px / 2.0

    @property
    def whole_pixels(self) -> int:
        return int(np.ceil(self.offset_px))

    @property
    def subpixel(self) -> float:
        """The fraction of a pixel left over, applied as an interpolated shift."""
        return self.whole_pixels - self.offset_px

    def stitched_width(self, width: int) -> int:
        return width + self.whole_pixels

    def label(self) -> str:
        """Folder-name fragment identifying this offset, e.g. `off2500.00`."""
        return f"off{self.offset_px:.2f}"

    def legacy_suffix(self) -> str:
        """The folder suffix of the legacy DESY pipeline: twice the offset."""
        return f"{2.0 * self.offset_px:.2f}"


def level(projection: NDArray, side: str, channel: str) -> NDArray:
    """Level one half and flip the left one into place.

    The level comes from a strip at the outer edge, away from the sample.
    """
    inner, outer = LEVELLING_MARGIN
    if side == "right":
        return projection - np.mean(projection[:, -outer:-inner])
    if side == "left":
        sign = -1 if is_antisymmetric(channel) else 1
        flipped = sign * np.fliplr(projection)
        return flipped - np.mean(flipped[:, inner:outer])
    raise ValueError(f"side must be 'left' or 'right', got {side!r}")


def flip(projection: NDArray, channel: str) -> NDArray:
    """A projection mirrored left to right; `dx` changes sign."""
    sign = -1 if is_antisymmetric(channel) else 1
    return sign * np.fliplr(projection)


def stitch_pair(first: NDArray, second: NDArray, geometry: StitchGeometry,
                channel: str, *, mirrored: bool = False,
                blend: bool = False, axis_side: str = "left",
                levelling: str = "overlap") -> NDArray:
    """Join a projection and its opposing partner into one wide projection.

    `first` is the projection at theta, `second` the one at theta+180.
    `axis_side` is the side of the frame the rotation axis is near, where the
    two halves overlap: "left", or "right" when the sample runs off the
    right edge. `mirrored` swaps which of the two is placed unflipped, which
    mirrors the joined projection.

    `levelling` "air" subtracts from each half the mean of its outer air
    strip (`LEVELLING_MARGIN`). "overlap" does the same and then, for `dx`,
    sets one offset per half and row from two conditions: the halves agree
    in the overlap, and the joined row sums to zero (air at both outer
    edges, so the integrated phase is zero at both ends). See
    `level_by_overlap`.
    """
    if levelling not in LEVELLING:
        raise ValueError(f"levelling must be one of {LEVELLING}, got {levelling!r}")
    if axis_side == "right":
        # Mirrored, the axis is on the left; joined, mirrored back.
        return flip(stitch_pair(flip(first, channel), flip(second, channel),
                                geometry, channel, mirrored=mirrored,
                                blend=blend, levelling=levelling), channel)
    if axis_side != "left":
        raise ValueError(f"axis_side must be 'left' or 'right', got {axis_side!r}")
    from scipy.ndimage import shift as subpixel_shift

    if first.shape != second.shape:
        raise ValueError(
            f"opposing projections must have the same shape, got {first.shape} "
            f"and {second.shape}")

    if mirrored:
        first, second = second, first

    if needs_levelling(channel):
        right = level(first, "right", channel)
        left = level(second, "left", channel)
    else:
        right = first
        left = np.fliplr(second)

    height, width = right.shape
    full_width = geometry.stitched_width(width)

    # NaN marks "no data"; the overlap is where both halves have data.
    right_half = np.full((height, full_width), np.nan)
    left_half = np.full((height, full_width), np.nan)

    left_half[:, :width] = left
    right_half[:, geometry.whole_pixels:geometry.whole_pixels + width] = right
    if geometry.subpixel:
        right_half = subpixel_shift(right_half, shift=[0, -geometry.subpixel],
                                    mode="reflect", order=1)

    overlap = ~(np.isnan(right_half) | np.isnan(left_half))
    composite = right_half.copy()
    weights = None

    if blend and overlap.any():
        # Ramp the weights across the overlap to avoid a visible seam.
        columns = np.flatnonzero(overlap.any(axis=0))
        start, end = columns[0], columns[-1]
        weights = np.zeros_like(right_half)
        weights[:, start:end + 1] = np.linspace(0, 1, end - start + 1)[np.newaxis, :]
        composite[overlap] = (right_half[overlap] * weights[overlap]
                              + left_half[overlap] * (1 - weights[overlap]))
    elif overlap.any():
        composite[overlap] = (right_half[overlap] + left_half[overlap]) / 2

    joined = np.where(np.isnan(composite), left_half, composite)
    if levelling == "overlap" and is_antisymmetric(channel) and overlap.any():
        joined = level_by_overlap(joined, right_half, left_half, overlap,
                                  weights)
    return joined


def level_by_overlap(joined: NDArray, right_half: NDArray, left_half: NDArray,
                     overlap: NDArray, weights: NDArray | None = None,
                     rows: int = OVERLAP_ROWS) -> NDArray:
    """Remove one offset per half and row from a joined dx.

    The difference of the offsets is the median, over the overlap columns,
    of right minus left half, median-filtered over `rows` rows. Their level
    makes each joined row sum to zero. `weights` are the right half's
    weights in the overlap (None: averaged, 1/2).
    """
    from scipy.ndimage import median_filter

    columns = np.flatnonzero(overlap.any(axis=0))
    start, end = int(columns[0]), int(columns[-1]) + 1
    with np.errstate(invalid="ignore"):
        difference = np.nanmedian(right_half[:, start:end] - left_half[:, start:end],
                                  axis=1)
    difference = median_filter(np.nan_to_num(difference),
                               size=min(rows, len(difference)), mode="nearest")
    width = joined.shape[1]
    share = (np.full(end - start, 0.5) if weights is None
             else np.nanmean(weights[:, start:end], axis=0))
    left = (np.nansum(joined, axis=1)
            - difference * ((width - end) + share.sum())) / width
    offset = np.empty_like(joined)
    offset[:, :start] = left[:, None]
    offset[:, start:end] = left[:, None] + difference[:, None] * share[None, :]
    offset[:, end:] = (left + difference)[:, None]
    return joined - offset


def opposing_index(index: int, angle_step_deg: float) -> int:
    """Index of the projection 180 degrees away from `index`."""
    if angle_step_deg <= 0:
        raise ValueError(f"angle step must be positive, got {angle_step_deg}")
    return int(np.round(index + 180.0 / angle_step_deg))


def max_stitchable_index(n_projections: int, angle_step_deg: float) -> int:
    """Highest index whose opposing partner exists.

    A scan short of a full turn has no partner for its last few projections.
    """
    index = int(np.round(180.0 / angle_step_deg)) - 1
    while index >= 0 and opposing_index(index, angle_step_deg) > n_projections - 1:
        index -= 1
    return index
