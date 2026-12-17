"""Per-frame corrections, applied first.

In order: subtract the dark, normalise by the ring current, clamp
non-positive values, repair bad pixels.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

#: Values above this are treated as saturated (12-bit detector).
DEFAULT_SATURATION = 4050.0


def subtract_dark(frames: NDArray, dark: NDArray) -> NDArray:
    """Subtract the averaged dark from every frame."""
    if dark.shape != frames.shape[-2:]:
        raise ValueError(
            f"dark {dark.shape} does not match frames {frames.shape[-2:]}")
    return frames - dark


def apply_intensity_scale(frames: NDArray, scale: NDArray | None) -> NDArray:
    """Normalise each frame by its own ring-current factor, one per frame
    along the leading axis."""
    if scale is None:
        return frames
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (frames.shape[0],):
        raise ValueError(
            f"intensity scale {scale.shape} does not match "
            f"{frames.shape[0]} frames")
    return frames * scale[:, None, None]


def clamp_positive(frames: NDArray, floor: float = 1.0) -> NDArray:
    """Raise non-positive values to `floor`, since later steps divide by the
    data and take logarithms."""
    return np.where(frames <= 0, floor, frames)


def correct_bad_pixels(frame: NDArray, threshold: float,
                       saturation: float = DEFAULT_SATURATION) -> NDArray:
    """Replace dead and saturated pixels with the local median.

    A pixel is bad if its ratio to the local median falls in the lowest
    `threshold` fraction, or if it is saturated.
    """
    if threshold <= 0:
        return frame

    from scipy.ndimage import median_filter

    median = median_filter(frame, size=5, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = frame / median
    ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)

    mask = (ratio < np.percentile(ratio, threshold * 100)) | (frame > saturation)
    if mask.any():
        frame = frame.copy()
        frame[mask] = median[mask]
    return frame


def correct_frames(frames: NDArray, *, dark: NDArray | None = None,
                   intensity_scale: NDArray | None = None,
                   bad_pixel_threshold: float = 0.0,
                   saturation: float = DEFAULT_SATURATION) -> NDArray:
    """Apply the whole per-frame correction chain, in order."""
    corrected = np.asarray(frames, dtype=np.float32)
    if dark is not None:
        corrected = subtract_dark(corrected, dark)
    corrected = apply_intensity_scale(corrected, intensity_scale)
    corrected = clamp_positive(corrected)
    if bad_pixel_threshold > 0:
        corrected = np.stack([
            correct_bad_pixels(frame, bad_pixel_threshold, saturation)
            for frame in corrected])
    return corrected.astype(np.float32)


def average_darks(darks: NDArray) -> NDArray:
    """Mean dark frame from a (n_darks, Y, X) stack."""
    darks = np.asarray(darks, dtype=float)
    if darks.ndim != 3:
        raise ValueError(f"expected (n_darks, Y, X), got shape {darks.shape}")
    return darks.mean(axis=0)
