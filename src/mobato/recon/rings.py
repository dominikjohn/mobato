"""Ring suppression on the projections: the Moosmann ring filter.

The mean of all projections holds the detector's stationary pattern, which
reconstructs as rings. Median-filtering that mean with growing kernels and
comparing gives a correction per pixel, applied to every projection: as a
factor on intensities such as T (as in the Matlab original and the DESY
scripts), as an offset on line integrals such as the phase, which can be
zero or negative. Corrections beyond `max_correction` are taken as features
of the sample, not of the detector, and left out.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

#: Median kernels, smallest first, as the DESY scripts use them.
KERNELS = (3, 5, 13)
#: Largest correction kept: 3 % of an intensity, or of the spread of a line
#: integral's mean projection.
MAX_CORRECTION = 0.03


def jm_factor(mean: NDArray, kernels=KERNELS,
              max_correction: float = MAX_CORRECTION) -> NDArray:
    """The multiplicative mask for intensities, from their mean projection."""
    from scipy.ndimage import median_filter

    work = np.asarray(mean, dtype=np.float64).copy()
    factor = np.ones_like(work)
    with np.errstate(divide="ignore", invalid="ignore"):
        for size in kernels:
            step = np.clip(np.nan_to_num(median_filter(work, size) / work,
                                         nan=1.0, posinf=1.0, neginf=1.0),
                           0.7, 1.3)
            # Each pass's correction once. The DESY function multiplies the
            # mean by the whole mask so far on every pass, which with three
            # kernels largely undoes the first.
            work *= step
            factor *= step
    factor[np.abs(factor - 1) > max_correction] = 1.0
    return factor.astype(np.float32)


def jm_offset(mean: NDArray, kernels=KERNELS,
              max_correction: float = MAX_CORRECTION) -> NDArray:
    """The additive correction for line integrals, from their mean
    projection; limited to `max_correction` of its 1-99 % spread."""
    from scipy.ndimage import median_filter

    work = np.asarray(mean, dtype=np.float64).copy()
    finite = work[np.isfinite(work)]
    spread = (float(np.subtract(*np.percentile(finite, (99, 1))))
              if finite.size else 0.0)
    total = np.zeros_like(work)
    for size in kernels:
        step = np.nan_to_num(median_filter(work, size) - work)
        total += step
        work += step
    total[np.abs(total) > max_correction * spread] = 0.0
    return total.astype(np.float32)


def jm_ring_filter(projections: NDArray, *, intensities: bool,
                   kernels=KERNELS,
                   max_correction: float = MAX_CORRECTION) -> NDArray:
    """`projections` (n_angles, rows, cols) with the detector pattern of
    their mean taken out, as a factor for `intensities`, else as an offset."""
    mean = np.nanmean(projections, axis=0)
    if intensities:
        return projections * jm_factor(mean, kernels, max_correction)[None]
    return projections + jm_offset(mean, kernels, max_correction)[None]
