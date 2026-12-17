"""A pure-numpy UMPA, for running without the compiled package.

Ported from `speckle_matching.py` of the original UMPA implementation by
Pierre Thibault (https://github.com/pierrethibault/UMPA, 2015; also included
in https://github.com/optimato/UMPA), which accompanies M.-C. Zdora et al.,
Phys. Rev. Lett. 118, 203903 (2017). That code is licensed under the Apache
License 2.0, and so is this file (see LICENSES/Apache-2.0.txt).

Changes from the original: it handles non-square frames, reports fit
diagnostics once rather than per pixel, and avoids `np.matrix`.

A per-pixel Python loop, so much slower than the compiled `umpa` backend: for
tests, previews and small crops.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def cc(a: NDArray, b: NDArray, mode: str = "same") -> NDArray:
    """Cross-correlation via FFT convolution."""
    from scipy import signal
    return signal.fftconvolve(a, b[::-1, ::-1], mode=mode)


def quad_fit(a: NDArray) -> tuple[float, NDArray, NDArray]:
    """Fit a paraboloid to `a`.

    Returns `(c, x0, h)`: the value at the optimum, its position in pixels,
    and the Hessian.
    """
    rows, cols = np.indices(a.shape)
    r, c_ = rows.ravel(), cols.ravel()

    # Model: p0 + p1 r + p2 c + p3 r^2 + p4 c^2 + p5 rc
    design = np.vstack([np.ones_like(r), r, c_, r ** 2, c_ ** 2, r * c_]).T
    p = np.linalg.lstsq(design, a.ravel(), rcond=None)[0]

    hessian_2x2 = np.array([[2 * p[3], p[5]], [p[5], 2 * p[4]]])
    try:
        x0 = -np.linalg.solve(hessian_2x2, np.array([p[1], p[2]]))
    except np.linalg.LinAlgError:
        # Flat or singular: report the centre and let the caller clamp.
        x0 = np.array([a.shape[0] / 2.0, a.shape[1] / 2.0])

    value = p[0] + 0.5 * (p[1] * x0[0] + p[2] * x0[1])
    hessian = np.array([[p[3], 0.5 * p[5]], [0.5 * p[5], p[4]]])
    return float(value), x0, hessian


def quad_max(a: NDArray, diagnostics: dict | None = None) -> tuple[float | None, NDArray]:
    """Position of the fitted maximum of `a`.

    Positive curvature and saddles are counted in `diagnostics`.
    """
    value, x0, hessian = quad_fit(a)

    reason = None
    if hessian[0, 0] > 0:
        reason = "positive_curvature_axis0"
    elif hessian[1, 1] > 0:
        reason = "positive_curvature_axis1"
    elif np.linalg.det(hessian) < 0:
        reason = "saddle"

    if reason is not None:
        if diagnostics is not None:
            diagnostics[reason] = diagnostics.get(reason, 0) + 1
        return None, x0
    return value, x0


def sub_pix_min(a: NDArray, width: int = 1,
                diagnostics: dict | None = None) -> NDArray:
    """Sub-pixel position of the minimum of a 2D array, by paraboloid fit."""
    shape = a.shape
    centre = np.array(np.unravel_index(a.argmin(), shape))

    # Keep the fit window inside the array.
    for axis in (0, 1):
        if centre[axis] < width:
            centre[axis] = width
        elif centre[axis] + width >= shape[axis]:
            centre[axis] = shape[axis] - width - 1

    window = -np.real(a[centre[0] - width:centre[0] + width + 1,
                        centre[1] - width:centre[1] + width + 1])
    _, position = quad_max(window, diagnostics)
    return position - (width - centre)


def match_speckles(sample: NDArray, reference: NDArray, nw: int, *, step: int = 1,
                   max_shift: int = 4, df: bool = True) -> dict[str, NDArray]:
    """UMPA speckle matching.

    Parameters
    ----------
    sample, reference
        (n_steps, Y, X) stacks with and without the object, at matching
        modulator positions.
    nw
        Window half-width; the window is `2 * nw + 1` across.
    max_shift
        Largest displacement considered, in pixels.
    df
        Fit the darkfield term as well.

    Returns `{'T', 'dx', 'dy', 'df', 'f'}`, each `(Y', X')` where the output
    is trimmed by `nw + max_shift` at every edge.
    """
    sample = np.asarray(sample, dtype=float)
    reference = np.asarray(reference, dtype=float)
    height, width = sample[0].shape
    n_steps = len(sample)

    window = np.multiply.outer(np.hamming(2 * nw + 1), np.hamming(2 * nw + 1))
    window /= window.sum()

    sample_sq = sum(image ** 2 for image in sample)
    reference_sq = sum(image ** 2 for image in reference)

    l1 = cc(sample_sq, window)
    l3 = cc(reference_sq, window)
    if df:
        sample_sum = sum(image for image in sample)
        reference_sum = sum(image for image in reference)
        mean_intensity = reference_sum.mean() / n_steps
        l2 = mean_intensity * mean_intensity * n_steps
        l4 = mean_intensity * cc(sample_sum, window)
        l6 = mean_intensity * cc(reference_sum, window)

    ns = max_shift
    margin = ns + nw
    # Rows from the row extent, columns from the column extent.
    row_range = np.arange(margin, height - margin - 1, step)
    col_range = np.arange(margin, width - margin - 1, step)
    if row_range.size == 0 or col_range.size == 0:
        raise ValueError(
            f"frame {height}x{width} is too small for window {2 * nw + 1} and "
            f"max_shift {max_shift}: it leaves no interior pixels")

    shape = (row_range.size, col_range.size)
    dx = np.zeros(shape)
    dy = np.zeros(shape)
    transmission = np.zeros(shape)
    darkfield = np.zeros(shape)
    residual = np.zeros(shape)

    diagnostics: dict[str, int] = {}

    for ri, i in enumerate(row_range):
        for ci, j in enumerate(col_range):
            t1 = l1[i, j]
            t3 = l3[i - ns:i + ns + 1, j - ns:j + ns + 1]
            if df:
                t2 = l2
                t4 = l4[i, j]
                t6 = l6[i - ns:i + ns + 1, j - ns:j + ns + 1]
            else:
                t2 = t4 = t6 = 0.0

            t5 = np.zeros((2 * ns + 1, 2 * ns + 1))
            for k in range(n_steps):
                t5 += cc(
                    reference[k][i - nw - ns:i + nw + ns + 1,
                                 j - nw - ns:j + nw + ns + 1],
                    window * sample[k][i - nw:i + nw + 1, j - nw:j + nw + 1],
                    mode="valid")

            if df:
                denominator = t2 * t3 - t6 ** 2
                with np.errstate(divide="ignore", invalid="ignore"):
                    k_term = (t2 * t5 - t4 * t6) / denominator
                    beta = (t3 * t4 - t5 * t6) / denominator
                k_term = np.nan_to_num(k_term)
                beta = np.nan_to_num(beta)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    k_term = np.nan_to_num(t5 / t3)
                beta = 0.0

            amplitude = beta + k_term
            with np.errstate(divide="ignore", invalid="ignore"):
                visibility = np.nan_to_num(k_term / amplitude)

            cost = (t1 + (beta ** 2) * t2 + (k_term ** 2) * t3
                    - 2 * beta * t4 - 2 * k_term * t5 + 2 * beta * k_term * t6)

            shift_y, shift_x = sub_pix_min(cost, diagnostics=diagnostics)
            # sub_pix_min can land outside the searched range.
            iy = int(np.clip(round(shift_y), 0, 2 * ns))
            ix = int(np.clip(round(shift_x), 0, 2 * ns))

            dy[ri, ci] = shift_y - ns
            dx[ri, ci] = shift_x - ns
            transmission[ri, ci] = amplitude[iy, ix]
            darkfield[ri, ci] = visibility[iy, ix]
            residual[ri, ci] = cost[iy, ix]

    if diagnostics:
        total = shape[0] * shape[1]
        logger.info("reference UMPA: degenerate paraboloid fits at %s of %d pixels",
                    ", ".join(f"{count} {reason}"
                              for reason, count in sorted(diagnostics.items())),
                    total)

    return {"T": transmission, "dx": dx, "dy": dy, "df": darkfield, "f": residual}
