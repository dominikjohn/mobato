"""LCS: low-coherence system retrieval (Quénot et al., Optica 8, 1412 (2021)).

Per pixel, the sample frames are fitted as a linear combination of the
reference frame and its derivatives, over all modulator steps:

    I_s = T I_r - D_x dI_r/dx - D_y dI_r/dy + D_f lap(I_r)

with T the transmission, (D_x, D_y) the displacement of the pattern and D_f
a diffusion coefficient (the dark-field term). The normal equations are
smoothed with a Gaussian over neighbouring pixels, which plays the role of
UMPA's analysis window, and regularised with a small Tikhonov term. Unlike
UMPA there is no search: one linear solve per pixel, so the displacements must
stay small compared with the pattern's features.

Signals, in mobato's conventions:

    dx, dy   displacement in pixels, with UMPA's sign (a sample that is the
             reference moved by one pixel towards -x gives dx = +1)
    T        transmission
    df       D_f in px^2, a diffusion coefficient: 0 without dark-field,
             reconstructed directly (no logarithm). For a pattern of period p,
             4 pi^2 D_f / p^2 is the logarithmic loss of visibility.

Parameters (`retrieval.params`):

    alpha    1e-3    Tikhonov term per unknown, relative to the mean of its
                     diagonal element of the normal equations

The implementation follows the LCS reconstruction written for the ModSplat
comparison (modsplat, `paper_figs/scripts/lcs.py`), extended from one detector
row to whole frames.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mobato.retrieval.base import RetrievalBackendBase
from mobato.retrieval.registry import register

logger = logging.getLogger(__name__)

#: Tikhonov term per unknown, relative to its mean diagonal element.
DEFAULT_ALPHA = 1e-3


@register
class LcsBackend(RetrievalBackendBase):
    """Low-coherence system: a linear fit of the reference and its derivatives."""

    name = "lcs"
    signals = ("dx", "dy", "T", "df")
    #: `df` is a diffusion coefficient, reconstructed without a logarithm.
    darkfield_log = False
    #: D_f is small and may be negative; the writer's default `df` range is
    #: made for UMPA's visibility ratio.
    clip = {"df": None}

    def __call__(self, sample: NDArray, reference: NDArray, *, window: int = 3,
                 darkfield: bool = True, alpha: float = DEFAULT_ALPHA,
                 **params: Any) -> dict[str, NDArray]:
        self.check_inputs(sample, reference)
        if params:
            raise ValueError(f"lcs got unexpected parameters {sorted(params)}")
        if window < 1 or window % 2 == 0:
            raise ValueError(f"window must be odd and at least 1, got {window}")

        unknowns = 4 if darkfield else 3
        steps = sample.shape[0]
        if window == 1 and steps < unknowns:
            raise ValueError(
                f"lcs fits {unknowns} values per pixel and has {steps} modulator "
                f"steps; use a window above 1 or more steps")

        x = solve(np.asarray(sample, np.float64), np.asarray(reference, np.float64),
                  sigma=(window - 1) / 2, alpha=alpha, darkfield=darkfield)

        result = {
            "T": x[..., 0].astype(np.float32),
            # LCS's D is the shift of the reference that reproduces the sample;
            # UMPA reports the opposite sign.
            "dx": (-x[..., 1]).astype(np.float32),
            "dy": (-x[..., 2]).astype(np.float32),
        }
        result["df"] = (x[..., 3] if darkfield
                        else np.zeros(sample.shape[1:])).astype(np.float32)
        return result


def design_columns(reference: NDArray, darkfield: bool = True) -> NDArray:
    """The fitted columns per step and pixel, (n_steps, Y, X, 3 or 4):
    I_r, -dI_r/dx, -dI_r/dy and, with `darkfield`, the Laplacian of I_r."""
    ddx = np.gradient(reference, axis=2)
    ddy = np.gradient(reference, axis=1)
    columns = [reference, -ddx, -ddy]
    if darkfield:
        # Second differences in both directions, edges repeated.
        padded = np.pad(reference, ((0, 0), (1, 1), (1, 1)), mode="edge")
        lap = (padded[:, 1:-1, 2:] + padded[:, 1:-1, :-2]
               + padded[:, 2:, 1:-1] + padded[:, :-2, 1:-1] - 4 * reference)
        columns.append(lap)
    return np.stack(columns, axis=-1)


def solve(sample: NDArray, reference: NDArray, *, sigma: float = 1.0,
          alpha: float = DEFAULT_ALPHA, darkfield: bool = True) -> NDArray:
    """Least-squares fit of every pixel, (Y, X, 3 or 4): T, D_x, D_y[, D_f]."""
    from scipy import ndimage

    columns = design_columns(reference, darkfield)
    # Scaling the columns to unit spread keeps the normal equations balanced.
    scale = columns.std(axis=(0, 1, 2))
    scale[scale == 0] = 1.0
    columns = columns / scale

    ata = np.einsum("syxk,syxl->yxkl", columns, columns)
    atb = np.einsum("syxk,syx->yxk", columns, sample)
    if sigma > 0:
        ata = ndimage.gaussian_filter(ata, sigma=(sigma, sigma, 0, 0), mode="nearest")
        atb = ndimage.gaussian_filter(atb, sigma=(sigma, sigma, 0), mode="nearest")

    # Tikhonov term per unknown, relative to its own diagonal: one term for all
    # would be set by the transmission column, whose values are far larger
    # than the derivatives', and would shrink the displacements.
    # The transmission column, the reference itself, needs none.
    ridge = alpha * np.diagonal(ata, axis1=-2, axis2=-1).mean(axis=(0, 1))
    ridge[0] = 0.0
    ata = ata + np.diag(ridge)
    return np.linalg.solve(ata, atb[..., None])[..., 0] / scale
