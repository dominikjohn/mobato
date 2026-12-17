"""Operations on differential-phase fields, shared by the integrators.

* **Anti-symmetric mirroring** (Bon 2012) makes a gradient field periodic for
  Fourier integration.
* **Polynomial ramp fitting** over the sample-free areas removes background
  drift.
* **Residual cleanup** interpolates over pixels where UMPA's fit failed.

Uses scipy; rasterio's inpainting is used when installed.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def antisym_mirror(image: NDArray, axis: str, mode: str = "reflect") -> NDArray:
    """Mirror `image` into twice its size, negating the mirrored half.

    Anti-symmetric extension (Bon 2012), which makes a gradient field periodic
    for Fourier integration. `axis` ('dx' or 'dy') is the axis the derivative
    was taken along.
    """
    if axis not in ("dx", "dy"):
        raise ValueError(f"axis must be 'dx' or 'dy', got {axis!r}")

    height, width = image.shape
    mirrored = np.pad(image, ((height, 0), (width, 0)), mode=mode)
    if axis == "dx":
        mirrored[:, :width] *= -1
    else:
        mirrored[:height] *= -1
    return mirrored


def sym_mirror(image: NDArray, mode: str = "reflect") -> NDArray:
    """Mirror `image` into twice its size without negating."""
    height, width = image.shape
    return np.pad(image, ((height, 0), (width, 0)), mode=mode)


def poly_fit_2d(image: NDArray, order: int = 1,
                mask: NDArray | None = None) -> NDArray:
    """Least-squares 2D polynomial surface fitted to `image` over `mask`.

    Coordinates are normalised to [-1, 1] for numerical precision.
    """
    if order < 0:
        raise ValueError(f"order must be non-negative, got {order}")

    height, width = image.shape
    rows, cols = np.indices(image.shape)
    y = (rows / max(height - 1, 1)) * 2.0 - 1.0
    x = (cols / max(width - 1, 1)) * 2.0 - 1.0

    valid = np.isfinite(image)
    if mask is not None:
        valid = valid & mask
    if not valid.any():
        raise ValueError(
            "the ramp-correction mask selects no finite pixels; check that the "
            "background areas lie inside the frame")

    # Terms of total degree <= order, as Polynomial2D uses.
    powers = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    design = np.stack([(x ** i) * (y ** j) for i, j in powers], axis=-1)

    coefficients, *_ = np.linalg.lstsq(design[valid], image[valid], rcond=None)
    return design @ coefficients


def _inpaint(image: NDArray, bad: NDArray) -> NDArray:
    """Fill `bad` pixels by interpolating from the good ones."""
    try:
        import rasterio.fill
        # Inverse-distance weighted from the surrounding valid pixels.
        return rasterio.fill.fillnodata(image.copy(), (~bad).astype(np.uint8),
                                        smoothing_iterations=0)
    except ImportError:
        from scipy.ndimage import distance_transform_edt
        # Nearest valid neighbour.
        indices = distance_transform_edt(bad, return_distances=False,
                                         return_indices=True)
        return image[tuple(indices)]


def cleanup_residual(image: NDArray, residual: NDArray | None,
                     threshold: float, *, jump_sigma: float = 8.0,
                     jump_tolerance: float = 1.2,
                     smooth_sigma: float = 2.0) -> NDArray:
    """Interpolate over pixels where the retrieval failed.

    Masks pixels whose UMPA residual `f` exceeds `threshold`, and phase jumps:
    pixels differing from a heavily blurred copy by more than
    `jump_tolerance`. Both are inpainted, then the repaired region is lightly
    smoothed.
    """
    from scipy.ndimage import binary_dilation, binary_opening, gaussian_filter

    if residual is not None:
        bad = residual > threshold
    else:
        bad = np.zeros(image.shape, dtype=bool)

    blurred = gaussian_filter(image, jump_sigma)
    bad = bad | (np.abs(image - blurred) >= jump_tolerance)

    # Opening drops isolated single pixels.
    bad = binary_opening(bad, structure=np.ones((3, 3), dtype=bool))
    if not bad.any():
        return image

    repaired = _inpaint(image, bad)

    # Smooth a slightly wider region, so the inpainted boundary leaves no seam.
    widened = binary_dilation(bad, structure=np.ones((3, 3), dtype=bool),
                              iterations=5)
    smoothed = gaussian_filter(repaired, smooth_sigma)
    repaired = np.where(widened, smoothed, repaired)

    logger.debug("residual cleanup repaired %d of %d pixels",
                 int(bad.sum()), bad.size)
    return repaired
