"""Phase integration: differential phase in, integrated phase out.

Methods are registered by name and chosen with `post.integration`. `fourier`
masks pixels by the UMPA residual and removes a ramp from dx/dy before
integrating; `least_squares` is in `mobato.post.least_squares`.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import scipy.constants
from numpy.typing import NDArray

from mobato.plugins import PluginNotFound, PluginRegistry
from mobato.post.fields import antisym_mirror, cleanup_residual, poly_fit_2d

logger = logging.getLogger(__name__)

INTEGRATOR_PATH_ENV = "MOBATO_INTEGRATOR_PATH"

#: Displacements are clipped to +/- this many pixels before integration.
DISPLACEMENT_LIMIT = 8.0

#: An integrated phase whose 99th percentile exceeds this is treated as failed
#: and zeroed.
FAILURE_PERCENTILE_LIMIT = 1e3


class IntegratorNotFound(PluginNotFound):
    """Raised when no phase-integration method matches a requested name."""


_REGISTRY = PluginRegistry(
    kind="integrator",
    env_var=INTEGRATOR_PATH_ENV,
    entry_point_group="mobato.integrators",
    builtin_module=None,
    error_class=IntegratorNotFound,
)


def register(cls=None, *, name: str | None = None):
    """Register a phase-integration method."""
    return _REGISTRY.register(cls, name=name)


def available() -> list[str]:
    return _REGISTRY.available()


def get_integrator_class(name: str) -> type:
    return _REGISTRY.get(name)


def create_integrator(name: str, *args, **kwargs):
    return _REGISTRY.get(name)(*args, **kwargs)


def wavevector(energy_ev: float) -> float:
    """Wavevector k = 2*pi*E / (h*c), for energy in eV."""
    planck_ev_s = scipy.constants.physical_constants[
        "Planck constant in eV s"][0]
    return 2 * np.pi * energy_ev / (planck_ev_s * scipy.constants.c)


@runtime_checkable
class PhaseIntegrator(Protocol):
    """Turns a differential phase pair into an integrated phase map."""

    name: ClassVar[str]

    def __call__(self, dx: NDArray, dy: NDArray, *, energy_ev: float,
                 distance_m: float, pixel_size_m: float,
                 mask: NDArray | None = None,
                 residual: NDArray | None = None,
                 **params: Any) -> NDArray:
        ...


#: Columns, counted in from each outer edge, that `row_lowpass_px` pins to
#: zero: the air strips of a stitched projection.
ROW_PIN_MARGIN = (5, 100)


def row_integrated(dx: NDArray) -> NDArray:
    """dx summed along each row, with the line through the mean of the
    `ROW_PIN_MARGIN` columns at the two outer edges removed: zero at both
    ends of every row."""
    inner, outer = ROW_PIN_MARGIN
    width = dx.shape[1]
    phase = np.cumsum(dx, axis=1)
    left = phase[:, inner:outer].mean(axis=1)
    right = phase[:, width - outer:width - inner].mean(axis=1)
    x_left, x_right = (inner + outer - 1) / 2, width - (inner + outer + 1) / 2
    x = np.arange(width)
    return phase - (left[:, None] + (right - left)[:, None]
                    * (x[None, :] - x_left) / (x_right - x_left))


def smooth(image: NDArray, sigma_px: float) -> NDArray:
    """Gaussian of `sigma_px` with nearest-edge boundaries. For sigma of 16
    px and more, on block means of sigma/8 px, interpolated back
    bilinearly."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    factor = int(sigma_px // 8)
    if factor < 2:
        return gaussian_filter(image, sigma_px, mode="nearest")
    height, width = image.shape
    pad_y, pad_x = (-height) % factor, (-width) % factor
    padded = np.pad(image, ((0, pad_y), (0, pad_x)), mode="edge")
    small = padded.reshape(padded.shape[0] // factor, factor,
                           padded.shape[1] // factor, factor).mean(axis=(1, 3))
    small = gaussian_filter(small, sigma_px / factor, mode="nearest")
    y = (np.arange(height) + 0.5) / factor - 0.5
    x = (np.arange(width) + 0.5) / factor - 0.5
    out = np.empty(image.shape, dtype=np.result_type(image, np.float32))
    for start in range(0, height, 256):
        rows = y[start:start + 256]
        yy, xx = np.meshgrid(rows, x, indexing="ij")
        out[start:start + len(rows)] = map_coordinates(small, [yy, xx], order=1,
                                                       mode="nearest")
    return out


def with_row_lowpass(phase: NDArray, dx: NDArray, sigma_px: float) -> NDArray:
    """`phase` with its part broader than a Gaussian of `sigma_px` replaced
    by that of `row_integrated(dx)`.

    For stitched projections with air at both outer edges. The broad phase
    then depends on dx along each row and the two air strips only; dy and
    the 2D solution supply the finer structure.
    """
    return phase + smooth(row_integrated(dx) - phase, sigma_px)

@register
class FourierIntegrator:
    """Fourier-space integration with anti-symmetric mirroring.

    Divides the transform of `dx + i*dy` by `2*pi*i*(k + i*l)`. With
    `row_lowpass_px`, the part of the result broader than a Gaussian of that
    width comes from dx integrated along each row and pinned to zero at both
    outer edges (`with_row_lowpass`); for stitched projections.
    """

    name = "fourier"

    def __call__(self, dx: NDArray, dy: NDArray, *, energy_ev: float,
                 distance_m: float, pixel_size_m: float,
                 mask: NDArray | None = None,
                 residual: NDArray | None = None,
                 residual_threshold: float = 1e6,
                 ramp_order: int = 1,
                 pre_ramp: bool = True,
                 row_lowpass_px: float | None = None,
                 workers: int = 2,
                 **params: Any) -> NDArray:
        if params:
            raise TypeError(f"fourier got unexpected parameters {sorted(params)}")
        if row_lowpass_px is not None and row_lowpass_px <= 0:
            raise ValueError(f"row_lowpass_px must be positive, got {row_lowpass_px}")
        if dx.shape != dy.shape:
            raise ValueError(f"dx {dx.shape} and dy {dy.shape} must match")
        if distance_m <= 0 or pixel_size_m <= 0 or energy_ev <= 0:
            raise ValueError(
                f"energy ({energy_ev}), distance ({distance_m}) and pixel size "
                f"({pixel_size_m}) must all be positive - an unset geometry "
                f"would silently scale the phase to zero")

        from scipy import fft

        dx = cleanup_residual(np.asarray(dx, dtype=float), residual,
                              residual_threshold)
        dy = cleanup_residual(np.asarray(dy, dtype=float), residual,
                              residual_threshold)
        dx = np.clip(dx, -DISPLACEMENT_LIMIT, DISPLACEMENT_LIMIT)
        dy = np.clip(dy, -DISPLACEMENT_LIMIT, DISPLACEMENT_LIMIT)
        # The row low-pass integrates dx as given: the air levels of the two
        # outer strips differ after overlap levelling, and a plane fitted to
        # them would put a parabola into every row.
        row_dx = dx

        if pre_ramp:
            # A constant offset in dx integrates into a ramp across the frame,
            # so remove it from the gradients before integrating.
            dx = dx - poly_fit_2d(dx, order=1, mask=mask)
            dy = dy - poly_fit_2d(dy, order=1, mask=mask)

        mirrored_x = antisym_mirror(dx, "dx")
        mirrored_y = antisym_mirror(dy, "dy")

        k = fft.fftfreq(mirrored_x.shape[1])
        l = fft.fftfreq(mirrored_y.shape[0])
        # The zero frequency is the undetermined constant; avoid dividing by
        # zero there.
        k[k == 0] = 1e-10
        l[l == 0] = 1e-10
        k, l = np.meshgrid(k, l)

        transform = fft.fft2(mirrored_x + 1j * mirrored_y, workers=workers)
        integrated = fft.ifft2(transform / ((2 * np.pi * 1j) * (k + 1j * l)),
                               workers=workers)
        # Discard the mirrored quadrants, keeping the original field.
        phase = np.real(integrated)[dx.shape[0]:, dy.shape[1]:]
        if row_lowpass_px:
            phase = with_row_lowpass(phase, row_dx, row_lowpass_px)

        phase = phase * (wavevector(energy_ev) / distance_m) * (pixel_size_m ** 2)
        phase = phase - poly_fit_2d(phase, order=ramp_order, mask=mask)

        if np.percentile(phase, 99) > FAILURE_PERCENTILE_LIMIT:
            # A failed integration is zeroed rather than passed on.
            logger.warning(
                "phase integration failed: 99th percentile %.3g exceeds %g; "
                "returning zeros", np.percentile(phase, 99),
                FAILURE_PERCENTILE_LIMIT)
            return np.zeros_like(phase)

        return phase


def residual_threshold_from(residual: NDArray, percentile: float = 99.0) -> float:
    """Threshold for masking failed pixels: the 99th percentile of a
    representative residual image `f`, applied to the whole scan."""
    return float(np.round(np.percentile(np.clip(residual, 0, 1e7), percentile)))
