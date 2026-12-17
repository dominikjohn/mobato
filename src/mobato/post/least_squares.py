"""Least-squares phase integration.

Solves for the phase whose gradients best match the measured dx/dy:

    minimise  || W (D phi - g) ||^2  +  lambda^2 || D phi ||^2
                                      +  mu^2 || phi on the background ||^2

`D` is the pair of first-difference operators, `g` the measured gradients and
`W` optional robust weights. The background term pins phi to zero in the
sample-free areas, which also fixes the additive constant. Differences are
taken inside the frame, so no periodic extension is needed. Compared with
Fourier integration this suppresses the low-frequency gradients that noise
produces, at the cost of an iterative solve.

The operator is applied as a function rather than stored as a matrix. The
normal equations are solved by conjugate gradients, preconditioned by the
Neumann Laplacian `D^T D`, which the DCT-II diagonalises with eigenvalues
`4 sin^2(pi k / 2N)`.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mobato.post.fields import cleanup_residual, poly_fit_2d
from mobato.post.integrate import (
    DISPLACEMENT_LIMIT,
    FAILURE_PERCENTILE_LIMIT,
    register,
    wavevector,
)

logger = logging.getLogger(__name__)


def _forward(phi: NDArray) -> tuple[NDArray, NDArray]:
    """First differences along x and y, shapes (H, W-1) and (H-1, W)."""
    return np.diff(phi, axis=1), np.diff(phi, axis=0)


def _adjoint(gx: NDArray, gy: NDArray, shape: tuple[int, int]) -> NDArray:
    """Transpose of `_forward`: minus the divergence, with zero flux.

    Must be the exact transpose for conjugate gradients to converge to the
    right answer; a test checks `<A x, y> == <x, A^T y>`.
    """
    out = np.zeros(shape, dtype=float)
    out[:, :-1] -= gx
    out[:, 1:] += gx
    out[:-1, :] -= gy
    out[1:, :] += gy
    return out


#: Lower bound on a Huber weight, so that a cluster of down-weighted equations
#: still determines the pixels it involves.
WEIGHT_FLOOR = 1e-3


def _huber_weights(residual: NDArray, delta_scale: float,
                   max_fraction: float = 0.05,
                   floor: float = WEIGHT_FLOOR) -> NDArray:
    """Huber weights, with the scale from the median absolute deviation.

    `max_fraction` caps the fraction of equations that are down-weighted,
    which stops the scale collapsing where most residuals are near zero.
    """
    absolute = np.abs(residual)
    median = np.median(absolute)
    scale = 1.4826 * median if median > 0 else absolute.mean()
    if not np.isfinite(scale) or scale <= 0:
        return np.ones_like(residual)

    delta = delta_scale * scale
    if 0 < max_fraction < 1:
        # Keep at least the (1 - max_fraction) quantile at full weight.
        delta = max(delta, float(np.quantile(absolute, 1.0 - max_fraction)))
    if not np.isfinite(delta) or delta <= 0:
        return np.ones_like(residual)

    weights = np.where(absolute <= delta, 1.0,
                       delta / np.maximum(absolute, 1e-30))
    return np.maximum(weights, floor)


@register
class LeastSquaresIntegrator:
    """Integrate dx/dy by least squares, with the background pinned to zero.

    Parameters
    ----------
    regularisation
        Tikhonov weight on the gradient of the solution. Default 0: the
        background constraint is usually enough, and this term smooths the
        sample as well as the noise.
    background_weight
        Weight of the "phi is zero" equations over `mask`. Too high pulls the
        field to zero around the sample and leaves a dark rim; too low lets
        low-frequency gradients through. Worth checking on one projection
        when the background areas change. May be zero only if
        `regularisation` is positive.
    robust
        Down-weight outlying gradients by iteratively reweighted least
        squares with a Huber rule. Off by default: the gradients are already
        clipped to +/-`DISPLACEMENT_LIMIT`, and on test data reweighting did
        not improve the result.
    reweights
        Number of reweighting passes; each is a full solve.
    huber_delta
        Where the Huber rule turns from quadratic to linear, in robust
        standard deviations of the residual.
    max_downweighted
        Largest fraction of gradient equations that may be down-weighted.
    maxiter
        Iteration limit per solve.
    tol
        Relative residual at which a solve has converged.
    """

    name = "least_squares"

    def __call__(self, dx: NDArray, dy: NDArray, *, energy_ev: float,
                 distance_m: float, pixel_size_m: float,
                 mask: NDArray | None = None,
                 residual: NDArray | None = None,
                 residual_threshold: float = 1e6,
                 ramp_order: int = 1,
                 regularisation: float = 0.0,
                 background_weight: float = 0.05,
                 robust: bool = False,
                 reweights: int = 2,
                 huber_delta: float = 2.0,
                 max_downweighted: float = 0.05,
                 maxiter: int = 200,
                 tol: float = 1e-4,
                 **params: Any) -> NDArray:
        if params:
            raise TypeError(
                f"least_squares got unexpected parameters {sorted(params)}")
        if dx.shape != dy.shape:
            raise ValueError(f"dx {dx.shape} and dy {dy.shape} must match")
        if distance_m <= 0 or pixel_size_m <= 0 or energy_ev <= 0:
            raise ValueError(
                f"energy ({energy_ev}), distance ({distance_m}) and pixel size "
                f"({pixel_size_m}) must all be positive - an unset geometry "
                f"would silently scale the phase to zero")
        if regularisation < 0 or background_weight < 0:
            raise ValueError("regularisation and background_weight must be "
                             ">= 0")
        if background_weight == 0 and regularisation == 0:
            raise ValueError(
                "with no background constraint and no regularisation the "
                "system is singular: the gradients leave phi undetermined up "
                "to an additive constant. Give background_weight a positive "
                "value, or regularisation one")

        dx = cleanup_residual(np.asarray(dx, dtype=float), residual,
                              residual_threshold)
        dy = cleanup_residual(np.asarray(dy, dtype=float), residual,
                              residual_threshold)
        dx = np.clip(dx, -DISPLACEMENT_LIMIT, DISPLACEMENT_LIMIT)
        dy = np.clip(dy, -DISPLACEMENT_LIMIT, DISPLACEMENT_LIMIT)

        background = self._background(mask, dx.shape, background_weight)
        # Without a background mask, pin the frame mean to fix the constant.
        pin_mean = background is None and background_weight > 0
        phase = self._solve(dx, dy, background=background, pin_mean=pin_mean,
                            background_weight=background_weight,
                            regularisation=regularisation,
                            robust=robust, reweights=reweights,
                            huber_delta=huber_delta,
                            max_downweighted=max_downweighted,
                            maxiter=maxiter, tol=tol)

        phase = phase * (wavevector(energy_ev) / distance_m) * (pixel_size_m ** 2)
        if ramp_order is not None and ramp_order >= 0:
            phase = phase - poly_fit_2d(phase, order=ramp_order, mask=mask)

        if np.percentile(phase, 99) > FAILURE_PERCENTILE_LIMIT:
            logger.warning(
                "phase integration failed: 99th percentile %.3g exceeds %g; "
                "returning zeros", np.percentile(phase, 99),
                FAILURE_PERCENTILE_LIMIT)
            return np.zeros_like(phase)
        return phase

    @staticmethod
    def _background(mask: NDArray | None, shape: tuple[int, int],
                    weight: float) -> NDArray | None:
        """Where phi is pinned to zero, or None when nothing pins it."""
        if weight == 0:
            return None
        if mask is None:
            # Pin only the mean; pinning every pixel would shrink the solution.
            logger.debug("no background mask; fixing the mean instead")
            return None
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError(
                f"background mask {mask.shape} does not match the field {shape}")
        if not mask.any():
            raise ValueError(
                "the background mask selects no pixels, so nothing fixes the "
                "constant of integration")
        return mask

    def _solve(self, gx_target: NDArray, gy_target: NDArray, *,
               background: NDArray | None, pin_mean: bool,
               background_weight: float,
               regularisation: float, robust: bool, reweights: int,
               huber_delta: float, max_downweighted: float,
               maxiter: int, tol: float) -> NDArray:
        """Solve the normal equations by preconditioned conjugate gradients.

        The preconditioner is `D^T D`, the Neumann Laplacian, inverted by one
        forward and one inverse DCT-II.
        """
        from scipy.fft import dctn, idctn
        from scipy.sparse.linalg import LinearOperator, cg

        shape = gx_target.shape
        height, width = shape
        n = height * width
        # The gradients lie between pixels, one fewer along the differenced
        # axis; drop the last column/row to align them with the differences.
        bx = gx_target[:, :-1]
        by = gy_target[:-1, :]
        n_background = int(background.sum()) if background is not None else 0

        # The pin's diagonal contribution, which lifts the preconditioner's
        # constant mode.
        mu2 = background_weight ** 2
        if background is not None:
            shift = mu2 * n_background / n
        elif pin_mean:
            shift = mu2 / n
        else:
            shift = 0.0
        shift = max(shift, 1e-10)

        eigen_y = 4 * np.sin(np.pi * np.arange(height) / (2 * height)) ** 2
        eigen_x = 4 * np.sin(np.pi * np.arange(width) / (2 * width)) ** 2

        weights_x = np.ones_like(bx)
        weights_y = np.ones_like(by)
        solution = np.zeros(n)
        lam2 = regularisation ** 2

        for pass_index in range(reweights + 1 if robust else 1):
            total_x = weights_x + lam2
            total_y = weights_y + lam2

            def normal(flat: NDArray) -> NDArray:
                phi = flat.reshape(shape)
                dphi_x, dphi_y = _forward(phi)
                out = _adjoint(dphi_x * total_x, dphi_y * total_y, shape)
                if background is not None:
                    out[background] += mu2 * phi[background]
                elif pin_mean:
                    out += mu2 * phi.mean() / n
                return out.ravel()

            # Regularisation and the constraint both pull towards zero, so
            # only the data rows contribute to the right-hand side.
            rhs = _adjoint(bx * weights_x, by * weights_y, shape).ravel()

            denominator = (eigen_y[:, None] + eigen_x[None, :]) * float(
                total_x.mean() + total_y.mean()) / 2.0 + shift

            def precondition(flat: NDArray) -> NDArray:
                spectrum = dctn(flat.reshape(shape), type=2, norm="ortho")
                return idctn(spectrum / denominator, type=2,
                             norm="ortho").ravel()

            operator = LinearOperator((n, n), matvec=normal, dtype=float)
            preconditioner = LinearOperator((n, n), matvec=precondition,
                                            dtype=float)

            # Start from the preconditioned right-hand side: the DCT Poisson
            # solution.
            start = solution if pass_index else precondition(rhs)

            solution, info = _conjugate_gradients(
                operator, rhs, x0=start, M=preconditioner, rtol=tol,
                maxiter=maxiter)

            # `info` only says whether `tol` was reached; report the residual.
            achieved = _relative_residual(normal, rhs, solution)
            if info > 0:
                logger.warning(
                    "phase integration stopped at %d iteration(s) with "
                    "relative residual %.2e (wanted %.0e). Raise "
                    "post.params.maxiter, or loosen post.params.tol if this "
                    "is already close enough for the image",
                    maxiter, achieved, tol)
            logger.debug("cg pass %d: info %d, relative residual %.2e",
                         pass_index, info, achieved)

            if not robust or pass_index == reweights:
                break
            phi = solution.reshape(shape)
            dphi_x, dphi_y = _forward(phi)
            weights_x = _huber_weights(dphi_x - bx, huber_delta,
                                       max_downweighted)
            weights_y = _huber_weights(dphi_y - by, huber_delta,
                                       max_downweighted)
            logger.debug("reweighting: %d of %d gradient equations down-weighted",
                         int((weights_x < 1).sum() + (weights_y < 1).sum()),
                         weights_x.size + weights_y.size)

        return solution.reshape(shape)


def _relative_residual(operator, rhs: NDArray, solution: NDArray) -> float:
    """||A x - b|| / ||b||."""
    norm = float(np.linalg.norm(rhs))
    if norm == 0:
        return 0.0
    return float(np.linalg.norm(operator(solution) - rhs) / norm)


def _conjugate_gradients(operator, rhs, *, x0, M, rtol, maxiter):
    """`scipy.sparse.linalg.cg`, passing the tolerance as `rtol` (scipy
    >= 1.12) or `tol` (older)."""
    from scipy.sparse.linalg import cg

    try:
        return cg(operator, rhs, x0=x0, M=M, rtol=rtol, maxiter=maxiter)
    except TypeError:
        return cg(operator, rhs, x0=x0, M=M, tol=rtol, maxiter=maxiter)
