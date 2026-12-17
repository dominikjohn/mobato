"""Fitting an eigenflat basis to one projection.

The reference for each projection is built from the component weights that
best fit the projection's sample-free background. Sample inside the
background areas biases the fit and shows up as structure in the retrieved
signals.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
from numpy.typing import NDArray

from mobato.prep.eigenflats import EigenflatBasis

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class MatchedFlat:
    """A reference built for one frame, and the weights that produced it."""

    flat: NDArray
    weights: NDArray
    #: Residual of the background fit; large values suggest sample in the
    #: background areas.
    residual: float


def background_mask(shape: tuple[int, int], areas) -> NDArray:
    """Boolean mask of the sample-free pixels, from a `BackgroundAreas`."""
    mask = np.zeros(shape, dtype=bool)
    for region in areas.real():
        rows, cols = region.as_slices()
        mask[rows, cols] = True
    if not mask.any():
        raise ValueError(
            f"background areas {areas} select no pixels of a {shape} frame; "
            f"check the row/column ranges against the real frame size")
    return mask


def design_matrix(basis: EigenflatBasis, mask: NDArray) -> NDArray:
    """The `(n_masked, n_components)` matrix of the background fit.

    Depends only on the basis and the mask, so it is built once per scan and
    passed to `match_flat`.
    """
    return basis.components[:, mask].T


def match_flat(frame: NDArray, basis: EigenflatBasis, mask: NDArray,
               design: NDArray | None = None) -> MatchedFlat:
    """Fit `basis` to `frame` over `mask` and build the matching reference.

    Solves, in the masked region only,

        frame - mean  ~=  sum_i weight_i * component_i

    as a bounded least-squares problem, then evaluates the result over the
    whole frame.
    """
    from scipy.optimize import lsq_linear

    if frame.shape != basis.frame_shape:
        raise ValueError(
            f"frame {frame.shape} does not match the eigenflat basis "
            f"{basis.frame_shape}")
    if mask.shape != frame.shape:
        raise ValueError(f"mask {mask.shape} does not match frame {frame.shape}")

    if design is None:
        design = design_matrix(basis, mask)       # (n_masked, n_components)
    target = (frame[mask] - basis.mean[mask]).ravel()

    solution = lsq_linear(design, target)
    weights = np.asarray(solution["x"], dtype=float)

    return MatchedFlat(
        flat=basis.reconstruct(weights),
        weights=weights,
        residual=float(np.sqrt(np.mean((design @ weights - target) ** 2))),
    )


def match_stack(sample: NDArray, bases: list[EigenflatBasis],
                mask: NDArray,
                designs: list[NDArray] | None = None) -> tuple[NDArray, NDArray]:
    """Build a reference for every modulator step of one projection.

    Returns `(reference, weights)` with shapes matching `sample` and
    (n_steps, n_components). `designs` are the precomputed design matrices;
    without them they are rebuilt per step.
    """
    if sample.shape[0] != len(bases):
        raise ValueError(
            f"{sample.shape[0]} sample steps but {len(bases)} eigenflat bases; "
            f"the flats and projections disagree about the number of "
            f"modulator steps")
    if designs is not None and len(designs) != len(bases):
        raise ValueError(
            f"{len(designs)} design matrices for {len(bases)} bases")

    matched = [match_flat(sample[step], bases[step], mask,
                          None if designs is None else designs[step])
               for step in range(sample.shape[0])]
    reference = np.stack([m.flat for m in matched]).astype(sample.dtype)
    weights = np.stack([m.weights for m in matched])

    residuals = np.array([m.residual for m in matched])
    logger.debug("flat matching residual: mean %.4g, max %.4g",
                 residuals.mean(), residuals.max())
    return reference, weights


def mean_flat_stack(flats: NDArray) -> NDArray:
    """Plain per-step mean flats, used when eigenflats are disabled."""
    flats = np.asarray(flats)
    if flats.ndim != 4:
        raise ValueError(
            f"expected (n_steps, n_flats, Y, X), got shape {flats.shape}")
    return flats.mean(axis=1)
