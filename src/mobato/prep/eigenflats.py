"""Eigenflats: a PCA basis describing how the beam profile varies.

The flats of each modulator step are decomposed into a mean plus a few
principal components, and each projection gets its own reference by fitting
the components to its sample-free background (see `mobato.prep.matching`).
Flats taken before and after the scan are decomposed as separate blocks,
since the beam drifts in between.
"""

from __future__ import annotations

import dataclasses
import logging
import time

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class EigenflatBasis:
    """A mean flat plus the principal components of the flats around it."""

    #: (n_components, Y, X). With split blocks, both blocks' components.
    components: NDArray
    #: (Y, X) mean flat.
    mean: NDArray
    #: Eigenvalues per component, largest first within each block.
    eigenvalues: NDArray
    #: Whether the flats were split into before/after blocks.
    split: bool = True

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    @property
    def frame_shape(self) -> tuple[int, int]:
        return tuple(self.mean.shape)  # type: ignore[return-value]

    def reconstruct(self, weights: NDArray) -> NDArray:
        """Build a flat as `mean + sum(weight_i * component_i)`.

        `einsum` avoids a temporary copy of the whole component stack.
        """
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (self.n_components,):
            raise ValueError(
                f"expected {self.n_components} weights, got {weights.shape}")
        return np.einsum("i,iyx->yx", weights, self.components) + self.mean


def _pca_block(flats: NDArray, mean: NDArray, n_components: int,
               normalized: bool) -> tuple[NDArray, NDArray]:
    """PCA of one block of flats about a shared mean.

    Uses the Gram matrix (n_flats x n_flats) rather than the pixel covariance,
    because there are a few hundred flats and several million pixels.
    """
    centred = (flats - mean).reshape(flats.shape[0], -1)
    gram = np.dot(centred, centred.T)

    values, vectors = np.linalg.eig(gram)
    # np.linalg.eig on a symmetric matrix can return tiny imaginary parts.
    values, vectors = np.real(values), np.real(vectors)

    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]

    components = np.dot(vectors.T, centred)
    if normalized:
        # Scale each component to unit variance, so the fitted weights are
        # comparable between components and between scans.
        with np.errstate(divide="ignore", invalid="ignore"):
            components /= np.sqrt(np.abs(values))[:, None]
        components = np.nan_to_num(components, nan=0.0, posinf=0.0, neginf=0.0)

    components = components.reshape(flats.shape)
    keep = min(n_components, components.shape[0])
    return components[:keep], values[:keep]


def eigenflats(flats: NDArray, n_components: int = 15, *, split: bool = True,
               normalized: bool = True, middle: int | None = None) -> EigenflatBasis:
    """Decompose one modulator step's flats into a mean plus components.

    Parameters
    ----------
    flats
        (n_flats, Y, X) for one modulator step.
    n_components
        Components kept per block; with `split` the basis holds twice this.
    split
        Decompose the flats before and after the scan separately.
    middle
        Index where the after-block starts; defaults to the midpoint.

    A block of n flats supports at most n components; fewer is logged.
    """
    flats = np.asarray(flats, dtype=float)
    if flats.ndim != 3:
        raise ValueError(f"expected (n_flats, Y, X), got shape {flats.shape}")
    if flats.shape[0] < 2:
        raise ValueError(
            f"need at least 2 flats to form a basis, got {flats.shape[0]}")

    started = time.monotonic()

    if not split:
        mean = flats.mean(axis=0)
        components, values = _pca_block(flats, mean, n_components, normalized)
    else:
        if middle is None:
            middle = flats.shape[0] // 2
        before, after = flats[:middle], flats[middle:]
        if before.shape[0] == 0 or after.shape[0] == 0:
            logger.warning(
                "only %d flats: cannot split into before/after blocks, "
                "decomposing them as one", flats.shape[0])
            return eigenflats(flats, n_components, split=False,
                              normalized=normalized)

        # The mean of the two block means, which differs from the mean of all
        # flats when the blocks differ in size.
        mean = (before.mean(axis=0) + after.mean(axis=0)) / 2
        components_before, values_before = _pca_block(
            before, mean, n_components, normalized)
        components_after, values_after = _pca_block(
            after, mean, n_components, normalized)
        components = np.concatenate([components_before, components_after])
        values = np.concatenate([values_before, values_after])

    wanted = n_components * (2 if split else 1)
    if components.shape[0] < wanted:
        # `eigenflats_per_step` reports the aggregate once.
        logger.debug("%d flats yielded only %d of %d components",
                     flats.shape[0], components.shape[0], wanted)

    logger.debug("eigenflats: %d flats -> %d components in %.2fs",
                 flats.shape[0], components.shape[0], time.monotonic() - started)
    return EigenflatBasis(components=components, mean=mean,
                          eigenvalues=values, split=split)


def eigenflats_per_step(flats: NDArray, n_components: int = 15,
                        **kwargs) -> list[EigenflatBasis]:
    """One basis per modulator step, from a (n_steps, n_flats, Y, X) stack."""
    flats = np.asarray(flats)
    if flats.ndim != 4:
        raise ValueError(
            f"expected (n_steps, n_flats, Y, X), got shape {flats.shape}")
    started = time.monotonic()
    bases = [eigenflats(flats[step], n_components, **kwargs)
             for step in range(flats.shape[0])]

    # One line for the whole set, rather than one per step.
    counts = {basis.n_components for basis in bases}
    wanted = n_components * (2 if kwargs.get("split", True) else 1)
    logger.info("eigenflats: %d steps x %d flats -> %s components each in %.2fs",
                flats.shape[0], flats.shape[1],
                counts.pop() if len(counts) == 1 else f"{min(counts)}-{max(counts)}",
                time.monotonic() - started)
    if any(basis.n_components < wanted for basis in bases):
        logger.warning(
            "only %d flats per step, so fewer components than the requested %d "
            "could be formed; the flat set is probably incomplete",
            flats.shape[1], wanted)
    return bases
