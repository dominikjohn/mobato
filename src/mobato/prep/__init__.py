"""Turning raw frames into the (sample, reference) pairs a backend consumes."""

from mobato.prep.cache import EigenflatCache, basis_key, cache_for
from mobato.prep.eigenflats import EigenflatBasis, eigenflats, eigenflats_per_step
from mobato.prep.frames import (
    average_darks,
    correct_bad_pixels,
    correct_frames,
    subtract_dark,
)
from mobato.prep.matching import (
    MatchedFlat,
    background_mask,
    design_matrix,
    match_flat,
    match_stack,
    mean_flat_stack,
)
from mobato.prep.stack import Preparer, ProjectionStack

__all__ = [
    "EigenflatBasis",
    "EigenflatCache",
    "MatchedFlat",
    "Preparer",
    "ProjectionStack",
    "average_darks",
    "basis_key",
    "cache_for",
    "background_mask",
    "correct_bad_pixels",
    "correct_frames",
    "design_matrix",
    "eigenflats",
    "eigenflats_per_step",
    "match_flat",
    "match_stack",
    "mean_flat_stack",
    "subtract_dark",
]
