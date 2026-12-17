"""Acquisition geometry for tomographic reconstruction.

Parallel beam only; `beam` is reserved for a cone-beam mode. The detector
pixel size and the rotation-axis offset are both in metres.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Literal

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

BeamMode = Literal["parallel"]


@dataclasses.dataclass(frozen=True)
class ReconGeometry:
    """Everything the reconstructor needs to know about the acquisition.

    Parameters
    ----------
    pixel_size_m
        Effective detector pixel size at the sample.
    angles_deg
        Projection angles, one per projection.
    axis_shift_px
        Rotation-axis displacement from the detector centre, in pixels;
        positive towards increasing column index. Half of
        `StitchGeometry.offset_px`, and normally 0 for a stitched scan.
    detector_distance_m
        Sample-to-detector distance. Recorded only; it does not affect a
        parallel-beam reconstruction.
    """

    pixel_size_m: float
    angles_deg: NDArray
    axis_shift_px: float = 0.0
    detector_distance_m: float = 0.0
    beam: BeamMode = "parallel"

    def __post_init__(self) -> None:
        if self.pixel_size_m <= 0:
            raise ValueError(
                f"pixel_size_m must be positive, got {self.pixel_size_m}")
        angles = np.asarray(self.angles_deg, dtype=float)
        if angles.ndim != 1 or angles.size < 2:
            raise ValueError(
                f"angles_deg must be a 1D array of at least 2 angles, got "
                f"shape {angles.shape}")
        object.__setattr__(self, "angles_deg", angles)
        if self.beam != "parallel":
            raise ValueError(
                f"only parallel-beam geometry is implemented, got {self.beam!r}")

    @property
    def n_angles(self) -> int:
        return int(self.angles_deg.size)

    @property
    def angular_range_deg(self) -> float:
        return float(self.angles_deg[-1] - self.angles_deg[0])

    @property
    def rotation_axis_offset_m(self) -> float:
        """Axis displacement in metres: `axis_shift_px * pixel_size_m`."""
        return self.axis_shift_px * self.pixel_size_m

    def describe(self) -> str:
        return (f"{self.beam} beam, {self.n_angles} angles over "
                f"{self.angular_range_deg:.2f} deg, pixel {self.pixel_size_m:g} m, "
                f"axis offset {self.axis_shift_px:g} px "
                f"({self.rotation_axis_offset_m:g} m)")


def angles_for(n_projections: int, max_angle_deg: float) -> NDArray:
    """Evenly spaced angles."""
    return np.linspace(0.0, max_angle_deg, n_projections)
