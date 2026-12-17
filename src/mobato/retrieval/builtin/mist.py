"""MIST dark-field and phase retrieval (Alloo et al.).

Four backends, one per algorithm of the vendored script:

======================== ===================== =====================
name                     algorithm             uses
======================== ===================== =====================
`mist_evolving`          `Multiple_Evolving`   every modulator step
`mist_devolving`         `Multiple_Devolving`  every modulator step
`mist_single_evolving`   `Single_Evolving`     step 0 only
`mist_single_devolving`  `Single_Devolving`    step 0 only
======================== ===================== =====================

Evolving and devolving are two forms of the X-ray Fokker-Planck equation. In
the devolving form, positive dark-field is unresolved microstructure and
negative dark-field is sharp edges; in the evolving form all sample-induced
diffusion is positive.

Channels, per projection:

``df``
    The dark-field, corrected for attenuation. Signed.
``df_pos``, ``df_neg``
    Its positive and negative parts, both stored as positive magnitudes.
``T``
    The transmission.
``phase``
    Phase in radians, from the script's transmission `Iob = exp(2 phi /
    gamma)`, with the sign flipped to match UMPA's integrated `Int_q`. No
    integration stage is needed.

Parameters, under `retrieval.params`:

``gamma``
    The sample's delta/beta. Required.
``regkr2``
    Regularisation of the inverse Laplacian, in rad^2 um^-2. Suppresses phase
    structure larger than `2*pi/sqrt(regkr2)`. Default 1e-4.
``cutoff``
    Where the low- and mid-pass filters that combine the two dark-field
    solutions meet, in um^2. Default 10.
``alpha_divisor``
    The per-pixel solve is regularised by `std(A) / alpha_divisor`.
    Default 10000.
``normalise``
    `reference_mean` (default) divides both stacks by the mean reference;
    `none` passes them through unchanged.

Wavelength, propagation distance and pixel size come from the scan geometry.

The script sizes its arrays from module globals and writes files through the
current directory, so calls are serialised by a lock; use the process
executor for parallelism. The multiple-exposure solve holds a `(steps + 4, 4,
Y, X)` float64 system in memory; `estimate_memory` gives the peak.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from mobato.retrieval import _alloo
from mobato.retrieval.base import RetrievalBackendBase
from mobato.retrieval.registry import register

logger = logging.getLogger(__name__)

#: hc in eV um: `wavelength_um = HC_EV_UM / energy_ev`.
HC_EV_UM = 1.2398419843320026

#: Warn above this much estimated peak memory for one projection.
MEMORY_WARNING_BYTES = 8 * 1024 ** 3

#: The per-pixel solve has four unknowns; fewer steps leave it underdetermined.
MIN_USEFUL_STEPS = 4

#: Defaults of the tuning parameters, as in the published script.
DEFAULT_CUTOFF = 10
DEFAULT_ALPHA_DIVISOR = 10000
DEFAULT_REGKR2 = 0.0001

#: Pixel size of the dataset in the published script, for `scaled_regkr2`.
PUBLISHED_PIXEL_UM = 6.5


def scaled_regkr2(pixel_size_um: float) -> float:
    """`DEFAULT_REGKR2` rescaled from `PUBLISHED_PIXEL_UM` to another pixel size.

    Keeps the regularised fraction of the frequency band constant. For
    comparison only: the best value depends on the data's low-frequency noise
    and the field of view, and is found by a sweep.
    """
    pixel_size_um = float(pixel_size_um)
    if pixel_size_um <= 0:
        raise ValueError(f"pixel size must be positive, got {pixel_size_um}")
    return DEFAULT_REGKR2 * (PUBLISHED_PIXEL_UM / pixel_size_um) ** 2


def estimate_memory(n_steps: int, shape: tuple[int, int]) -> int:
    """Approximate peak memory, in bytes, for one multiple-exposure projection.

    Four arrays the size of the `(n_steps + 4, 4, Y, X)` float64 system.
    """
    rows, columns = shape
    return 4 * (n_steps + 4) * 4 * rows * columns * 8


class _MistBackend(RetrievalBackendBase):
    """Shared adapter for the four published algorithms."""

    #: The function's name in the vendored script.
    algorithm: ClassVar[str] = ""
    #: Single-exposure algorithms take one step and a different signature.
    single_exposure: ClassVar[bool] = False

    signals = ("df", "df_pos", "df_neg", "T", "phase")
    #: The pipeline passes the acquisition geometry to backends that set this.
    needs_geometry = True
    #: Name the output directory after the backend only, with no window.
    uses_window = False

    #: No default clipping range: the dark-field's scale depends on the
    #: propagation distance and pixel size. Set `output.clip` per run if needed.
    clip = {"df": None, "df_pos": None, "df_neg": None, "phase": None}
    #: The positive part of the dark-field is a diffusion coefficient.
    darkfield_channel = "df_pos"
    darkfield_log = False

    def check_inputs(self, sample: NDArray, reference: NDArray) -> None:
        if sample.ndim != 3:
            raise ValueError(
                f"sample must be (n_steps, Y, X), got shape {sample.shape}")
        if sample.shape != reference.shape:
            raise ValueError(
                f"sample {sample.shape} and reference {reference.shape} "
                f"must have the same shape")
        if self.single_exposure:
            return
        if sample.shape[0] < 2:
            raise ValueError(
                f"{self.name} needs at least 2 modulator steps, got "
                f"{sample.shape[0]}. Use the single-exposure variant "
                f"'mist_single_{'devolving' if 'devolving' in self.name else 'evolving'}' "
                f"for a scan with one mask position.")

    def __call__(self, sample: NDArray, reference: NDArray, *,
                 geometry: Any, gamma: float | None = None,
                 normalise: str = "reference_mean",
                 savedir: str | os.PathLike | None = None,
                 cutoff: float = DEFAULT_CUTOFF,
                 alpha_divisor: float = DEFAULT_ALPHA_DIVISOR,
                 regkr2: float | None = None,
                 window: int | None = None, darkfield: bool | None = None,
                 **params: Any) -> dict[str, NDArray]:
        # The pipeline passes UMPA's window and darkfield to every backend.
        del window, darkfield
        if params:
            raise TypeError(
                f"{self.name} got unexpected parameters {sorted(params)}. It "
                f"takes gamma, normalise, savedir, cutoff, alpha_divisor and "
                f"regkr2.")
        if self.single_exposure and (cutoff != DEFAULT_CUTOFF
                                     or alpha_divisor != DEFAULT_ALPHA_DIVISOR):
            # The single-exposure algorithms have no regularised solve and no
            # dark-field filter.
            raise TypeError(
                f"{self.name} has no cutoff or alpha_divisor - they belong to "
                f"the multiple-exposure filtering and solve. It takes gamma, "
                f"normalise, savedir and regkr2.")
        self.check_inputs(sample, reference)

        gamma = _require_gamma(gamma)
        pixel_size_um, prop_um, wavelength_um = _geometry_um(geometry)
        if regkr2 is None:
            regkr2 = DEFAULT_REGKR2

        Is, Ir = _normalise(sample, reference, normalise)
        Is, Ir = _sanitise(Is, Ir, self.name)
        n_steps, rows, columns = Is.shape

        if not self.single_exposure and n_steps < MIN_USEFUL_STEPS:
            logger.warning(
                "%s fits 4 unknowns per pixel from %d modulator step(s); the "
                "solution rests mostly on the Tikhonov term. %d or more steps "
                "are needed for a determined system.",
                self.name, n_steps, MIN_USEFUL_STEPS)

        module = _alloo.load()
        with _alloo.LOCK:
            # The script reads the frame size from module globals and saves
            # through the working directory, both process-wide.
            _alloo.set_frame_shape(module, rows, columns)
            with _output_dir(savedir) as directory:
                previous = os.getcwd()
                try:
                    with _alloo.quiet():
                        df, positive, negative, transmission = self._run(
                            module, Is, Ir, gamma=gamma,
                            pixel_size=pixel_size_um, prop=prop_um,
                            wavelength=wavelength_um, savedir=str(directory),
                            cutoff=cutoff, alpha_divisor=alpha_divisor,
                            regkr2=regkr2)
                finally:
                    # The script changes directory and does not change back.
                    os.chdir(previous)

        for label, array in (("df", df), ("T", transmission)):
            if not np.isfinite(np.asarray(array)).any():
                raise RuntimeError(
                    f"{self.name} returned an entirely non-finite {label} from "
                    f"input that was finite. The retrieval itself produced it, "
                    f"not the data: gamma={gamma:g}, regkr2={regkr2:g}, "
                    f"alpha_divisor={alpha_divisor:g}. A gamma far from the "
                    f"sample's real delta/beta is the first thing to vary.")

        _report_overflow(transmission, gamma, regkr2, pixel_size_um,
                         (rows, columns), self.name)

        return {
            "df": np.asarray(df, dtype=np.float32),
            # Both parts as positive magnitudes.
            "df_pos": np.asarray(positive, dtype=np.float32),
            "df_neg": np.asarray(-1 * np.asarray(negative), dtype=np.float32),
            "T": np.asarray(transmission, dtype=np.float32),
            "phase": _phase_from_transmission(transmission, gamma),
        }

    def _run(self, module, Is, Ir, *, gamma, pixel_size, prop, wavelength,
             savedir, cutoff, alpha_divisor, regkr2):
        """Call the published function, with its own argument order."""
        function = getattr(module, self.algorithm)
        if self.single_exposure:
            # Single-exposure algorithms use the first modulator step.
            return function(Is[0], Ir[0], pixel_size, gamma, prop, wavelength,
                            savedir, regkr2)

        estimated = estimate_memory(Is.shape[0], Is.shape[1:])
        if estimated > MEMORY_WARNING_BYTES:
            logger.warning(
                "%s builds a %d x 4 x %d x %d coefficient system per "
                "projection: roughly %.1f GB at peak. Crop with prep.clip, or "
                "run it on a node with the memory.",
                self.name, Is.shape[0] + 4, Is.shape[1], Is.shape[2],
                estimated / 1024 ** 3)
        return function(Is.shape[0], Is, Ir, gamma, wavelength, prop,
                        pixel_size, savedir, cutoff, alpha_divisor, regkr2)


@register
class MistEvolvingBackend(_MistBackend):
    """Multiple-exposure evolving perspective."""

    name = "mist_evolving"
    algorithm = "Multiple_Evolving"


@register
class MistDevolvingBackend(_MistBackend):
    """Multiple-exposure devolving perspective. Separates the dark-field into
    microstructure (positive) and sharp edges (negative)."""

    name = "mist_devolving"
    algorithm = "Multiple_Devolving"


@register
class MistSingleEvolvingBackend(_MistBackend):
    """Single-exposure evolving perspective: one modulator position."""

    name = "mist_single_evolving"
    algorithm = "Single_Evolving"
    single_exposure = True


@register
class MistSingleDevolvingBackend(_MistBackend):
    """Single-exposure devolving perspective, after Beltran et al. (2023)."""

    name = "mist_single_devolving"
    algorithm = "Single_Devolving"
    single_exposure = True


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #

def _require_gamma(gamma: float | None) -> float:
    if gamma is None:
        raise ValueError(
            "MIST needs 'gamma', the sample's delta/beta ratio, which is a "
            "property of the material and the beam energy and has no sensible "
            "default (the paper uses 2335 for perspex at 25 keV). Set it under "
            "retrieval.params:\n"
            "    retrieval:\n"
            "      backend: mist_evolving\n"
            "      params: {gamma: 2335}")
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return gamma


def _geometry_um(geometry: Any) -> tuple[float, float, float]:
    """Pixel size, propagation distance and wavelength, in micrometres."""
    values = {}
    for name in ("pixel_size_m", "propagation_distance_m", "energy_ev"):
        value = getattr(geometry, name, None)
        if value is None:
            raise ValueError(
                f"MIST needs {name}, which is neither recorded by the scan nor "
                f"set under 'geometry:' in the config. UMPA runs without it, "
                f"which is why a scan can reach this point missing it.")
        values[name] = float(value)

    return (values["pixel_size_m"] * 1e6,
            values["propagation_distance_m"] * 1e6,
            HC_EV_UM / values["energy_ev"])


#: Largest fraction of non-positive reference pixels that is repaired rather
#: than refused.
REPAIRABLE_FRACTION = 1e-3


def _sanitise(sample: NDArray, reference: NDArray,
              name: str) -> tuple[NDArray, NDArray]:
    """Check the stacks, and repair a few non-positive reference pixels.

    Non-finite pixels are refused: the Fourier transforms in the solve would
    spread them over the whole frame. Non-positive reference pixels, which the
    eigenflat fit can produce, are set to the median of the others, up to
    `REPAIRABLE_FRACTION` of the frame.
    """
    for label, array in (("sample", sample), ("reference", reference)):
        bad = ~np.isfinite(array)
        if bad.any():
            raise ValueError(
                f"{name}: {int(bad.sum())} of {array.size} {label} pixels are "
                f"not finite. A Fourier transform spreads one of those across "
                f"the whole frame, so every channel would come back NaN. Set "
                f"prep.bad_pixel_threshold, or prep.clip away the region.")

    nonpositive = reference <= 0
    count = int(nonpositive.sum())
    if not count:
        return sample, reference

    fraction = count / reference.size
    if fraction > REPAIRABLE_FRACTION:
        raise ValueError(
            f"{name}: {count} of {reference.size} reference pixels "
            f"({fraction:.2%}) are zero or negative, and the retrieval "
            f"divides by them. That is too many to be a fitting artefact - "
            f"check the background areas the eigenflats were matched on, and "
            f"the flat field itself.")

    # The median, not a small value: the retrieval divides by the reference
    # pixelwise, so a small value would become a large spike.
    floor = float(np.median(reference[reference > 0]))
    logger.warning(
        "%s: %d of %d reference pixels (%.2g%%) were zero or negative and "
        "have been set to the median of the rest, %.3g. The reference is "
        "fitted, not measured, so a few below zero are a fitting artefact, "
        "but the results at those pixels are not meaningful.",
        name, count, reference.size, 100 * fraction, floor)
    reference = np.where(nonpositive, floor, reference)
    return sample, reference


def _normalise(sample: NDArray, reference: NDArray,
               mode: str) -> tuple[NDArray, NDArray]:
    """Divide both stacks by the mean reference, or leave them as they are.

    The script expects flat-corrected input near 1. Dividing both stacks by
    the reference averaged over the modulator steps removes the beam profile
    and leaves every sample-to-reference ratio unchanged. `none` is for input
    that is already flat-corrected.
    """
    sample = np.asarray(sample, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    if mode == "none":
        return sample, reference
    if mode != "reference_mean":
        raise ValueError(
            f"normalise must be 'reference_mean' or 'none', got {mode!r}")

    flat = reference.mean(axis=0)
    # Dead pixels would put infinities into the Laplacian.
    bad = ~np.isfinite(flat) | (flat <= 0)
    if bad.any():
        logger.warning("%d pixel(s) have no reference signal; setting them to 1",
                       int(bad.sum()))
        flat = np.where(bad, 1.0, flat)
    return sample / flat, reference / flat


#: Largest exponent `np.exp` can take in double precision without overflowing.
EXP_LIMIT = 709.78


def _report_overflow(transmission: NDArray, gamma: float, regkr2: float,
                     pixel_size_um: float, shape, name: str) -> None:
    """Warn when the transmission `exp(2 phi / gamma)` has overflowed.

    Overflow happens where the retrieved phase exceeds about `355 * gamma`
    rad, which sets the dark-field there to infinity. It appears first in the
    thickest projections.
    """
    transmission = np.asarray(transmission)
    broken = int(np.count_nonzero((transmission == 0)
                                  | ~np.isfinite(transmission)))
    if not broken:
        return

    advice = (f"regkr2={regkr2:.4g} suppresses phase structure above "
              f"{2 * math.pi / math.sqrt(regkr2):.4g} um "
              f"({2 * math.pi / math.sqrt(regkr2) / pixel_size_um:.0f} px). "
              f"Overflow is local, so look first for reference pixels well "
              f"below the typical level - the retrieval divides by the "
              f"reference in 2*pi/(wavelength*prop*ref), and the warnings "
              f"above count any that were repaired. Then raise gamma. Raising "
              f"regkr2 would work by deleting the large scales, which for a "
              f"reconstruction costs the quantitative interior.")

    logger.warning(
        "%s: the transmission overflowed on %d of %d pixels, so the "
        "dark-field is infinite there. exp(2 phi / gamma) breaks down past a "
        "phase of %.3g rad at gamma=%g, and the thick views reach it first - "
        "which is why some projections fail and others do not. %s",
        name, broken, transmission.size, 0.5 * EXP_LIMIT * gamma, gamma,
        advice)


def _phase_from_transmission(transmission: NDArray, gamma: float) -> NDArray:
    """Phase from the script's transmission `Iob = exp(2 phi / gamma)`.

    Negated, so that an attenuating sample has positive phase, as in UMPA's
    integrated `Int_q`. The script's own `Phase_*.tif` keeps its sign.
    """
    transmission = np.asarray(transmission, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        phase = -gamma / 2 * np.log(transmission)
    return np.nan_to_num(phase, nan=0.0, posinf=0.0,
                         neginf=0.0).astype(np.float32)


class _output_dir:
    """The directory the script writes its own TIFFs to.

    A temporary directory, removed afterwards, unless `savedir` is given.
    """

    def __init__(self, savedir):
        self.savedir = savedir
        self._temporary = None

    def __enter__(self):
        if self.savedir is not None:
            os.makedirs(self.savedir, exist_ok=True)
            return self.savedir
        self._temporary = tempfile.TemporaryDirectory(prefix="mobato-mist-")
        return self._temporary.name

    def __exit__(self, *exception):
        if self._temporary is not None:
            self._temporary.cleanup()
        return False
