"""Refractive index of materials at the scan's energy, for the Paganin filter.

delta and beta come from xraylib (`Refractive_Index_Re/Im`), from a formula
or a NIST compound name and a density. The filter for a stain in a bulk
material uses the contrast between the two (Beltran et al. 2010):
(delta_bulk - delta_stain) / (beta_bulk - beta_stain). Both delta and beta
scale with the density, so where the stain dominates the ratio depends
little on how densely it is deposited.
"""

from __future__ import annotations

import dataclasses
import math

#: hc in eV m.
HC_EV_M = 1.239841984e-6


@dataclasses.dataclass(frozen=True)
class Material:
    """A formula (e.g. "H2O", "Ag") or an xraylib NIST compound name, and a
    density in g/cm^3."""

    label: str
    formula: str
    density: float


#: Bulk materials the sample sits in, water first.
BULK = {
    "water": Material("Water", "H2O", 1.0),
    "soft tissue": Material("Soft tissue (ICRP)", "Tissue, Soft (ICRP)", 1.03),
    "ethanol": Material("Ethanol", "C2H6O", 0.789),
    "paraffin": Material("Paraffin", "C25H52", 0.9),
    "pmma": Material("PMMA", "C5H8O2", 1.18),
}

#: Stains, as the heavy element deposited.
STAINS = {
    "Ag": Material("Silver", "Ag", 10.49),
    "I": Material("Iodine", "I", 4.93),
    "W": Material("Tungsten (PTA)", "W", 19.25),
    "Os": Material("Osmium", "Os", 22.59),
    "Au": Material("Gold", "Au", 19.32),
    "Pb": Material("Lead", "Pb", 11.34),
    "U": Material("Uranium (uranyl acetate)", "U", 19.1),
}


def missing() -> str | None:
    """Why the materials cannot be computed here, or None."""
    try:
        import xraylib  # noqa: F401
    except ImportError:
        return ("xraylib is not installed: pip install xraylib, or set "
                "delta/beta by hand")
    return None


def wavelength_m(energy_ev: float) -> float:
    return HC_EV_M / energy_ev


def refractive_index(material: Material, energy_ev: float) -> tuple[float, float]:
    """(delta, beta) of `material` at `energy_ev`. xraylib takes a formula or
    a NIST compound name alike."""
    import xraylib

    energy_kev = energy_ev / 1000.0
    real = xraylib.Refractive_Index_Re(material.formula, energy_kev,
                                       material.density)
    imaginary = xraylib.Refractive_Index_Im(material.formula, energy_kev,
                                            material.density)
    return 1.0 - real, imaginary


def attenuation_per_cm(material: Material, energy_ev: float) -> float:
    """Linear attenuation coefficient mu = 4 pi beta / lambda, in 1/cm."""
    _, beta = refractive_index(material, energy_ev)
    return 4 * math.pi * beta / wavelength_m(energy_ev) / 100


def delta_beta(stain: Material | None, bulk: Material, energy_ev: float) -> float:
    """The filter's delta/beta: the bulk's own, or with a stain the contrast
    (delta_bulk - delta_stain) / (beta_bulk - beta_stain)."""
    delta_b, beta_b = refractive_index(bulk, energy_ev)
    if stain is None:
        return delta_b / beta_b
    delta_s, beta_s = refractive_index(stain, energy_ev)
    return (delta_b - delta_s) / (beta_b - beta_s)


__all__ = ["Material", "BULK", "STAINS", "missing", "wavelength_m",
           "refractive_index", "attenuation_per_cm", "delta_beta"]
