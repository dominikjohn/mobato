"""Post-processing of retrieved signals: phase integration."""

from mobato.post.fields import (
    antisym_mirror,
    cleanup_residual,
    poly_fit_2d,
    sym_mirror,
)
# Importing it registers the integrator.
from mobato.post.least_squares import LeastSquaresIntegrator
from mobato.post.integrate import (
    FourierIntegrator,
    IntegratorNotFound,
    PhaseIntegrator,
    available,
    create_integrator,
    get_integrator_class,
    register,
    residual_threshold_from,
    wavevector,
)

__all__ = [
    "FourierIntegrator",
    "IntegratorNotFound",
    "LeastSquaresIntegrator",
    "PhaseIntegrator",
    "antisym_mirror",
    "available",
    "cleanup_residual",
    "create_integrator",
    "get_integrator_class",
    "poly_fit_2d",
    "register",
    "residual_threshold_from",
    "sym_mirror",
    "wavevector",
]
