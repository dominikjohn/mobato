"""Least-squares phase integration.

The reason this method exists is the Fourier one's behaviour on noisy data, so
the tests that matter compare the two on the same input rather than checking
the solver in isolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobato.post import available, create_integrator
from mobato.post.least_squares import _adjoint, _forward, _huber_weights

ENERGY = 30000.0
DISTANCE = 0.5
PIXEL = 1e-6
SHAPE = (24, 32)


def _scale() -> float:
    """The factor the integrator applies after solving, so a test can undo it."""
    from mobato.post import wavevector
    return (wavevector(ENERGY) / DISTANCE) * PIXEL ** 2


def _bump(shape=SHAPE) -> np.ndarray:
    """A smooth field that is flat at the left and right edges.

    Flat edges matter: the background constraint says the phase is zero there,
    so a test field that is not would be asking the solver for something
    inconsistent and the error would be the test's, not the method's.
    """
    rows, cols = np.indices(shape)
    y = (rows - shape[0] / 2) / (shape[0] / 5)
    x = (cols - shape[1] / 2) / (shape[1] / 6)
    return np.exp(-(x ** 2 + y ** 2))


def _gradients(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dx/dy as the integrator reads them: forward differences, edge repeated.

    The last column has no difference to its right, and the integrator drops
    it, so what it holds is irrelevant - repeating its neighbour keeps the
    array the shape the contract expects without inventing a gradient.
    """
    dx = np.zeros_like(phi)
    dy = np.zeros_like(phi)
    dx[:, :-1] = np.diff(phi, axis=1)
    dx[:, -1] = dx[:, -2]
    dy[:-1, :] = np.diff(phi, axis=0)
    dy[-1, :] = dy[-2, :]
    return dx, dy


def _background(shape=SHAPE, width: int = 5) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[:, :width] = True
    mask[:, -width:] = True
    return mask


def _integrate(name, dx, dy, **params):
    return create_integrator(name)(dx, dy, energy_ev=ENERGY, distance_m=DISTANCE,
                                   pixel_size_m=PIXEL, **params)


# --------------------------------------------------------------------------- #
# the operator
# --------------------------------------------------------------------------- #

def test_the_adjoint_really_is_the_transpose():
    """<A x, y> == <x, A^T y>, or the solver converges confidently to the
    wrong answer - it has no way to notice that the operator it was handed is
    inconsistent."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=SHAPE)
    ygx = rng.normal(size=(SHAPE[0], SHAPE[1] - 1))
    ygy = rng.normal(size=(SHAPE[0] - 1, SHAPE[1]))

    fx, fy = _forward(x)
    left = float(np.sum(fx * ygx) + np.sum(fy * ygy))
    right = float(np.sum(x * _adjoint(ygx, ygy, SHAPE)))

    assert left == pytest.approx(right, rel=1e-12, abs=1e-12)


def test_forward_differences_have_the_expected_shapes():
    fx, fy = _forward(np.zeros(SHAPE))
    assert fx.shape == (SHAPE[0], SHAPE[1] - 1)
    assert fy.shape == (SHAPE[0] - 1, SHAPE[1])


def test_huber_leaves_ordinary_residuals_alone():
    rng = np.random.default_rng(1)
    residual = rng.normal(0, 1, 1000)
    weights = _huber_weights(residual, 2.0)
    assert weights.max() == pytest.approx(1.0)
    # A normal sample has few points beyond two robust sigmas.
    assert (weights < 1).mean() < 0.15


def test_huber_cuts_an_outlier_down():
    residual = np.concatenate([np.random.default_rng(2).normal(0, 1, 500),
                               [1000.0]])
    weights = _huber_weights(residual, 2.0)
    assert weights[-1] < 0.01


# --------------------------------------------------------------------------- #
# it integrates
# --------------------------------------------------------------------------- #

def test_it_is_registered():
    assert "least_squares" in available()


def test_a_known_field_is_recovered():
    phi = _bump()
    dx, dy = _gradients(phi)

    result = _integrate("least_squares", dx, dy, mask=_background(),
                        ramp_order=0, robust=False) / _scale()

    expected = phi - phi[_background()].mean()
    assert np.abs(result - expected).max() < 0.05 * np.ptp(expected)


def test_the_background_comes_out_near_zero():
    """The constraint's whole purpose: the empty columns are known, so they
    should hold the solution down rather than drift with it."""
    mask = _background()
    dx, dy = _gradients(_bump())

    result = _integrate("least_squares", dx, dy, mask=mask, ramp_order=0,
                        robust=False) / _scale()

    assert np.abs(result[mask]).max() < 0.05 * np.ptp(result)


def test_the_shape_is_preserved():
    dx, dy = _gradients(_bump())
    result = _integrate("least_squares", dx, dy, mask=_background())
    assert result.shape == SHAPE


# --------------------------------------------------------------------------- #
# why it exists
# --------------------------------------------------------------------------- #

def test_noise_does_not_become_a_low_frequency_gradient():
    """The motivating failure. Fourier integration divides by the spatial
    frequency, so noise at low frequency is amplified and appears as slow
    gradients across a frame that has none.

    Compared on the *same* noisy input, against the same truth.
    """
    phi = _bump()
    dx, dy = _gradients(phi)
    rng = np.random.default_rng(3)
    noise = 0.05 * np.ptp(dx)
    dx = dx + rng.normal(0, noise, dx.shape)
    dy = dy + rng.normal(0, noise, dy.shape)

    mask = _background()
    truth = phi - phi[mask].mean()

    least_squares = _integrate("least_squares", dx, dy, mask=mask,
                               ramp_order=0, robust=False) / _scale()
    fourier = _integrate("fourier", dx, dy, mask=mask, ramp_order=0,
                         pre_ramp=False) / _scale()

    def low_frequency_error(field):
        # Compare the smooth part: a boxcar over a quarter of the frame keeps
        # the drift and drops the pixel noise both methods carry.
        from scipy.ndimage import uniform_filter
        return np.abs(uniform_filter(field - truth, size=SHAPE[0] // 4)).max()

    assert low_frequency_error(least_squares) < low_frequency_error(fourier)


def test_a_down_weighted_equation_is_discounted_not_deleted():
    """Huber's weight is delta/|r|, which for a large outlier is effectively
    zero. Down-weighted equations cluster - whatever caused them does - and a
    pixel whose equations are all gone is tied to nothing, so the solver puts
    it wherever it likes."""
    from mobato.post.least_squares import WEIGHT_FLOOR

    # The ceiling off, so this tests the floor rather than the interaction:
    # with three residuals, 5% of them rounds to none and the ceiling would
    # set delta at the outlier itself.
    residual = np.array([0.1, 0.2, 1e6])
    weights = _huber_weights(residual, 2.0, max_fraction=0.0)

    assert weights[-1] == pytest.approx(WEIGHT_FLOOR)
    assert weights.min() > 0


# --------------------------------------------------------------------------- #
# what it refuses
# --------------------------------------------------------------------------- #

def test_a_singular_system_is_refused():
    """Gradients leave phi undetermined up to a constant. Solving anyway gives
    a different member of that family per projection, which is flicker down
    the reconstruction rather than an error anyone would see."""
    dx, dy = _gradients(_bump())
    with pytest.raises(ValueError, match="singular"):
        _integrate("least_squares", dx, dy, background_weight=0.0,
                   regularisation=0.0)


def test_regularisation_alone_is_enough_to_be_solvable():
    dx, dy = _gradients(_bump())
    result = _integrate("least_squares", dx, dy, background_weight=0.0,
                        regularisation=0.01, mask=_background())
    assert np.isfinite(result).all()


def test_a_mask_of_the_wrong_shape_is_refused():
    dx, dy = _gradients(_bump())
    with pytest.raises(ValueError, match="does not match"):
        _integrate("least_squares", dx, dy, mask=np.ones((4, 4), dtype=bool))


def test_an_empty_mask_is_refused():
    dx, dy = _gradients(_bump())
    with pytest.raises(ValueError, match="no pixels"):
        _integrate("least_squares", dx, dy, mask=np.zeros(SHAPE, dtype=bool))


def test_unknown_parameters_are_refused():
    dx, dy = _gradients(_bump())
    with pytest.raises(TypeError, match="unexpected parameters"):
        _integrate("least_squares", dx, dy, mask=_background(), smoothing=3)


def test_an_unset_geometry_is_refused():
    dx, dy = _gradients(_bump())
    with pytest.raises(ValueError, match="must all be positive"):
        create_integrator("least_squares")(dx, dy, energy_ev=0.0,
                                           distance_m=DISTANCE,
                                           pixel_size_m=PIXEL)


def test_without_a_mask_the_mean_is_fixed_rather_than_the_field():
    """Pinning every pixel to zero would shrink the solution rather than fix
    its offset, which is a different thing from having no background."""
    phi = _bump()
    dx, dy = _gradients(phi)

    result = _integrate("least_squares", dx, dy, mask=None, ramp_order=0,
                        robust=False) / _scale()

    assert result.mean() == pytest.approx(0.0, abs=1e-6 * np.ptp(result))
    # The structure survives: this is a gauge choice, not a penalty.
    assert np.ptp(result) == pytest.approx(np.ptp(phi), rel=0.1)


def test_the_preconditioner_inverts_the_laplacian_it_claims_to():
    """The whole reason this finishes. `D^T D` is the Neumann Laplacian and
    the DCT-II diagonalises it exactly, so applying one and then the other
    must return what it started with - up to the constant mode, which `D^T D`
    annihilates and the constraint is there to determine."""
    from scipy.fft import dctn, idctn

    height, width = SHAPE
    eigen_y = 4 * np.sin(np.pi * np.arange(height) / (2 * height)) ** 2
    eigen_x = 4 * np.sin(np.pi * np.arange(width) / (2 * width)) ** 2
    denominator = eigen_y[:, None] + eigen_x[None, :]
    denominator[0, 0] = 1.0                       # the null space

    rng = np.random.default_rng(5)
    phi = rng.normal(size=SHAPE)
    phi -= phi.mean()                             # orthogonal to the null space

    fx, fy = _forward(phi)
    laplacian = _adjoint(fx, fy, SHAPE)           # D^T D phi
    recovered = idctn(dctn(laplacian, type=2, norm="ortho") / denominator,
                      type=2, norm="ortho")

    assert np.abs(recovered - phi).max() < 1e-9


def test_it_converges_without_hitting_the_iteration_cap(caplog):
    """With the DCT preconditioner the solve converges well within the cap."""
    import logging

    dx, dy = _gradients(_bump())
    with caplog.at_level(logging.WARNING, logger="mobato.post.least_squares"):
        _integrate("least_squares", dx, dy, mask=_background(), robust=False)

    assert "did not converge" not in caplog.text


def test_a_good_fit_does_not_make_everything_an_outlier():
    """The Huber scale is the MAD of the residual, which goes to zero where
    most of the frame fits well; `max_downweighted` keeps the weighting from
    then down-weighting every equation with a real residual.
    """
    # Nine tenths fit perfectly, one tenth carries ordinary residual.
    residual = np.zeros(1000)
    residual[:100] = np.random.default_rng(6).normal(0, 1, 100)

    weights = _huber_weights(residual, 2.0)

    # Without the ceiling the MAD here is exactly zero and this would be ~10%.
    assert (weights < 1).mean() <= 0.05


def test_the_ceiling_still_lets_real_outliers_through():
    rng = np.random.default_rng(7)
    residual = np.concatenate([rng.normal(0, 1, 1000), [500.0, -600.0]])

    weights = _huber_weights(residual, 2.0, max_fraction=0.05)

    assert weights[-1] < 0.05 and weights[-2] < 0.05
    assert (weights < 1).mean() <= 0.06


def test_a_stiffer_background_pulls_harder_on_its_surroundings():
    """The halo, as a measurement. The constraint says the empty columns are
    zero; pinned hard enough it stops saying that and starts dragging the
    field next to them, which is a dark rim around the sample rather than a
    flatter background."""
    phi = _bump()
    dx, dy = _gradients(phi)
    mask = _background()
    truth = phi - phi[mask].mean()

    common = dict(mask=mask, ramp_order=0, robust=False)
    gentle = _integrate("least_squares", dx, dy, background_weight=0.05,
                        **common) / _scale()
    stiff = _integrate("least_squares", dx, dy, background_weight=50.0,
                       **common) / _scale()

    # Just inside the background, where a rim would sit.
    edge = np.zeros(SHAPE, dtype=bool)
    edge[:, 6:10] = True
    edge[:, -10:-6] = True

    assert (np.abs(stiff - truth)[edge].max()
            > np.abs(gentle - truth)[edge].max())
