"""Phase integration and the field operations it depends on."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.post import (
    antisym_mirror,
    available,
    cleanup_residual,
    create_integrator,
    poly_fit_2d,
    residual_threshold_from,
    sym_mirror,
    wavevector,
)
from mobato.post.integrate import IntegratorNotFound, get_integrator_class

ENERGY, DISTANCE, PIXEL = 37500.0, 0.7, 1.35e-6


# --------------------------------------------------------------------------- #
# mirroring
# --------------------------------------------------------------------------- #

def test_antisym_mirror_doubles_the_image():
    assert antisym_mirror(np.ones((10, 14)), "dx").shape == (20, 28)


def test_antisym_mirror_negates_along_the_derivative_axis():
    image = np.ones((4, 6))
    mirrored = antisym_mirror(image, "dx")
    assert (mirrored[:, :6] == -1).all()      # mirrored half, negated
    assert (mirrored[:, 6:] == 1).all()       # original half


def test_antisym_mirror_dy_negates_the_other_half():
    mirrored = antisym_mirror(np.ones((4, 6)), "dy")
    assert (mirrored[:4] == -1).all()
    assert (mirrored[4:] == 1).all()


def test_antisym_mirror_rejects_an_unknown_axis():
    with pytest.raises(ValueError, match="'dx' or 'dy'"):
        antisym_mirror(np.ones((4, 4)), "dz")


def test_sym_mirror_does_not_negate():
    assert (sym_mirror(np.ones((4, 6))) == 1).all()


# --------------------------------------------------------------------------- #
# polynomial ramp fitting
# --------------------------------------------------------------------------- #

def test_poly_fit_recovers_a_plane():
    rows, cols = np.indices((30, 40), dtype=float)
    plane = 3.0 + 0.5 * cols - 0.25 * rows
    assert np.allclose(poly_fit_2d(plane, order=1), plane, atol=1e-8)


def test_poly_fit_recovers_a_quadratic():
    rows, cols = np.indices((30, 40), dtype=float)
    surface = 1.0 + 0.01 * cols ** 2 - 0.02 * rows ** 2 + 0.3 * rows * cols
    assert np.allclose(poly_fit_2d(surface, order=2), surface, atol=1e-6)


def test_poly_fit_is_stable_on_a_large_frame():
    # Unnormalised coordinates on a 3720-wide frame raised to the polynomial
    # order span ~1e7, and the fit loses exactly the low-order terms that
    # matter. Normalisation is what keeps this accurate.
    rows, cols = np.indices((1701, 3720), dtype=float)
    plane = 5.0 + 1e-4 * cols - 2e-4 * rows
    assert np.allclose(poly_fit_2d(plane, order=1), plane, rtol=1e-6, atol=1e-6)


def test_poly_fit_uses_only_the_masked_region():
    """A sample in the middle must not drag the background fit."""
    rows, cols = np.indices((30, 40), dtype=float)
    plane = 2.0 + 0.1 * cols
    with_sample = plane.copy()
    with_sample[:, 15:25] += 50.0

    mask = np.zeros(plane.shape, dtype=bool)
    mask[:, :10] = True
    mask[:, -10:] = True

    assert np.allclose(poly_fit_2d(with_sample, order=1, mask=mask), plane, atol=1e-8)


def test_poly_fit_ignores_non_finite_values():
    rows, cols = np.indices((20, 20), dtype=float)
    plane = 1.0 + 0.2 * cols
    spoiled = plane.copy()
    spoiled[5, 5] = np.nan
    assert np.allclose(poly_fit_2d(spoiled, order=1), plane, atol=1e-8)


def test_poly_fit_order_zero_is_the_mean():
    values = np.arange(20 * 20, dtype=float).reshape(20, 20)
    assert np.allclose(poly_fit_2d(values, order=0), values.mean())


def test_poly_fit_with_an_empty_mask_says_so():
    with pytest.raises(ValueError, match="selects no finite pixels"):
        poly_fit_2d(np.ones((10, 10)), mask=np.zeros((10, 10), dtype=bool))


def test_poly_fit_rejects_a_negative_order():
    with pytest.raises(ValueError, match="non-negative"):
        poly_fit_2d(np.ones((10, 10)), order=-1)


# --------------------------------------------------------------------------- #
# residual cleanup
# --------------------------------------------------------------------------- #

def test_cleanup_repairs_pixels_flagged_by_the_residual():
    field = np.zeros((40, 40))
    field[20, 20] = 100.0                      # a failed fit
    residual = np.zeros((40, 40))
    residual[19:22, 19:22] = 1e7               # flagged over a 3x3, so opening keeps it

    cleaned = cleanup_residual(field, residual, threshold=1e6)
    assert abs(cleaned[20, 20]) < 10.0


def test_cleanup_leaves_a_clean_field_alone():
    rows, cols = np.indices((40, 40), dtype=float)
    smooth = 0.001 * cols
    cleaned = cleanup_residual(smooth, np.zeros((40, 40)), threshold=1e6)
    assert np.allclose(cleaned, smooth, atol=1e-6)


def test_cleanup_without_a_residual_still_catches_phase_jumps():
    field = np.zeros((40, 40))
    field[18:23, 18:23] = 50.0                 # a wrapped patch
    cleaned = cleanup_residual(field, None, threshold=1e6)
    assert cleaned.max() < field.max()


def test_cleanup_ignores_isolated_single_pixels_in_the_residual():
    # Opening drops these: a lone hot pixel in f is usually noise, not a
    # genuinely failed fit.
    field = np.zeros((40, 40))
    residual = np.zeros((40, 40))
    residual[10, 10] = 1e7
    assert np.allclose(cleanup_residual(field, residual, threshold=1e6), field)


def test_residual_threshold_comes_from_the_data():
    residual = np.arange(10000, dtype=float).reshape(100, 100)
    assert residual_threshold_from(residual, 99.0) == pytest.approx(9899, abs=2)


# --------------------------------------------------------------------------- #
# the physics
# --------------------------------------------------------------------------- #

def test_wavevector_matches_the_known_wavelength():
    # 37.5 keV is about 0.33 angstrom.
    wavelength = 2 * np.pi / wavevector(37500.0)
    assert wavelength == pytest.approx(0.3306e-10, rel=1e-3)


@pytest.fixture
def known_phase():
    """A smooth bump and its gradients, in the pixel units UMPA reports."""
    rows, cols = np.indices((64, 80), dtype=float)
    phase = 30 * np.exp(-(((cols - 40) / 15) ** 2 + ((rows - 32) / 12) ** 2))
    gy, gx = np.gradient(phase)
    return phase, gx, gy


def test_integration_recovers_a_known_phase_field(known_phase):
    """The central check: integrate a field's own gradients and get it back."""
    phase, gx, gy = known_phase
    result = create_integrator("fourier")(
        gx, gy, energy_ev=ENERGY, distance_m=DISTANCE, pixel_size_m=PIXEL,
        ramp_order=0, pre_ramp=False)

    expected = phase * (wavevector(ENERGY) / DISTANCE) * PIXEL ** 2
    # Both are defined up to the constant of integration.
    centred = result - result.mean()
    reference = expected - expected.mean()

    assert np.corrcoef(centred.ravel(), reference.ravel())[0, 1] > 0.999
    # Fourier integration with a mirrored extension slightly underestimates
    # the amplitude; a few percent is expected and stable.
    assert np.abs(centred - reference).max() / np.abs(reference).max() < 0.06


def test_integration_scales_with_the_pixel_size_squared(known_phase):
    _, gx, gy = known_phase
    integrator = create_integrator("fourier")
    common = dict(energy_ev=ENERGY, distance_m=DISTANCE, ramp_order=0,
                  pre_ramp=False)
    single = integrator(gx, gy, pixel_size_m=PIXEL, **common)
    double = integrator(gx, gy, pixel_size_m=2 * PIXEL, **common)
    assert np.ptp(double) == pytest.approx(4 * np.ptp(single), rel=1e-6)


def test_integration_scales_inversely_with_distance(known_phase):
    _, gx, gy = known_phase
    integrator = create_integrator("fourier")
    common = dict(energy_ev=ENERGY, pixel_size_m=PIXEL, ramp_order=0,
                  pre_ramp=False)
    near = integrator(gx, gy, distance_m=DISTANCE, **common)
    far = integrator(gx, gy, distance_m=2 * DISTANCE, **common)
    assert np.ptp(far) == pytest.approx(np.ptp(near) / 2, rel=1e-6)


def test_output_keeps_the_input_shape(known_phase):
    _, gx, gy = known_phase
    result = create_integrator("fourier")(
        gx, gy, energy_ev=ENERGY, distance_m=DISTANCE, pixel_size_m=PIXEL)
    assert result.shape == gx.shape


def test_ramp_correction_removes_a_background_slope(known_phase):
    phase, gx, gy = known_phase
    rows, cols = np.indices(gx.shape, dtype=float)
    # A drifting background.
    result = create_integrator("fourier")(
        gx + 0.05, gy - 0.02, energy_ev=ENERGY, distance_m=DISTANCE,
        pixel_size_m=PIXEL, ramp_order=1)
    edges = np.concatenate([result[:, :5].ravel(), result[:, -5:].ravel()])
    assert abs(edges.mean()) < 0.1 * np.abs(result).max()


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #

def test_mismatched_gradients_are_refused():
    with pytest.raises(ValueError, match="must match"):
        create_integrator("fourier")(
            np.zeros((10, 10)), np.zeros((10, 12)),
            energy_ev=ENERGY, distance_m=DISTANCE, pixel_size_m=PIXEL)


@pytest.mark.parametrize("field,value", [
    ("energy_ev", 0.0), ("distance_m", 0.0), ("pixel_size_m", -1.0)])
def test_unset_geometry_is_refused(field, value):
    # An unset distance would scale the phase to zero rather than fail.
    kwargs = dict(energy_ev=ENERGY, distance_m=DISTANCE, pixel_size_m=PIXEL)
    kwargs[field] = value
    with pytest.raises(ValueError, match="must all be positive"):
        create_integrator("fourier")(np.zeros((10, 10)), np.zeros((10, 10)), **kwargs)


def test_a_diverging_integration_returns_zeros(caplog):
    # Better a blank projection than one that quietly poisons a reconstruction.
    rng = np.random.default_rng(0)
    wild = rng.normal(0, 8, (40, 40)) * 1e3
    result = create_integrator("fourier")(
        wild, wild, energy_ev=ENERGY, distance_m=1e-9, pixel_size_m=1.0,
        ramp_order=0, pre_ramp=False)
    assert (result == 0).all()
    assert "failed" in caplog.text


def test_unknown_parameters_are_refused():
    with pytest.raises(TypeError, match="unexpected parameters"):
        create_integrator("fourier")(
            np.zeros((10, 10)), np.zeros((10, 10)), energy_ev=ENERGY,
            distance_m=DISTANCE, pixel_size_m=PIXEL, nonsense=1)


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #

def test_fourier_is_registered():
    assert "fourier" in available()
    assert get_integrator_class("fourier").name == "fourier"


def test_unknown_integrator_lists_what_exists():
    with pytest.raises(IntegratorNotFound, match="fourier"):
        get_integrator_class("nope")


def test_a_trimmed_frame_is_reported_when_integrating(tmp_path, caplog):
    """`prep.background` is written for the frame prep works on. Retrieval
    trims its analysis window from every edge, so the same numbers land a few
    pixels off on the channels it wrote - harmless for a wide band, not for a
    narrow one, and silent either way unless it is said."""
    import logging

    import numpy as np

    from mobato.config import (
        BackgroundAreas,
        ExecutionConfig,
        OutputConfig,
        PostConfig,
        PrepConfig,
        RunConfig,
        ScanConfig,
    )
    from mobato.io import Layout, TiffWriter
    from mobato.loaders import ScanLoaderBase, ScanMetadata
    from mobato.loaders import registry as loader_registry
    from mobato.pipeline.integrate import run_integration

    FULL, RETRIEVED = (30, 40), (20, 30)      # five trimmed from every edge

    class TrimmingLoader(ScanLoaderBase):
        name = "trim_test_loader"

        def __init__(self, path, scan, **options):
            self.path, self.scan = path, scan

        @property
        def n_projections(self): return 2

        @property
        def n_steps(self): return 2

        @property
        def frame_shape(self): return FULL

        def metadata(self):
            return ScanMetadata(energy_ev=30000.0, pixel_size_m=1e-6,
                                propagation_distance_m=0.5)

    loader_registry.register(TrimmingLoader)

    config = RunConfig(
        scan=ScanConfig(loader="trim_test_loader", name="s", path=tmp_path / "raw"),
        prep=PrepConfig(background=BackgroundAreas(
            fov_mode="single", y=(2, -2), left_x=(0, 4), right_x=(-4, None))),
        post=PostConfig(integration="fourier"),
        output=OutputConfig(root=tmp_path),
        execution=ExecutionConfig(executor="serial", retries=0, use_task_db=False),
    )

    layout = Layout(root=tmp_path, scan="s", subdir=config.results_subdir)
    writer = TiffWriter(layout, clip={})
    for index in range(2):
        for channel in ("dx", "dy"):
            writer.write(channel, index, np.zeros(RETRIEVED))

    with caplog.at_level(logging.INFO, logger="mobato.pipeline.integrate"):
        run_integration(config)

    assert "trimmed the frame" in caplog.text
    assert "5.0, 5.0" in caplog.text
