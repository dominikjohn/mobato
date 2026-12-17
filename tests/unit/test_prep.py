"""Eigenflats, flat matching, and the per-frame correction chain."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from mobato.config import BackgroundAreas
from mobato.prep import (
    average_darks,
    background_mask,
    correct_bad_pixels,
    correct_frames,
    eigenflats,
    eigenflats_per_step,
    match_flat,
    match_stack,
    mean_flat_stack,
)


@pytest.fixture
def flats() -> np.ndarray:
    """Flats built from a known 2-component model, with a drift halfway.

    The before/after split exists precisely to handle this drift, so the
    fixture has to contain one.
    """
    rng = np.random.default_rng(0)
    base = np.linspace(90, 110, 24 * 32).reshape(24, 32)
    mode_a = np.sin(np.linspace(0, 3, 24 * 32)).reshape(24, 32)
    mode_b = np.cos(np.linspace(0, 5, 24 * 32)).reshape(24, 32)

    frames = []
    for i in range(12):
        drift = 0.0 if i < 6 else 4.0     # beam moves between the two blocks
        frames.append(base + drift
                      + rng.normal(0, 1) * mode_a
                      + rng.normal(0, 1) * mode_b)
    return np.stack(frames)


# --------------------------------------------------------------------------- #
# eigenflats
# --------------------------------------------------------------------------- #

def test_split_yields_components_from_both_blocks(flats):
    basis = eigenflats(flats, n_components=3, split=True)
    assert basis.n_components == 6      # 3 from before, 3 from after
    assert basis.mean.shape == (24, 32)


def test_unsplit_yields_one_blocks_worth(flats):
    assert eigenflats(flats, n_components=3, split=False).n_components == 3


def test_split_mean_is_the_mean_of_block_means(flats):
    # Not the mean of all flats: with unequal blocks those differ, and the
    # legacy code uses the former.
    basis = eigenflats(flats, n_components=2, split=True)
    expected = (flats[:6].mean(axis=0) + flats[6:].mean(axis=0)) / 2
    assert np.allclose(basis.mean, expected)


def test_basis_spans_the_flats_it_came_from(flats):
    """A flat in the decomposed set is reconstructible from the basis."""
    basis = eigenflats(flats, n_components=6, split=False)
    mask = np.ones(flats.shape[1:], dtype=bool)
    matched = match_flat(flats[0], basis, mask)
    assert np.allclose(matched.flat, flats[0], atol=1e-6)


def test_reconstruct_rejects_wrong_weight_count(flats):
    basis = eigenflats(flats, n_components=2, split=False)
    with pytest.raises(ValueError, match="expected 2 weights"):
        basis.reconstruct(np.zeros(5))


def test_fewer_flats_than_components_is_allowed(caplog):
    small = np.random.default_rng(1).normal(100, 1, (3, 8, 8))
    assert eigenflats(small, n_components=10, split=False).n_components == 3


def test_incomplete_flats_are_warned_about_once_for_the_whole_stack(caplog):
    import logging
    caplog.set_level(logging.WARNING)
    stack = np.random.default_rng(1).normal(100, 1, (6, 3, 8, 8))
    eigenflats_per_step(stack, n_components=10, split=False)
    # Six steps, one warning - not one per step.
    assert caplog.text.count("probably incomplete") == 1


def test_too_few_flats_to_split_falls_back(caplog):
    single_block = np.random.default_rng(2).normal(100, 1, (2, 8, 8))
    basis = eigenflats(single_block, n_components=1, split=True, middle=0)
    assert basis.split is False
    assert "cannot split" in caplog.text


def test_one_flat_is_an_error():
    with pytest.raises(ValueError, match="at least 2 flats"):
        eigenflats(np.zeros((1, 8, 8)))


def test_wrong_dimensionality_is_an_error():
    with pytest.raises(ValueError, match=r"\(n_flats, Y, X\)"):
        eigenflats(np.zeros((8, 8)))


def test_per_step_keeps_steps_independent():
    # Each modulator position produces an unrelated illumination pattern;
    # pooling them would be meaningless.
    stack = np.random.default_rng(3).normal(100, 2, (4, 6, 10, 12))
    bases = eigenflats_per_step(stack, n_components=2)
    assert len(bases) == 4
    assert not np.allclose(bases[0].mean, bases[1].mean)


def test_per_step_rejects_a_non_stack():
    with pytest.raises(ValueError, match=r"\(n_steps, n_flats, Y, X\)"):
        eigenflats_per_step(np.zeros((6, 10, 12)))


# --------------------------------------------------------------------------- #
# matching
# --------------------------------------------------------------------------- #

def test_background_mask_covers_the_configured_areas():
    areas = BackgroundAreas(fov_mode="single", y=(0, 10),
                            left_x=(0, 5), right_x=(-5, None))
    mask = background_mask((10, 40), areas)
    assert mask.sum() == 10 * 10
    assert mask[:, :5].all() and mask[:, -5:].all()
    assert not mask[:, 5:-5].any()


def test_background_mask_excludes_the_double_fov_placeholder():
    areas = BackgroundAreas(fov_mode="double", y=(0, 10), left_x=(0, 5))
    mask = background_mask((10, 40), areas)
    assert mask[:, :5].all()
    assert not mask[:, -5:].any()


def test_background_area_entirely_outside_the_frame_is_an_error():
    # The config cannot catch this: whether x=500:600 exists depends on the
    # frame width, which is unknown until data is opened.
    areas = BackgroundAreas(fov_mode="single", y=(0, 10),
                            left_x=(500, 600), right_x=(600, 700))
    with pytest.raises(ValueError, match="select no pixels"):
        background_mask((10, 40), areas)


def test_match_fits_only_the_masked_region(flats):
    """A sample blocking the middle must not perturb the background fit."""
    basis = eigenflats(flats, n_components=4, split=False)
    mask = np.zeros(flats.shape[1:], dtype=bool)
    mask[:, :6] = True

    clean = flats[2]
    with_sample = clean.copy()
    with_sample[:, 10:20] *= 0.3          # an absorbing object, outside the mask

    assert np.allclose(match_flat(clean, basis, mask).weights,
                       match_flat(with_sample, basis, mask).weights, atol=1e-8)


def test_sample_inside_the_background_area_corrupts_the_fit(flats):
    """The failure mode BackgroundAreas exists to prevent."""
    basis = eigenflats(flats, n_components=4, split=False)
    mask = np.zeros(flats.shape[1:], dtype=bool)
    mask[:, :6] = True

    clean = flats[2]
    intruding = clean.copy()
    intruding[:, 2:5] *= 0.3              # object overlapping the mask

    assert not np.allclose(match_flat(clean, basis, mask).weights,
                           match_flat(intruding, basis, mask).weights, atol=1e-6)


def test_match_reports_a_residual(flats):
    basis = eigenflats(flats, n_components=2, split=False)
    mask = np.ones(flats.shape[1:], dtype=bool)
    assert match_flat(flats[0], basis, mask).residual >= 0


def test_match_rejects_a_mismatched_frame(flats):
    basis = eigenflats(flats, n_components=2, split=False)
    with pytest.raises(ValueError, match="does not match the eigenflat basis"):
        match_flat(np.zeros((5, 5)), basis, np.ones((5, 5), dtype=bool))


def test_match_stack_checks_step_agreement(flats):
    basis = eigenflats(flats, n_components=2, split=False)
    sample = np.zeros((3,) + flats.shape[1:])
    with pytest.raises(ValueError, match="modulator steps"):
        match_stack(sample, [basis, basis], np.ones(flats.shape[1:], dtype=bool))


def test_match_stack_shapes(flats):
    basis = eigenflats(flats, n_components=2, split=False)
    sample = np.stack([flats[0], flats[1]])
    reference, weights = match_stack(sample, [basis, basis],
                                     np.ones(flats.shape[1:], dtype=bool))
    assert reference.shape == sample.shape
    assert weights.shape == (2, basis.n_components)


def test_mean_flat_stack_averages_within_each_step():
    stack = np.arange(2 * 3 * 4 * 5, dtype=float).reshape(2, 3, 4, 5)
    assert np.allclose(mean_flat_stack(stack), stack.mean(axis=1))


# --------------------------------------------------------------------------- #
# frame corrections
# --------------------------------------------------------------------------- #

def test_correction_chain_order():
    frames = np.full((2, 4, 4), 100.0)
    dark = np.full((4, 4), 10.0)
    out = correct_frames(frames, dark=dark, intensity_scale=np.array([2.0, 0.5]))
    # (100 - 10) * scale
    assert np.allclose(out[0], 180.0)
    assert np.allclose(out[1], 45.0)


def test_non_positive_values_are_clamped():
    # Everything downstream divides by the reference or takes its log.
    frames = np.zeros((1, 3, 3))
    out = correct_frames(frames, dark=np.ones((3, 3)))
    assert (out > 0).all()


def test_intensity_scale_length_is_checked():
    with pytest.raises(ValueError, match="does not match"):
        correct_frames(np.ones((2, 3, 3)), intensity_scale=np.ones(3))


def test_dark_shape_is_checked():
    with pytest.raises(ValueError, match="does not match"):
        correct_frames(np.ones((2, 3, 3)), dark=np.ones((4, 4)))


def test_no_intensity_scale_is_a_no_op():
    frames = np.full((2, 3, 3), 5.0)
    assert np.allclose(correct_frames(frames, intensity_scale=None), frames)


def test_bad_pixel_correction_replaces_saturated_pixels():
    frame = np.full((9, 9), 1000.0)
    frame[4, 4] = 4095.0                   # saturated
    fixed = correct_bad_pixels(frame, threshold=0.01)
    assert fixed[4, 4] == pytest.approx(1000.0)


def test_bad_pixel_correction_replaces_dead_pixels():
    frame = np.full((9, 9), 1000.0)
    frame[2, 2] = 1.0                      # dead
    fixed = correct_bad_pixels(frame, threshold=0.05)
    assert fixed[2, 2] == pytest.approx(1000.0)


def test_bad_pixel_correction_off_by_default():
    frame = np.full((9, 9), 1000.0)
    frame[4, 4] = 4095.0
    assert correct_bad_pixels(frame, threshold=0.0)[4, 4] == 4095.0


def test_bad_pixel_correction_does_not_mutate_its_input():
    frame = np.full((9, 9), 1000.0)
    frame[4, 4] = 4095.0
    original = frame.copy()
    correct_bad_pixels(frame, threshold=0.01)
    assert np.array_equal(frame, original)


def test_average_darks():
    darks = np.stack([np.full((3, 3), 10.0), np.full((3, 3), 20.0)])
    assert np.allclose(average_darks(darks), 15.0)


def test_average_darks_checks_shape():
    with pytest.raises(ValueError, match=r"\(n_darks, Y, X\)"):
        average_darks(np.ones((3, 3)))


# --------------------------------------------------------------------------- #
# where the flats are split
# --------------------------------------------------------------------------- #

class _Loader:
    """Just enough loader to answer the question the preparer asks."""

    def __init__(self, split):
        self._split = split

    def flat_split_index(self):
        return self._split


def _decide(split_index, *, configured=True, n_flats=10):
    from mobato.config import PrepConfig
    from mobato.prep.stack import Preparer
    return Preparer._flat_blocks(
        _Loader(split_index), PrepConfig(split_flats=configured), n_flats)


def test_a_loader_that_cannot_say_falls_back_to_the_midpoint():
    # None means unknown, and eigenflats() then splits at n // 2 - what the
    # legacy code always did.
    assert _decide(None) == (True, None)


def test_the_real_boundary_is_used_when_the_loader_knows_it():
    assert _decide(3) == (True, 3)


def test_a_single_block_is_not_split(caplog):
    """A scan with flats only beforehand has no drift between blocks.

    Splitting it anyway would cut one homogeneous set at an arbitrary point
    and model a drift that is not there.
    """
    caplog.set_level(logging.INFO)
    assert _decide(10, n_flats=10) == (False, None)
    assert _decide(0, n_flats=10) == (False, None)
    assert "single block" in caplog.text


def test_the_config_can_switch_splitting_off_regardless():
    assert _decide(3, configured=False) == (False, None)


def test_an_off_midpoint_split_is_reported(caplog):
    caplog.set_level(logging.INFO)
    _decide(3, n_flats=10)
    assert "3 before / 7 after" in caplog.text


def test_an_unequal_split_keeps_the_blocks_apart():
    """The loader's block boundary is used, not the midpoint, which would put
    a before-scan flat into the after-scan block."""
    before = np.stack([np.full((4, 4), value) for value in (10.0, 11.0)])
    after = np.stack([np.full((4, 4), value) for value in (30.0, 31.0, 32.0, 33.0)])
    flats = np.concatenate([before, after])          # midpoint is 3, not 2

    # Mean of the two block means: (10.5 + 31.5) / 2.
    assert eigenflats(flats, n_components=1, split=True,
                      middle=2).mean.mean() == pytest.approx(21.0)
    # Split at the midpoint, one before-flat lands in the after-block:
    # (17 + 32) / 2.
    assert eigenflats(flats, n_components=1,
                      split=True).mean.mean() == pytest.approx(24.5)


class _FlatsOnly:
    """A loader with one flat group holding a dead and a saturated pixel."""

    def __init__(self):
        rng = np.random.default_rng(1)
        self.flats = 1000 + 10 * rng.normal(size=(4, 32, 32)).astype(np.float32)
        self.flats[:, 5, 5] = 0.0
        self.flats[:, 20, 20] = 4095.0

    def read_flats(self, step=None):
        return self.flats


def test_flats_get_dead_and_saturated_pixels_replaced():
    from mobato.config import PrepConfig
    from mobato.prep.stack import Preparer

    loader = _FlatsOnly()
    flats = Preparer.group_flats(loader, PrepConfig(), np.zeros((32, 32)), 0)
    assert np.all(np.abs(flats[:, 5, 5] - 1000) < 50)
    assert np.all(np.abs(flats[:, 20, 20] - 1000) < 50)

    off = Preparer.group_flats(loader, PrepConfig(flat_bad_pixel_threshold=0.0),
                               np.zeros((32, 32)), 0)
    assert np.all(off[:, 20, 20] == 4095.0)


def test_the_flat_correction_is_part_of_the_eigenflat_cache_key():
    from mobato.config import PrepConfig
    from mobato.prep.cache import basis_key

    shape = dict(frame_shape=(32, 32), n_flats=4, n_groups=1)
    assert basis_key(PrepConfig(), **shape) != \
        basis_key(PrepConfig(flat_bad_pixel_threshold=0.0), **shape)


class _ScaledFlats(_FlatsOnly):
    """Flats taken at twice the reference ring current."""

    def flat_intensity_scale(self, group):
        return np.full(self.flats.shape[0], 0.5)


def test_flats_get_the_same_ring_current_normalisation_as_the_projections():
    from mobato.config import PrepConfig
    from mobato.prep.stack import Preparer

    loader = _ScaledFlats()
    dark = np.zeros((32, 32))
    config = PrepConfig(flat_bad_pixel_threshold=0.0)
    # Away from the fixture's dead pixel, which is clamped to 1.
    clean = np.s_[:, :4, :4]
    scaled = Preparer.group_flats(loader, config, dark, 0)
    assert np.allclose(scaled[clean], loader.flats[clean] * 0.5)

    off = Preparer.group_flats(
        loader, config.replace(beam_current_correction=False), dark, 0)
    assert np.allclose(off[clean], loader.flats[clean])


def test_the_ring_current_normalisation_is_part_of_the_eigenflat_cache_key():
    from mobato.config import PrepConfig
    from mobato.prep.cache import basis_key

    shape = dict(frame_shape=(32, 32), n_flats=4, n_groups=1)
    assert basis_key(PrepConfig(), **shape) != \
        basis_key(PrepConfig(beam_current_correction=False), **shape)


def test_the_threaded_flat_correction_matches_one_flat_at_a_time():
    from mobato.config import PrepConfig
    from mobato.prep.frames import correct_bad_pixels
    from mobato.prep.stack import Preparer

    loader = _FlatsOnly()
    config = PrepConfig()
    flats = Preparer.group_flats(loader, config, np.zeros((32, 32)), 0)
    expected = np.stack([
        correct_bad_pixels(np.maximum(frame, 1.0), config.flat_bad_pixel_threshold,
                           config.flat_saturation)
        for frame in loader.flats])
    assert np.array_equal(flats, expected.astype(np.float32))


def test_flat_threads_stay_within_the_flats_and_the_cap():
    from mobato.prep.stack import MAX_FLAT_THREADS, flat_threads

    assert flat_threads(1) == 1
    assert 1 <= flat_threads(1000) <= MAX_FLAT_THREADS
