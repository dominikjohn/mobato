"""Choosing the rotation-axis shift automatically.

The judgement is separated from the reconstruction on purpose: `pick_peak` is
a pure function over a score curve, so what the autofocus *decides* can be
tested without reconstructing anything. That is the whole difficulty with
testing an autofocus otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobato.pipeline.autofocus import (
    ENOUGH_TO_JUDGE,
    METRICS,
    SMOOTH_ENOUGH,
    pick_peak,
    sharpness,
)


def _curve(peak: float, values, width: float = 8.0, floor: float = 1.0) -> dict:
    """A plausible focus curve: one maximum, falling away either side."""
    return {float(v): floor + np.exp(-((v - peak) / width) ** 2) for v in values}


# --------------------------------------------------------------------------- #
# the measures
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("metric", sorted(METRICS))
def test_a_sharp_image_scores_above_a_blurred_one(metric):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    sharp = rng.normal(100, 10, (64, 64))
    blurred = gaussian_filter(sharp, 3)

    assert sharpness(sharp, metric) > sharpness(blurred, metric)


def test_an_unknown_metric_is_refused():
    with pytest.raises(ValueError, match="unknown sharpness metric"):
        sharpness(np.zeros((4, 4)), "eyeballs")


def test_nans_do_not_poison_the_score():
    """A failed reconstruction can leave them, and one NaN would otherwise
    make the whole slice score NaN and silently win or lose."""
    image = np.ones((16, 16))
    image[3, 3] = np.nan
    assert np.isfinite(sharpness(image))


# --------------------------------------------------------------------------- #
# the judgement
# --------------------------------------------------------------------------- #

def test_a_clear_peak_is_found():
    scores = _curve(7.0, np.arange(-20, 21, 5))
    value, prominence, warnings = pick_peak(scores)

    assert value == pytest.approx(7.0, abs=1.5)
    assert warnings == []


def test_a_smooth_curve_survives_smoothing_and_noise_does_not():
    """The scores have no common scale - entropy carries a large arbitrary
    offset, the gradient measure starts near zero - so what separates a curve
    from noise has to be a property of its shape."""
    values = np.linspace(-30, 30, 40)
    real = _curve(0.0, values, width=12.0)
    rng = np.random.default_rng(9)
    noise = {float(v): 1.0 + 1e-3 * rng.normal() for v in values}

    assert pick_peak(real)[1] > SMOOTH_ENOUGH
    assert pick_peak(noise)[1] < SMOOTH_ENOUGH


def test_the_peak_is_interpolated_between_samples():
    """The samples are a coarse grid and the optimum rarely sits on one."""
    scores = _curve(3.0, np.arange(-20, 21, 5))
    value, _, _ = pick_peak(scores)

    assert value not in scores          # not simply the best sample
    assert value == pytest.approx(3.0, abs=1.0)


def test_a_peak_at_the_edge_is_flagged():
    """The real maximum is outside the range, and narrowing around this one
    would only confirm a wrong answer more precisely."""
    scores = _curve(60.0, np.arange(-20, 21, 5))
    value, _, warnings = pick_peak(scores)

    assert value == 20.0
    assert any("edge of the searched range" in w for w in warnings)


def test_a_flat_curve_is_flagged():
    rng = np.random.default_rng(1)
    values = np.linspace(-30, 30, 40)
    scores = {float(v): 1.0 + 1e-3 * rng.normal() for v in values}
    _, prominence, warnings = pick_peak(scores)

    assert prominence < SMOOTH_ENOUGH
    assert any("noise with a maximum in it" in w for w in warnings)


def test_too_few_candidates_is_not_judged():
    """A broad peak sampled nine times and noise sampled nine times score
    0.68 and 0.59 - not a distinction worth acting on, so it is not made."""
    rng = np.random.default_rng(4)
    coarse = np.arange(-20, 21, 5)
    assert len(coarse) < ENOUGH_TO_JUDGE

    _, prominence, warnings = pick_peak(
        {float(v): 1.0 + 1e-3 * rng.normal() for v in coarse})

    assert prominence is None
    assert not any("noise with a maximum" in w for w in warnings)


def test_two_summits_are_flagged():
    """Rings and noise score as sharp too, so a curve with more than one
    maximum is measuring something other than focus."""
    values = np.arange(-20, 21, 5)
    scores = {float(v): 1.0 + np.exp(-((v + 15) / 3) ** 2)
              + np.exp(-((v - 15) / 3) ** 2) for v in values}
    _, _, warnings = pick_peak(scores)

    assert any("separate maxima" in w for w in warnings)


def test_identical_scores_say_so_rather_than_choosing():
    scores = {float(v): 2.0 for v in range(-10, 11, 5)}
    value, prominence, warnings = pick_peak(scores)

    assert prominence == 0.0
    assert any("says nothing" in w for w in warnings)
    assert value in scores


def test_a_single_candidate_is_not_evidence():
    _, prominence, warnings = pick_peak({1.0: 5.0})
    assert prominence == 0.0
    assert any("only one value" in w for w in warnings)


def test_nothing_to_choose_between_is_an_error():
    with pytest.raises(ValueError, match="no candidates"):
        pick_peak({})


def test_a_noisy_curve_still_finds_the_right_neighbourhood():
    rng = np.random.default_rng(2)
    values = np.arange(-30, 31, 5)
    scores = {float(v): s + 0.03 * rng.normal()
              for v, s in _curve(-12.0, values).items()}

    value, _, _ = pick_peak(scores)
    assert value == pytest.approx(-12.0, abs=3.0)


def test_the_search_can_be_restricted_to_some_projections(monkeypatch):
    """A continuous multi-turn scan need not be reconstructed in full to find
    an axis that does not move during it."""
    from mobato.pipeline import autofocus

    seen = {}

    def fake_sweep(config, parameter, values, *, rows, binning, indices=None,
                   stack_cache=None):
        seen["indices"] = indices
        return []

    monkeypatch.setattr(autofocus, "run_sweep", fake_sweep, raising=False)
    monkeypatch.setitem(
        __import__("sys").modules, "mobato.pipeline.sweep",
        __import__("types").SimpleNamespace(
            run_sweep=fake_sweep, load_previews=lambda results: {},
            preview_dir=lambda config, parameter: None))

    with pytest.raises(RuntimeError, match="nothing to choose between"):
        autofocus.find_axis_shift(object(), indices=[3, 4, 5])
    assert seen["indices"] == [3, 4, 5]


# --------------------------------------------------------------------------- #
# streaks are not blur
# --------------------------------------------------------------------------- #

def _slice_with_streaks(strength: float, size: int = 128) -> np.ndarray:
    """A disc, with radial lines through it - what a misplaced axis makes."""
    rows, cols = np.indices((size, size)) - size / 2
    radius = np.hypot(rows, cols)
    image = (radius < size / 4).astype(float)

    angle = np.arctan2(rows, cols)
    streaks = np.cos(angle * 24) * (radius > size / 4)
    return image + strength * streaks


def test_streaking_raises_entropy():
    """The criterion has to fall as the artefact grows, or it is measuring
    the wrong thing."""
    clean = sharpness(_slice_with_streaks(0.0), "entropy")
    streaked = sharpness(_slice_with_streaks(0.4), "entropy")

    assert clean > streaked, "entropy should prefer the unstreaked slice"


def test_streaking_fools_the_sharpness_measures():
    """Why entropy is the default. Streaks are high spatial frequency, so a
    gradient measure scores a misaligned reconstruction as the sharper one -
    and the search then peaks on the wrong shift."""
    clean = sharpness(_slice_with_streaks(0.0), "gradient")
    streaked = sharpness(_slice_with_streaks(0.4), "gradient")

    assert streaked > clean


def test_entropy_is_the_default():
    from mobato.pipeline.autofocus import METRICS

    assert next(iter(METRICS)) == "entropy"
    assert sharpness(np.ones((8, 8))) == sharpness(np.ones((8, 8)), "entropy")


def test_a_concentrated_histogram_beats_a_spread_one():
    rng = np.random.default_rng(11)
    concentrated = np.repeat([0.0, 1.0], 2048).reshape(64, 64)
    spread = rng.uniform(0, 1, (64, 64))

    assert sharpness(concentrated, "entropy") > sharpness(spread, "entropy")
