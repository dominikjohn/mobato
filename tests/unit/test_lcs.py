"""The LCS backend: signs as UMPA's, transmission, dark field, parameters."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from mobato.retrieval import create_backend


def _pattern(shape=(48, 48), steps=6, seed=3):
    """Smooth random structure per modulator step, as a modulator would give."""
    rng = np.random.default_rng(seed)
    return np.stack([ndimage.gaussian_filter(rng.normal(100, 20, shape), 2.0)
                     for _ in range(steps)])


def _inner(image, margin=6):
    return image[margin:-margin, margin:-margin]


def _shifted(reference, dy=0.0, dx=0.0):
    """The reference moved by (-dy, -dx): UMPA reports that as (dy, dx)."""
    return np.stack([ndimage.shift(frame, (-dy, -dx), order=3, mode="nearest")
                     for frame in reference])


def test_lcs_is_registered_with_its_signals():
    backend = create_backend("lcs")
    assert backend.signals == ("dx", "dy", "T", "df")


def test_a_shift_along_x_has_umpa_s_sign():
    reference = _pattern()
    result = create_backend("lcs")(_shifted(reference, dx=0.3), reference, window=3)
    assert np.median(_inner(result["dx"])) == pytest.approx(0.3, abs=0.06)
    assert np.median(_inner(result["dy"])) == pytest.approx(0.0, abs=0.06)


def test_a_shift_along_y_has_umpa_s_sign():
    reference = _pattern()
    result = create_backend("lcs")(_shifted(reference, dy=0.3), reference, window=3)
    assert np.median(_inner(result["dy"])) == pytest.approx(0.3, abs=0.06)
    assert np.median(_inner(result["dx"])) == pytest.approx(0.0, abs=0.06)


def test_the_sign_flips_with_the_direction():
    reference = _pattern()
    backend = create_backend("lcs")
    forward = backend(_shifted(reference, dx=0.25), reference, window=3)
    backward = backend(_shifted(reference, dx=-0.25), reference, window=3)
    assert np.median(_inner(forward["dx"])) == pytest.approx(
        -np.median(_inner(backward["dx"])), abs=0.05)


def test_attenuation_alone_gives_the_transmission():
    reference = _pattern()
    result = create_backend("lcs")(0.7 * reference, reference, window=3)
    assert np.median(_inner(result["T"])) == pytest.approx(0.7, abs=0.01)
    assert np.abs(_inner(result["dx"])).max() < 0.02
    assert np.abs(_inner(result["df"])).max() < 0.02


def test_a_blur_shows_as_a_positive_diffusion_coefficient():
    """Blurring by a Gaussian of width s adds (s^2 / 2) lap(I) to first order."""
    reference = _pattern()
    blur = 0.6
    sample = np.stack([ndimage.gaussian_filter(frame, blur, mode="nearest")
                       for frame in reference])
    result = create_backend("lcs")(sample, reference, window=3)
    assert np.median(_inner(result["df"])) == pytest.approx(blur**2 / 2, rel=0.3)
    assert np.median(_inner(result["T"])) == pytest.approx(1.0, abs=0.05)


def test_without_darkfield_the_channel_is_zero():
    reference = _pattern()
    result = create_backend("lcs")(_shifted(reference, dx=0.2), reference,
                                   window=3, darkfield=False)
    assert not result["df"].any()
    assert np.median(_inner(result["dx"])) == pytest.approx(0.2, abs=0.06)


def test_the_outputs_have_the_frame_shape():
    reference = _pattern(shape=(20, 33))
    result = create_backend("lcs")(reference.copy(), reference, window=5)
    assert all(result[name].shape == (20, 33) for name in ("dx", "dy", "T", "df"))
    assert all(result[name].dtype == np.float32 for name in result)


def test_unknown_parameters_are_refused():
    reference = _pattern(steps=4)
    with pytest.raises(ValueError, match="unexpected parameters"):
        create_backend("lcs")(reference, reference, window=3, nonsense=1)


def test_an_even_window_is_refused():
    reference = _pattern(steps=4)
    with pytest.raises(ValueError, match="odd"):
        create_backend("lcs")(reference, reference, window=4)


def test_a_single_pixel_window_needs_enough_steps():
    reference = _pattern(steps=3)
    with pytest.raises(ValueError, match="modulator steps"):
        create_backend("lcs")(reference, reference, window=1)


def test_the_dark_field_volume_is_reconstructed_without_a_logarithm(tmp_path):
    from mobato.config import RetrievalConfig, RunConfig, ScanConfig
    from mobato.pipeline.reconstruct import signal_source

    config = RunConfig(scan=ScanConfig(loader="desy_dpc", name="s", path=tmp_path),
                       retrieval=RetrievalConfig(backend="lcs"))
    assert signal_source(config, "darkfield") == ("df", False)
