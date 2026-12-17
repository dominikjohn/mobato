"""Retrieval backends: the UMPA adapter and its reference implementation."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from mobato.retrieval import create_backend
from mobato.retrieval.builtin.umpa import _half_width, _load_umpa


@pytest.fixture
def stack():
    rng = np.random.default_rng(0)
    sample = rng.normal(100, 5, (4, 30, 30))
    return sample, sample + rng.normal(0, 0.1, sample.shape)


# --------------------------------------------------------------------------- #
# the window convention
# --------------------------------------------------------------------------- #

def test_full_window_converts_to_the_half_width_umpa_takes():
    assert _half_width(3) == 1 and _half_width(5) == 2 and _half_width(1) == 0


def test_even_window_is_refused_with_a_migration_hint():
    with pytest.raises(ValueError, match="full window, not the half-width"):
        _half_width(2)


# --------------------------------------------------------------------------- #
# a missing UMPA is an error, never a silent downgrade
# --------------------------------------------------------------------------- #

def test_missing_umpa_names_the_package_and_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "UMPA", None)   # forces ImportError
    with pytest.raises(ImportError) as excinfo:
        _load_umpa()
    message = str(excinfo.value)
    assert "not installed" in message
    assert "github.com/optimato/UMPA" in message


def test_umpa_backend_does_not_silently_fall_back(monkeypatch, stack):
    # `umpa` never falls back to the reference implementation.
    monkeypatch.setitem(sys.modules, "UMPA", None)
    sample, reference = stack
    with pytest.raises(ImportError):
        create_backend("umpa")(sample, reference, window=3)


def test_umpa_installed_with_a_different_api_says_so(monkeypatch):
    fake = types.ModuleType("UMPA")
    fake.UMPAModelDF = object          # the C++ class API, no match_unbiased
    monkeypatch.setitem(sys.modules, "UMPA", fake)
    with pytest.raises(ImportError, match="does not provide 'match_unbiased'"):
        _load_umpa()


def test_umpa_adapter_calls_match_unbiased_as_the_legacy_code_does(monkeypatch, stack):
    calls = {}
    fake = types.ModuleType("UMPA")

    def match_unbiased(sample, reference, w, step=1, df=True, **kwargs):
        calls.update(w=w, step=step, df=df, dtype=sample.dtype)
        return {name: np.zeros((5, 5)) for name in ("dx", "dy", "T", "df", "f")}

    fake.match_unbiased = match_unbiased
    monkeypatch.setitem(sys.modules, "UMPA", fake)

    sample, reference = stack
    create_backend("umpa")(sample, reference, window=5, darkfield=True)
    # Half-width, not the full window; float64, as UMPA requires.
    assert calls == {"w": 2, "step": 1, "df": True, "dtype": np.dtype("float64")}


def test_single_pixel_window_disables_darkfield(monkeypatch, stack, caplog):
    seen = {}
    fake = types.ModuleType("UMPA")
    fake.match_unbiased = lambda s, r, w, step=1, df=True, **k: (
        seen.update(df=df) or {"dx": np.zeros((2, 2))})
    monkeypatch.setitem(sys.modules, "UMPA", fake)

    sample, reference = stack
    create_backend("umpa")(sample, reference, window=1, darkfield=True)
    assert seen["df"] is False
    assert "no darkfield term" in caplog.text


# --------------------------------------------------------------------------- #
# input validation, shared by both backends
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", ["umpa", "umpa_reference"])
def test_mismatched_shapes_are_refused(name):
    backend = create_backend(name)
    with pytest.raises(ValueError, match="same shape"):
        backend(np.zeros((4, 10, 10)), np.zeros((4, 10, 12)), window=3)


@pytest.mark.parametrize("name", ["umpa", "umpa_reference"])
def test_a_single_step_is_refused(name):
    backend = create_backend(name)
    with pytest.raises(ValueError, match="at least 2 modulator steps"):
        backend(np.zeros((1, 10, 10)), np.zeros((1, 10, 10)), window=3)


@pytest.mark.parametrize("name", ["umpa", "umpa_reference"])
def test_two_dimensional_input_is_refused(name):
    backend = create_backend(name)
    with pytest.raises(ValueError, match=r"\(n_steps, Y, X\)"):
        backend(np.zeros((10, 10)), np.zeros((10, 10)), window=3)


# --------------------------------------------------------------------------- #
# the reference implementation
# --------------------------------------------------------------------------- #

def test_reference_returns_every_signal(stack):
    sample, reference = stack
    result = create_backend("umpa_reference")(sample, reference, window=3,
                                              darkfield=False)
    assert set(result) == {"dx", "dy", "T", "df", "f"}


def test_reference_handles_non_square_frames():
    # Guards against building the row range from the row extent but
    # iterating it as the column range, which only works on square frames.
    rng = np.random.default_rng(1)
    sample = rng.normal(100, 5, (3, 20, 34))
    result = create_backend("umpa_reference")(
        sample, sample.copy(), window=3, darkfield=False)
    assert result["dx"].shape == (9, 23)


def test_reference_output_is_trimmed_by_the_window_and_shift():
    rng = np.random.default_rng(2)
    sample = rng.normal(100, 5, (3, 30, 30))
    result = create_backend("umpa_reference")(
        sample, sample.copy(), window=3, darkfield=False, max_shift=4)
    # arange(nw + ns, N - nw - ns - 1) leaves N - 2*(nw+ns) - 1 pixels.
    assert result["dx"].shape == (30 - 11, 30 - 11)


def _speckle(shape, seed=3):
    """Smooth random structure, standing in for a modulator pattern.

    White noise will not do: speckle matching needs spatial correlation, and
    without it the cost surface has no meaningful minimum.
    """
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    return np.stack([gaussian_filter(rng.normal(100, 20, shape), 1.5)
                     for _ in range(4)])


def test_reference_finds_no_shift_for_identical_input():
    # Asserted on a robust statistic, not the maximum: isolated pixels get a
    # degenerate paraboloid fit and land far outside the search window (see
    # test_structureless_input_can_exceed_the_search_range). That is normal,
    # and is what the `f` residual channel exists to mask downstream.
    sample = _speckle((26, 26))
    result = create_backend("umpa_reference")(
        sample, sample.copy(), window=3, darkfield=False)
    for channel in ("dx", "dy"):
        assert np.median(np.abs(result[channel])) < 0.3, channel
        assert np.percentile(np.abs(result[channel]), 95) < 1.0, channel


def test_reference_recovers_a_known_shift():
    sample = _speckle((30, 30), seed=7)
    # Rolling the reference one pixel towards +x means the sample sits one
    # pixel towards -x of it, which UMPA reports as dx = +1.
    reference = np.roll(sample, 1, axis=-1)
    result = create_backend("umpa_reference")(
        sample, reference, window=3, darkfield=False)
    assert np.median(result["dx"]) == pytest.approx(1.0, abs=0.2)
    assert np.median(result["dy"]) == pytest.approx(0.0, abs=0.2)


def test_reference_shift_sign_flips_with_direction():
    sample = _speckle((30, 30), seed=7)
    backend = create_backend("umpa_reference")
    forward = backend(sample, np.roll(sample, 1, axis=-1), window=3, darkfield=False)
    backward = backend(sample, np.roll(sample, -1, axis=-1), window=3, darkfield=False)
    assert np.median(forward["dx"]) == pytest.approx(-np.median(backward["dx"]), abs=0.2)


def test_reference_recovers_a_shift_along_the_other_axis():
    sample = _speckle((30, 30), seed=7)
    result = create_backend("umpa_reference")(
        sample, np.roll(sample, 1, axis=-2), window=3, darkfield=False)
    assert np.median(result["dy"]) == pytest.approx(1.0, abs=0.2)
    assert np.median(result["dx"]) == pytest.approx(0.0, abs=0.2)


def test_structureless_input_can_exceed_the_search_range():
    """Degenerate fits are stored unclamped, as upstream UMPA does.

    With no correlation structure the paraboloid fit can put the minimum
    outside the searched +/-max_shift window. The legacy pipeline handles this
    downstream, by masking on the `f` residual - which is why `f` is written
    out rather than discarded.
    """
    rng = np.random.default_rng(4)
    noise = rng.normal(100, 20, (4, 26, 26))
    result = create_backend("umpa_reference")(
        noise, noise.copy(), window=3, darkfield=False, max_shift=4)
    assert np.abs(result["dx"]).max() > 4
    assert np.isfinite(result["f"]).all()


def test_reference_frame_too_small_says_so():
    with pytest.raises(ValueError, match="too small for window"):
        create_backend("umpa_reference")(
            np.zeros((3, 8, 8)), np.zeros((3, 8, 8)), window=3, max_shift=4)


def test_reference_rejects_unknown_parameters(stack):
    sample, reference = stack
    with pytest.raises(TypeError, match="unexpected parameters"):
        create_backend("umpa_reference")(sample, reference, window=3, nonsense=1)


# --------------------------------------------------------------------------- #
# what actually gets written
# --------------------------------------------------------------------------- #

class _Declaring:
    """A backend that declares three signals."""

    name = "declaring"
    signals = ("dx", "dy", "T")


def test_only_declared_signals_are_written():
    """UMPA hands back internal debug arrays beside its five signals. Writing
    them puts files in a directory the resume check knows nothing about - and
    they are not necessarily images, so the TIFF writer may fail on them."""
    from mobato.pipeline.retrieve import _channels_to_write

    returned = {"dx": 1, "dy": 2, "T": 3, "debug_d": 4, "debug_dc": 5}
    assert _channels_to_write(_Declaring(), returned) == ["dx", "dy", "T"]


def test_a_backend_that_withholds_a_declared_signal_is_an_error():
    """The resume check looks for every declared channel, so a missing one
    means every projection looks incomplete on every run, forever."""
    from mobato.pipeline.retrieve import _channels_to_write

    with pytest.raises(KeyError, match="dy"):
        _channels_to_write(_Declaring(), {"dx": 1, "T": 3})


def test_a_backend_declaring_nothing_gets_what_it_returned():
    from mobato.pipeline.retrieve import _channels_to_write

    class Undeclared:
        name = "undeclared"
        signals = ()

    assert _channels_to_write(Undeclared(), {"b": 1, "a": 2}) == ["a", "b"]


def test_a_write_that_produces_no_file_says_what_it_was_given(tmp_path, monkeypatch):
    import numpy as np

    from mobato.io import Layout, TiffWriter
    from mobato.io import writers

    writer = TiffWriter(Layout(root=tmp_path, scan="s", subdir="umpa_w3"), clip={})
    monkeypatch.setattr(writers, "_write_tiff", lambda path, data: None)

    with pytest.raises(OSError, match="produced no file"):
        writer.write("T", 0, np.ones((4, 4)))
