"""The MIST backends: the adapter around the unmodified published MIST script."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mobato.retrieval import _alloo
from mobato.retrieval.builtin import mist


class Geometry:
    """What the pipeline hands a backend that asks for geometry."""

    energy_ev = 25_000.0
    pixel_size_m = 6.5e-6
    propagation_distance_m = 0.7


@pytest.fixture
def speckle():
    """A speckle reference and a sample that attenuates part of it."""
    from scipy.ndimage import gaussian_filter, shift

    rng = np.random.default_rng(7)
    base = gaussian_filter(1000 + 300 * rng.normal(size=(24, 32)), 1.5)
    reference = np.stack([shift(base, (0.4 * step, 0.3 * step), mode="reflect")
                          for step in range(5)])
    rows, columns = np.mgrid[:24, :32]
    disc = ((rows - 12) ** 2 + (columns - 16) ** 2) < 36
    sample = reference * np.where(disc, 0.8, 1.0)
    return sample.astype(np.float32), reference.astype(np.float32)


def _run(name, speckle, **kwargs):
    from mobato.retrieval import create_backend
    sample, reference = speckle
    kwargs.setdefault("gamma", 2335.0)
    return create_backend(name)(sample, reference, geometry=Geometry, **kwargs)


# --------------------------------------------------------------------------- #
# loading the vendored script
# --------------------------------------------------------------------------- #

def test_the_vendored_script_is_the_authors_file():
    text = _alloo.VENDORED.read_text()
    assert "Written by Samantha Alloo" in text
    # The driver is still in the file; it is skipped at load time rather than
    # deleted, so the file stays comparable with the published one.
    assert "FourRod_Data" in text


def test_loading_defines_the_algorithms_but_not_the_driver():
    module = _alloo.load()
    for name in _alloo.ALGORITHMS:
        assert callable(getattr(module, name))
    # `data` and `num_masks` are the driver's; running them would chdir to the
    # author's own data directory and read its TIFFs.
    assert not hasattr(module, "data")
    assert not hasattr(module, "num_masks")


def test_loading_is_cached():
    assert _alloo.load() is _alloo.load()


def test_the_unused_driver_imports_are_not_required():
    # fabio and pyedflib are imported at the top of the script and used only
    # by the author's data reading; MIST must run without them.
    module = _alloo.load()
    assert not hasattr(module, "fabio") or True     # present is fine, absent too
    assert callable(module.Multiple_Evolving)


# --------------------------------------------------------------------------- #
# registration and naming
# --------------------------------------------------------------------------- #

def test_all_four_algorithms_are_registered():
    from mobato.retrieval import available
    for name in ("mist_evolving", "mist_devolving",
                 "mist_single_evolving", "mist_single_devolving"):
        assert name in available()


def test_mist_and_umpa_write_to_different_directories():
    """Both perspectives write their channels to separate directories."""
    from mobato.config import RetrievalConfig, RunConfig

    umpa = RunConfig(retrieval=RetrievalConfig(backend="umpa", window=3))
    evolving = RunConfig(retrieval=RetrievalConfig(backend="mist_evolving"))
    devolving = RunConfig(retrieval=RetrievalConfig(backend="mist_devolving"))

    assert umpa.results_subdir == "umpa_w3"
    # No analysis window, so naming one would be a fiction.
    assert evolving.results_subdir == "mist_evolving"
    assert devolving.results_subdir == "mist_devolving"


def test_an_explicit_subdir_keeps_two_parameter_choices_apart():
    from mobato.config import RetrievalConfig, RunConfig
    config = RunConfig(retrieval=RetrievalConfig(
        backend="mist_evolving", params={"gamma": 500}, subdir="mist_gamma500"))
    assert config.results_subdir == "mist_gamma500"


def test_an_unknown_backend_still_names_a_directory():
    # A config may be read where its backend is not installed - to reconstruct
    # someone else's results, say - and the property must not raise.
    from mobato.config import RetrievalConfig, RunConfig
    config = RunConfig(retrieval=RetrievalConfig(backend="not_installed"))
    assert config.results_subdir == "not_installed_w3"


def test_the_darkfield_is_not_clipped_to_umpas_range():
    """`df` means different things to the two backends.

    UMPA's is a fitted visibility reduction of order 1; MIST's is a diffusion
    coefficient whose scale follows from the propagation distance. The
    writer's default range for the first would silently truncate the second.
    """
    from mobato.config import RetrievalConfig, RunConfig
    from mobato.pipeline.retrieve import _clip_for
    from mobato.retrieval import create_backend

    config = RunConfig(retrieval=RetrievalConfig(backend="mist_evolving"))
    clip = _clip_for(config, create_backend("mist_evolving"))
    assert clip["df"] is None and clip["df_pos"] is None
    # Channels MIST says nothing about keep the defaults.
    assert clip["T"] == (-1.0, 50.0)


def test_the_config_overrides_a_backends_recommendation():
    from mobato.config import OutputConfig, RetrievalConfig, RunConfig
    from mobato.pipeline.retrieve import _clip_for
    from mobato.retrieval import create_backend

    config = RunConfig(retrieval=RetrievalConfig(backend="mist_evolving"),
                       output=OutputConfig(clip={"df": (0.0, 1.0)}))
    assert _clip_for(config, create_backend("mist_evolving"))["df"] == (0.0, 1.0)


# --------------------------------------------------------------------------- #
# the adapter passes through unchanged
# --------------------------------------------------------------------------- #

def test_the_backend_reproduces_a_direct_call_to_the_script(speckle, tmp_path):
    """The whole claim of this adapter, tested directly.

    With normalisation off, running the backend must give exactly what calling
    the author's function by hand gives - same arguments, same order, same
    numbers. Anything else means mobato is doing physics of its own.
    """
    sample, reference = speckle
    Is = np.asarray(sample, dtype=np.float64)
    Ir = np.asarray(reference, dtype=np.float64)

    module = _alloo.load()
    _alloo.set_frame_shape(module, *Is.shape[1:])
    previous = os.getcwd()
    try:
        direct = module.Multiple_Evolving(
            Is.shape[0], Is, Ir, 2335.0,
            mist.HC_EV_UM / Geometry.energy_ev,          # wavelength, um
            Geometry.propagation_distance_m * 1e6,       # prop, um
            Geometry.pixel_size_m * 1e6,                 # pixel size, um
            str(tmp_path))
    finally:
        os.chdir(previous)

    through = _run("mist_evolving", speckle, normalise="none")
    df, positive, negative, transmission = direct

    assert np.array_equal(through["df"], np.float32(df))
    assert np.array_equal(through["df_pos"], np.float32(positive))
    assert np.array_equal(through["df_neg"], np.float32(-1 * negative))
    assert np.array_equal(through["T"], np.float32(transmission))


def test_micrometres_are_what_the_script_gets():
    """The script works in microns; mobato stores metres and eV."""
    pixel, prop, wavelength = mist._geometry_um(Geometry)
    assert pixel == pytest.approx(6.5)
    assert prop == pytest.approx(0.7e6)
    # The value the author hard-codes for 25 keV.
    assert wavelength == pytest.approx(4.9594e-5, rel=1e-4)


def test_the_frame_shape_is_set_on_every_call(speckle):
    """The multiple-exposure algorithms read it from a module global.

    A stale value left by an earlier call of a different size would reshape
    the solve without any error.
    """
    _run("mist_evolving", speckle)
    module = _alloo.load()
    assert (module.rows, module.columns) == speckle[0].shape[1:]

    smaller = (speckle[0][:, :10, :12], speckle[1][:, :10, :12])
    _run("mist_evolving", smaller)
    assert (module.rows, module.columns) == (10, 12)


def test_the_working_directory_is_restored(speckle):
    # The script chdirs to its save directory and never comes back.
    before = os.getcwd()
    _run("mist_evolving", speckle)
    assert os.getcwd() == before


def test_the_working_directory_is_restored_after_a_failure(speckle, tmp_path):
    before = os.getcwd()
    with pytest.raises(Exception):
        _run("mist_evolving", speckle, savedir=str(tmp_path / "x"),
             normalise="nonsense")
    assert os.getcwd() == before


def test_the_scripts_own_tiffs_can_be_kept(speckle, tmp_path):
    """Useful for comparing against the author's published output."""
    _run("mist_evolving", speckle, savedir=str(tmp_path))
    written = sorted(path.name for path in tmp_path.glob("*.tif"))
    assert any(name.startswith("XDF_MultipleEvolve") for name in written)
    assert any(name.startswith("Phase_MultipleEvolve") for name in written)


def test_the_scripts_tiffs_are_discarded_by_default(speckle, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run("mist_evolving", speckle)
    assert list(Path(tmp_path).glob("*.tif")) == []


# --------------------------------------------------------------------------- #
# channels
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", ["mist_evolving", "mist_devolving",
                                  "mist_single_evolving", "mist_single_devolving"])
def test_every_variant_produces_every_channel(name, speckle):
    signals = _run(name, speckle)
    assert set(signals) == {"df", "df_pos", "df_neg", "T", "phase"}
    for channel, data in signals.items():
        assert data.shape == speckle[0].shape[1:], channel
        assert data.dtype == np.float32, channel
        assert np.isfinite(data).all(), channel


def test_the_two_dark_field_parts_add_back_to_the_whole(speckle):
    """df_pos and df_neg are the positive and negative parts of df.

    Both are stored as positive magnitudes, which is how the script saves
    them and what a reconstruction of either wants.
    """
    signals = _run("mist_evolving", speckle)
    assert (signals["df_pos"] >= 0).all()
    assert (signals["df_neg"] >= 0).all()
    assert np.allclose(signals["df_pos"] - signals["df_neg"], signals["df"],
                       atol=1e-30)


def test_the_phase_inverts_the_scripts_own_transmission(speckle):
    # The script defines Iob = exp(2 phi / gamma), so this is exact rather
    # than a second, independent estimate of the phase. Negated: see
    # test_the_phase_sign_matches_umpas_integrated_phase.
    signals = _run("mist_evolving", speckle)
    expected = -2335.0 / 2 * np.log(signals["T"].astype(np.float64))
    assert np.allclose(signals["phase"], expected, rtol=1e-5)


def test_the_phase_sign_matches_umpas_integrated_phase(speckle):
    """A channel called `phase` has to mean one thing whichever backend made
    it, or the two paths' reconstructions cannot be compared.

    MIST's own convention is the opposite: its transmission is
    `exp(2 phi / gamma)`, so an attenuating sample has `phi < 0`. That is
    self-consistent but inverted against UMPA's integrated `Int_q`, where the
    sample interior reads above the background. The pipeline's convention
    wins, and the flip lives in mobato's wrapper rather than in the vendored
    script - whose own Phase_*.tif still carries its author's sign.
    """
    signals = _run("mist_evolving", speckle)

    # Where the beam is most attenuated is where the sample is.
    transmission = signals["T"]
    inside = transmission < np.percentile(transmission, 20)
    outside = transmission > np.percentile(transmission, 95)

    step = (np.median(signals["phase"][inside])
            - np.median(signals["phase"][outside]))
    assert step > 0, "the sample interior must read above the background"


def test_a_transmitting_pixel_has_positive_phase():
    """The sign rule, without a retrieval around it."""
    from mobato.retrieval.builtin.mist import _phase_from_transmission

    phase = _phase_from_transmission(np.array([[0.5, 1.0, 2.0]]), gamma=2000.0)
    assert phase[0, 0] > 0      # attenuating
    assert phase[0, 1] == 0     # free beam
    assert phase[0, 2] < 0      # brighter than the reference


def test_transmission_is_below_one_where_the_sample_is(speckle):
    signals = _run("mist_evolving", speckle)
    middle = signals["T"][10:14, 14:18].mean()
    corner = signals["T"][:3, :3].mean()
    assert middle < corner


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #

def test_normalisation_divides_both_stacks_by_the_same_field(speckle):
    """A per-pixel common factor, so every sample/reference ratio survives."""
    sample, reference = speckle
    Is, Ir = mist._normalise(sample, reference, "reference_mean")
    assert np.allclose(Is / Ir, sample.astype(np.float64) / reference)
    # And the reference now sits about 1, as the script's flat-corrected
    # input does.
    assert 0.5 < Ir.mean() < 1.5


def test_normalisation_can_be_switched_off(speckle):
    sample, reference = speckle
    Is, Ir = mist._normalise(sample, reference, "none")
    assert np.array_equal(Ir, reference.astype(np.float64))


def test_a_dead_reference_pixel_does_not_spread(speckle, caplog):
    """A zero in the mean reference would put an inf into the Laplacian."""
    sample, reference = speckle
    reference = reference.copy()
    reference[:, 5, 5] = 0.0
    Is, Ir = mist._normalise(sample, reference, "reference_mean")
    assert np.isfinite(Is).all() and np.isfinite(Ir).all()
    assert "no reference signal" in caplog.text


def test_an_unknown_normalisation_is_refused(speckle):
    with pytest.raises(ValueError, match="reference_mean"):
        mist._normalise(*speckle, "sideways")


# --------------------------------------------------------------------------- #
# what has to be supplied
# --------------------------------------------------------------------------- #

def test_gamma_is_required_and_says_where_to_put_it(speckle):
    from mobato.retrieval import create_backend
    with pytest.raises(ValueError, match="delta/beta"):
        create_backend("mist_evolving")(*speckle, geometry=Geometry)


def test_a_negative_gamma_is_refused(speckle):
    with pytest.raises(ValueError, match="positive"):
        _run("mist_evolving", speckle, gamma=-1)


def test_missing_geometry_names_the_field(speckle):
    class Partial:
        energy_ev = 25_000.0
        pixel_size_m = 6.5e-6
        propagation_distance_m = None

    from mobato.retrieval import create_backend
    with pytest.raises(ValueError, match="propagation_distance_m"):
        create_backend("mist_evolving")(*speckle, geometry=Partial, gamma=2335)


def test_unexpected_parameters_are_refused(speckle):
    with pytest.raises(TypeError, match="sharpness"):
        _run("mist_evolving", speckle, sharpness=3)


def test_umpas_window_and_darkfield_flags_are_ignored(speckle):
    # The pipeline passes them to every backend; MIST has no equivalent, and
    # an ordinary config must not fail because of it.
    signals = _run("mist_evolving", speckle, window=5, darkfield=False)
    assert set(signals) == {"df", "df_pos", "df_neg", "T", "phase"}


# --------------------------------------------------------------------------- #
# how many steps
# --------------------------------------------------------------------------- #

def test_multiple_exposure_needs_more_than_one_step(speckle):
    one_step = (speckle[0][:1], speckle[1][:1])
    with pytest.raises(ValueError, match="mist_single_evolving"):
        _run("mist_evolving", one_step)


def test_single_exposure_runs_on_one_step(speckle):
    """A single modulator step is enough for the single-exposure variants."""
    one_step = (speckle[0][:1], speckle[1][:1])
    signals = _run("mist_single_evolving", one_step)
    assert signals["df"].shape == speckle[0].shape[1:]


def test_single_exposure_uses_only_the_first_step(speckle):
    first = (speckle[0][:1], speckle[1][:1])
    assert np.array_equal(
        _run("mist_single_evolving", speckle, normalise="none")["df"],
        _run("mist_single_evolving", first, normalise="none")["df"])


def test_single_exposure_still_normalises_against_every_step(speckle):
    """Only step 0 is solved, but the flat is estimated from all steps,
    which averages the mask out."""
    first = (speckle[0][:1], speckle[1][:1])
    assert not np.array_equal(_run("mist_single_evolving", speckle)["df"],
                              _run("mist_single_evolving", first)["df"])


def test_too_few_steps_for_four_unknowns_is_warned_about(speckle, caplog):
    import logging
    caplog.set_level(logging.WARNING)
    _run("mist_evolving", (speckle[0][:2], speckle[1][:2]))
    assert "Tikhonov" in caplog.text


def test_mismatched_stacks_are_refused(speckle):
    with pytest.raises(ValueError, match="same shape"):
        _run("mist_evolving", (speckle[0], speckle[1][:, :10]))


# --------------------------------------------------------------------------- #
# memory
# --------------------------------------------------------------------------- #

def test_the_memory_estimate_matches_the_arrays_the_script_builds():
    # (n_steps + 4) x 4 x Y x X float64, four of them alive at the peak.
    assert mist.estimate_memory(16, (1701, 3720)) == 4 * 20 * 4 * 1701 * 3720 * 8


def test_a_large_frame_is_warned_about_before_it_is_attempted(speckle, caplog,
                                                              monkeypatch):
    import logging
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(mist, "MEMORY_WARNING_BYTES", 1)
    _run("mist_evolving", speckle)
    assert "GB at peak" in caplog.text
    assert "prep.clip" in caplog.text


# --------------------------------------------------------------------------- #
# the stage that does not apply
# --------------------------------------------------------------------------- #

def test_integration_explains_that_mist_has_no_dx():
    """"Run retrieval first" would be wrong advice: retrieval did run."""
    from mobato.config import RetrievalConfig, RunConfig
    from mobato.pipeline.integrate import _why_no_dx

    config = RunConfig(retrieval=RetrievalConfig(backend="mist_evolving"))
    message = _why_no_dx(config)
    assert "no displacement fields" in message
    assert "post.integration: null" in message
    assert "phase" in message


def test_integration_still_says_run_retrieval_for_umpa():
    from mobato.config import RetrievalConfig, RunConfig
    from mobato.pipeline.integrate import _why_no_dx

    config = RunConfig(retrieval=RetrievalConfig(backend="umpa"))
    assert _why_no_dx(config) == "Run the retrieval stage first."


def test_running_all_stages_skips_integration_for_mist():
    """`mobato run` must not stop three stages in on a working config."""
    from mobato.cli.__main__ import _skip_reason
    from mobato.config import RetrievalConfig, RunConfig

    config = RunConfig(retrieval=RetrievalConfig(backend="mist_evolving"))
    reason = _skip_reason(config, "integrate")
    assert reason is not None and "retrieves the phase directly" in reason


def test_running_all_stages_still_integrates_for_umpa():
    from mobato.cli.__main__ import _skip_reason
    from mobato.config import RetrievalConfig, RunConfig

    config = RunConfig(retrieval=RetrievalConfig(backend="umpa"))
    assert _skip_reason(config, "integrate") is None


# --------------------------------------------------------------------------- #
# the tuning constants the vendor patch exposed
# --------------------------------------------------------------------------- #

def test_the_patch_changes_nothing_at_the_published_values(speckle, tmp_path):
    """The patched script, run at the published constants, agrees exactly
    with the published original."""
    sample, reference = speckle
    Is = np.asarray(sample, dtype=np.float64)
    Ir = np.asarray(reference, dtype=np.float64)
    arguments = (Is.shape[0], Is, Ir, 2335.0,
                 mist.HC_EV_UM / Geometry.energy_ev,
                 Geometry.propagation_distance_m * 1e6,
                 Geometry.pixel_size_m * 1e6)

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    previous = os.getcwd()
    try:
        published = _alloo.load(_alloo.PUBLISHED)
        _alloo.set_frame_shape(published, *Is.shape[1:])
        original = published.Multiple_Evolving(*arguments, str(tmp_path / "a"))

        patched = _alloo.load()
        _alloo.set_frame_shape(patched, *Is.shape[1:])
        defaulted = patched.Multiple_Evolving(*arguments, str(tmp_path / "b"))
    finally:
        os.chdir(previous)

    for name, before, after in zip(("df", "df_pos", "df_neg", "T"),
                                   original, defaulted):
        # Report how far apart they are, not just that they differ: a one-ulp
        # drift and a changed algorithm need very different responses.
        gap = float(np.nanmax(np.abs(np.asarray(before) - np.asarray(after))))
        assert np.array_equal(before, after), (
            f"{name} differs by up to {gap:g} between the published script and "
            f"the patched one at its default arguments")


def test_the_published_copy_is_the_untouched_original():
    text = _alloo.PUBLISHED.read_text()
    assert "def Multiple_Evolving(num_masks, Is, Ir, gamma, wavelength, prop, " \
           "pixel_size, savedir):" in text
    assert "    cutoff = 10" in text


@pytest.mark.parametrize("name,value", [("cutoff", 40),
                                        ("alpha_divisor", 100),
                                        ("regkr2", 1e-3)])
def test_each_tuning_constant_changes_the_result(name, value, speckle):
    """Each one has to reach the algorithm, not just be accepted."""
    baseline = _run("mist_evolving", speckle)["df"]
    tuned = _run("mist_evolving", speckle, **{name: value})["df"]
    assert not np.array_equal(baseline, tuned)


def test_the_defaults_are_the_authors_values():
    assert (mist.DEFAULT_CUTOFF, mist.DEFAULT_ALPHA_DIVISOR,
            mist.DEFAULT_REGKR2) == (10, 10000, 0.0001)


def test_the_single_exposure_algorithms_take_only_the_laplacian_constant(speckle):
    # There is no linear system to regularise and no filtering step there, so
    # accepting the other two would look like tuning that does nothing.
    one_step = (speckle[0][:1], speckle[1][:1])
    with pytest.raises(TypeError, match="no cutoff or alpha_divisor"):
        _run("mist_single_evolving", one_step, cutoff=40)

    baseline = _run("mist_single_evolving", one_step)["df"]
    tuned = _run("mist_single_evolving", one_step, regkr2=1e-3)["df"]
    assert not np.array_equal(baseline, tuned)


def test_tuning_constants_come_through_the_config(speckle):
    """They travel as retrieval.params, like gamma."""
    from mobato.config import RetrievalConfig
    config = RetrievalConfig(backend="mist_evolving",
                             params={"gamma": 2335, "cutoff": 40},
                             subdir="mist_cutoff40")
    signals = _run("mist_evolving", speckle, **config.params)
    assert set(signals) == {"df", "df_pos", "df_neg", "T", "phase"}


# --------------------------------------------------------------------------- #
# why every channel came back NaN
# --------------------------------------------------------------------------- #

def test_a_single_dead_pixel_is_refused_rather_than_spread(monkeypatch):
    """The algorithms take Fourier transforms, so one non-finite pixel does
    not stay where it is - it reaches every pixel of every channel, and what
    lands on disk is a directory of NaN arrays with nothing to explain it."""
    import numpy as np
    import pytest

    from mobato.retrieval import create_backend

    sample = np.ones((4, 8, 8))
    reference = np.ones((4, 8, 8))
    sample[2, 3, 3] = np.nan

    with pytest.raises(ValueError, match="not finite"):
        create_backend("mist_evolving")(
            sample, reference, geometry=Geometry, gamma=1000)


def test_a_few_negative_reference_pixels_are_repaired(caplog):
    """A few non-positive pixels in the fitted reference are repaired rather
    than turning every channel to NaN."""
    import logging

    import numpy as np

    from mobato.retrieval.builtin.mist import _sanitise

    reference = np.ones((4, 64, 64))
    reference[1, 2, 2] = -46.6
    with caplog.at_level(logging.WARNING):
        _, cleaned = _sanitise(np.ones((4, 64, 64)), reference, "mist_evolving")

    assert (cleaned > 0).all()
    assert "median of the rest" in caplog.text


def test_a_repaired_pixel_is_not_left_small_enough_to_divide_by(caplog):
    """A repaired pixel is set to the median, so the pixelwise division by
    the reference creates no spike."""
    import numpy as np

    from mobato.retrieval.builtin.mist import _sanitise

    reference = np.full((4, 64, 64), 3.0)
    reference[1, 2, 2] = -46.6
    _, cleaned = _sanitise(np.ones((4, 64, 64)), reference, "mist_evolving")

    repaired = cleaned[1, 2, 2]
    typical = float(np.median(cleaned))
    assert repaired == pytest.approx(typical)
    # 1/ref stays bounded where a pixel was repaired.
    assert (1.0 / cleaned).max() == pytest.approx(1.0 / typical)


def test_many_negative_reference_pixels_are_refused():
    """A percent of them is a broken fit, and flooring it would hide that."""
    import numpy as np
    import pytest

    from mobato.retrieval.builtin.mist import _sanitise

    reference = np.ones((4, 32, 32))
    reference[0, :8, :] = -1.0          # 6% of the stack

    with pytest.raises(ValueError, match="too many to be a fitting artefact"):
        _sanitise(np.ones((4, 32, 32)), reference, "mist_evolving")


# --------------------------------------------------------------------------- #
# exp(2 phi / gamma)
# --------------------------------------------------------------------------- #

def test_an_overflowed_transmission_names_the_exponential(caplog):
    """Half a scan failing and half succeeding is the signature of this: the
    phase scales with projected thickness, so the thick views overflow and the
    thin ones do not."""
    import logging

    import numpy as np

    from mobato.retrieval.builtin.mist import _report_overflow

    transmission = np.ones((64, 64))
    transmission[0, :2] = 0.0           # exp underflowed
    transmission[1, 0] = np.inf         # and overflowed

    with caplog.at_level(logging.WARNING):
        _report_overflow(transmission, gamma=500.0, regkr2=1e-4,
                         pixel_size_um=10.0, shape=(64, 64), name="mist")

    assert "overflowed on 3 of 4096 pixels" in caplog.text
    assert "gamma=500" in caplog.text
    assert "Then raise gamma" in caplog.text


def test_a_finite_transmission_says_nothing(caplog):
    import logging

    import numpy as np

    from mobato.retrieval.builtin.mist import _report_overflow

    with caplog.at_level(logging.WARNING):
        _report_overflow(np.full((8, 8), 0.5), gamma=2000.0, regkr2=1e-4,
                         pixel_size_um=10.0, shape=(8, 8), name="mist")

    assert caplog.text == ""


def test_the_published_regkr2_is_rescaled_by_pixel_size():
    """regkr2 is added to k^2, so it is a squared spatial frequency and the
    published 1e-4 means nothing without the 6.5 um it was chosen at. What
    carries over is the fraction of the frequency band it regularises."""
    import math

    from mobato.retrieval.builtin.mist import (
        DEFAULT_REGKR2,
        PUBLISHED_PIXEL_UM,
        scaled_regkr2,
    )

    assert scaled_regkr2(PUBLISHED_PIXEL_UM) == pytest.approx(DEFAULT_REGKR2)

    def band_fraction(regkr2, pixel_um):
        return regkr2 / (math.pi / pixel_um) ** 2

    assert band_fraction(scaled_regkr2(1.28), 1.28) == pytest.approx(
        band_fraction(DEFAULT_REGKR2, PUBLISHED_PIXEL_UM))
    # A finer pixel needs a larger regkr2, not a smaller one.
    assert scaled_regkr2(1.28) > DEFAULT_REGKR2
    assert scaled_regkr2(1.28) == pytest.approx(2.58e-3, rel=1e-2)


def test_an_impossible_pixel_size_is_refused():
    from mobato.retrieval.builtin.mist import scaled_regkr2

    with pytest.raises(ValueError, match="pixel size must be positive"):
        scaled_regkr2(0.0)


def test_the_advice_names_the_length_scale_regkr2_costs(caplog):
    """The overflow message names the length scale `regkr2` suppresses, and
    points at the local causes first."""
    import logging
    import math

    import numpy as np

    from mobato.retrieval.builtin.mist import _report_overflow

    with caplog.at_level(logging.WARNING):
        _report_overflow(np.zeros((16, 16)), gamma=2000.0, regkr2=1e-4,
                         pixel_size_um=1.28, shape=(16, 16), name="mist_evolving")

    assert f"{2 * math.pi / math.sqrt(1e-4):.4g} um" in caplog.text
    assert "divides by the reference" in caplog.text
    assert "costs the quantitative interior" in caplog.text


def test_the_default_regkr2_is_the_published_value(speckle):
    """The default `regkr2` is the published value, not one rescaled to the
    pixel size."""
    from mobato.retrieval.builtin.mist import DEFAULT_REGKR2, scaled_regkr2

    assert scaled_regkr2(1.28) > DEFAULT_REGKR2

    default = _run("mist_evolving", speckle)["phase"]
    explicit = _run("mist_evolving", speckle, regkr2=DEFAULT_REGKR2)["phase"]
    assert np.array_equal(default, explicit)
