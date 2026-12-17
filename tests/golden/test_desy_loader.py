"""The DESY loader against a real P07 scan.

Everything here is checked against ground truth read off the fixture's own
NeXus files and the `settings.p` the legacy pipeline wrote next to its
results, so these tests fail if a port changes what the loader sees.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.golden.conftest import EXPECTED, SCAN

pytestmark = pytest.mark.golden


# --------------------------------------------------------------------------- #
# scan structure
# --------------------------------------------------------------------------- #

def test_finds_every_modulator_step(loader):
    assert loader.n_steps == EXPECTED["n_steps"]


def test_step_folders_are_in_acquisition_order(loader):
    # Lexical sorting would put _dpc_010 before _dpc_2; the step number must win.
    numbers = [int(p.name.rsplit("_", 1)[1]) for p in loader.step_folders]
    assert numbers == sorted(numbers) == list(range(EXPECTED["n_steps"]))


def test_projection_count_comes_from_the_scan_log(loader):
    assert loader.n_projections == EXPECTED["n_projections"]


def test_frame_shape(loader):
    assert loader.frame_shape == EXPECTED["frame_shape"]


def test_lowercase_dpc_marker_is_matched(raw_dir):
    # This beamtime writes '_dpc_000'; others write '_DPC_000'.
    assert any("_dpc_" in p.name for p in raw_dir.iterdir())


def test_strict_mode_also_matches_this_scan(raw_dir):
    from mobato.loaders import create_loader
    strict = create_loader("desy_dpc", raw_dir, SCAN, missing_ok=True, strict=True)
    assert strict.n_steps == EXPECTED["n_steps"]


def test_unknown_scan_name_fails_clearly(raw_dir):
    from mobato.loaders import create_loader
    with pytest.raises(FileNotFoundError, match="no step folders"):
        create_loader("desy_dpc", raw_dir, "not_a_scan")


def test_step_subset(raw_dir):
    from mobato.loaders import create_loader
    subset = create_loader("desy_dpc", raw_dir, SCAN, missing_ok=True,
                           steps=[0, 1, 2])
    assert subset.n_steps == 3
    assert subset.read_projection(0).shape[0] == 3


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #

def test_metadata_matches_the_nexus(loader):
    meta = loader.metadata()
    assert meta.energy_ev == EXPECTED["energy_ev"]
    assert meta.pixel_size_m == pytest.approx(EXPECTED["pixel_size_m"], rel=1e-4)
    assert meta.propagation_distance_m == pytest.approx(
        EXPECTED["propagation_distance_m"], rel=1e-6)
    assert meta.exposure == EXPECTED["exposure"]


def test_metadata_records_which_layout_matched(loader):
    # The legacy reader fell through five try/except branches silently; knowing
    # which one matched is the point of naming them.
    assert loader.metadata().source == EXPECTED["nexus_variant"]


def test_pixel_size_uses_the_legacy_formula(loader):
    meta = loader.metadata()
    expected = meta.extra["raw_pixel_size"] / meta.extra["magnification"] / 1e3
    assert meta.pixel_size_m == pytest.approx(expected, rel=1e-12)


def test_geometry_is_complete_so_the_config_need_not_supply_it(loader):
    assert loader.metadata().missing() == []


def test_angles_span_a_half_turn(loader):
    angles = loader.metadata().angles
    assert angles.shape == (EXPECTED["n_projections"],)
    assert angles[0] == pytest.approx(0.0, abs=1e-3)
    assert loader.metadata().max_angle_deg == pytest.approx(179.94, abs=0.01)
    assert np.all(np.diff(angles) > 0)


# --------------------------------------------------------------------------- #
# reading frames
# --------------------------------------------------------------------------- #

def test_read_projection_returns_the_step_stack(loader):
    projection = loader.read_projection(0)
    assert projection.shape == (EXPECTED["n_steps"],) + EXPECTED["frame_shape"]
    assert projection.dtype == np.float32


def test_read_projection_step_subset(loader):
    assert loader.read_projection(0, steps=[0, 3]).shape[0] == 2


def test_projections_differ_between_steps(loader):
    # The modulator moves between steps; identical frames would mean the step
    # index is being ignored.
    projection = loader.read_projection(0)
    assert not np.array_equal(projection[0], projection[1])


def test_projections_differ_between_angles(loader):
    assert not np.array_equal(loader.read_projection(0), loader.read_projection(1))


def test_absent_projection_says_so(loader):
    # The fixture holds only projections 0 and 1 of 3500.
    with pytest.raises(FileNotFoundError, match="missing"):
        loader.read_projection(2)


def test_out_of_range_projection_is_an_index_error(loader):
    with pytest.raises(IndexError, match="out of range"):
        loader.read_projection(EXPECTED["n_projections"])


def test_flats_and_darks_are_distinguished_by_image_key(loader):
    flats = loader.read_flats(step=0)
    darks = loader.read_darks()
    # Darks are near the detector pedestal; flats carry the full beam.
    assert darks.mean() < 500
    assert flats.mean() > 1500
    assert flats.mean() > darks.mean() * 3


def test_the_flat_split_matches_the_midpoint_on_a_full_scan(loader):
    """The scan runs 40 darks, 100 flats, 3500 projections, 100 flats.

    So the real boundary is 100 of 200 - the midpoint the legacy code assumed,
    which is why reading it from the log changes nothing for an ordinary
    scan while protecting a scan whose two blocks differ in size.
    """
    log = loader._logs[0]
    flats = log.indices_of(1)
    before = int((flats < log.indices_of(0)[0]).sum())
    assert before == log.n_flats // 2 == 100


def test_the_split_counts_only_the_flats_on_disk(loader):
    # The fixture holds the first 3 flats of the 200, all from the before
    # block, so there is nothing to split and the preparer decomposes them
    # whole. Counting the logged 100 would index past the stack.
    assert loader.flat_split_index() == loader.read_flats(step=0).shape[0] == 3


def test_scan_log_counts_match_the_full_scan(loader):
    log = loader._logs[0]
    assert log.n_projections == EXPECTED["n_projections"]
    assert log.n_flats == EXPECTED["n_flats"]
    assert log.n_darks == EXPECTED["n_darks"]


def test_frames_are_twelve_bit(loader):
    # The detector is 12-bit in a uint16 container; a value above 4095 would
    # mean the frame was rescaled somewhere it should not have been.
    projection = loader.read_projection(0)
    assert projection.max() <= 4095


# --------------------------------------------------------------------------- #
# partial fixtures
# --------------------------------------------------------------------------- #

def test_incomplete_flats_are_refused_without_missing_ok(raw_dir):
    # Silently averaging 3 flats where the scan took 200 produces subtly wrong
    # eigenflats. That has to be opt-in.
    from mobato.loaders import create_loader
    strict = create_loader("desy_dpc", raw_dir, SCAN)
    with pytest.raises(FileNotFoundError, match="missing"):
        strict.read_flats(step=0)


def test_missing_ok_message_warns_about_eigenflats(raw_dir):
    from mobato.loaders import create_loader
    strict = create_loader("desy_dpc", raw_dir, SCAN)
    with pytest.raises(FileNotFoundError, match="eigenflats"):
        strict.read_flats(step=0)


def test_missing_ok_uses_what_is_present(raw_dir, caplog):
    # A fresh loader: the warning is emitted once per loader, so the shared
    # session fixture would already have used up its one line.
    from mobato.loaders import create_loader
    fresh = create_loader("desy_dpc", raw_dir, SCAN, missing_ok=True)
    assert fresh.read_flats(step=0).shape[0] == 3      # the fixture's cap
    assert "using 3 of 200" in caplog.text


def test_missing_frames_are_warned_about_once_not_once_per_step(raw_dir, caplog):
    from mobato.loaders import create_loader
    fresh = create_loader("desy_dpc", raw_dir, SCAN, missing_ok=True)
    fresh.read_flats()                                  # all 16 steps
    assert caplog.text.count("flat frames present on disk") == 1


# --------------------------------------------------------------------------- #
# corrections
# --------------------------------------------------------------------------- #

def test_beam_current_scale_is_per_step(loader):
    scale = loader.corrections(0).intensity_scale
    assert scale.shape == (EXPECTED["n_steps"],)


def test_beam_current_scale_matches_the_legacy_formula(loader):
    # scale = 1 / (ring current / 100), with the current interpolated to the
    # frame's own timestamp.
    import h5py
    scale = loader.corrections(0).intensity_scale
    with h5py.File(loader._nexus_files[0], "r") as handle:
        current = np.asarray(
            handle["entry/hardware/beam_current/current/value"][()], dtype=float)
    assert scale[0] == pytest.approx(1.0 / (current[0] / 100.0), rel=2e-3)


def test_detector_writes_a_non_trivial_orientation_tag(loader):
    from mobato.loaders.orientation import read_orientation_tag
    path = loader._resolve(0, loader._logs[0].files_of(0)[0])
    assert read_orientation_tag(path) == EXPECTED["orientation_tag"]


def test_tag_is_honoured_by_default(loader):
    # Default mode is 'tag'; this detector's tag 3 means rotate 180.
    assert loader.orientation.mode == "tag"
    raw = _loader(loader, orientation="raw")
    assert np.array_equal(loader.read_projection(0),
                          np.flip(raw.read_projection(0), axis=(-2, -1)))


def test_tag_reproduces_the_legacy_kit_flip(loader):
    """The legacy settings.p says camera='kit', i.e. np.flip(im) on both axes.

    Reading the tag arrives at exactly the same array, which is why mobato
    has no camera flag: it would be a proxy for what the file already records.
    """
    raw = _loader(loader, orientation="raw")
    legacy = np.flip(raw.read_projection(0), axis=(-2, -1))
    assert np.array_equal(loader.read_projection(0), legacy)


def test_raw_mode_warns_that_viewers_will_disagree(loader, caplog):
    _loader(loader, orientation="raw").read_projection(0)
    assert "Orientation=3" in caplog.text and "picked by eye" in caplog.text


def test_orientation_is_reflected_in_corrections(loader):
    corrections = loader.corrections(0)
    assert corrections.flip_vertical and corrections.flip_horizontal


def test_unknown_orientation_is_rejected(raw_dir):
    from mobato.loaders import create_loader
    with pytest.raises(ValueError, match="orientation mode must be one of"):
        create_loader("desy_dpc", raw_dir, SCAN, orientation="sideways")


def _loader(reference, **kwargs):
    from mobato.loaders import create_loader
    return create_loader("desy_dpc", reference.path, reference.scan,
                         missing_ok=True, **kwargs)
