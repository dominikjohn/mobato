"""The Monash MCT loader: both storage layouts, and the unit conversions."""

from __future__ import annotations

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

N_ANGLES, N_STEPS, FRAME = 12, 3, (5, 7)
SCANS = "EXPERIMENT/SCANS/00_00"


def _write(path, sample, *, flats_after=False, n_flats=4):
    """One Monash-shaped file. `sample` fixes the layout by its rank."""
    with h5py.File(path, "w") as handle:
        handle[f"{SCANS}/SAMPLE/DATA"] = sample
        handle[f"{SCANS}/SAMPLE/ANGLES"] = np.linspace(0, 182.5, N_ANGLES)
        handle[f"{SCANS}/SAMPLE/POSITION"] = np.array([0.0, 0.0, 0.0])
        handle[f"{SCANS}/SAMPLE/EXPOSURE_TIME"] = 0.03

        field = np.ones((n_flats,) + FRAME, dtype=np.uint16)
        handle[f"{SCANS}/FLAT_FIELD/BEFORE/DATA"] = field * 2
        if flats_after:
            handle[f"{SCANS}/FLAT_FIELD/AFTER/DATA"] = field * 3
        handle[f"{SCANS}/DARK_FIELD/BEFORE/DATA"] = field

        handle["EXPERIMENT/INSTRUMENT/SOURCE/ENERGY"] = 20.0          # keV
        handle["EXPERIMENT/INSTRUMENT/SOURCE/BEAM_MODE"] = "mono"
        handle["EXPERIMENT/INSTRUMENT/DETECTOR/PIXEL_SIZE"] = np.array([3.6, 3.6])
        handle["EXPERIMENT/INSTRUMENT/DETECTOR/POSITION"] = np.array([0., 0., 0.155])


@pytest.fixture
def one_file_per_step(tmp_path):
    """The original layout: <scan>_1.h5 ... one per modulator position."""
    for step in range(N_STEPS):
        sample = np.full((N_ANGLES,) + FRAME, step, dtype=np.uint16)
        _write(tmp_path / f"scanA_{step + 1}.h5", sample)
    return tmp_path


@pytest.fixture
def all_steps_in_one_file(tmp_path):
    """The newer layout: a leading step axis on SAMPLE/DATA."""
    sample = np.zeros((N_STEPS, N_ANGLES) + FRAME, dtype=np.uint16)
    for step in range(N_STEPS):
        sample[step] = step
    _write(tmp_path / "scanB.h5", sample)
    return tmp_path


@pytest.fixture
def single_step(tmp_path):
    """A plain 3D scan - one modulator position, as CT_Test.h5 is."""
    _write(tmp_path / "scanC.h5",
           np.zeros((N_ANGLES,) + FRAME, dtype=np.uint16))
    return tmp_path


def _load(path, scan):
    from mobato.loaders import create_loader
    return create_loader("monash_mct", path, scan)


# --------------------------------------------------------------------------- #
# layout detection
# --------------------------------------------------------------------------- #

def test_registered_under_both_names():
    from mobato.loaders import available
    assert "monash_mct" in available() and "monash_imbl" in available()


def test_one_file_per_step_is_detected(one_file_per_step):
    loader = _load(one_file_per_step, "scanA")
    assert loader.per_file_steps
    assert loader.n_steps == N_STEPS
    assert loader.n_projections == N_ANGLES
    assert "one per step" in loader.describe()


def test_all_steps_in_one_file_is_detected(all_steps_in_one_file):
    loader = _load(all_steps_in_one_file, "scanB")
    assert not loader.per_file_steps
    assert loader.n_steps == N_STEPS
    assert loader.n_projections == N_ANGLES
    assert "on axis 0" in loader.describe()


def test_a_three_dimensional_scan_is_a_single_step(single_step):
    loader = _load(single_step, "scanC")
    assert loader.n_steps == 1
    assert loader.n_projections == N_ANGLES
    assert "single step" in loader.describe()


def test_frame_shape_is_the_trailing_axes(all_steps_in_one_file):
    assert _load(all_steps_in_one_file, "scanB").frame_shape == FRAME


def test_a_missing_scan_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no HDF5 file"):
        _load(tmp_path, "nope")


def test_an_unknown_scan_group_lists_what_exists(all_steps_in_one_file):
    from mobato.loaders import create_loader
    with pytest.raises(KeyError, match="Scan groups present"):
        create_loader("monash_mct", all_steps_in_one_file, "scanB", group="99_99")


# --------------------------------------------------------------------------- #
# reading, both layouts alike
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("fixture,scan", [("one_file_per_step", "scanA"),
                                          ("all_steps_in_one_file", "scanB")])
def test_a_projection_gathers_every_step(fixture, scan, request):
    loader = _load(request.getfixturevalue(fixture), scan)
    projection = loader.read_projection(0)
    assert projection.shape == (N_STEPS,) + FRAME
    # Each step's frames were filled with its own index, so the stack shows
    # whether the steps were gathered in order.
    assert [float(projection[s][0, 0]) for s in range(N_STEPS)] == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("fixture,scan", [("one_file_per_step", "scanA"),
                                          ("all_steps_in_one_file", "scanB")])
def test_step_subset(fixture, scan, request):
    loader = _load(request.getfixturevalue(fixture), scan)
    assert loader.read_projection(0, steps=[0, 2]).shape[0] == 2


def test_out_of_range_projection(all_steps_in_one_file):
    with pytest.raises(IndexError, match="out of range"):
        _load(all_steps_in_one_file, "scanB").read_projection(N_ANGLES)


def test_flats_come_back_one_group_per_step(all_steps_in_one_file):
    flats = _load(all_steps_in_one_file, "scanB").read_flats()
    assert flats.shape == (N_STEPS, 4) + FRAME


def test_darks_are_read(all_steps_in_one_file):
    assert _load(all_steps_in_one_file, "scanB").read_darks().shape == (4,) + FRAME


def test_before_and_after_flats_are_concatenated(tmp_path):
    _write(tmp_path / "both.h5", np.zeros((N_ANGLES,) + FRAME, dtype=np.uint16),
           flats_after=True)
    loader = _load(tmp_path, "both")
    assert loader.n_flat_blocks == 2
    assert loader.read_flats(step=0).shape[0] == 8      # 4 before + 4 after


def test_flat_blocks_are_read_in_acquisition_order(tmp_path):
    """AFTER sorts before BEFORE alphabetically, which would reverse them.

    Reading them back to front would hand the eigenflat split the after-scan
    flats as the before-block, so the two blocks would model each other's
    drift.
    """
    _write(tmp_path / "both.h5", np.zeros((N_ANGLES,) + FRAME, dtype=np.uint16),
           flats_after=True)
    loader = _load(tmp_path, "both")
    assert [name for name, _ in loader.flat_blocks()] == ["BEFORE", "AFTER"]

    flats = loader.read_flats(step=0)
    assert np.all(flats[:4] == 2)      # BEFORE, written as 2
    assert np.all(flats[4:] == 3)      # AFTER, written as 3


def test_the_split_index_is_the_real_block_boundary(tmp_path):
    _write(tmp_path / "both.h5", np.zeros((N_ANGLES,) + FRAME, dtype=np.uint16),
           flats_after=True)
    assert _load(tmp_path, "both").flat_split_index() == 4


def test_unequal_blocks_split_where_the_scan_paused(tmp_path):
    """The midpoint is not the boundary when the blocks differ in size."""
    path = tmp_path / "uneven.h5"
    _write(path, np.zeros((N_ANGLES,) + FRAME, dtype=np.uint16), n_flats=6)
    with h5py.File(path, "r+") as handle:
        handle[f"{SCANS}/FLAT_FIELD/AFTER/DATA"] = np.full(
            (2,) + FRAME, 3, dtype=np.uint16)
    loader = _load(tmp_path, "uneven")
    assert loader.flat_split_index() == 6                  # not 8 // 2
    assert loader.read_flats(step=0).shape[0] == 8


def test_a_before_only_scan_reports_one_flat_block(single_step):
    # The beamline takes flats after the scan only when there is time, so a
    # file may hold one block or two; the loader reports what is there rather
    # than assuming either.
    loader = _load(single_step, "scanC")
    assert loader.n_flat_blocks == 1
    # No after-block: the whole stack is the before-block, which tells the
    # preparer not to split rather than to cut a homogeneous set in half.
    assert loader.flat_split_index() == 4
    assert loader.read_flats(step=0).shape[0] == 4


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #

def test_energy_is_converted_from_kev(single_step):
    # Unconverted, 20.0 would give a phase 1000x wrong.
    metadata = _load(single_step, "scanC").metadata()
    assert metadata.energy_ev == 20000.0
    assert metadata.extra["raw_energy_kev"] == 20.0


def test_pixel_size_is_converted_from_micrometres(single_step):
    metadata = _load(single_step, "scanC").metadata()
    assert metadata.pixel_size_m == pytest.approx(3.6e-6)


def test_the_propagation_distance_is_left_unset(single_step):
    """The propagation distance is not recorded, so it is left unset; the
    stage-position difference is reported in `extra` only."""
    metadata = _load(single_step, "scanC").metadata()
    assert metadata.propagation_distance_m is None
    assert metadata.extra["stage_gap_m"] == pytest.approx(0.155)


def test_the_missing_distance_is_reported_for_the_config_to_supply(single_step):
    assert _load(single_step, "scanC").metadata().missing() == [
        "propagation_distance_m"]


def test_the_config_supplies_the_distance(single_step):
    from mobato.config import GeometryConfig
    metadata = _load(single_step, "scanC").metadata().overridden_by(
        GeometryConfig(propagation_distance_m=0.5))
    assert metadata.propagation_distance_m == 0.5
    assert metadata.missing() == []


def test_angles_are_read(single_step):
    metadata = _load(single_step, "scanC").metadata()
    assert metadata.angles.shape == (N_ANGLES,)
    assert metadata.max_angle_deg == pytest.approx(182.5)


def test_an_implausible_conversion_is_warned_about(tmp_path, caplog):
    """A format change in units must surface, not silently scale the phase."""
    _write(tmp_path / "odd.h5", np.zeros((N_ANGLES,) + FRAME, dtype=np.uint16))
    with h5py.File(tmp_path / "odd.h5", "r+") as handle:
        del handle["EXPERIMENT/INSTRUMENT/SOURCE/ENERGY"]
        handle["EXPERIMENT/INSTRUMENT/SOURCE/ENERGY"] = 20000.0   # already eV
    _load(tmp_path, "odd").metadata()
    assert "outside the plausible range" in caplog.text


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #

def test_discovery_strips_the_step_index(one_file_per_step):
    from mobato.loaders import get_loader_class
    assert get_loader_class("monash_mct").discover(one_file_per_step) == ["scanA"]


def test_discovery_of_a_single_file_scan(single_step):
    from mobato.loaders import get_loader_class
    assert get_loader_class("monash_mct").discover(single_step) == ["scanC"]
