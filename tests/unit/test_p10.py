"""The P10 Eiger loader: one HDF5 file per frame, grouped by modulator step."""

from __future__ import annotations

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

N_STEPS, N_FLATS, N_PROJ, FRAME = 3, 4, 6, (5, 7)
SCAN = "sample_a"


def _write(path, value):
    with h5py.File(path, "w") as handle:
        # The Eiger writes a single frame with a leading axis of 1.
        handle["entry/data/data"] = np.full((1,) + FRAME, value, dtype=np.uint32)


@pytest.fixture
def scan(tmp_path):
    """A scan of three groups, each [flats | projections | flats].

    Frame values encode where they came from, so a mis-sliced group is visible
    in the numbers rather than only in the shapes.
    """
    directory = tmp_path / SCAN
    directory.mkdir()
    for step in range(N_STEPS):
        frame = 1
        for _ in range(N_FLATS):                     # before-flats: 100 + step
            _write(directory / f"scan_{step + 1:05d}_data_{frame:06d}.h5",
                   100 + step)
            frame += 1
        for projection in range(N_PROJ):             # projections: 10 * p + step
            _write(directory / f"scan_{step + 1:05d}_data_{frame:06d}.h5",
                   10 * projection + step)
            frame += 1
        for _ in range(N_FLATS):                     # after-flats: 200 + step
            _write(directory / f"scan_{step + 1:05d}_data_{frame:06d}.h5",
                   200 + step)
            frame += 1
    return tmp_path


def _load(path, **options):
    from mobato.loaders import create_loader
    options.setdefault("flats", N_FLATS)
    options.setdefault("projections", N_PROJ)
    options.setdefault("min_group_files", 1)
    return create_loader("p10", path, SCAN, **options)


# --------------------------------------------------------------------------- #
# registration and discovery
# --------------------------------------------------------------------------- #

def test_registered_under_both_names():
    from mobato.loaders import available
    assert "p10" in available() and "p10_eiger" in available()


def test_discovery_finds_scan_directories(scan):
    from mobato.loaders import get_loader_class
    assert get_loader_class("p10").discover(scan) == [SCAN]


def test_discovery_ignores_directories_without_frame_files(tmp_path):
    from mobato.loaders import get_loader_class
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "log.h5").touch()
    assert get_loader_class("p10").discover(tmp_path) == []


# --------------------------------------------------------------------------- #
# the group structure
# --------------------------------------------------------------------------- #

def test_each_group_is_a_modulator_step(scan):
    loader = _load(scan)
    assert loader.n_steps == N_STEPS
    assert loader.n_projections == N_PROJ
    assert loader.frame_shape == FRAME


def test_frames_are_ordered_by_number_not_by_name(tmp_path):
    """Frame 10 must not sort between 1 and 2."""
    directory = tmp_path / SCAN
    directory.mkdir()
    for frame in range(1, 13):
        _write(directory / f"scan_00001_data_{frame:06d}.h5", frame)
    loader = _load(tmp_path, flats=1, projections=10)
    # Projection 8 is frame 10 (one leading flat), which sorts as "10" < "2".
    assert loader.read_projection(8)[0, 0, 0] == 10


def test_the_projection_block_sits_between_the_flat_blocks(scan):
    loader = _load(scan)
    # Projection 0 of step 0 was written as 10 * 0 + 0.
    assert loader.read_projection(0)[0, 0, 0] == 0
    assert loader.read_projection(3)[0, 0, 0] == 30
    # And each step differs by its index.
    assert list(loader.read_projection(1)[:, 0, 0]) == [10, 11, 12]


def test_flats_are_the_two_blocks_either_side(scan):
    flats = _load(scan).read_flats(step=0)
    assert flats.shape == (2 * N_FLATS,) + FRAME
    assert list(flats[:, 0, 0]) == [100] * N_FLATS + [200] * N_FLATS


def test_all_steps_of_flats_come_back_stacked(scan):
    assert _load(scan).read_flats().shape == (N_STEPS, 2 * N_FLATS) + FRAME


def test_the_flat_split_is_the_leading_block(scan):
    # Known by construction here, unlike DESY where it is read from the log.
    assert _load(scan).flat_split_index() == N_FLATS


def test_small_groups_are_not_modulator_steps(scan, caplog):
    """An alignment acquisition sharing the directory is not a step."""
    import logging
    caplog.set_level(logging.INFO)
    stray = scan / SCAN / "scan_00009_data_000001.h5"
    _write(stray, 0)
    loader = _load(scan, min_group_files=N_FLATS * 2 + N_PROJ)
    assert loader.n_steps == N_STEPS
    assert "below the" in caplog.text


def test_leading_groups_can_be_skipped(scan, caplog):
    """The legacy loader always dropped the first group, silently."""
    loader = _load(scan, skip_groups=1)
    assert loader.n_steps == N_STEPS - 1
    assert "skipping the first 1" in caplog.text
    # Step 0 is now what was step 1.
    assert loader.read_projection(0)[0, 0, 0] == 1


def test_nothing_is_skipped_by_default(scan):
    # Dropping a modulator step changes the physics; it must be asked for.
    assert _load(scan).n_steps == N_STEPS


# --------------------------------------------------------------------------- #
# what the files do not say
# --------------------------------------------------------------------------- #

def test_the_frame_counts_are_required(scan):
    """They are not guessable, and a wrong guess reads silently wrong data."""
    from mobato.loaders import create_loader
    with pytest.raises(ValueError, match="needs 'flats' and 'projections'"):
        create_loader("p10", scan, SCAN, min_group_files=1)


def test_the_error_says_how_many_files_a_group_holds(scan):
    from mobato.loaders import create_loader
    with pytest.raises(ValueError, match=f"{2 * N_FLATS + N_PROJ}"):
        create_loader("p10", scan, SCAN, min_group_files=1)


def test_counts_larger_than_the_group_are_refused(scan):
    with pytest.raises(ValueError, match="too few"):
        _load(scan, projections=100)


def test_a_count_mismatch_is_warned_about(scan, caplog):
    import logging
    caplog.set_level(logging.WARNING)
    _load(scan, flats=3)          # 2*3 + 6 = 12, but the groups hold 14
    assert "not the 12 that" in caplog.text


def test_the_geometry_must_come_from_the_config(scan):
    """These files carry frames and nothing else."""
    metadata = _load(scan).metadata()
    assert metadata.missing() == ["energy_ev", "pixel_size_m",
                                  "propagation_distance_m"]
    assert "set geometry in the config" in metadata.source


def test_the_config_supplies_the_geometry(scan):
    from mobato.config import GeometryConfig
    metadata = _load(scan).metadata().overridden_by(GeometryConfig(
        energy_ev=10000, pixel_size_m=3.83e-6, propagation_distance_m=0.247))
    assert metadata.missing() == []


def test_angles_are_built_from_the_config(scan):
    """The scan records no rotation at all, so the config states it."""
    from mobato.config import GeometryConfig
    metadata = _load(scan).metadata().overridden_by(
        GeometryConfig(max_angle_deg=360, n_projections=N_PROJ))
    assert metadata.angles is not None
    assert len(metadata.angles) == N_PROJ
    # linspace with the endpoint, as the legacy P10 script uses.
    assert metadata.angles[0] == 0 and metadata.angles[-1] == 360


def test_recorded_angles_are_not_replaced_by_the_config():
    from mobato.config import GeometryConfig
    from mobato.loaders import ScanMetadata
    recorded = np.array([0.0, 1.0, 2.0])
    metadata = ScanMetadata(angles=recorded).overridden_by(
        GeometryConfig(max_angle_deg=360, n_projections=10))
    assert np.array_equal(metadata.angles, recorded)


# --------------------------------------------------------------------------- #
# the detector
# --------------------------------------------------------------------------- #

def test_the_eiger_has_no_dark_current(scan):
    darks = _load(scan).read_darks()
    assert darks.shape == (1,) + FRAME
    assert not darks.any()


def test_frames_come_back_as_float32(scan):
    assert _load(scan).read_projection(0).dtype == np.float32


def test_a_step_subset_can_be_read(scan):
    assert _load(scan).read_projection(0, steps=[0, 2]).shape[0] == 2


def test_an_out_of_range_projection_is_an_index_error(scan):
    with pytest.raises(IndexError, match="out of range"):
        _load(scan).read_projection(N_PROJ)


def test_a_missing_scan_directory_says_so(tmp_path):
    from mobato.loaders import create_loader
    with pytest.raises(FileNotFoundError, match="no scan directory"):
        create_loader("p10", tmp_path, "absent", flats=1, projections=1)


def test_a_directory_without_groups_says_what_is_expected(tmp_path):
    from mobato.loaders import create_loader
    (tmp_path / SCAN).mkdir()
    with pytest.raises(FileNotFoundError, match="_data_"):
        create_loader("p10", tmp_path, SCAN, flats=1, projections=1)


def test_a_file_without_the_dataset_says_so(scan):
    loader = _load(scan)
    path = loader.groups[0][0]
    with h5py.File(path, "w") as handle:
        handle["something/else"] = np.zeros((1, 2))
    with pytest.raises(KeyError, match="entry/data/data"):
        loader.read_flats(step=0)


def test_describe_names_the_frame_layout(scan):
    description = _load(scan).describe()
    assert f"{N_PROJ} projections x {N_STEPS} steps" in description
    assert f"{N_FLATS} flats" in description
