"""The interlaced loader: one folder, the modulator cycling frame by frame."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("tifffile")

PERIOD = 4
N_PROJECTION_GROUPS = 5
FLAT_CYCLE = 2
FRAME = (6, 8)


@pytest.fixture
def interlaced_scan(tmp_path):
    """A synthetic interlaced scan: one folder, one nexus, everything in it.

    Each frame's pixel value encodes its position in the sequence, so the
    tests can see exactly which frames were grouped together.
    """
    import h5py
    import tifffile

    raw = tmp_path / "raw"
    folder = raw / "scan01"
    folder.mkdir(parents=True)

    names, keys, angles = [], [], []

    # Darks first, then flats (2 full cycles worth), then the projections.
    for i in range(3):
        names.append(f"scan01_{i:05d}_dar.tif")
        keys.append(2)
        angles.append(0.0)

    n_flats = PERIOD * FLAT_CYCLE * 3        # 3 frames per group
    for i in range(n_flats):
        names.append(f"scan01_{100 + i:05d}_ref.tif")
        keys.append(1)
        angles.append(0.0)

    for group in range(N_PROJECTION_GROUPS):
        for step in range(PERIOD):
            names.append(f"scan01_{1000 + group * PERIOD + step:05d}_img.tif")
            keys.append(0)
            # The stage keeps turning within a group: a small spread.
            angles.append(group * 10.0 + step * 0.05)

    for position, name in enumerate(names):
        tifffile.imwrite(str(folder / name),
                         np.full(FRAME, float(position), dtype=np.float32))

    with h5py.File(folder / "scan01_nexus.h5", "w") as handle:
        handle["entry/scan/data/image_file/value"] = np.array(
            names, dtype=h5py.string_dtype())
        handle["entry/scan/data/image_key/value"] = np.array(keys, dtype=int)
        handle["entry/scan/data/image_file/time"] = np.arange(
            len(names), dtype=np.int64) * 1000
        handle["entry/scan/data/s_rot/value"] = np.array(angles, dtype=float)
        # 100 mA plus 1 mA per frame, so a frame's current encodes its position.
        handle["entry/hardware/beam_current/current/time"] = np.arange(
            len(names), dtype=float) * 1000
        handle["entry/hardware/beam_current/current/value"] = 100.0 + np.arange(
            len(names), dtype=float)
        handle["entry/scan/setup/p07_energy"] = np.array([37500.0])
        handle["entry/scan/setup/o_ccd_dist"] = np.array([700.0])
        handle["entry/hardware/camera/pixelsize"] = np.array([0.0069])
        handle["entry/hardware/camera/magnification"] = np.array([5.0])
        handle["entry/hardware/camera/exptime"] = np.array([65.0])
        handle["entry/beamline/experiment"] = np.array(
            ["microtomography"], dtype=h5py.string_dtype())
    return raw


@pytest.fixture
def loader(interlaced_scan):
    from mobato.loaders import create_loader
    return create_loader("desy_interlaced", interlaced_scan, "scan01",
                         period=PERIOD, flat_cycle=FLAT_CYCLE)


# --------------------------------------------------------------------------- #
# grouping
# --------------------------------------------------------------------------- #

def test_registered():
    from mobato.loaders import available
    assert "desy_interlaced" in available()


def test_frames_group_into_projections(loader):
    assert loader.n_projections == N_PROJECTION_GROUPS
    assert loader.n_steps == PERIOD


def test_a_projection_is_a_contiguous_block_of_frames(loader):
    """Projection i is frames [i*period, (i+1)*period), in order."""
    first = loader.read_projection(0)
    second = loader.read_projection(1)
    assert first.shape == (PERIOD,) + FRAME

    # Pixel values encode sequence position, so the block is visible directly.
    starts = [float(first[s][0, 0]) for s in range(PERIOD)]
    assert starts == [starts[0] + s for s in range(PERIOD)]
    assert float(second[0][0, 0]) == starts[0] + PERIOD


def test_step_subset(loader):
    assert loader.read_projection(0, steps=[0, 2]).shape[0] == 2


def test_period_is_required():
    from mobato.loaders import get_loader_class
    with pytest.raises(TypeError):
        get_loader_class("desy_interlaced")("path", "scan")


def test_a_nonsense_period_is_refused(interlaced_scan):
    from mobato.loaders import create_loader
    with pytest.raises(ValueError, match="period must be at least 2"):
        create_loader("desy_interlaced", interlaced_scan, "scan01", period=1)


def test_a_period_that_does_not_divide_is_warned_about(interlaced_scan, caplog):
    # The first sign a period is simply wrong.
    from mobato.loaders import create_loader
    create_loader("desy_interlaced", interlaced_scan, "scan01", period=3,
                  flat_cycle=1)
    assert "do not divide evenly" in caplog.text


def test_step_folders_with_frames_in_them_are_not_interlaced_scans(tmp_path):
    # P05 2025 beamtimes write stepped scans with the frames directly in each
    # <scan>_DPC_NNN folder; those steps belong to desy_dpc.
    from mobato.loaders import get_loader_class
    from mobato.status import discover_scans
    raw = tmp_path / "raw"
    for step in range(3):
        folder = raw / f"P04riS1_a_DPC_{step:03d}"
        folder.mkdir(parents=True)
        (folder / f"{folder.name}_nexus.h5").write_bytes(b"")
        (folder / f"{folder.name}_000000_img.tif").write_bytes(b"")
    interlaced = raw / "scan01"
    interlaced.mkdir()
    (interlaced / "scan01_nexus.h5").write_bytes(b"")
    (interlaced / "scan01_000000_img.tif").write_bytes(b"")
    assert get_loader_class("desy_interlaced").discover(raw) == ["scan01"]
    assert discover_scans(raw) == [("P04riS1_a", "desy_dpc"),
                                   ("scan01", "desy_interlaced")]


def test_a_conventional_scan_folder_is_diagnosed(tmp_path):
    from mobato.loaders import create_loader
    (tmp_path / "raw").mkdir()
    with pytest.raises(FileNotFoundError, match="desy_dpc"):
        create_loader("desy_interlaced", tmp_path / "raw", "scan01", period=4)


# --------------------------------------------------------------------------- #
# the alternating flat sets
# --------------------------------------------------------------------------- #

def test_flat_groups_cover_both_sweep_directions(loader):
    assert loader.n_flat_groups == PERIOD * FLAT_CYCLE


def test_even_and_odd_projections_use_different_flat_sets(loader):
    """The modulator sweeps forward and back, so the sets alternate.

    This reproduces the legacy `flats[0:steps]` / `flats[steps:2*steps]` split.
    """
    even = list(loader.flat_steps_for(0))
    odd = list(loader.flat_steps_for(1))
    assert even == list(range(0, PERIOD))
    assert odd == list(range(PERIOD, 2 * PERIOD))
    assert list(loader.flat_steps_for(2)) == even       # cycles back


def test_one_flat_group_per_frame_of_a_projection(loader):
    assert len(list(loader.flat_steps_for(0))) == loader.n_steps


def test_flat_cycle_one_uses_the_same_set_throughout(interlaced_scan):
    from mobato.loaders import create_loader
    single = create_loader("desy_interlaced", interlaced_scan, "scan01",
                           period=PERIOD, flat_cycle=1)
    assert single.n_flat_groups == PERIOD
    assert list(single.flat_steps_for(0)) == list(single.flat_steps_for(1))


def test_flats_are_grouped_by_position_in_the_cycle(loader):
    flats = loader.read_flats()
    assert flats.shape == (PERIOD * FLAT_CYCLE, 3) + FRAME
    # Group g holds frames g, g+8, g+16 of the flat sequence.
    group0 = flats[0][:, 0, 0]
    assert np.allclose(np.diff(group0), PERIOD * FLAT_CYCLE)


def test_a_single_flat_group(loader):
    assert loader.read_flats(step=3).shape == (3,) + FRAME


def test_out_of_range_flat_group_is_reported(loader):
    with pytest.raises(IndexError, match="out of range"):
        loader.read_flats(step=99)


def test_flats_that_do_not_cover_every_group_are_diagnosed(interlaced_scan):
    # 24 flats cannot fill period 5 x cycle 2 = 10 groups evenly.
    from mobato.loaders import create_loader
    wrong = create_loader("desy_interlaced", interlaced_scan, "scan01",
                          period=7, flat_cycle=2)
    with pytest.raises(ValueError, match="differing numbers of frames|no frames"):
        wrong.read_flats()


# --------------------------------------------------------------------------- #
# angles and metadata
# --------------------------------------------------------------------------- #

def test_angle_is_the_group_mean(loader):
    angles = loader.metadata().angles
    assert angles.shape == (N_PROJECTION_GROUPS,)
    # Group 0 spans 0.00, 0.05, 0.10, 0.15 - mean 0.075.
    assert angles[0] == pytest.approx(0.075)
    assert angles[1] == pytest.approx(10.075)


def test_a_wide_angular_spread_is_warned_about(interlaced_scan, caplog):
    from mobato.loaders import create_loader
    # Period 8 spans two of the fixture's 10-degree groups, a huge spread.
    wide = create_loader("desy_interlaced", interlaced_scan, "scan01",
                         period=8, flat_cycle=1)
    wide.metadata()
    assert "treated as a single angle" in caplog.text


def test_metadata_comes_from_the_single_nexus(loader):
    metadata = loader.metadata()
    assert metadata.energy_ev == 37500.0
    assert metadata.propagation_distance_m == pytest.approx(0.7)
    assert metadata.source == "nexus:p05p07-current"


def test_darks_are_read(loader):
    assert loader.read_darks().shape == (3,) + FRAME


def test_corrections_cover_every_step(loader):
    assert loader.corrections(0).intensity_scale.shape == (PERIOD,)


def test_each_flat_is_scaled_by_the_current_at_its_own_time(loader):
    """Pixel value and current both encode the frame position, so the scale
    must be 100 / (100 + value) for each flat, in `read_flats` order."""
    for group in (0, PERIOD + 1):
        flats = loader.read_flats(group)
        scale = loader.flat_intensity_scale(group)
        assert np.allclose(scale, 100.0 / (100.0 + flats[:, 0, 0]))


def test_describe_mentions_the_interlacing(loader):
    assert "interlaced steps" in loader.describe()
