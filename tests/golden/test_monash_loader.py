"""The Monash loader against the real CT_Test.h5."""

from __future__ import annotations

import numpy as np
import pytest

from tests.golden.conftest import MONASH_EXPECTED as E

pytestmark = pytest.mark.golden


def test_scan_shape(monash_loader):
    assert monash_loader.n_projections == E["n_projections"]
    assert monash_loader.frame_shape == E["frame_shape"]


def test_a_plain_ct_is_read_as_a_single_step(monash_loader):
    # SAMPLE/DATA is 3D here, so there is one modulator position. UMPA needs
    # at least two, which is a property of this file rather than the loader.
    assert monash_loader.n_steps == E["n_steps"]
    assert "single step" in monash_loader.describe()


def test_energy_is_converted_from_the_recorded_kev(monash_loader):
    metadata = monash_loader.metadata()
    assert metadata.extra["raw_energy_kev"] == 20.0
    assert metadata.energy_ev == E["energy_ev"]


def test_pixel_size_is_converted_from_the_recorded_micrometres(monash_loader):
    metadata = monash_loader.metadata()
    assert metadata.extra["raw_pixel_size_um"] == pytest.approx(3.6)
    assert metadata.pixel_size_m == pytest.approx(E["pixel_size_m"])


def test_pixel_size_matches_device_size_over_magnification(monash_loader):
    # 6.5 um / 1.806 = 3.6 um, so the recorded value is already effective.
    import h5py
    with h5py.File(monash_loader.files[0], "r") as handle:
        device = handle["EXPERIMENT/INSTRUMENT/DETECTOR/DEVICE_PIXEL_SIZE"][0]
        magnification = handle["EXPERIMENT/INSTRUMENT/DETECTOR/MAGNIFICATION"][()]
    assert monash_loader.metadata().pixel_size_m == pytest.approx(
        device / magnification * 1e-6, rel=1e-3)


def test_the_propagation_distance_is_left_to_the_config(monash_loader):
    # Not measured at this beamline. The stage gap is kept for reference, but
    # only geometry.propagation_distance_m makes the scan processable.
    metadata = monash_loader.metadata()
    assert metadata.propagation_distance_m is None
    assert metadata.extra["stage_gap_m"] == pytest.approx(E["stage_gap_m"])
    assert metadata.missing() == ["propagation_distance_m"]


def test_angles_span_the_scan_arc(monash_loader):
    angles = monash_loader.metadata().angles
    assert angles.shape == (E["n_projections"],)
    assert monash_loader.metadata().max_angle_deg == pytest.approx(
        E["max_angle_deg"], abs=1e-3)
    assert np.all(np.diff(angles) > 0)


def test_this_file_holds_a_before_block_only(monash_loader):
    # A property of this file, not of the format: the beamline also writes an
    # AFTER block when the scan leaves time for one.
    assert monash_loader.flat_blocks() == E["flat_blocks"]
    # No boundary inside the stack, so the preparer decomposes it as one
    # block rather than cutting a homogeneous set at its midpoint.
    assert monash_loader.flat_split_index() == E["flat_blocks"][0][1]


def test_reads_a_projection(monash_loader):
    projection = monash_loader.read_projection(0)
    assert projection.shape == (E["n_steps"],) + E["frame_shape"]
    assert projection.dtype == np.float32
    assert projection.max() > 0


def test_reads_flats_and_darks(monash_loader):
    assert monash_loader.read_flats(step=0).shape == (100,) + E["frame_shape"]
    assert monash_loader.read_darks().shape == (100,) + E["frame_shape"]


def test_flats_are_brighter_than_darks(monash_loader):
    # A sanity check that the two blocks were not swapped.
    assert monash_loader.read_flats(step=0)[0].mean() > \
        monash_loader.read_darks()[0].mean() * 3
