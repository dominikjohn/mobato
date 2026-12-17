"""Reading the P05/P07 scan log, and what it does when the log is wrong."""

from __future__ import annotations

import logging

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from mobato.loaders.builtin.desy_nexus import KEY_DARK, NexusError, read_scan_log


def _write(path, *, n_files, n_keys=None, n_times=None, s_rot=None, n_darks=2):
    """A minimal scan log, with each array's length controllable."""
    n_keys = n_files if n_keys is None else n_keys
    n_times = n_files if n_times is None else n_times

    keys = np.zeros(n_keys, dtype=int)
    keys[:n_darks] = KEY_DARK

    with h5py.File(path, "w") as handle:
        data = handle.create_group("entry/scan/data")
        image_file = data.create_group("image_file")
        image_file["value"] = np.array([f"f{i:04d}.tif" for i in range(n_files)],
                                       dtype="S16")
        image_file["time"] = np.arange(n_times, dtype=np.int64)
        data.create_group("image_key")["value"] = keys
        if s_rot is not None:
            data.create_group("s_rot")["value"] = np.asarray(s_rot, dtype=float)
    return path


def test_a_consistent_log_reads(tmp_path):
    path = _write(tmp_path / "ok.h5", n_files=10, s_rot=np.linspace(0, 180, 10))
    log = read_scan_log(path)

    assert log.filenames.size == 10
    assert log.rotation[-1] == pytest.approx(180.0)


def test_angles_recorded_only_for_non_dark_frames(tmp_path):
    """What older P07 files do, and the reason the fallback exists."""
    path = _write(tmp_path / "nodark.h5", n_files=10, n_darks=2,
                  s_rot=np.linspace(0, 180, 8))
    log = read_scan_log(path)

    assert log.rotation[:2] == pytest.approx([0.0, 0.0])      # darks, unset
    assert log.rotation[2] == pytest.approx(0.0)
    assert log.rotation[-1] == pytest.approx(180.0)


def test_a_log_with_more_keys_than_files_says_so(tmp_path):
    """Mismatched frame-table lengths raise an error naming the scan log,
    before any indexing."""
    path = _write(tmp_path / "ragged.h5", n_files=10, n_keys=12, n_times=10,
                  s_rot=np.linspace(0, 180, 10))

    with pytest.raises(NexusError, match="scan log is inconsistent"):
        read_scan_log(path)


def test_the_inconsistency_message_suggests_the_usual_cause(tmp_path):
    path = _write(tmp_path / "ragged2.h5", n_files=10, n_keys=12, n_times=10)

    with pytest.raises(NexusError, match="aborted"):
        read_scan_log(path)


def test_angles_that_fit_neither_shape_are_ignored_not_guessed(tmp_path, caplog):
    """Which frames they belong to would be a guess, and a wrong guess
    misattributes every angle in the scan - silently."""
    path = _write(tmp_path / "odd.h5", n_files=10, n_darks=2,
                  s_rot=np.linspace(0, 180, 5))

    with caplog.at_level(logging.WARNING):
        log = read_scan_log(path)

    assert np.all(log.rotation == 0.0)
    assert "cannot be matched to frames" in caplog.text
    assert "geometry.max_angle_deg" in caplog.text


def test_a_log_with_no_angles_at_all_is_not_an_error(tmp_path):
    path = _write(tmp_path / "noangles.h5", n_files=10)
    assert np.all(read_scan_log(path).rotation == 0.0)
