"""Beamtime discovery and per-scan processing status."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.io import Layout, TiffWriter
from mobato.status import (
    STAGE_SYMBOLS,
    beamtime_status,
    discover_scans,
    format_table,
    scan_status,
)

SUBDIR = "umpa_w3"


@pytest.fixture
def beamtime(tmp_path):
    (tmp_path / "raw").mkdir()
    return tmp_path


def _write(beamtime, scan, channel, count):
    layout = Layout(root=beamtime, scan=scan, subdir=SUBDIR)
    writer = TiffWriter(layout, clip={})
    for index in range(count):
        writer.write(channel, index, np.ones((4, 4), dtype=np.float32))


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #

def test_an_untouched_scan_is_raw(beamtime):
    assert scan_status(beamtime, "s", SUBDIR).stage == "raw"


def test_dx_marks_a_scan_retrieved(beamtime):
    _write(beamtime, "s", "dx", 3)
    assert scan_status(beamtime, "s", SUBDIR).stage == "retrieved"


def test_stitched_projections_mark_it_stitched(beamtime):
    _write(beamtime, "s", "dx", 3)
    _write(beamtime, "s", "dx_stitched", 2)
    assert scan_status(beamtime, "s", SUBDIR).stage == "stitched"


def test_integrated_phase_marks_it_integrated(beamtime):
    _write(beamtime, "s", "dx", 3)
    _write(beamtime, "s", "Int_q", 3)
    assert scan_status(beamtime, "s", SUBDIR).stage == "integrated"


def test_a_volume_marks_it_reconstructed(beamtime):
    _write(beamtime, "s", "dx", 3)
    _write(beamtime, "s", "Int_q", 3)
    _write(beamtime, "s", "reco", 5)
    assert scan_status(beamtime, "s", SUBDIR).stage == "reconstructed"


def test_the_furthest_stage_reached_wins(beamtime):
    # A scan can be partway through several stages; report the furthest.
    _write(beamtime, "s", "dx", 1)
    _write(beamtime, "s", "reco", 1)
    assert scan_status(beamtime, "s", SUBDIR).stage == "reconstructed"


def test_every_stage_has_a_symbol():
    from mobato.status import STAGE_MARKERS
    for stage, _ in STAGE_MARKERS:
        assert stage in STAGE_SYMBOLS
    assert "raw" in STAGE_SYMBOLS


# --------------------------------------------------------------------------- #
# counts
# --------------------------------------------------------------------------- #

def test_counts_report_what_is_present(beamtime):
    _write(beamtime, "s", "dx", 7)
    status = scan_status(beamtime, "s", SUBDIR, n_projections=10)
    counts = {c.channel: c for c in status.counts}
    assert counts["dx"].present == 7
    assert counts["dx"].expected == 10
    assert not counts["dx"].complete


def test_a_complete_channel_is_marked_complete(beamtime):
    _write(beamtime, "s", "dx", 10)
    counts = {c.channel: c for c in
              scan_status(beamtime, "s", SUBDIR, n_projections=10).counts}
    assert counts["dx"].complete


def test_progress_is_a_fraction(beamtime):
    _write(beamtime, "s", "dx", 5)
    assert scan_status(beamtime, "s", SUBDIR, n_projections=10).progress == 0.5


def test_progress_without_a_total_is_zero(beamtime):
    _write(beamtime, "s", "dx", 5)
    assert scan_status(beamtime, "s", SUBDIR).progress == 0.0


def test_counts_render_with_and_without_a_total(beamtime):
    _write(beamtime, "s", "dx", 3)
    with_total = scan_status(beamtime, "s", SUBDIR, n_projections=10)
    assert "dx 3/10" in with_total.describe()
    without = scan_status(beamtime, "s", SUBDIR)
    assert "dx 3" in without.describe()


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #

def test_discovers_conventional_scans(beamtime):
    for step in range(3):
        (beamtime / "raw" / f"tumour_a_dpc_{step:03d}").mkdir()
        (beamtime / "raw" / f"tumour_b_DPC_{step:03d}").mkdir()
    found = dict(discover_scans(beamtime / "raw"))
    assert set(found) == {"tumour_a", "tumour_b"}
    assert found["tumour_a"] == "desy_dpc"


def test_discovery_ignores_unrelated_folders(beamtime):
    (beamtime / "raw" / "notes").mkdir()
    (beamtime / "raw" / "scan_a_dpc_000").mkdir()
    assert [name for name, _ in discover_scans(beamtime / "raw")] == ["scan_a"]


def test_discovery_of_a_missing_directory_is_empty(tmp_path):
    assert discover_scans(tmp_path / "nope") == []


def test_a_scan_is_claimed_by_one_loader_only(beamtime):
    # desy_dpc is registered under three names; the scan must appear once.
    (beamtime / "raw" / "scan_a_dpc_000").mkdir()
    found = discover_scans(beamtime / "raw")
    assert len(found) == 1


# --------------------------------------------------------------------------- #
# the whole beamtime
# --------------------------------------------------------------------------- #

def test_beamtime_status_covers_every_scan(beamtime):
    for scan in ("alpha", "beta"):
        for step in range(2):
            (beamtime / "raw" / f"{scan}_dpc_{step:03d}").mkdir()
    _write(beamtime, "alpha", "Int_q", 4)

    statuses = {s.name: s for s in beamtime_status(beamtime, subdir=SUBDIR)}
    assert set(statuses) == {"alpha", "beta"}
    assert statuses["alpha"].stage == "integrated"
    assert statuses["beta"].stage == "raw"


def test_a_scan_that_cannot_be_opened_is_still_listed(beamtime):
    # A scan still being written has no nexus yet; it must not vanish.
    (beamtime / "raw" / "partial_dpc_000").mkdir()
    statuses = beamtime_status(beamtime, subdir=SUBDIR, open_scans=True)
    assert [s.name for s in statuses] == ["partial"]
    assert statuses[0].note and "could not open" in statuses[0].note


def test_beamtime_accepts_the_raw_directory_directly(beamtime):
    (beamtime / "raw" / "scan_a_dpc_000").mkdir()
    assert beamtime_status(beamtime / "raw", subdir=SUBDIR)[0].name == "scan_a"


def test_table_lists_the_legend(beamtime):
    (beamtime / "raw" / "scan_a_dpc_000").mkdir()
    table = format_table(beamtime_status(beamtime, subdir=SUBDIR))
    assert "scan_a" in table and "reconstructed" in table


def test_empty_table_says_so():
    assert "No scans" in format_table([])


def test_status_serialises_for_the_json_listing(beamtime):
    import json

    for step in range(2):
        (beamtime / "raw" / f"alpha_dpc_{step:03d}").mkdir()
    _write(beamtime, "alpha", "Int_q", 4)

    (status,) = beamtime_status(beamtime, subdir=SUBDIR)
    data = json.loads(json.dumps(status.to_dict()))
    assert data["name"] == "alpha"
    assert data["stage"] == "integrated"
    assert data["counts"]["Int_q"]["present"] == 4


def test_last_activity_reads_folders_and_nexus_files_not_frames(tmp_path):
    import os
    import time

    from mobato.status import last_activity
    folder = tmp_path / "s_DPC_000"
    folder.mkdir()
    frame = folder / "s_DPC_000_000001_img.tif"
    nexus = folder / "s_DPC_000_nexus.h5"
    sub = folder / "tiff0000"
    for path in (frame, nexus):
        path.write_bytes(b"")
    sub.mkdir()
    old = time.time() - 3600
    for path in (frame, nexus, sub, folder):
        os.utime(path, (old, old))
    os.utime(frame, None)       # a frame alone does not count
    assert last_activity([folder]) == pytest.approx(old)
    os.utime(nexus, None)       # a NeXus file written in place does
    assert time.time() - last_activity([folder]) < 60
    assert last_activity([tmp_path / "missing"]) is None
    assert last_activity([]) is None
