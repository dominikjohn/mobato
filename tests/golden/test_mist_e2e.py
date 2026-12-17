"""MIST on real P07 data, and beside UMPA on the same scan.

The same small crop the UMPA end-to-end test uses, so the two runs are
directly comparable. Nothing here checks the physics - the fixture holds 3
flats where the scan took 200 - only that real frames go in, five channels
come out, and the two backends coexist instead of overwriting each other.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobato.config import (
    BackgroundAreas,
    ExecutionConfig,
    OutputConfig,
    PrepConfig,
    Region,
    RetrievalConfig,
    RunConfig,
    ScanConfig,
)
from mobato.io import Layout, read_tiff
from mobato.pipeline import run_retrieval
from tests.golden.conftest import SCAN

pytestmark = pytest.mark.golden

CROP = Region(y=(800, 820), x=(0, 160))
CROP_SHAPE = (20, 160)

#: MIST needs the delta/beta ratio; roughly soft tissue at this energy. The
#: value scales the phase, not the dark-field's structure.
GAMMA = 1500.0


def _config(root, raw_dir, backend, **retrieval) -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=raw_dir, name=SCAN,
                        options={"missing_ok": True}),
        prep=PrepConfig(
            clip=CROP,
            background=BackgroundAreas(fov_mode="double", y=(0, 20), left_x=(20, 150)),
            n_components=2),
        retrieval=RetrievalConfig(backend=backend, **retrieval),
        output=OutputConfig(root=root),
        execution=ExecutionConfig(executor="serial", retries=0),
    )


@pytest.fixture(scope="module")
def completed(tmp_path_factory, raw_dir):
    """One MIST run over two projections of the real scan."""
    root = tmp_path_factory.mktemp("mist")
    config = _config(root, raw_dir, "mist_evolving", params={"gamma": GAMMA})
    report = run_retrieval(config, indices=[0, 1])
    return config, report, root


def _layout(config, root):
    return Layout(root=root, scan=SCAN, subdir=config.results_subdir)


# --------------------------------------------------------------------------- #
# it runs on real frames
# --------------------------------------------------------------------------- #

def test_every_projection_succeeds(completed):
    _, report, _ = completed
    assert report.failed == []
    assert report.succeeded == 2


def test_all_five_channels_are_written(completed):
    config, _, root = completed
    layout = _layout(config, root)
    for channel in ("df", "df_pos", "df_neg", "T", "phase"):
        assert layout.path(channel, 0).exists(), channel


def test_the_channels_keep_the_full_crop(completed):
    """Unlike UMPA, MIST trims nothing: it is a per-pixel solve, not a window."""
    config, _, root = completed
    layout = _layout(config, root)
    for channel in ("df", "df_pos", "df_neg", "T", "phase"):
        assert read_tiff(layout.path(channel, 0)).shape == CROP_SHAPE, channel


def test_outputs_are_finite(completed):
    config, _, root = completed
    layout = _layout(config, root)
    for channel in ("df", "df_pos", "df_neg", "T", "phase"):
        assert np.isfinite(read_tiff(layout.path(channel, 0))).all(), channel


def test_the_two_dark_field_parts_are_positive(completed):
    config, _, root = completed
    layout = _layout(config, root)
    assert (read_tiff(layout.path("df_pos", 0)) >= 0).all()
    assert (read_tiff(layout.path("df_neg", 0)) >= 0).all()


def test_projections_give_different_results(completed):
    config, _, root = completed
    layout = _layout(config, root)
    assert not np.array_equal(read_tiff(layout.path("df", 0)),
                              read_tiff(layout.path("df", 1)))


def test_the_attenuation_image_is_still_written(completed):
    # Written by prep before any backend runs, so it is the same diagnostic
    # whichever backend produced the rest.
    config, _, root = completed
    assert _layout(config, root).path("attenuation", 0).exists()


def test_rerunning_skips_completed_work(completed, raw_dir):
    _, _, root = completed
    report = run_retrieval(
        _config(root, raw_dir, "mist_evolving", params={"gamma": GAMMA}),
        indices=[0, 1])
    assert report.skipped == 2 and report.succeeded == 0


# --------------------------------------------------------------------------- #
# beside UMPA, and beside itself
# --------------------------------------------------------------------------- #

def test_umpa_and_mist_results_sit_side_by_side(completed, raw_dir):
    """The point of the exercise: both sets of channels, one scan."""
    config, _, root = completed
    umpa = _config(root, raw_dir, "umpa_reference", window=3, darkfield=False)
    report = run_retrieval(umpa, indices=[0])
    assert report.succeeded == 1

    processed = root / "processed" / SCAN
    assert (processed / "mist_evolving").is_dir()
    assert (processed / "umpa_reference_w3").is_dir()
    # MIST's dark-field and UMPA's transmission, from the same projection.
    assert _layout(config, root).path("df_pos", 0).exists()
    assert _layout(umpa, root).path("T", 0).exists()


def test_the_two_perspectives_do_not_overwrite_each_other(completed, raw_dir):
    config, _, root = completed
    devolving = _config(root, raw_dir, "mist_devolving", params={"gamma": GAMMA})
    assert run_retrieval(devolving, indices=[0]).succeeded == 1

    evolving_df = read_tiff(_layout(config, root).path("df", 0))
    devolving_df = read_tiff(_layout(devolving, root).path("df", 0))
    assert devolving.results_subdir != config.results_subdir
    # Two perspectives on the same data: related, not identical.
    assert not np.array_equal(evolving_df, devolving_df)


def test_a_mist_scan_is_reported_as_retrieved(completed):
    """It writes no dx, so the status marker has to know about df."""
    from mobato.status import scan_status
    config, _, root = completed
    status = scan_status(root, SCAN, config.results_subdir, n_projections=2)
    assert status.stage == "retrieved"
    assert status.progress == 1.0


# --------------------------------------------------------------------------- #
# what it refuses to guess
# --------------------------------------------------------------------------- #

def test_a_missing_gamma_fails_before_any_work_is_done(tmp_path, raw_dir):
    config = _config(tmp_path, raw_dir, "mist_evolving")
    report = run_retrieval(config, indices=[0])
    assert report.succeeded == 0
    assert "delta/beta" in report.failed[0][1]
