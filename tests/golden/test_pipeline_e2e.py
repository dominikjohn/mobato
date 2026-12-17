"""The whole chain on real data: raw frames in, signal channels on disk.

Deliberately a small crop of a real P07 scan. The point is not numerical
agreement with the legacy output - the fixture holds 3 flats where the scan
took 200, so no code could reproduce it - but that every stage runs, hands the
next one something of the right shape, and puts the result where the layout
says it goes.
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
from mobato.io import read_tiff
from mobato.pipeline import run_retrieval
from tests.golden.conftest import SCAN

pytestmark = pytest.mark.golden

# A small window of real detector. Only the left background strip (x 20:600 of
# the full frame) falls inside it, so this is genuinely a double-FOV case.
CROP = Region(y=(800, 820), x=(0, 160))
CROP_SHAPE = (20, 160)
# The reference UMPA trims nw + max_shift from each edge, twice, plus one.
RESULT_SHAPE = (9, 149)


def _config(tmp_path, raw_dir, **overrides) -> RunConfig:
    config = RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=raw_dir, name=SCAN,
                        options={"missing_ok": True}),
        prep=PrepConfig(
            clip=CROP,
            background=BackgroundAreas(fov_mode="double", y=(0, 20), left_x=(20, 150)),
            n_components=2),
        retrieval=RetrievalConfig(backend="umpa_reference", window=3, darkfield=False),
        output=OutputConfig(root=tmp_path),
        execution=ExecutionConfig(executor="serial", retries=0),
    )
    return config.replace(**overrides) if overrides else config


@pytest.fixture(scope="module")
def completed(tmp_path_factory, raw_dir):
    """Run the pipeline once; the assertions below inspect what it produced."""
    root = tmp_path_factory.mktemp("e2e")
    config = _config(root, raw_dir)
    report = run_retrieval(config, indices=[0, 1])
    return config, report, root


# --------------------------------------------------------------------------- #
# it runs
# --------------------------------------------------------------------------- #

def test_every_projection_succeeds(completed):
    _, report, _ = completed
    assert report.failed == []
    assert report.succeeded == 2
    assert report.ok


def test_all_backend_channels_are_written(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    for channel in ("dx", "dy", "T", "df", "f"):
        assert layout.path(channel, 0).exists(), channel


def test_attenuation_is_written_before_retrieval(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    assert layout.path("attenuation", 0).exists()


def test_bulky_channels_land_in_scratch(completed):
    _, _, root = completed
    assert (root / "scratch_cc" / SCAN).is_dir()
    assert list((root / "scratch_cc" / SCAN).rglob("dx_0000.tif"))


def test_results_directory_names_the_full_window(completed):
    config, _, root = completed
    assert config.results_subdir == "umpa_reference_w3"
    assert list((root / "processed" / SCAN).glob("umpa_reference_w3"))


# --------------------------------------------------------------------------- #
# the results are the right shape and physically plausible
# --------------------------------------------------------------------------- #

def test_crop_is_applied_to_the_attenuation(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    assert read_tiff(layout.path("attenuation", 0)).shape == CROP_SHAPE


def test_retrieved_channels_are_trimmed_by_the_window(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    for channel in ("dx", "dy", "T"):
        assert read_tiff(layout.path(channel, 0)).shape == RESULT_SHAPE, channel


def test_transmission_agrees_with_the_attenuation_image(completed):
    """Two independent paths to the same quantity.

    `attenuation` is mean(sample)/mean(reference) computed in prep; `T` is the
    amplitude UMPA fits. They are not identical, but a disagreement of more
    than a few percent means prep and retrieval are seeing different data.
    """
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    attenuation = read_tiff(layout.path("attenuation", 0))
    transmission = read_tiff(layout.path("T", 0))
    assert transmission.mean() == pytest.approx(attenuation.mean(), rel=0.05)


def test_displacements_are_subpixel_and_centred(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    for channel in ("dx", "dy"):
        shifts = read_tiff(layout.path(channel, 0))
        assert np.abs(shifts).max() < 5.0, channel      # within max_shift
        assert abs(float(shifts.mean())) < 1.0, channel


def test_darkfield_is_unity_when_disabled(completed):
    # With df off the model has beta = 0, so visibility K/(beta+K) is exactly 1.
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    assert np.allclose(read_tiff(layout.path("df", 0)), 1.0)


def test_outputs_contain_no_nans(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    for channel in ("dx", "dy", "T", "f", "attenuation"):
        assert np.isfinite(read_tiff(layout.path(channel, 0))).all(), channel


def test_projections_give_different_results(completed):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    assert not np.array_equal(read_tiff(layout.path("dx", 0)),
                              read_tiff(layout.path("dx", 1)))


# --------------------------------------------------------------------------- #
# resume
# --------------------------------------------------------------------------- #

def test_rerunning_skips_completed_work(completed, raw_dir):
    """The resume check: a re-run finishes a partial job, it does not redo it."""
    _, _, root = completed
    report = run_retrieval(_config(root, raw_dir), indices=[0, 1])
    assert report.skipped == 2
    assert report.succeeded == 0


def test_a_missing_channel_makes_a_projection_incomplete(completed, raw_dir):
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    layout.path("dx", 1).unlink()

    report = run_retrieval(_config(root, raw_dir), indices=[0, 1])
    assert report.skipped == 1
    assert report.succeeded == 1


# --------------------------------------------------------------------------- #
# phase integration, on the pipeline's own output
# --------------------------------------------------------------------------- #

def test_integration_runs_on_the_retrieved_dx_dy(completed, raw_dir):
    """The second stage, consuming what the first wrote."""
    from mobato.io import Layout
    from mobato.pipeline import run_integration

    config, _, root = completed
    report = run_integration(_config(root, raw_dir), indices=[0, 1])
    assert report.failed == []
    assert report.succeeded + report.skipped == 2

    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    phase = read_tiff(layout.path("Int_q", 0))
    assert phase.shape == RESULT_SHAPE
    assert np.isfinite(phase).all()


def test_integrated_phase_uses_the_legacy_filename(completed, raw_dir):
    from mobato.io import Layout
    from mobato.pipeline import run_integration

    config, _, root = completed
    run_integration(_config(root, raw_dir), indices=[0])
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    # The legacy pipeline writes Int_q/IP_0000.tif, and downstream scripts
    # look for exactly that.
    assert layout.path("Int_q", 0).name == "IP_0000.tif"
    assert layout.path("Int_q", 0).exists()


def test_integration_resumes(completed, raw_dir):
    from mobato.pipeline import run_integration
    _, _, root = completed
    run_integration(_config(root, raw_dir), indices=[0, 1])
    again = run_integration(_config(root, raw_dir), indices=[0, 1])
    assert again.skipped == 2 and again.succeeded == 0


def test_integration_without_dx_says_to_run_retrieval_first(tmp_path, raw_dir):
    from mobato.pipeline import run_integration
    with pytest.raises(FileNotFoundError, match="Run the retrieval stage first"):
        run_integration(_config(tmp_path, raw_dir), indices=[0])


# --------------------------------------------------------------------------- #
# the shared task database
# --------------------------------------------------------------------------- #

def test_a_run_records_its_work_in_the_task_database(completed):
    from mobato.execution import TaskDatabase
    config, _, root = completed
    from mobato.io import Layout
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)

    path = layout.run_dir() / "tasks" / "retrieve.db"
    assert path.exists()
    assert TaskDatabase(path).counts()["finished"] == 2


def test_deleting_an_output_requeues_it_despite_the_database(completed, raw_dir):
    """Disk decides what needs doing; the database only decides who does it.

    Without this, a result deleted by hand - because it was corrupt, say -
    would stay marked finished forever and never regenerate.
    """
    from mobato.execution import TaskDatabase
    from mobato.io import Layout

    config, _, root = completed
    layout = Layout(root=root, scan=SCAN, subdir=config.results_subdir)
    database = TaskDatabase(layout.run_dir() / "tasks" / "retrieve.db")

    layout.path("dx", 0).unlink()
    assert database.state(0) == "finished"      # database still thinks it is done

    report = run_retrieval(_config(root, raw_dir), indices=[0, 1])
    assert report.succeeded == 1
    assert layout.path("dx", 0).exists()
