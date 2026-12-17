"""Binning as a stage: smaller copies beside the originals."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.config import (
    BinConfig,
    ConfigError,
    ExecutionConfig,
    OutputConfig,
    RetrievalConfig,
    RunConfig,
    ScanConfig,
)
from mobato.io import Layout, read_tiff
from mobato.io.writers import TiffWriter
from mobato.pipeline.binning import (
    bin_image,
    bin_volume,
    binned_subdir,
    present_channels,
    run_binning,
)

SCAN = "scan_a"


@pytest.fixture
def processed(tmp_path):
    """A results directory holding two channels, an attenuation and a volume."""
    layout = Layout(root=tmp_path, scan=SCAN, subdir="umpa_w3")
    writer = TiffWriter(layout, clip={})
    for index in range(4):
        writer.write("T", index, np.full((8, 12), float(index + 1)))
        writer.write("dx", index, np.full((8, 12), -float(index)))
        writer.write("attenuation", index, np.full((8, 12), 0.5))
    for index in range(5):
        writer.write("reco", index, np.full((8, 12), float(index)))
    return tmp_path


def _config(root, **binning) -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=root / "raw", name=SCAN),
        retrieval=RetrievalConfig(backend="umpa", window=3),
        bin=BinConfig(**binning),
        output=OutputConfig(root=root),
        execution=ExecutionConfig(executor="serial", retries=0))


def _layout(root, subdir):
    return Layout(root=root, scan=SCAN, subdir=subdir)


# --------------------------------------------------------------------------- #
# the arithmetic
# --------------------------------------------------------------------------- #

def test_binning_averages_blocks():
    image = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert bin_image(image, 2) == pytest.approx(2.5)


def test_binning_by_one_is_the_identity():
    image = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(bin_image(image, 1), image)


def test_a_partial_block_is_trimmed_from_the_top_and_left():
    # As Utils.bin_image does, so the binned frame stays aligned with the
    # rotation axis at the other edge.
    image = np.arange(25.0).reshape(5, 5)
    assert bin_image(image, 2).shape == (2, 2)
    assert bin_image(image, 2)[0, 0] == pytest.approx(np.mean([6, 7, 11, 12]))


def test_summing_is_available_for_counts():
    image = np.ones((4, 4))
    assert bin_image(image, 2, "sum")[0, 0] == 4.0


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="mean.*sum"):
        bin_image(np.ones((4, 4)), 2, "median")


def test_a_volume_is_binned_in_three_dimensions():
    """A tomogram binned only in-plane would stop having cubic voxels."""
    block = np.stack([np.full((4, 4), 1.0), np.full((4, 4), 3.0)])
    binned = bin_volume(block, 2)
    assert binned.shape == (2, 2)          # the slice axis is gone
    assert binned[0, 0] == pytest.approx(2.0)


def test_a_short_final_block_is_kept():
    # Dropping it would silently lose the last slice of a volume whose slice
    # count is not a multiple of the factor.
    block = np.full((1, 4, 4), 5.0)
    assert bin_volume(block, 2)[0, 0] == pytest.approx(5.0)


# --------------------------------------------------------------------------- #
# where the output goes
# --------------------------------------------------------------------------- #

def test_binned_output_is_a_sibling_directory():
    assert binned_subdir("umpa_w3", 2) == "umpa_w3_bin2"
    assert binned_subdir("mist_evolving", 4) == "mist_evolving_bin4"


def test_the_originals_are_left_alone(processed):
    run_binning(_config(processed, projections=2))
    original = _layout(processed, "umpa_w3")
    assert read_tiff(original.path("T", 0)).shape == (8, 12)


def test_projections_are_binned(processed):
    run_binning(_config(processed, projections=2))
    binned = _layout(processed, "umpa_w3_bin2")
    assert read_tiff(binned.path("T", 0)).shape == (4, 6)
    assert read_tiff(binned.path("dx", 3)) == pytest.approx(-3.0)


def test_every_channel_present_is_binned_by_default(processed):
    """One config serves UMPA, MIST and a stitched result alike."""
    run_binning(_config(processed, projections=2))
    binned = _layout(processed, "umpa_w3_bin2")
    assert binned.path("T", 0).exists() and binned.path("dx", 0).exists()


def test_channels_can_be_named_explicitly(processed):
    run_binning(_config(processed, projections=2, channels=("T",)))
    binned = _layout(processed, "umpa_w3_bin2")
    assert binned.path("T", 0).exists()
    assert not binned.path("dx", 0).exists()


def test_present_channels_ignores_empty_directories(processed):
    layout = _layout(processed, "umpa_w3")
    layout.channel_dir("df").mkdir(parents=True, exist_ok=True)
    assert "df" not in present_channels(layout, ())
    assert set(present_channels(layout, ())) >= {"T", "dx"}


def test_the_volume_channel_is_not_binned_as_a_projection(processed):
    # It has its own factor and is binned in three dimensions, not two.
    layout = _layout(processed, "umpa_w3")
    assert "reco" not in present_channels(layout, ())


# --------------------------------------------------------------------------- #
# the volume
# --------------------------------------------------------------------------- #

def test_the_volume_is_binned_along_the_slice_axis_too(processed):
    run_binning(_config(processed, volume=2))
    binned = _layout(processed, "umpa_w3_bin2")
    # 5 slices at factor 2 gives 3: two full blocks and a short one.
    slices = sorted(binned.channel_dir("reco").glob("*.tif"))
    assert len(slices) == 3
    assert read_tiff(binned.path("reco", 0)).shape == (4, 6)
    # Slices 0 and 1 held 0.0 and 1.0.
    assert read_tiff(binned.path("reco", 0)) == pytest.approx(0.5)


def test_the_last_partial_block_survives(processed):
    run_binning(_config(processed, volume=2))
    binned = _layout(processed, "umpa_w3_bin2")
    # Slice 4 alone, since there is no slice 5.
    assert read_tiff(binned.path("reco", 2)) == pytest.approx(4.0)


def test_both_can_be_binned_in_one_run(processed):
    report = run_binning(_config(processed, projections=2, volume=2))
    binned = _layout(processed, "umpa_w3_bin2")
    assert binned.path("T", 0).exists() and binned.path("reco", 0).exists()
    assert report.succeeded == 4 + 3


def test_different_factors_write_to_different_directories(processed):
    run_binning(_config(processed, projections=2, volume=4))
    assert _layout(processed, "umpa_w3_bin2").path("T", 0).exists()
    assert _layout(processed, "umpa_w3_bin4").path("reco", 0).exists()


# --------------------------------------------------------------------------- #
# running it
# --------------------------------------------------------------------------- #

def test_binning_off_does_nothing(processed):
    report = run_binning(_config(processed))
    assert report.attempted == 0 and report.succeeded == 0
    assert not (processed / "processed" / SCAN / "umpa_w3_bin1").exists()
    assert not (processed / "scratch_cc" / SCAN / "umpa_w3_bin1").exists()


def test_rerunning_skips_what_is_done(processed):
    run_binning(_config(processed, projections=2))
    report = run_binning(_config(processed, projections=2))
    assert report.skipped == 4 and report.succeeded == 0


def test_nothing_to_bin_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no channel there holds"):
        run_binning(_config(tmp_path, projections=2))


def test_no_volume_to_bin_says_so(processed):
    layout = _layout(processed, "umpa_w3")
    for path in layout.channel_dir("reco").glob("*.tif"):
        path.unlink()
    with pytest.raises(FileNotFoundError, match="Run the reconstruction stage"):
        run_binning(_config(processed, volume=2))


def test_a_binning_run_records_its_provenance(processed):
    from mobato import provenance
    run_binning(_config(processed, projections=2))
    records = provenance.read(_layout(processed, "umpa_w3_bin2").run_dir())
    assert records and records[0]["stage"] == "bin"


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #

def test_a_zero_factor_is_refused():
    with pytest.raises(ConfigError, match="at least 1"):
        BinConfig(projections=0)


def test_binning_is_off_by_default():
    assert not BinConfig().enabled
    assert not RunConfig().bin.enabled


def test_either_factor_enables_the_stage():
    assert BinConfig(projections=2).enabled
    assert BinConfig(volume=2).enabled


def test_the_stage_is_skipped_when_off():
    from mobato.cli.__main__ import _skip_reason
    assert _skip_reason(RunConfig(), "bin") is not None
    assert _skip_reason(RunConfig(bin=BinConfig(volume=2)), "bin") is None


def test_binning_runs_last():
    from mobato.pipeline import STAGES
    assert list(STAGES)[-1] == "bin"


# --------------------------------------------------------------------------- #
# the shared attenuation channel
# --------------------------------------------------------------------------- #

def test_binning_does_not_overwrite_the_attenuation_it_binned(processed):
    """A binned run writes its own `attenuation` and never replaces the
    full-resolution original."""
    run_binning(_config(processed, projections=2))
    original = _layout(processed, "umpa_w3").path("attenuation", 0)
    assert read_tiff(original).shape == (8, 12)


def test_the_binned_attenuation_lands_inside_the_binned_run(processed):
    run_binning(_config(processed, projections=2))
    binned = processed / "processed" / SCAN / "umpa_w3_bin2" / "attenuation"
    assert read_tiff(binned / "att_0000.tif").shape == (4, 6)


def test_a_layout_that_would_overwrite_its_source_is_refused(processed):
    """The general guard, not just the attenuation instance of it."""
    from mobato.pipeline.binning import _bin_one

    layout = _layout(processed, "umpa_w3")
    writer = TiffWriter(layout, clip={})
    with pytest.raises(ValueError, match="overwrite its own source"):
        _bin_one(0, source=layout, writer=writer, channels=["T"], factor=2,
                 method="mean")


def test_no_channel_is_shared_between_runs(processed):
    """Two backends over one scan each get their own attenuation.

    They compute the same image when the prep settings match, so this costs a
    copy - but the settings are exactly what the run directory's name does not
    record, and a wrong shared image is worse than a duplicated right one.
    """
    umpa = _layout(processed, "umpa_w3")
    mist = _layout(processed, "mist_evolving")
    assert umpa.path("attenuation", 0) != mist.path("attenuation", 0)
    assert umpa.path("T", 0) != mist.path("T", 0)


def test_the_legacy_arrangement_is_still_available(processed):
    """For reading what is already on disk, and for anyone who wants it."""
    from mobato.io.layout import SHARED_CHANNELS, Layout

    umpa = Layout(root=processed, scan=SCAN, subdir="umpa_w3",
                  shared_channels=SHARED_CHANNELS)
    mist = Layout(root=processed, scan=SCAN, subdir="mist_evolving",
                  shared_channels=SHARED_CHANNELS)
    assert umpa.path("attenuation", 0) == mist.path("attenuation", 0)


# --------------------------------------------------------------------------- #
# binning a finished reconstruction after the fact
# --------------------------------------------------------------------------- #

def test_a_reconstruction_is_binned_beside_itself(processed):
    from mobato.pipeline.binning import bin_reconstruction, read_binned
    report = bin_reconstruction(_config(processed), factor=2)
    layout = _layout(processed, "umpa_w3")
    assert report.succeeded == 3 and not report.failed
    assert read_tiff(layout.path("reco_b2", 0)) == pytest.approx(0.5)
    assert read_tiff(layout.path("reco_b2", 2)) == pytest.approx(4.0)
    assert layout.path("reco", 0).exists()
    entry = read_binned(layout.run_dir())["reco_b2"]
    assert entry["complete"] and not entry["source_deleted"]
    assert entry["source_slices"] == 5 and entry["slices"] == 3


def test_a_rerun_keeps_what_is_written(processed):
    from mobato.pipeline.binning import bin_reconstruction
    bin_reconstruction(_config(processed), factor=2)
    report = bin_reconstruction(_config(processed), factor=2)
    assert report.skipped == 3 and report.succeeded == 0


def test_the_full_resolution_is_deleted_when_asked(processed):
    from mobato.pipeline.binning import bin_reconstruction, read_binned
    bin_reconstruction(_config(processed), factor=4, delete_source=True)
    layout = _layout(processed, "umpa_w3")
    assert not layout.channel_dir("reco").exists()
    assert layout.path("reco_b4", 1).exists()
    assert read_binned(layout.run_dir())["reco_b4"]["source_deleted"]


def test_nothing_is_deleted_when_a_slice_fails(processed, monkeypatch):
    from mobato.pipeline import binning
    real = binning.bin_volume

    def flaky(slices, factor, method="mean"):
        if np.allclose(slices[0], 2.0):
            raise OSError("disk full")
        return real(slices, factor, method)

    monkeypatch.setattr(binning, "bin_volume", flaky)
    report = binning.bin_reconstruction(_config(processed), factor=2,
                                        delete_source=True)
    assert report.failed
    layout = _layout(processed, "umpa_w3")
    assert layout.path("reco", 0).exists()
    assert not binning.read_binned(layout.run_dir())["reco_b2"]["complete"]


def test_nothing_to_bin_says_so(tmp_path):
    from mobato.pipeline.binning import bin_reconstruction
    with pytest.raises(FileNotFoundError, match="Reconstruct first"):
        bin_reconstruction(_config(tmp_path), factor=2)


def test_the_gui_counts_a_deleted_source_as_reconstructed(processed):
    from mobato.gui import workflow
    from mobato.pipeline.binning import bin_reconstruction
    config = _config(processed)
    bin_reconstruction(config, factor=2, delete_source=True)
    run = _layout(processed, "umpa_w3").run_dir()
    facts = workflow.ScanFacts(
        name=SCAN, loader="desy_dpc", beamtime=processed,
        config_path=run.parent / "mobato.yaml", config=config,
        subdir="umpa_w3", reco_slices=5,
        binned=workflow._read_binned(run))
    assert workflow._output(facts, "reconstruct") == (5, 5)
    states = workflow.binned_states(facts)
    assert [s.step for s in states] == ["bin:umpa_w3:reco_b2"]
    assert states[0].state == "done"
    assert states[0].label == "Phase, binned 2×"
    assert "full resolution deleted" in states[0].detail
    # Nothing left at full resolution to bin.
    assert workflow.bin_sources(facts) == []


def test_a_bin_job_is_submitted_on_the_runs_config(processed, tmp_path):
    from mobato.gui import workflow
    config = _config(processed)
    home = _layout(processed, "umpa_w3").run_dir().parent
    home.mkdir(parents=True, exist_ok=True)
    facts = workflow.ScanFacts(
        name=SCAN, loader="desy_dpc", beamtime=processed,
        config_path=home / "mobato.yaml", config=config, subdir="umpa_w3",
        counts={"reco": 5}, reco_slices=5)
    sources = workflow.bin_sources(facts)
    assert [s.label for s in sources] == ["Phase"]
    scripts = []

    def submit(path, dependency=None):
        scripts.append(path.read_text())
        return "901"

    job = workflow.submit_bin(facts, sources[0], 4, workflow.ClusterSettings(),
                              delete_source=True, submit=submit)
    assert job == "901"
    assert "mobato bin-volume" in scripts[0]
    assert "--signal phase --factor 4 --delete-source" in scripts[0]
    records = workflow.read_job_records(home, SCAN)
    assert records["bin:umpa_w3:reco_b4"].job == "901"


def test_the_preview_offers_the_binned_volume(processed):
    from mobato.gui import workflow
    from mobato.gui.preview import source_for
    from mobato.pipeline.binning import bin_reconstruction
    config = _config(processed)
    bin_reconstruction(config, factor=2, delete_source=True)
    run = _layout(processed, "umpa_w3").run_dir()
    facts = workflow.ScanFacts(
        name=SCAN, loader="desy_dpc", beamtime=processed,
        config_path=run.parent / "mobato.yaml", config=config,
        subdir="umpa_w3", reco_slices=5, binned=workflow._read_binned(run))
    source = source_for(facts, "bin:umpa_w3:reco_b2")
    assert list(source.volumes) == ["Phase, binned 2×"]
    assert len(source.items()) == 3
