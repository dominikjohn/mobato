"""The preview window's sources: what a step wrote, the newest, the images."""

from __future__ import annotations

import dataclasses
import os

import numpy as np

from mobato.config import ReconConfig, RunConfig, ScanConfig, StitchConfig
from mobato.gui import preview, workflow
from mobato.gui.workflow import ScanFacts, ScanGeometry
from mobato.io import Layout, TiffWriter
from mobato.prep.cache import EigenflatCache
from mobato.prep.eigenflats import EigenflatBasis

SUBDIR = "umpa_w3"


def _facts(tmp_path, **config) -> ScanFacts:
    run = RunConfig(scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw",
                                    name="s"), **config)
    return ScanFacts(name="s", loader="desy_dpc", beamtime=tmp_path,
                     config_path=workflow.config_path(tmp_path, "s"),
                     config=run, geometry=ScanGeometry(10, 2, (8, 12)),
                     subdir=SUBDIR)


def _write(tmp_path, channels, indices):
    writer = TiffWriter(Layout(root=tmp_path, scan="s", subdir=SUBDIR), clip={})
    for index in indices:
        for k, channel in enumerate(channels):
            writer.write(channel, index, np.full((8, 12), index + k / 10))
    return Layout(root=tmp_path, scan="s", subdir=SUBDIR)


def test_retrieval_preview_follows_the_newest_projection(tmp_path):
    layout = _write(tmp_path, ("dx", "dy", "T"), [0, 1, 2, 7])
    os.utime(layout.path("dx", 1), (2e9, 2e9))
    source = preview.source_for(_facts(tmp_path), "retrieve")
    assert source.channels == ("dx", "dy", "T")
    items = source.items()
    assert [item.key for item in items] == [0, 1, 2, 7]
    newest = source.newest(items)
    assert newest.key == 1
    panels = source.load(newest)
    assert [panel.title for panel in panels] == ["dx", "dy", "T"]
    assert panels[2].image[0, 0] == np.float32(1.2)


def test_a_channel_not_written_yet_shows_no_image(tmp_path):
    layout = _write(tmp_path, ("dx", "dy", "T"), [3])
    layout.path("T", 3).unlink()
    source = preview.source_for(_facts(tmp_path), "retrieve")
    panels = source.load(source.items()[0])
    assert panels[2].image is None and panels[0].image is not None


def test_integration_and_stitching_previews(tmp_path):
    _write(tmp_path, ("Int_q",), [4])
    _write(tmp_path, ("dx_stitched", "T_stitched"), [5])
    integrated = preview.source_for(_facts(tmp_path), "integrate")
    assert integrated.channels == ("Int_q",)
    assert [item.key for item in integrated.items()] == [4]
    stitched = preview.source_for(
        _facts(tmp_path, stitch=StitchConfig(enabled=True)), "stitch")
    assert stitched.channels == ("dx_stitched", "T_stitched")


def test_eigenflat_preview_shows_the_mean_and_components(tmp_path):
    directory = tmp_path / "scratch_cc" / "s" / "eigenflats" / "key"
    cache = EigenflatCache(directory)
    for group in (0, 1):
        cache.write(group, EigenflatBasis(
            components=np.ones((3, 8, 12), dtype=np.float32) * group,
            mean=np.full((8, 12), 10.0 + group, dtype=np.float32),
            eigenvalues=np.array([3.0, 2.0, 1.0])))
    source = preview.source_for(_facts(tmp_path), "prepare")
    assert not source.live
    items = source.items()
    assert [item.key for item in items] == [0, 1]
    panels = source.load(items[1])
    assert [panel.title for panel in panels] == [
        "mean flat", "component 1", "component 2"]
    assert panels[0].image[0, 0] == 11.0


def test_reconstruction_preview_lists_the_slices(tmp_path):
    reco = Layout(root=tmp_path, scan="s", subdir=SUBDIR).channel_dir("reco")
    reco.mkdir(parents=True)
    import tifffile
    for k in range(3):
        tifffile.imwrite(reco / f"slice_{k:05d}.tif",
                         np.full((6, 6), k, dtype=np.float32))
    source = preview.source_for(
        _facts(tmp_path, recon=ReconConfig(enabled=True)), "reconstruct")
    items = source.items()
    assert len(items) == 3
    assert items[1].label == "slice 1, slice_00001.tif"
    assert source.load(items[2])[0].image[0, 0] == 2.0


def test_steps_without_output_or_config_have_no_preview(tmp_path):
    facts = _facts(tmp_path)
    assert preview.source_for(facts, "prepare") is None
    assert preview.source_for(facts, "focus") is None
    no_config = workflow.dataclasses.replace(facts, config=None)
    assert preview.source_for(no_config, "retrieve") is None


def test_the_volumes_can_be_chosen_each_with_its_unit(tmp_path):
    import tifffile
    layout = Layout(root=tmp_path, scan="s", subdir=SUBDIR)
    for channel, value in (("reco", 1.0), ("reco_T", 2.0)):
        directory = layout.channel_dir(channel)
        directory.mkdir(parents=True)
        tifffile.imwrite(directory / "slice_00000.tif",
                         np.full((6, 6), value, dtype=np.float32))
    facts = _facts(tmp_path, recon=ReconConfig(enabled=True))
    source = preview.source_for(facts, "reconstruct")
    # No dark field written: not offered.
    assert source.choices() == ["Phase", "Attenuation"]
    panel = source.load(source.items()[0])[0]
    assert (panel.title, panel.unit, panel.image[0, 0]) == ("phase", "1/nm³", 1.0)
    source.choose("Attenuation")
    panel = source.load(source.items()[0])[0]
    assert (panel.title, panel.unit, panel.image[0, 0]) == ("attenuation", "1/cm", 2.0)
    # The attenuation's row in the steps opens on it.
    assert preview.source_for(facts, "reconstruct_attenuation").chosen == "Attenuation"


_APP = None


def test_the_slice_window_has_a_colour_bar_and_a_volume_choice(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import tifffile
    from qtpy.QtWidgets import QApplication
    from mobato.gui.preview_dialog import PreviewWindow
    global _APP
    # Kept for the session: deleting it with listings in flight aborts.
    _APP = QApplication.instance() or QApplication([])
    layout = Layout(root=tmp_path, scan="s", subdir=SUBDIR)
    for channel in ("reco", "reco_T"):
        directory = layout.channel_dir(channel)
        directory.mkdir(parents=True)
        tifffile.imwrite(directory / "slice_00000.tif",
                         np.linspace(0, 1, 36, dtype=np.float32).reshape(6, 6))
    source = preview.source_for(_facts(tmp_path, recon=ReconConfig(enabled=True)),
                                "reconstruct")
    window = PreviewWindow(source, title="t")
    panel = preview.Panel("phase", np.linspace(0, 1, 36).reshape(6, 6),
                          unit="1/nm³", quantity="Electron density")
    window._fill([panel])
    bar = window.panels[0].bar
    assert not bar.isHidden() and bar.unit == "1/nm³" and bar.quantity == "Electron density"
    assert bar.limits == window.panels[0].limits()
    assert window.volume.count() == 2
    assert window.refreshed.text() == "Not refreshed yet"
    window._listed([])
    assert window.refreshed.text().startswith("Last refreshed ")
    window._failed("gone")
    assert window.refreshed.text().startswith("Last refresh failed ")
    window.done(0)
    from qtpy.QtCore import QThreadPool
    QThreadPool.globalInstance().waitForDone(5000)


def test_typing_a_window_value_switches_to_custom_and_holds_it(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication
    from mobato.gui.preview_dialog import CUSTOM, ImagePanel
    global _APP
    _APP = QApplication.instance() or QApplication([])
    panel = ImagePanel()
    panel.set(preview.Panel("a", np.linspace(1, 2, 100).reshape(10, 10)))
    shown = panel.limits()
    # Leaving a field unchanged is not typing.
    panel._typed()
    assert panel.preset.currentText() != CUSTOM and panel.limits() == shown
    panel.low.setText("0")
    panel._typed()
    assert panel.preset.currentText() == CUSTOM
    assert panel.limits() == (0.0, float(panel.high.text()))
    # Custom values stay for the next image, Keep or not.
    panel.set(preview.Panel("b", np.linspace(5, 9, 100).reshape(10, 10)))
    assert panel.limits()[0] == 0.0
    # A percentile again: from the image.
    panel.preset.setCurrentIndex(0)
    panel._auto()
    assert panel.limits()[0] > 4.9


def test_same_height_maps_slices_between_binnings():
    from mobato.gui.preview_dialog import same_height
    # Same count: the same slice.
    assert same_height(7, 200, 200) == 7
    # Binned by 2: slices 10 and 11 became slice 5.
    assert same_height(10, 200, 100) == 5
    assert same_height(11, 200, 100) == 5
    # Back to full resolution: the first of the slices binned into it.
    assert same_height(5, 100, 200) == 11 or same_height(5, 100, 200) == 10
    # Binned by 4 with a short last block (201 slices -> 51).
    assert same_height(200, 201, 51) == 50
    assert same_height(0, 201, 51) == 0
    # Out of range or an empty volume is clamped.
    assert same_height(99, 10, 5) == 4
    assert same_height(3, 10, 0) == 0


def test_another_volume_keeps_the_slice_height(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import tifffile
    from qtpy.QtCore import QThreadPool
    from qtpy.QtWidgets import QApplication
    from mobato.gui.preview_dialog import PreviewWindow
    global _APP
    _APP = QApplication.instance() or QApplication([])
    full, binned = tmp_path / "reco", tmp_path / "reco_b2"
    for directory, count in ((full, 8), (binned, 4)):
        directory.mkdir()
        for k in range(count):
            tifffile.imwrite(directory / f"slice_{k:05d}.tif",
                             np.full((4, 4), k, dtype=np.float32))
    source = preview.SliceSource(volumes={
        "Phase": ([full], ("", "")), "Phase, binned 2×": ([binned], ("", ""))},
        live=False)
    window = PreviewWindow(source, title="t")
    window._listed(source.items())
    window._show(window.items[6])
    window.volume.setCurrentText("Phase, binned 2×")
    window._choose()
    window._listed(source.items())
    # Full-resolution slice 6 lies in binned slice 3, not slice 0.
    assert window.items.index(window.shown) == 3
    window.done(0)
    QThreadPool.globalInstance().waitForDone(5000)


def test_slices_are_followed_only_while_a_job_writes_them(tmp_path):
    from mobato.gui.workflow import JobRecord
    layout = Layout(root=tmp_path, scan="s", subdir=SUBDIR)
    layout.channel_dir("reco").mkdir(parents=True)
    facts = _facts(tmp_path, recon=ReconConfig(enabled=True))
    assert not preview.source_for(facts, "reconstruct").live
    running = dataclasses.replace(
        facts, jobs={"reconstruct": JobRecord("5", {"RUNNING": 5})})
    assert preview.source_for(running, "reconstruct").live
