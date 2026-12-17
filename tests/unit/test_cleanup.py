"""Removing a run's output, and the guards that keep it to that.

Deletion is the one operation here with no undo, so the interesting tests are
the ones about what it refuses to touch.
"""

from __future__ import annotations

import pytest

from mobato.io.cleanup import UnsafeTarget, check_within, measure, remove, targets_for
from mobato.io.layout import Layout

SCAN = "a_scan"


@pytest.fixture
def layout(tmp_path) -> Layout:
    return Layout(root=tmp_path, scan=SCAN, subdir="umpa_w3")


def _populate(layout: Layout, channels=("T", "dx"), n=3) -> None:
    for channel in channels:
        directory = layout.channel_dir(channel)
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(n):
            (directory / f"{channel}_{index:04d}.tif").write_bytes(b"x" * 100)


# --------------------------------------------------------------------------- #
# where attenuation lives
# --------------------------------------------------------------------------- #

def test_attenuation_belongs_to_the_run(layout):
    """It is a function of the prep settings - the crop above all - and none
    of those are in the run directory's name, so a shared one is silently
    replaced by the next run that crops differently."""
    assert layout.channel_dir("attenuation") == layout.run_dir() / "attenuation"


def test_two_crops_do_not_share_an_attenuation(tmp_path):
    cropped = Layout(root=tmp_path, scan=SCAN, subdir="umpa_w3_crop")
    full = Layout(root=tmp_path, scan=SCAN, subdir="umpa_w3")
    assert cropped.path("attenuation", 0) != full.path("attenuation", 0)


# --------------------------------------------------------------------------- #
# what gets removed
# --------------------------------------------------------------------------- #

def test_the_run_directories_are_listed_with_their_size(layout):
    _populate(layout)
    targets = targets_for(layout)

    assert [t.label for t in targets] == ["run", "run"]
    present = [t for t in targets if t.exists]
    assert sum(t.files for t in present) == 6        # 3 each in T and dx
    assert sum(t.bytes for t in present) == 600


def test_both_trees_are_covered(layout):
    """dx goes to scratch_cc and T to processed; a clean that took only one
    would leave half a run behind."""
    _populate(layout)
    paths = {t.path for t in targets_for(layout)}
    assert layout.channel_dir("T").parent in paths
    assert layout.channel_dir("dx").parent in paths


def test_removal_takes_the_run_and_nothing_else(layout, tmp_path):
    _populate(layout)
    neighbour = tmp_path / "processed" / SCAN / "mist_evolving"
    neighbour.mkdir(parents=True)
    (neighbour / "keep.tif").write_bytes(b"x")

    remove(targets_for(layout))

    assert not layout.run_dir().exists()
    assert (neighbour / "keep.tif").exists()


def test_the_eigenflat_cache_is_left_alone_unless_asked(layout, tmp_path):
    cache = tmp_path / "scratch_cc" / SCAN / "eigenflats" / "abc123"
    cache.mkdir(parents=True)
    (cache / "group_000.json").write_bytes(b"{}")

    assert all(t.label != "eigenflats" for t in targets_for(layout))

    targets = targets_for(layout, eigenflats=cache)
    assert [t.label for t in targets][-1] == "eigenflats"


def test_nothing_is_removed_by_listing(layout):
    _populate(layout)
    targets_for(layout)
    assert layout.channel_dir("T").exists()


# --------------------------------------------------------------------------- #
# what it refuses
# --------------------------------------------------------------------------- #

def test_a_path_outside_the_scan_is_refused(layout, tmp_path):
    with pytest.raises(UnsafeTarget, match="refusing to remove"):
        check_within(tmp_path / "somewhere_else", layout.scan_trees())


def test_the_scan_directory_itself_is_refused(layout):
    """Removing the whole scan is not what "clean this run" means."""
    with pytest.raises(UnsafeTarget):
        check_within(layout.scan_trees()[0], layout.scan_trees())


def test_a_symlink_cannot_smuggle_a_path_out(layout, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    layout.run_dir().mkdir(parents=True)
    link = layout.run_dir() / "escape"
    link.symlink_to(outside)

    with pytest.raises(UnsafeTarget):
        check_within(link, layout.scan_trees())


def test_raw_data_inside_the_results_tree_stops_everything(tmp_path):
    """Not filtered but refused: if raw is in there, the layout is not what
    anyone believes it to be and no deletion here should be trusted."""
    layout = Layout(root=tmp_path, scan=SCAN, subdir="umpa_w3")
    raw = tmp_path / "processed" / SCAN / "raw"
    raw.mkdir(parents=True)

    with pytest.raises(UnsafeTarget, match="raw directory"):
        targets_for(layout, raw=raw)


def test_raw_beside_the_results_is_fine(tmp_path):
    layout = Layout(root=tmp_path, scan=SCAN, subdir="umpa_w3")
    raw = tmp_path / "raw"
    raw.mkdir()
    targets_for(layout, raw=raw)      # does not raise


def test_measuring_an_absent_directory_is_not_an_error(tmp_path):
    target = measure(tmp_path / "nope", "run")
    assert not target.exists
    assert target.files == 0
    assert "absent" in target.describe()
