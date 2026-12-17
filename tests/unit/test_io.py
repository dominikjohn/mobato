"""Output layout, the legacy-name compatibility, and the resume check."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.io import Layout, TiffWriter, get_writer
from mobato.io.writers import DEFAULT_CLIP, read_tiff


@pytest.fixture
def layout(tmp_path) -> Layout:
    return Layout(root=tmp_path, scan="scan1", subdir="umpa_w3")


@pytest.fixture
def writer(layout) -> TiffWriter:
    return TiffWriter(layout)


# --------------------------------------------------------------------------- #
# layout
# --------------------------------------------------------------------------- #

def test_bulky_channels_go_to_scratch(layout):
    # The DESY quota policy expects dx/dy/f in scratch_cc.
    assert "scratch_cc" in str(layout.path("dx", 0))
    assert "scratch_cc" in str(layout.path("f", 0))


def test_keeper_channels_go_to_processed(layout):
    for channel in ("T", "df", "Int_q"):
        assert "processed" in str(layout.path(channel, 0))


def test_scratch_split_can_be_disabled(tmp_path):
    flat = Layout(root=tmp_path, scan="s", subdir="umpa_w3", split_scratch=False)
    assert "scratch_cc" not in str(flat.path("dx", 0))


def test_filename_uses_the_legacy_prefix(layout):
    # The legacy pipeline writes Int_q as IP_0000.tif and attenuation as att_.
    assert layout.path("Int_q", 7).name == "IP_0007.tif"
    assert layout.path("attenuation", 7).name == "att_0007.tif"
    assert layout.path("dx", 7).name == "dx_0007.tif"


def test_attenuation_lives_inside_the_run_directory(layout):
    # It does not depend on the window, but it does depend on the prep
    # settings - the crop above all - and none of those name the directory.
    # Beside the run directories, the next run that cropped differently
    # would replace it.
    assert layout.channel_dir("attenuation").parent.name == "umpa_w3"
    assert layout.channel_dir("T").parent.name == "umpa_w3"


def test_ensure_creates_directories(layout):
    layout.ensure(["dx", "T"])
    assert layout.channel_dir("dx").is_dir()
    assert layout.channel_dir("T").is_dir()


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #

def test_write_then_read_round_trip(writer):
    data = np.linspace(0, 1, 40).reshape(5, 8).astype(np.float32)
    path = writer.write("dx", 3, data)
    assert np.allclose(read_tiff(path), data)


def test_clipping_uses_the_channel_range(writer):
    data = np.array([[-100.0, 100.0]], dtype=np.float32)
    written = read_tiff(writer.write("dx", 0, data))
    assert written.min() == -15.0 and written.max() == 15.0


def test_transmission_headroom_covers_stained_samples(writer):
    """A strongly attenuating sample can exceed the legacy limit of 5."""
    data = np.array([[0.5, 30.0]], dtype=np.float32)
    written = read_tiff(writer.write("T", 0, data))
    assert written.max() == pytest.approx(30.0)


def test_attenuation_headroom_covers_stained_samples(writer):
    data = np.array([[0.5, 30.0]], dtype=np.float32)
    written = read_tiff(writer.write("attenuation", 0, data))
    assert written.max() == pytest.approx(30.0)


def test_default_clip_limits():
    assert DEFAULT_CLIP["T"] == (-1.0, 50.0)
    assert DEFAULT_CLIP["attenuation"] == (-1.0, 50.0)


def test_clipping_can_be_disabled_per_channel(layout):
    unclipped = TiffWriter(layout, clip={"dx": None})
    data = np.array([[-100.0, 100.0]], dtype=np.float32)
    assert read_tiff(unclipped.write("dx", 0, data)).max() == 100.0


def test_unknown_channel_is_written_unclipped(writer):
    data = np.array([[-1e6, 1e6]], dtype=np.float32)
    written = read_tiff(writer.write("some_new_signal", 0, data))
    assert written.max() == pytest.approx(1e6)


def test_output_is_float32(writer):
    assert read_tiff(writer.write("dx", 0, np.ones((3, 3)))).dtype == np.float32


# --------------------------------------------------------------------------- #
# the resume check
# --------------------------------------------------------------------------- #

def test_exists_is_false_before_writing(writer):
    assert not writer.exists("dx", 0)


def test_exists_is_true_after_writing(writer):
    writer.write("dx", 0, np.ones((8, 8), dtype=np.float32))
    assert writer.exists("dx", 0)


def test_a_file_below_an_explicit_threshold_counts_as_absent(layout):
    # For resuming over output an older, non-atomic pipeline wrote.
    writer = TiffWriter(layout, min_valid_bytes=100_000)
    writer.write("dx", 0, np.ones((4, 4), dtype=np.float32))
    assert not writer.exists("dx", 0)


def test_small_outputs_are_not_redone_by_default(layout):
    # A threshold larger than a genuine output silently redoes that
    # projection on every run - easy to hit with a crop or a binned preview.
    writer = TiffWriter(layout)
    writer.write("dx", 0, np.ones((4, 4), dtype=np.float32))
    assert writer.exists("dx", 0)


def test_an_empty_file_is_never_valid(layout):
    layout.ensure(["dx"])
    layout.path("dx", 0).write_bytes(b"")
    assert not TiffWriter(layout).exists("dx", 0)


def test_missing_lists_incomplete_projections(writer):
    writer.write("dx", 0, np.ones((8, 8), dtype=np.float32))
    writer.write("dy", 0, np.ones((8, 8), dtype=np.float32))
    writer.write("dx", 1, np.ones((8, 8), dtype=np.float32))     # dy missing
    assert writer.missing(["dx", "dy"], [0, 1, 2]) == [1, 2]


def test_no_partial_file_is_left_behind(writer):
    writer.write("dx", 0, np.ones((8, 8), dtype=np.float32))
    assert not list(writer.layout.channel_dir("dx").glob("*.partial"))


def test_write_failure_leaves_no_partial_file(layout, monkeypatch):
    writer = TiffWriter(layout)
    layout.ensure(["dx"])

    def explode(path, data):
        raise OSError("disk full")

    monkeypatch.setattr("mobato.io.writers._write_tiff", explode)
    with pytest.raises(OSError):
        writer.write("dx", 0, np.ones((4, 4)))
    assert not list(layout.channel_dir("dx").glob("*"))


def test_rewriting_replaces_cleanly(writer):
    writer.write("dx", 0, np.zeros((8, 8), dtype=np.float32))
    path = writer.write("dx", 0, np.ones((8, 8), dtype=np.float32))
    assert np.allclose(read_tiff(path), 1.0)


def test_get_writer_by_name(layout):
    assert isinstance(get_writer("tiff", layout), TiffWriter)


def test_unknown_writer_names_the_valid_ones(layout):
    with pytest.raises(ValueError, match="tiff"):
        get_writer("zarr", layout)


def test_non_finite_output_is_reported(tmp_path, caplog):
    """Clipping bounds infinities as a side effect, so only a deliberately
    unclipped channel can carry them to disk - and an infinity reaches every
    pixel of a reconstruction through the filter."""
    import logging

    import numpy as np

    from mobato.io import Layout, TiffWriter

    writer = TiffWriter(Layout(root=tmp_path, scan="s", subdir="mist_evolving"),
                        clip={"df": None})
    data = np.ones((8, 8), dtype=np.float32)
    data[2, 2] = np.inf

    with caplog.at_level(logging.WARNING):
        writer.write("df", 0, data)

    assert "1 of 64 pixels are not finite" in caplog.text


def test_a_clipped_channel_cannot_carry_infinities(tmp_path, caplog):
    import logging

    import numpy as np

    from mobato.io import Layout, TiffWriter, read_tiff

    writer = TiffWriter(Layout(root=tmp_path, scan="s", subdir="umpa_w3"),
                        clip={"T": (0.0, 2.0)})
    data = np.ones((8, 8), dtype=np.float32)
    data[2, 2] = np.inf

    with caplog.at_level(logging.WARNING):
        path = writer.write("T", 0, data)

    assert read_tiff(path)[2, 2] == 2.0
    assert "not finite" not in caplog.text


def test_rows_of_a_tiff_match_the_whole_frame_cropped(tmp_path):
    import numpy as np
    import tifffile

    from mobato.io.writers import read_tiff, read_tiff_rows

    image = np.arange(40 * 30, dtype=np.float32).reshape(40, 30)
    plain = tmp_path / "plain.tif"
    packed = tmp_path / "packed.tif"
    tifffile.imwrite(plain, image)
    tifffile.imwrite(packed, image, compression="zlib")

    for path in (plain, packed):            # memory-mapped, and read whole
        rows = read_tiff_rows(path, (10, 14))
        assert rows.dtype == np.float32
        assert np.array_equal(rows, image[10:14])
        assert np.array_equal(read_tiff_rows(path), read_tiff(path))
