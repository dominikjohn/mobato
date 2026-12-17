"""The background-areas preview: flat-corrected on a fixed transmission
scale, with the areas blacked out beside the plain image."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib
matplotlib.use("Agg")

from mobato.config import BackgroundAreas
from mobato.loaders import ScanLoaderBase, ScanMetadata
from mobato.viz import TRANSMISSION_LIMITS, show_background_areas

FRAME = (40, 60)


class FakeLoader(ScanLoaderBase):
    name = "viz_test_loader"

    def __init__(self, flats=True):
        self._flats = flats

    @property
    def n_projections(self): return 4

    @property
    def n_steps(self): return 1

    @property
    def frame_shape(self): return FRAME

    def metadata(self):
        return ScanMetadata(energy_ev=30000.0, pixel_size_m=1e-6)

    def read_projection(self, index, steps=None):
        frame = np.full(FRAME, 800.0)
        frame[10:30, 20:40] = 400.0          # something absorbing in the middle
        return frame[None]

    def read_flats(self, step=None):
        if not self._flats:
            raise FileNotFoundError("no flats here")
        return np.full((3,) + FRAME, 1000.0)


def _areas():
    return BackgroundAreas(fov_mode="single", y=(5, 35),
                           left_x=(0, 10), right_x=(-10, None))


def test_it_shows_the_image_and_the_blacked_out_copy():
    axes = show_background_areas(FakeLoader(), _areas(), bin_factor=1)
    assert len(axes) == 2

    plain = axes[0].get_images()[0].get_array()
    blacked = axes[1].get_images()[0].get_array()
    assert plain[:, :10].mean() > 0
    assert np.allclose(blacked[5:35, :10], 0.0)
    assert np.allclose(blacked[5:35, -10:], 0.0)


def test_flat_correction_puts_empty_frame_at_transmission_one():
    axes = show_background_areas(FakeLoader(), _areas(), bin_factor=1)
    image = axes[0].get_images()[0]

    assert image.get_array()[0, 0] == pytest.approx(0.8)
    assert (image.norm.vmin, image.norm.vmax) == TRANSMISSION_LIMITS


def test_without_flats_it_falls_back_rather_than_failing(caplog):
    """A scan whose flats are elsewhere still gets a preview, on a percentile
    scale, with the reason logged."""
    import logging

    with caplog.at_level(logging.WARNING):
        axes = show_background_areas(FakeLoader(flats=False), _areas(),
                                     bin_factor=1)

    assert "no flats for the preview" in caplog.text
    assert axes[0].get_images()[0].get_array().max() > 100   # raw counts


def test_only_the_real_areas_are_blacked_out():
    """For a double FOV the mirrored placeholder is not background, and
    blacking it out would suggest it had been checked."""
    areas = BackgroundAreas(fov_mode="double", y=(5, 35), left_x=(0, 10))
    axes = show_background_areas(FakeLoader(), areas, bin_factor=1)
    blacked = axes[1].get_images()[0].get_array()

    assert np.allclose(blacked[5:35, :10], 0.0)
    assert blacked[5:35, -10:].mean() > 0


# --------------------------------------------------------------------------- #
# the cost of looking again
# --------------------------------------------------------------------------- #

class CountingLoader(FakeLoader):
    """Records how much raw data each preview actually reads."""

    def __init__(self, tmp_path, **kwargs):
        super().__init__(**kwargs)
        self.path = tmp_path / "raw"
        self.scan = "a_scan"
        self.projection_reads = 0
        self.flat_reads = 0

    def read_projection(self, index, steps=None):
        self.projection_reads += 1
        return super().read_projection(index, steps)

    def read_flats(self, step=None):
        self.flat_reads += 1
        return super().read_flats(step)


def test_the_preview_is_read_once_and_cached(tmp_path):
    """Choosing the areas means running this repeatedly with different
    numbers. Reading and flat-correcting is the whole cost of it."""
    loader = CountingLoader(tmp_path)

    show_background_areas(loader, _areas(), bin_factor=1, sample_projections=4)
    assert loader.projection_reads == 4
    assert loader.flat_reads == 1

    show_background_areas(loader, _areas(), bin_factor=1, sample_projections=4)
    assert loader.projection_reads == 4, "read the raw data a second time"
    assert loader.flat_reads == 1


def test_changing_the_areas_does_not_re_read(tmp_path):
    loader = CountingLoader(tmp_path)
    show_background_areas(loader, _areas(), bin_factor=1)
    before = loader.projection_reads

    other = BackgroundAreas(fov_mode="single", y=(2, 38),
                            left_x=(0, 20), right_x=(-20, None))
    show_background_areas(loader, other, bin_factor=1)

    assert loader.projection_reads == before


def test_a_different_sample_count_is_a_different_preview(tmp_path):
    loader = CountingLoader(tmp_path)
    show_background_areas(loader, _areas(), bin_factor=1, sample_projections=2)
    show_background_areas(loader, _areas(), bin_factor=1, sample_projections=6)

    assert loader.projection_reads == 8       # 2 then 6, nothing reused


def test_the_cache_can_be_turned_off(tmp_path):
    loader = CountingLoader(tmp_path)
    show_background_areas(loader, _areas(), bin_factor=1, use_cache=False)
    show_background_areas(loader, _areas(), bin_factor=1, use_cache=False)

    assert loader.projection_reads == 2


def test_the_cache_lands_beside_the_scan(tmp_path):
    loader = CountingLoader(tmp_path)
    show_background_areas(loader, _areas(), bin_factor=1, sample_projections=3)

    cached = tmp_path / "scratch_cc" / "a_scan" / "preview"
    assert [p.name for p in cached.glob("*.npy")] == \
        ["min_step0_n3_transmission.npy"]
