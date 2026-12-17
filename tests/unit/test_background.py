"""Automatic background-area detection, on a synthetic scan.

The scan has a beam that falls to 20% of its centre at the frame edges, a
speckle modulator, 1% noise, and a cylinder that moves sideways with the
rotation angle.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mobato.config import BackgroundAreas, PrepConfig, RunConfig, ScanConfig
from mobato.loaders.base import ScanLoaderBase
from mobato.prep.background import (EDGE_FRACTION, detect_background,
                                    illuminated_range)

HEIGHT, WIDTH = 64, 512
CENTRE = WIDTH / 2
RADIUS = 40          # cylinder radius, px
WOBBLE = 15          # sideways motion of the cylinder over the rotation, px
CENTRE_ATTENUATION = 0.2


def beam_profile():
    u = (np.arange(WIDTH) - CENTRE) / CENTRE
    columns = 1.0 - 0.8 * u ** 4                 # 20% of the centre at the edges
    v = (np.arange(HEIGHT) - HEIGHT / 2) / (HEIGHT / 2)
    rows = 1.0 - 0.3 * v ** 2
    return 1000.0 * np.outer(rows, columns)


class SyntheticScan(ScanLoaderBase):
    def __init__(self, *, sample=True, sample_centre=CENTRE, drift=1.0,
                 n_projections=40, n_steps=4, seed=3):
        rng = np.random.default_rng(seed)
        from scipy.ndimage import gaussian_filter
        self._rng = rng
        self._beam = beam_profile()
        self._speckle = [1 + 0.2 * gaussian_filter(rng.normal(size=(HEIGHT, WIDTH)), 1.2)
                         for _ in range(n_steps)]
        self._sample = sample
        self._sample_centre = sample_centre
        self._drift = drift
        self._n_projections = n_projections
        self._n_steps = n_steps

    n_projections = property(lambda self: self._n_projections)
    n_steps = property(lambda self: self._n_steps)
    frame_shape = property(lambda self: (HEIGHT, WIDTH))

    def sample_columns(self, index):
        """Where the cylinder is at projection `index`, as (start, stop)."""
        centre = self._centre(index)
        return math.floor(centre - RADIUS), math.ceil(centre + RADIUS)

    def extent(self):
        spans = [self.sample_columns(i) for i in range(self._n_projections)]
        return min(s[0] for s in spans), max(s[1] for s in spans)

    def _centre(self, index):
        angle = 2 * math.pi * index / self._n_projections
        return self._sample_centre + WOBBLE * math.sin(angle)

    def _transmission(self, index):
        if not self._sample:
            return np.ones((HEIGHT, WIDTH))
        x = np.arange(WIDTH) - self._centre(index)
        thickness = 2 * np.sqrt(np.clip(RADIUS ** 2 - x ** 2, 0, None))
        mu = -math.log(1 - CENTRE_ATTENUATION) / (2 * RADIUS)
        return np.broadcast_to(np.exp(-mu * thickness), (HEIGHT, WIDTH))

    def _noisy(self, image):
        return image * (1 + 0.01 * self._rng.normal(size=image.shape))

    def read_projection(self, index, steps=None):
        steps = range(self._n_steps) if steps is None else steps
        t = self._transmission(index)
        return np.stack([self._noisy(self._drift * self._beam * self._speckle[s] * t)
                         for s in steps]).astype(np.float32)

    def read_flats(self, step=None):
        if step is None:
            return np.stack([self.read_flats(s) for s in range(self._n_steps)])
        return np.stack([self._noisy(self._beam * self._speckle[step])
                         for _ in range(10)]).astype(np.float32)

    def read_darks(self):
        return np.zeros((1, HEIGHT, WIDTH), dtype=np.float32)


def _config(tmp_path, fov_mode="single"):
    return RunConfig(
        scan=ScanConfig(loader="synthetic", path=tmp_path / "raw", name="s"),
        prep=PrepConfig(cache_eigenflats=False,
                        background=BackgroundAreas(fov_mode=fov_mode)))


def _beam_at(column):
    return (1.0 - 0.8 * ((column - CENTRE) / CENTRE) ** 4)


def test_clean_falling_edges_of_the_beam_are_used(tmp_path):
    # The beam falls to 20% of its centre, flat-corrected cleanly.
    detection = detect_background(SyntheticScan(), _config(tmp_path))
    assert detection.ok, detection.describe()
    assert detection.areas.left_x[0] <= 4
    assert detection.areas.right_x[1] >= WIDTH - 4
    assert not detection.warnings


class BadEdgeScan(SyntheticScan):
    """The beam's edge, below EDGE_FRACTION of its centre, is 30% brighter
    in the projections than in the flats, as when a steep edge has moved."""

    def read_projection(self, index, steps=None):
        frames = super().read_projection(index, steps)
        columns = np.arange(WIDTH)
        edge = _beam_at(columns) < EDGE_FRACTION
        return frames * np.where(edge, 1.3, 1.0).astype(np.float32)


def test_a_badly_corrected_beam_edge_is_left_out(tmp_path):
    scan = BadEdgeScan()
    detection = detect_background(scan, _config(tmp_path), margin_px=8)
    assert detection.ok, detection.describe()
    edge = np.flatnonzero(_beam_at(np.arange(WIDTH)) >= EDGE_FRACTION)
    assert detection.areas.left_x[0] >= edge[0]
    assert detection.areas.right_x[1] <= edge[-1] + 1
    start, stop = scan.extent()
    assert detection.areas.left_x[1] <= start
    assert detection.areas.right_x[0] >= stop
    assert any("beam's edge" in w for w in detection.warnings)


def test_areas_keep_the_margin_from_the_sample_at_every_angle(tmp_path):
    scan = SyntheticScan()
    detection = detect_background(scan, _config(tmp_path), margin_px=40)
    assert detection.ok, detection.describe()
    start, stop = scan.extent()
    assert detection.areas.left_x[1] <= start - 40 + 4      # within a binned pixel
    assert detection.areas.right_x[0] >= stop + 40 - 4


def test_beam_drift_neither_hides_nor_invents_sample(tmp_path):
    steady = detect_background(SyntheticScan(), _config(tmp_path))
    drifted = detect_background(SyntheticScan(drift=0.97), _config(tmp_path))
    assert drifted.ok, drifted.describe()
    assert abs(drifted.areas.left_x[1] - steady.areas.left_x[1]) <= 8
    assert abs(drifted.areas.right_x[0] - steady.areas.right_x[0]) <= 8


def test_no_sample_proposes_no_areas(tmp_path):
    detection = detect_background(SyntheticScan(sample=False), _config(tmp_path))
    assert not detection.ok
    assert any("no sample detected" in w for w in detection.warnings)


def test_an_off_axis_sample_gives_one_free_side(tmp_path):
    scan = SyntheticScan(sample_centre=WIDTH - 90)
    single = detect_background(scan, _config(tmp_path, "single"))
    assert not single.ok
    assert any("fov_mode 'double'" in w for w in single.warnings)

    double = detect_background(scan, _config(tmp_path, "double"))
    assert double.ok, double.describe()
    assert double.areas.free_side == "left"
    assert double.areas.left_x[1] <= scan.extent()[0] - 40 + 4



class WideSampleScan(SyntheticScan):
    """A thick sample over all but the leftmost columns, as in an off-axis
    scan of a wide sample: transmission 0.4 rising to 0.9 towards its edge."""

    EDGE = 56

    def _transmission(self, index):
        x = np.arange(WIDTH)
        t = np.where(x < self.EDGE, 1.0,
                     0.4 + 0.5 * np.exp(-(x - self.EDGE) / 30.0))
        return np.broadcast_to(t, (HEIGHT, WIDTH))


def test_a_little_empty_beam_is_enough_to_find_the_sample(tmp_path):
    # Under a tenth of the illuminated field is empty beam.
    detection = detect_background(WideSampleScan(), _config(tmp_path, "double"),
                                  margin_px=8)
    assert detection.ok, detection.describe()
    assert detection.areas.free_side == "left"
    assert detection.areas.left_x[1] <= WideSampleScan.EDGE - 8 + 4
    assert detection.sample_x[1] >= detection.illuminated_x[1] - 4
    assert detection.noise < 0.08

def test_illuminated_range_is_contiguous_around_the_centre():
    profile = np.array([0.1, 0.7, 0.9, 1.0, 1.0, 0.95, 0.5, 0.8, 0.2])
    # The dip at index 6 ends the range, though index 7 is bright again.
    assert illuminated_range(profile, 0.6) == (1, 6)


def test_prepare_does_not_need_the_background_areas(tmp_path):
    config = _config(tmp_path)
    assert not any("background" in f for f in config.missing_for("prepare"))
    assert any("background" in f for f in config.missing_for("retrieve"))


def test_detection_reports_its_progress(tmp_path):
    calls = []
    scan = SyntheticScan()
    detect_background(scan, _config(tmp_path),
                      progress=lambda done, total, what: calls.append(
                          (done, total, what)))
    total = calls[0][1]
    assert calls[0] == (0, total, "reading the darks and flats")
    assert calls[-1][0] == calls[-1][1] == total
    assert [done for done, _, _ in calls] == sorted(done for done, _, _ in calls)
    assert any(what.startswith("projection") for _, _, what in calls)


class CountingScan(SyntheticScan):
    """Records what the detection reads."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.projection_steps = []
        self.flat_reads = []

    def read_projection(self, index, steps=None):
        self.projection_steps.append(tuple(steps) if steps is not None
                                     else None)
        return super().read_projection(index, steps)

    def read_flats_sample(self, step, count):
        self.flat_reads.append((step, count))
        return super().read_flats_sample(step, count)

    def read_flats(self, step=None):
        if not self.flat_reads:
            self.flat_reads.append((step, "all"))
        return super().read_flats(step)


def test_detection_reads_one_step_and_a_few_flats(tmp_path):
    scan = CountingScan()
    detection = detect_background(scan, _config(tmp_path))
    assert detection.ok
    assert set(scan.projection_steps) == {(0,)}
    assert len(scan.projection_steps) == 16
    assert scan.flat_reads == [(0, 5)]


def test_the_step_can_be_chosen(tmp_path):
    scan = CountingScan()
    detect_background(scan, _config(tmp_path), step=2, n_flats=None)
    assert set(scan.projection_steps) == {(2,)}
    assert scan.flat_reads == [(2, "all")]


def test_flats_are_sampled_evenly():
    from mobato.loaders.base import spread
    assert spread(20, 5).tolist() == [0, 5, 10, 14, 19]
    assert spread(3, 5).tolist() == [0, 1, 2]
    indices, flats = SyntheticScan().read_flats_sample(1, 4)
    assert flats.shape[0] == 4 and indices.tolist() == [0, 3, 6, 9]


def test_no_beam_current_scaling_when_switched_off(tmp_path):
    from mobato.loaders.base import LoaderCorrections

    class Scaled(SyntheticScan):
        def corrections(self, index):
            return LoaderCorrections(intensity_scale=np.full(self.n_steps, 2.0))

    config = _config(tmp_path)
    off = config.replace(prep=config.prep.replace(beam_current_correction=False))
    plain = detect_background(SyntheticScan(), off)
    scaled = detect_background(Scaled(), off)
    assert np.allclose(plain.frame_preview, scaled.frame_preview)


def test_the_flat_fit_leaves_out_pixels_that_are_mostly_dark_current():
    from types import SimpleNamespace
    from mobato.prep import Preparer
    dark = np.full((4, 6), 100.0)
    # Dark-subtracted mean flats of two groups: the left column is faint in
    # one group only, the right one bright in both.
    flats = np.full((2, 4, 6), 500.0)
    flats[1, :, 0] = 80.0
    mask = np.zeros((4, 6), dtype=bool)
    mask[:, [0, 5]] = True
    preparer = SimpleNamespace(dark=dark, mask=mask, bases=None, mean_flats=flats)
    config = PrepConfig(background_min_flat_over_dark=2.0)
    kept = Preparer._enough_counts(preparer, config)
    assert kept[:, 5].all() and not kept[:, 0].any()
    with pytest.raises(ValueError, match="background_min_flat_over_dark"):
        Preparer._enough_counts(preparer, PrepConfig(background_min_flat_over_dark=10.0))
