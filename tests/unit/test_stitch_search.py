"""Finding the stitch offset: opposing pairs, the guess, the sweep."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mobato.pipeline import stitch_search
from mobato.recon.stitch import StitchGeometry, stitch_pair

FULL = 240          # width of the whole field, axis at its centre
HALF = 150          # width of one half-projection
ROWS = 48


def _blobs(seed=1):
    rng = np.random.default_rng(seed)
    return [(rng.uniform(-90, 90), rng.uniform(-90, 90), rng.uniform(3, 12),
             rng.uniform(0.2, 1.0), rng.integers(0, ROWS - 8))
            for _ in range(60)]


def _full(theta, blobs, wall=True):
    """Transmission of the whole field at `theta`: blobs of limited height,
    and a container wall concentric with the axis."""
    s = np.arange(FULL) - FULL / 2 + 0.5
    thickness = np.zeros((ROWS, FULL))
    c, sn = np.cos(theta), np.sin(theta)
    for x, y, r, a, top in blobs:
        u = x * c + y * sn
        chord = a * 2 * np.sqrt(np.clip(r ** 2 - (s - u) ** 2, 0, None))
        thickness[top:top + 8] += chord
    if wall:
        outer, inner = 112.0, 106.0
        shell = (2 * np.sqrt(np.clip(outer ** 2 - s ** 2, 0, None))
                 - 2 * np.sqrt(np.clip(inner ** 2 - s ** 2, 0, None)))
        thickness += shell
    return np.exp(-0.01 * thickness)


def _halves(theta, blobs, side):
    """The half-projections at theta and theta+180 with the axis `side`."""
    start = FULL // 2 - (HALF - 30) if side == "right" else FULL // 2 - 30
    a = _full(theta, blobs)[:, start:start + HALF]
    b = _full(theta + np.pi, blobs)[:, start:start + HALF]
    return a, b


#: Overlap 2 x 30 px, so the offset is HALF - 60.
TRUE_OFFSET = HALF - 60


@pytest.mark.parametrize("side", ["left", "right"])
def test_stitching_joins_the_halves_for_either_axis_side(side):
    blobs = _blobs()
    a, b = _halves(0.4, blobs, side)
    joined = stitch_pair(a, b, StitchGeometry(TRUE_OFFSET), "T", axis_side=side)
    assert joined.shape[1] == FULL
    assert np.allclose(joined, _full(0.4, blobs), atol=1e-6)


def test_the_guess_finds_the_offset_and_the_side_despite_the_wall():
    blobs = _blobs()
    thetas = np.linspace(0, np.pi, 8, endpoint=False)
    frames = [_halves(t, blobs, "right") for t in thetas]
    guess = stitch_search.guess_from_frames(
        frames, [(k, k + 8) for k in range(8)], rows_fraction=1.0)
    assert guess.axis_side == "right"
    assert abs(guess.offset_px - TRUE_OFFSET) < 1.0
    assert guess.correlation > 0.95
    other = next(c for c in guess.curves if c.side == "left")
    assert other.best[1] < guess.correlation
    assert "axis on the right" in guess.describe()


def test_half_turn_pairs_find_the_opposite_projection():
    angles = np.arange(0, 360, 0.5)
    pairs = stitch_search.half_turn_pairs(angles)
    assert len(pairs) == 360
    assert pairs[0] == (0, 360) and pairs[-1] == (359, 719)
    # A scan short of a full turn has no partner for its last half-turn.
    assert len(stitch_search.half_turn_pairs(np.arange(0, 270, 0.5))) == 180


def test_candidates_start_at_the_guess_and_spread_out():
    values = stitch_search.candidates_around(100.0, 10.0, 5)
    assert values[0] == 100.0
    assert sorted(values) == [90.0, 95.0, 100.0, 105.0, 110.0]
    assert [abs(v - 100) for v in values] == sorted(abs(v - 100) for v in values)


class _Metadata:
    def __init__(self, angles):
        self.angles = angles
        self.pixel_size_m = 1e-6
        self.propagation_distance_m = 0.5
        self.energy_ev = 40000.0

    def overridden_by(self, geometry):
        return self


class _Loader:
    def __init__(self, angles):
        self.angles = angles

    def metadata(self):
        return _Metadata(self.angles)


def _backend(projections, geometry, **params):
    """Stands in for the reconstruction: the mean over the angles."""
    assert projections.shape[0] == geometry.n_angles
    return projections.mean(axis=0)


def test_a_sweep_writes_previews_and_scores_in_order(tmp_path, monkeypatch):
    from mobato.config import RunConfig, ScanConfig, StitchConfig
    from mobato.io import Layout, TiffWriter

    angles = np.arange(0, 360, 18.0)            # 20 projections, 10 pairs
    config = RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="s"),
        stitch=StitchConfig(enabled=True, axis_side="right"))
    writer = TiffWriter(Layout(root=tmp_path, scan="s",
                               subdir=config.results_subdir), clip={})
    blobs = _blobs()
    for index, angle in enumerate(angles):
        a, _ = _halves(np.radians(angle), blobs, "right")
        writer.write("T", index, a)

    import mobato.loaders
    import mobato.recon
    monkeypatch.setattr(mobato.loaders, "create_loader",
                        lambda *args, **kwargs: _Loader(angles))
    monkeypatch.setattr(mobato.recon, "create_backend", lambda name: _backend)

    values = stitch_search.candidates_around(TRUE_OFFSET, 4, 3)
    results = stitch_search.run_stitch_sweep(
        config, values, row=10, binning=2, guess=TRUE_OFFSET)
    assert [r["offset"] for r in results] == values
    assert all("score" in r for r in results), results

    directory = stitch_search.sweep_dir(config, "T", 10)
    written = stitch_search.read_scores(directory)
    assert set(written) == set(values)
    assert written[TRUE_OFFSET]["guess"] and not written[values[1]]["guess"]
    assert stitch_search.preview_path(directory, TRUE_OFFSET).is_file()
    assert directory.name == "T_row0010"


def test_the_overlap_correlation_matches_the_direct_sum():
    rng = np.random.default_rng(3)
    frames = [(rng.random((6, 50)), rng.random((6, 50))) for _ in range(3)]
    for side in ("left", "right"):
        curve = stitch_search.overlap_curve(frames, side, min_overlap=4)
        for offset, score in zip(curve.offsets, curve.scores):
            m = 50 - int(offset)
            cross = var_a = var_b = 0.0
            for first, second in frames:
                if side == "left":
                    a, b = first[:, :m], second[:, :m][:, ::-1]
                else:
                    a, b = first[:, 50 - m:], second[:, 50 - m:][:, ::-1]
                a = a - a.mean(axis=1, keepdims=True)
                b = b - b.mean(axis=1, keepdims=True)
                cross += (a * b).sum()
                var_a += (a * a).sum()
                var_b += (b * b).sum()
            assert score == pytest.approx(cross / np.sqrt(var_a * var_b), abs=1e-9)


def test_the_phase_sweep_integrates_pair_by_pair_in_processes(tmp_path, monkeypatch):
    from mobato.config import RunConfig, ScanConfig, StitchConfig
    from mobato.io import Layout, TiffWriter
    from mobato.post.integrate import create_integrator

    angles = np.arange(0, 360, 18.0)            # 10 pairs
    config = RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="s"),
        stitch=StitchConfig(enabled=True, axis_side="right"))
    writer = TiffWriter(Layout(root=tmp_path, scan="s",
                               subdir=config.results_subdir), clip={})
    rng = np.random.default_rng(5)
    for index in range(len(angles)):
        writer.write("dx", index, rng.normal(size=(80, HALF)).astype(np.float32))
        writer.write("dy", index, rng.normal(size=(80, HALF)).astype(np.float32))

    import mobato.loaders
    import mobato.recon
    monkeypatch.setattr(mobato.loaders, "create_loader",
                        lambda *args, **kwargs: _Loader(angles))
    stacks = []

    def keep_stack(projections, geometry, **params):
        stacks.append(projections)
        return projections.mean(axis=0)

    monkeypatch.setattr(mobato.recon, "create_backend", lambda name: keep_stack)
    monkeypatch.setattr(stitch_search, "PHASE_CHUNK", 3)   # several chunks
    results = stitch_search.run_stitch_sweep(
        config, [TRUE_OFFSET], row=30, channel="Int_q", binning=1, workers=2)
    assert "score" in results[0], results
    assert stacks[0].shape == (10, stitch_search.SWEEP_ROWS, HALF + TRUE_OFFSET)

    # The same rows as integrating each stitched band directly, in pair order.
    layout = Layout(root=tmp_path, scan="s", subdir=config.results_subdir)
    pairs = stitch_search.half_turn_pairs(angles)
    top = 30 + stitch_search.SWEEP_ROWS // 2 - stitch_search.PHASE_BAND // 2
    integrator = create_integrator("fourier")
    from mobato.io.writers import read_tiff
    i, j = pairs[7]
    band = slice(top, top + stitch_search.PHASE_BAND)
    dx = stitch_pair(read_tiff(layout.path("dx", i))[band], read_tiff(layout.path("dx", j))[band],
                     StitchGeometry(TRUE_OFFSET), "dx", axis_side="right")
    dy = stitch_pair(read_tiff(layout.path("dy", i))[band], read_tiff(layout.path("dy", j))[band],
                     StitchGeometry(TRUE_OFFSET), "dy", axis_side="right")
    phase = integrator(dx, dy, energy_ev=40000.0, distance_m=0.5, pixel_size_m=1e-6,
                       mask=None, residual=None, residual_threshold=1e6,
                       ramp_order=config.post.ramp_order)
    rows = slice(30 - top, 30 - top + stitch_search.SWEEP_ROWS)
    assert np.allclose(stacks[0][7], np.asarray(phase, dtype=np.float32)[rows],
                       atol=1e-5)
