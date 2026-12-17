"""Overlap levelling of stitched dx, and the row low-pass of the Fourier integrator."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.post import create_integrator
from mobato.post.integrate import row_integrated, wavevector
from mobato.recon.stitch import StitchGeometry, stitch_pair

ENERGY, DISTANCE, PIXEL = 37500.0, 0.7, 1.35e-6
H, W, OFFSET = 40, 300, 240                     # half width, offset: 60 overlap columns


def _true_phase(rows=H, width=W + OFFSET):
    """A dome over the joined width, air in the outer 110 columns of each side."""
    x = np.arange(width) - (width - 1) / 2
    r = (width - 2 * 110) / 2
    dome = r * np.clip(1 - (x / r) ** 2, 0, None) ** 2
    return np.repeat(dome[None, :], rows, axis=0)


def _halves(phase, bias):
    """The two half projections whose join (axis on the left) is `phase`; each
    has `bias(column)` added to its dx in its own detector columns."""
    dx = np.gradient(phase, axis=1)
    left, right = dx[:, :W], dx[:, OFFSET:OFFSET + W]
    columns = np.arange(W)
    first = right + bias(columns)[None, :]
    second = -np.fliplr(left) + bias(columns)[None, :]
    return first, second, dx


def _phase_error(joined, phase):
    rows = row_integrated(joined)
    return np.abs(rows - (phase - phase[:, :1])).max() / phase.max()


@pytest.mark.parametrize("bias", [lambda u: 0.02 * (u < W - 105),
                                  lambda u: 0.01 - 0.03 * (u < W - 105)])
def test_overlap_levelling_removes_a_bias_that_differs_from_the_air_strip(bias):
    """A dx bias in each half's outer air strip (the levelling columns) that
    differs from the bias over the rest of the half."""
    phase = _true_phase()
    first, second, _ = _halves(phase, bias)
    geometry = StitchGeometry(float(OFFSET))
    air = stitch_pair(first, second, geometry, "dx", levelling="air")
    overlap = stitch_pair(first, second, geometry, "dx", levelling="overlap")
    assert _phase_error(overlap, phase) < 0.65 * _phase_error(air, phase)


def test_overlap_levelling_rows_sum_to_zero():
    phase = _true_phase()
    first, second, _ = _halves(phase, lambda u: 0.05 * np.sin(u / 40))
    joined = stitch_pair(first, second, StitchGeometry(float(OFFSET)), "dx")
    assert np.abs(joined.sum(axis=1)).max() < 1e-9


def test_overlap_levelling_leaves_other_channels():
    a, b = np.random.default_rng(0).normal(size=(2, H, W))
    geometry = StitchGeometry(float(OFFSET))
    for channel in ("dy", "T"):
        assert np.allclose(stitch_pair(a, b, geometry, channel, levelling="air"),
                           stitch_pair(a, b, geometry, channel, levelling="overlap"),
                           equal_nan=True)


def test_unknown_levelling_is_refused():
    a = np.zeros((H, W))
    with pytest.raises(ValueError, match="levelling"):
        stitch_pair(a, a, StitchGeometry(float(OFFSET)), "dx", levelling="edges")


def test_row_lowpass_keeps_the_broad_phase_when_dy_misses_an_edge():
    """A sample whose top surface lies inside the frame; dy misses the jump
    there. The broad phase below it comes out right only with the row
    low-pass."""
    rows, width = 160, 400
    dome = _true_phase(rows, width)
    phase = dome * (np.arange(rows) >= 30)[:, None]
    dx = np.gradient(phase, axis=1)
    dy = np.gradient(phase, axis=0)
    dy[25:35] = 0.0
    scale = wavevector(ENERGY) / DISTANCE * PIXEL ** 2
    fourier = create_integrator("fourier")
    common = dict(energy_ev=ENERGY, distance_m=DISTANCE, pixel_size_m=PIXEL,
                  ramp_order=0, pre_ramp=False)
    plain = fourier(dx, dy, **common) / scale
    split = fourier(dx, dy, row_lowpass_px=8.0, **common) / scale
    below = slice(80, 150)

    def error(result):
        result = result - result[below, :20].mean()
        return np.abs(result[below] - phase[below]).mean() / phase[below].mean()

    assert error(split) < 0.02
    assert error(plain) > 3 * error(split)


def test_row_lowpass_keeps_different_air_levels_of_the_two_edges():
    """After overlap levelling the dx air levels of the two outer strips
    differ. The plane removed before the 2D integration must not reach the
    row low-pass, which would turn that difference into a parabola."""
    rows, width = 60, 400
    phase = _true_phase(rows, width)
    dx = np.gradient(phase, axis=1)
    dx[:, :200] += 0.05
    dx[:, 200:] -= 0.05
    dy = np.gradient(phase, axis=0)
    mask = np.zeros(dx.shape, bool)
    mask[:, 5:100] = mask[:, -100:-5] = True
    scale = wavevector(ENERGY) / DISTANCE * PIXEL ** 2
    result = create_integrator("fourier")(dx, dy, energy_ev=ENERGY, distance_m=DISTANCE,
                                          pixel_size_m=PIXEL, mask=mask, ramp_order=1,
                                          row_lowpass_px=8.0) / scale
    expected = row_integrated(dx)
    assert np.abs(result - expected)[:, 20:-20].max() < 0.01 * phase.max()


def test_row_lowpass_must_be_positive():
    with pytest.raises(ValueError, match="row_lowpass_px"):
        create_integrator("fourier")(np.zeros((8, 8)), np.zeros((8, 8)), energy_ev=ENERGY,
                                     distance_m=DISTANCE, pixel_size_m=PIXEL,
                                     row_lowpass_px=0.0)


def test_the_block_smoothing_matches_a_gaussian():
    from scipy.ndimage import gaussian_filter
    from mobato.post.integrate import smooth
    rng = np.random.default_rng(1)
    image = gaussian_filter(rng.normal(size=(300, 700)), 20) * 100 + np.linspace(0, 5, 700)
    exact = gaussian_filter(image, 80.0, mode="nearest")
    assert np.abs(smooth(image, 80.0) - exact).max() < 0.02 * np.ptp(exact)


def test_two_writers_of_one_projection_do_not_collide(tmp_path, monkeypatch):
    """Each process writes its own temporary file; both writes succeed."""
    import os
    from mobato.io.layout import Layout
    from mobato.io.writers import get_writer
    writer = get_writer("tiff", Layout(root=tmp_path, scan="s", subdir="r"))
    data = np.ones((4, 5), np.float32)
    first = writer.write("dx_stitched", 3, data)
    monkeypatch.setattr(os, "getpid", lambda: 999999)
    assert writer.write("dx_stitched", 3, data) == first
    assert not list(first.parent.glob("*.partial"))
