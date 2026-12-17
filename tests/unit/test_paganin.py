"""Paganin's filter on the step-mean transmission, the materials' delta and
beta, and the stage writing a run of its own."""

from __future__ import annotations

import numpy as np
import pytest

from mobato import optics
from mobato.pipeline.paganin import normalise, paganin_filter

GEOMETRY = dict(distance_m=0.4, wavelength=optics.wavelength_m(20000.0),
                pixel_size_m=1.28e-6)


def test_the_filter_smooths_and_keeps_the_mean():
    rng = np.random.default_rng(0)
    image = 0.6 + 0.05 * rng.standard_normal((128, 160))
    filtered = paganin_filter(image, delta_beta=500, **GEOMETRY)
    assert filtered.shape == image.shape and filtered.dtype == np.float32
    assert filtered.std() < 0.3 * image.std()
    assert abs(filtered.mean() - image.mean()) < 2e-3
    # No filter at delta/beta 0.
    assert np.allclose(paganin_filter(image, delta_beta=0, **GEOMETRY), image,
                       atol=1e-6)


def test_more_delta_beta_smooths_more():
    image = np.ones((64, 64))
    image[:, 32:] = 0.5
    edge = [np.abs(np.diff(paganin_filter(image, delta_beta=value, **GEOMETRY)[32]))
            .max() for value in (10, 100, 1000)]
    assert edge[0] > edge[1] > edge[2]


def test_the_filter_matches_the_kernel_of_the_desy_script():
    """1 / (1 + z (delta/mu) k^2) with mu = 4 pi beta / lambda, k angular."""
    image = np.zeros((64, 64))
    image[32, 32] = 1.0
    gamma = 300.0
    mine = paganin_filter(image, delta_beta=gamma, pad=0, **GEOMETRY)
    k = 2 * np.pi * np.fft.fftfreq(64, d=GEOMETRY["pixel_size_m"])
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    delta_over_mu = gamma * GEOMETRY["wavelength"] / (4 * np.pi)
    theirs = np.real(np.fft.ifft2(np.fft.fft2(image)
                                  / (1 + GEOMETRY["distance_m"] * delta_over_mu * k2)))
    assert np.allclose(mine, theirs, atol=1e-6)


def test_the_background_sets_the_free_beam_to_one():
    image = np.full((10, 20), 0.8)
    mask = np.zeros_like(image, dtype=bool)
    mask[:, :3] = True
    assert np.allclose(normalise(image, mask), 1.0)
    assert normalise(image, None) is image


def test_water_and_a_silver_stain_at_20_kev():
    pytest.importorskip("xraylib")
    water = optics.BULK["water"]
    delta, beta = optics.refractive_index(water, 20000.0)
    assert delta == pytest.approx(5.76e-7, rel=0.02)
    assert optics.attenuation_per_cm(water, 20000.0) == pytest.approx(0.81, rel=0.03)
    # A stain's contrast to water: below its own delta/beta by water's delta,
    # water's beta being small beside silver's.
    silver = optics.STAINS["Ag"]
    contrast = optics.delta_beta(silver, water, 20000.0)
    delta_s, beta_s = optics.refractive_index(silver, 20000.0)
    assert contrast == pytest.approx((delta_s - delta) / (beta_s - beta))
    assert contrast < optics.delta_beta(None, silver, 20000.0)
    assert 30 < contrast < 70
    assert optics.delta_beta(None, water, 20000.0) == pytest.approx(1443, rel=0.03)
