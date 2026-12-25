import numpy as np
import pytest

from orbital_worlds.data import ozone
from orbital_worlds.radiometry import (
    LUMA,
    XYZ_TO_SRGB,
    CameraModel,
    cie1931,
    fit_k_rgb,
    sun_rgb,
)


def test_the_srgb_matrix_follows_from_its_primaries_and_d65():
    # Lindbloom's XYZ to linear sRGB matrix: the inverse of the matrix whose columns are the
    # primaries (IEC 61966-2-1: x, y of R, G, B) in XYZ, each scaled so that they add up to the
    # D65 white (X, Y, Z = 0.95047, 1, 1.08883); his values are this, rounded to 7 decimals
    xy = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
    primaries = np.stack([xy[:, 0] / xy[:, 1], np.ones(3), (1 - xy.sum(axis=1)) / xy[:, 1]])
    scale = np.linalg.solve(primaries, np.array([0.95047, 1.0, 1.08883]))
    derived = np.linalg.inv(primaries * scale)
    assert np.array_equal(np.round(derived, 7), XYZ_TO_SRGB)


def test_the_ozone_channel_means_are_weighted_means():
    w = np.arange(360.0, 831.0)
    assert np.all(ozone.responses(w) >= 0) and np.any(ozone.responses(w, signed=True) < 0)
    # a constant cross section is its own mean in every channel, with or without the lobes
    for signed in (False, True):
        assert np.allclose(ozone.channel_means(w, np.full(w.shape, 2e-21), signed), 2e-21)
    # one absorbing only beyond 600 nm weighs most in the red and least in the blue
    means = ozone.channel_means(w, np.where(w > 600.0, 1.0, 0.0))
    assert 1 > means[0] > means[1] > means[2] >= 0


def test_the_colour_matching_functions_have_equal_areas():
    # the CIE 1931 functions are normalised so that an equal-energy spectrum has X = Y = Z
    w = np.arange(360.0, 831.0)
    area = cie1931(w).sum(axis=0)
    assert np.allclose(area / area[1], 1.0, atol=0.01)
    assert cie1931([555.0])[0, 1] == pytest.approx(1.0, abs=0.02)  # peak of the luminosity


def test_the_sun_is_warmer_than_d65_and_has_unit_luminance():
    rgb = sun_rgb()
    assert float(LUMA @ rgb) == pytest.approx(1.0)
    assert rgb[0] > rgb[1] > rgb[2]  # 5772 K is redder than the 6504 K white point
    near_white = sun_rgb(6504.0)  # a blackbody near D65 is close to sRGB white
    assert np.allclose(near_white / near_white[1], 1.0, atol=0.06)


def test_camera_model_scale_balance_and_explicit_k():
    m = CameraModel(scale=2.0)
    assert m.k_luminance == pytest.approx(2.0)
    k = np.array(m.k)
    assert np.allclose(k * np.array(m.balance), k[1])
    explicit = CameraModel(k_rgb=(1.3, 1.15, 1.08), white_balance=(1.0, 1.0, 1.0))
    assert explicit.k == (1.3, 1.15, 1.08) and explicit.balance == (1.0, 1.0, 1.0)
    assert explicit.solar_irradiance[0] == pytest.approx(np.pi * 1.3)


def test_fit_k_rgb_recovers_the_panel_calibration():
    rng = np.random.default_rng(1)
    k = np.array([1.2, 1.0, 0.9])
    albedo = rng.uniform(0.1, 0.9, 50)
    cosine = rng.uniform(0.3, 1.0, 50)
    radiance = k * (albedo * cosine)[:, None] * (1 + rng.normal(0, 1e-3, (50, 3)))
    assert np.allclose(fit_k_rgb(radiance, albedo, cosine), k, rtol=2e-3)
