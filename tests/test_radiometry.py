import numpy as np
import pytest

from orbital_earth.radiometry import LUMA, CameraModel, cie1931, fit_k_rgb, sun_rgb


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
