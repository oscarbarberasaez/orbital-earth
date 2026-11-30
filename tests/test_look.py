import math

import numpy as np
import pytest

from orbital_earth.look import (
    LUMA,
    METER_CAP,
    MID_GREY,
    TARGET_LEVEL,
    WHITE_BALANCE,
    AutoExposure,
    camera_look,
    earth_white,
    meter,
    sun_white,
)


def scene(level, size=64):
    image = np.full((size, size, 3), level, np.float32)
    image[: size // 4] = 0.0  # space above the limb
    return image


def test_average_metering_puts_the_median_of_the_lit_background_at_mid_grey():
    image = scene(0.02)
    image[40:44, 10:20] = 0.5  # a few bright clouds do not move it
    assert math.isclose(meter(image), 0.02 / MID_GREY, rel_tol=1e-6)
    assert meter(np.zeros((8, 8, 3), np.float32)) is None


def test_without_lit_background_the_target_highlights_set_the_white():
    # the Earth has left the field: a thin, faint glow of the limb and a sunlit target
    image = np.zeros((100, 100, 3), np.float32)
    image[97:] = 0.02  # 3 % of the frame
    image[45:55, 45:55] = 1.2
    alpha = np.zeros((100, 100), np.float32)
    alpha[45:55, 45:55] = 1.0
    assert math.isclose(meter(image, alpha), 1.2 / TARGET_LEVEL, rel_tol=1e-6)
    image[60:] = 0.3  # the Earth back in the field
    assert math.isclose(meter(image, alpha), 0.3 / MID_GREY, rel_tol=1e-6)


def test_auto_exposure_follows_a_change_smoothly_and_within_its_rate_limit():
    auto = AutoExposure(tau_s=0.7, max_ev_per_s=2.0)
    first = auto.update(scene(0.02), 0.1)
    assert math.isclose(first, 0.02 / MID_GREY, rel_tol=1e-6)
    evs = [math.log2(auto.update(scene(0.32), 0.1)) for _ in range(60)]  # 4 EV brighter
    steps = np.diff([math.log2(first)] + evs)
    assert np.all(steps >= 0) and np.all(steps <= 2.0 * 0.1 + 1e-9)
    assert abs(evs[-1] - math.log2(0.32 / MID_GREY)) < 0.01  # settled after 6 s


def test_auto_exposure_keeps_the_exposure_when_there_is_nothing_to_meter():
    auto = AutoExposure()
    white = auto.update(scene(0.05), 0.1)
    assert auto.update(np.zeros((16, 16, 3), np.float32), 0.1) == white


def test_earth_white_does_not_darken_a_sunlit_overcast_beyond_the_cap():
    sun_cosine = 0.6
    dark_sea = scene(0.02)  # metering opens the exposure: kept
    assert math.isclose(earth_white(dark_sea, sun_cosine), meter(dark_sea), rel_tol=1e-6)
    overcast = scene(0.9)  # a whole cloud deck: the metering would grey it
    assert meter(overcast) > METER_CAP * sun_white(sun_cosine)
    assert math.isclose(earth_white(overcast, sun_cosine), METER_CAP * sun_white(sun_cosine))
    assert earth_white(np.zeros((8, 8, 3), np.float32), sun_cosine) == sun_white(sun_cosine)
    low = math.sin(math.radians(12.0))  # a Sun at 12 deg still caps it
    assert math.isclose(earth_white(overcast, low), METER_CAP * sun_white(low))


def test_the_exposure_scales_with_the_luminance_of_k_rgb():
    # radiances twice as large (k_rgb doubled) give a white twice as large: the same image
    image = scene(0.9)
    w1 = earth_white(image, 0.6)
    w2 = earth_white(2 * image, 0.6, k_luminance=2.0)
    assert math.isclose(w2, 2 * w1, rel_tol=1e-6)


def test_earth_white_leaves_a_low_sun_scene_to_the_metering():
    hazy = scene(0.9)  # a low Sun: mostly the air's light
    assert math.isclose(earth_white(hazy, 0.1), meter(hazy), rel_tol=1e-6)


def test_the_solar_disc_glare_is_round_and_leaves_the_frame_dark_away_from_it():
    # a 25 px Sun at 1e6 times the white in a black 1080p frame
    h, w = 1080, 1920
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.zeros((h, w, 3), np.float32)
    image[(yy - 540) ** 2 + (xx - 960) ** 2 <= 12**2] = 1e6
    out = camera_look(image, 1.0)[..., 1].astype(int)
    assert out[540, 960] == 255
    assert out[540, 960 + 60] < 255  # a white core a few disc radii wide
    assert out[540, 960 + 150] < 128  # and a halo that fades
    for r in (40, 80, 120, 160):  # round: the same along the axis and the diagonal
        d = round(r / math.sqrt(2))
        assert abs(out[540, 960 + r] - out[540 + d, 960 + d]) <= 3


def test_metering_spares_a_wide_saturated_band_but_not_bright_white_clouds():
    # an orange twilight layer at 3x the median-metered white over a quarter of the frame is
    # brought to 1.3x; the same area of white cloud at 3x keeps the median metering
    base = scene(0.05, size=80)
    orange = base.copy()
    orange[20:40] = (0.6, 0.15, 0.02)
    cloud = base.copy()
    cloud[20:40] = 0.6
    plain = meter(cloud)
    assert plain == pytest.approx(float(np.median(cloud[20:].reshape(-1, 3) @ LUMA)) / MID_GREY)
    spared = meter(orange)
    x = orange[20:40].reshape(-1, 3)[0] * np.asarray(WHITE_BALANCE) / spared
    assert x.max() == pytest.approx(1.3, rel=1e-3)


def test_a_reddened_solar_disc_in_the_frame_does_not_close_the_exposure():
    base = scene(0.05, size=200)  # the Sun well under 0.5 % of the frame, as on a camera
    base[50:100] = (0.6, 0.15, 0.02)
    with_sun = base.copy()
    with_sun[20:26, 80:86] = (400.0, 40.0, 0.1)
    assert math.isclose(meter(with_sun), meter(base), rel_tol=0.05)


def test_daylight_balance_turns_sunlit_white_into_neutral_grey():
    from orbital_earth.radiometry import CameraModel

    model = CameraModel()
    white_panel = np.array(model.k) * np.asarray(model.balance)
    assert np.allclose(white_panel, white_panel[1], rtol=1e-12)


def test_auto_balance_neutralises_the_lit_background_and_ignores_the_target():
    from orbital_earth.look import auto_balance

    image = scene(0.0)
    image[16:] = (0.3, 0.4, 0.6)  # a bluish lit Earth below black space
    image[30:34, 30:34] = (2.0, 0.1, 0.1)  # a red target
    alpha = np.zeros(image.shape[:2], np.float32)
    alpha[30:34, 30:34] = 1.0
    gains = auto_balance(image, alpha)
    assert gains[1] == 1.0
    assert np.allclose(np.array((0.3, 0.4, 0.6)) * gains, 0.4, rtol=1e-6)
    assert auto_balance(np.zeros((8, 8, 3), np.float32)) is None
    out = camera_look(image, 1.0, balance=gains)
    assert abs(int(out[40, 5, 0]) - int(out[40, 5, 2])) <= 1  # the Earth rendered grey


def test_camera_model_auto_balance():
    from orbital_earth.radiometry import CameraModel

    auto = CameraModel(white_balance="auto")
    assert auto.automatic and not CameraModel().automatic
    assert auto.balance == CameraModel().balance  # the daylight gains as the fallback
    with pytest.raises(ValueError):
        _ = CameraModel(white_balance="cloudy").balance



def test_a_camera_in_manual_mode_renders_the_iso_mid_grey_at_18_percent():
    # ISO 12232: the luminance 10 N^2 / (q S t) renders as 18 % grey; twice the exposure
    # time, twice the linear output (the ISO response is linear below its soft clip)
    from orbital_earth import look

    t, n, s = 1 / 640, 22.0, 640.0
    grey = 10 * n**2 / (look.ISO_Q * s * t)  # cd m-2
    rad = np.full((2, 2, 3), grey / look.SUN_PANEL_CD_M2, np.float32)  # k_luminance 1, grey
    img = look.photo_look(rad, t, n, s, balance=(1.0, 1.0, 1.0))
    lin = ((img / 255 + 0.055) / 1.055) ** 2.4
    assert lin.mean() == pytest.approx(0.18, rel=0.02)
    img2 = look.photo_look(rad, 2 * t, n, s, balance=(1.0, 1.0, 1.0))
    lin2 = ((img2 / 255 + 0.055) / 1.055) ** 2.4
    assert lin2.mean() == pytest.approx(0.36, rel=0.03)
    # the white of exposure_white is the luminance that renders as 1 before the curve
    w = look.exposure_white(t, n, s)
    assert w * look.SUN_PANEL_CD_M2 * 0.18 == pytest.approx(grey, rel=1e-6)


def test_the_look_on_tensors_matches_numpy():
    import torch

    from orbital_earth import look

    rng = np.random.default_rng(1)
    rad = (rng.random((96, 128, 3)) ** 3).astype(np.float32) * 0.8
    rad[40:44, 60:64] = 500.0  # a solar disc: the wide glare wings
    white = look.earth_white(rad, 0.6)
    assert look.earth_white(torch.from_numpy(rad), 0.6) == pytest.approx(white, rel=1e-6)
    a = look.camera_look(rad, white)
    b = look.camera_look(torch.from_numpy(rad), white).numpy()
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
    assert look.auto_balance(torch.from_numpy(rad)) == pytest.approx(look.auto_balance(rad))
    c = look.photo_look(rad, 1 / 640, 16, 640)
    d = look.photo_look(torch.from_numpy(rad), 1 / 640, 16, 640).numpy()
    assert np.abs(c.astype(int) - d.astype(int)).max() <= 1


def test_a_sequence_exposure_is_planned_without_lag():
    from orbital_earth import look

    # a step from day to night at frame 50 (17 stops) and a frame with nothing to meter
    metered = [0.4] * 50 + [1e-7] * 50
    metered[70] = None
    whites = look.plan_exposure(metered, sigma=2.0, night_white=2e-6, dusk=1.0)
    assert len(whites) == 100 and all(w > 0 for w in whites)
    assert whites[10] == pytest.approx(0.4) and whites[90] == pytest.approx(2e-6)  # the floor
    assert whites[70] == pytest.approx(2e-6)  # the gap filled from its neighbours
    # centred: half-way at the step, not later (no lag)
    assert math.log2(whites[49]) > math.log2(0.4 * 2e-6) / 2 > math.log2(whites[50])
    assert all(a >= b for a, b in zip(whites[:-1], whites[1:], strict=True))  # monotonic
    # the twilight follows only part of the darkening: day and night kept, darker in between
    dusk = look.plan_exposure(metered, sigma=2.0, night_white=2e-6)
    assert dusk[10] == pytest.approx(0.4) and dusk[90] == pytest.approx(2e-6)
    assert all(a >= b for a, b in zip(dusk[:-1], dusk[1:], strict=True))
    assert all(d >= w * (1 - 1e-9) for d, w in zip(dusk, whites, strict=True))
    assert dusk[50] > 2 * whites[50]  # mid-step: a higher white, a darker frame
    # the brightest 3 % kept below twice the white
    rad = np.zeros((10, 10, 3), np.float32)
    rad[:, :] = 0.1
    rad[0, :5] = 2.0  # 5 % bright
    assert look.sequence_meter(rad, 0.3) == pytest.approx(1.0, rel=1e-3)
    assert look.sequence_meter(rad[1:], 0.3) == pytest.approx(0.3)  # no bright part left
