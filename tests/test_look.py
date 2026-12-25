import math
import os

import numpy as np
import pytest

from orbital_worlds.look import (
    COLOUR_AREA,
    COLOUR_FLOOR,
    COLOUR_LEVEL,
    COLOUR_RATIO,
    GLARE_KNEE,
    GLARE_WINGS,
    LUMA,
    METER_CAP,
    MID_GREY,
    MIN_LIT_FRACTION,
    MIN_TARGET_PX,
    NIGHT_WHITE,
    TARGET_LEVEL,
    TOE,
    WHITE_BALANCE,
    AutoExposure,
    camera_look,
    dither,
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


def eclipse(target_level=8.5e-6, size=100):
    """A target in the Earth's shadow over a moonlit night: the lit background's median sets
    the night's floor, the target lit only by the night Earth many times brighter than it."""
    image = np.full((size, size, 3), 1.5e-7, np.float32)  # the moonlit ground
    image[: size // 4] = 0.0  # space
    image[40:60, 40:60] = target_level
    alpha = np.zeros((size, size), np.float32)
    alpha[40:60, 40:60] = 1.0
    return image, alpha


def test_at_night_a_target_in_eclipse_is_exposed_for_its_highlights():
    image, alpha = eclipse()
    assert meter(image, alpha) < NIGHT_WHITE  # the metering alone: under the night's floor
    assert earth_white(image, -0.6) == NIGHT_WHITE  # without a target: the city lights
    assert earth_white(image, -0.6, alpha) == pytest.approx(8.5e-6 / TARGET_LEVEL, rel=1e-6)
    # a faint target keeps the city lights' exposure; so does a target of a few pixels
    dim, alpha_dim = eclipse(target_level=1e-7)
    assert earth_white(dim, -0.6, alpha_dim) == NIGHT_WHITE
    small = np.zeros_like(alpha)
    small[50:52, 50:52] = 1.0
    assert earth_white(image, -0.6, small) == NIGHT_WHITE


def test_a_sequence_night_keeps_its_ratio_to_a_still_night():
    """NIGHT_WHITE was fitted on a night photograph (ISS070-E-75895, docs/model.md, Night side)
    and SEQUENCE_NIGHT_WHITE scaled with it: a sequence's night stays 1.15 EV darker than a
    still's, as the former 2e-6 against 9e-7."""
    from orbital_worlds import look

    assert pytest.approx(2e-6 / 9e-7, rel=0.01) == look.SEQUENCE_NIGHT_WHITE / NIGHT_WHITE


def test_the_night_target_rule_leaves_a_sunlit_or_low_sun_ground_unchanged():
    from orbital_worlds.look import _earth_white

    image, alpha = eclipse()
    for sun_cosine in (1e-3, 0.1, 0.2, 0.6):  # the ground under any Sun above the horizon
        old = max(_earth_white(image, sun_cosine, alpha, "average", 1.0, WHITE_BALANCE),
                  NIGHT_WHITE)  # fmt: skip
        assert earth_white(image, sun_cosine, alpha) == old


def test_the_night_target_rule_on_tensors_matches_numpy():
    import torch

    image, alpha = eclipse()
    rng = np.random.default_rng(2)
    image[40:60, 40:60] *= rng.random((20, 20, 3)).astype(np.float32) + 0.5
    white = earth_white(image, -0.6, alpha)
    assert white > NIGHT_WHITE
    tensor = earth_white(torch.from_numpy(image), -0.6, torch.from_numpy(alpha))
    assert tensor == pytest.approx(white, rel=1e-6)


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


def test_the_glare_of_a_coloured_source_keeps_its_colour():
    # an orange disc far above the white: its glare (bloom and wings) is orange, not the
    # yellow-olive a split per channel (red clipped at the knee, green not) made of it
    from orbital_worlds.look import glare_parts

    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.zeros((h, w, 3), np.float32)
    image[(yy - 128) ** 2 + (xx - 128) ** 2 <= 6**2] = np.array([40.0, 20.0, 5.0]) * 50
    normal, extra = glare_parts(image)
    for part in (normal, extra):
        lit = part[..., 1] > 0
        ratio = part[lit] / part[lit][:, 1:2]
        assert np.allclose(ratio, [2.0, 1.0, 0.25], rtol=1e-5)
    out = camera_look(image, 1.0).astype(float)
    r2 = (yy - 128) ** 2 + (xx - 128) ** 2
    ring = (r2 >= 25**2) & (r2 <= 40**2)
    r, g, b = (out[ring][:, c].mean() for c in range(3))
    assert r > g > b  # the halo stays orange


def test_the_dither_keeps_a_smooth_gradient_without_steps_and_black_and_white_exact():
    # a gradient of a tenth of a code a pixel: without the dither 8-bit codes draw steps ten
    # pixels wide; with it a column's mean follows the gradient to a few hundredths of a code
    from orbital_worlds.look import quantise

    h, w = 400, 300
    v = (100.0 + 0.1 * np.arange(w)) / 255.0
    srgb = np.repeat(np.broadcast_to(v[None, :], (h, w))[..., None], 3, axis=2)
    d = dither(h, w)
    assert d.min() > -1.0 and d.max() < 1.0
    assert abs(float(d.mean())) < 0.01
    codes = quantise(srgb, d)[..., 0].astype(float)
    assert np.abs(codes.mean(axis=0) - v * 255.0).max() < 0.15
    assert np.abs(np.round(v * 255.0)[None, :] - codes).max() <= 1  # at most a code away
    ends = quantise(np.stack([np.zeros((h, w)), np.ones((h, w)), np.zeros((h, w))], -1), d)
    assert (ends[..., 0] == 0).all() and (ends[..., 1] == 255).all()


def test_metering_spares_a_wide_saturated_band_but_not_bright_white_clouds():
    # an orange twilight layer far above the median-metered white over a quarter of the frame
    # is brought to COLOUR_LEVEL; the same area of white cloud at 3x keeps the median metering
    base = scene(0.05, size=80)
    orange = base.copy()
    orange[20:40] = (0.6, 0.15, 0.02)
    cloud = base.copy()
    cloud[20:40] = 0.6
    plain = meter(cloud)
    assert plain == pytest.approx(float(np.median(cloud[20:].reshape(-1, 3) @ LUMA)) / MID_GREY)
    spared = meter(orange)
    x = orange[20:40].reshape(-1, 3)[0] * np.asarray(WHITE_BALANCE) / spared
    assert x.max() == pytest.approx(COLOUR_LEVEL, rel=1e-3)


def test_a_reddened_solar_disc_in_the_frame_does_not_close_the_exposure():
    base = scene(0.05, size=200)  # the Sun well under 0.5 % of the frame, as on a camera
    base[50:100] = (0.6, 0.15, 0.02)
    with_sun = base.copy()
    with_sun[20:26, 80:86] = (400.0, 40.0, 0.1)
    assert math.isclose(meter(with_sun), meter(base), rel_tol=0.05)


def test_daylight_balance_turns_sunlit_white_into_neutral_grey():
    from orbital_worlds.radiometry import CameraModel

    model = CameraModel()
    white_panel = np.array(model.k) * np.asarray(model.balance)
    assert np.allclose(white_panel, white_panel[1], rtol=1e-12)


def test_auto_balance_neutralises_the_lit_background_and_ignores_the_target():
    from orbital_worlds.look import auto_balance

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
    from orbital_worlds.radiometry import CameraModel

    auto = CameraModel(white_balance="auto")
    assert auto.automatic and not CameraModel().automatic
    assert auto.balance == CameraModel().balance  # the daylight gains as the fallback
    with pytest.raises(ValueError):
        _ = CameraModel(white_balance="cloudy").balance



def test_a_camera_in_manual_mode_renders_the_iso_mid_grey_at_18_percent():
    # CIPA DC-004 (ISO 12232): the luminance 10 N^2 / (q S t) renders as 18 % grey; twice the
    # exposure time, twice the linear output (the ISO response is linear below its soft clip)
    from orbital_worlds import look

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

    from orbital_worlds import look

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


def test_the_tone_curve_is_aces_on_the_luminance_alike_in_numpy_torch_and_warp(monkeypatch):
    # the default look: no toe, the ACES curve on the luminance with the chromaticity kept
    # (look.tone), the same 8-bit image in NumPy, torch (CPU, and CUDA if there is one) and the
    # Warp kernels (on Warp's CPU backend; on CUDA if there is one); a synthetic radiance of
    # grey ramps, saturated colours below and above the white, and a solar disc (the wings)
    import importlib.util

    import torch

    from orbital_worlds import _look_torch, look

    assert look.TOE == 0.0 and look.MID_GREY == 0.18
    x = np.array([[0.02, 0.08, 0.3], [0.6, 0.3, 0.05], [3.0, 1.5, 0.2]], np.float32)
    y = x @ LUMA
    t = look.tone(x)
    assert np.allclose(t[:2] / t[:2, 1:2], x[:2] / x[:2, 1:2], rtol=1e-5)  # the colour kept
    assert np.allclose(t[:2] @ LUMA, look.aces(y[:2]), rtol=1e-5)  # ACES of the luminance
    assert t[2, 0] == 1.0 and t[2, 1] < 1.0  # a channel past 1 clipped, the others not
    h, w = 90, 160
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.repeat(np.linspace(0.0, 3.0, w, dtype=np.float32)[None, :, None], 3, 2)
    rad = np.repeat(rad, h, 0) * 0.3
    rad[30:50] *= np.array([1.0, 0.35, 0.08], np.float32)  # orange, from black past the white
    rad[60:75] *= np.array([0.15, 0.4, 1.0], np.float32)  # blue
    rad[(yy - 80) ** 2 + (xx - 140) ** 2 <= 9] = 1e4  # a solar disc
    white = 0.3
    ref = look.camera_look(rad, white).astype(int)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        for fast in (False, True):
            if fast and importlib.util.find_spec("warp") is None:
                continue
            fast_look = None
            if fast:  # orbital_worlds.fast needs Warp: imported only with it
                from orbital_worlds.fast import look as fast_look

            monkeypatch.setattr(_look_torch, "_fast_look", lambda dev, m=fast_look: m)
            out = look.camera_look(torch.from_numpy(rad).to(device), white).cpu().numpy()
            d = np.abs(out.astype(int) - ref)
            assert d.max() <= 1, (device, fast)
            assert (d > 0).mean() <= 4e-3, (device, fast)


def test_a_sequence_exposure_is_planned_without_lag():
    from orbital_worlds import look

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
    # the brightest 3 % kept below SEQUENCE_LEVEL (1.2) times the white
    rad = np.zeros((10, 10, 3), np.float32)
    rad[:, :] = 0.1
    rad[0, :5] = 2.0  # 5 % bright
    assert look.sequence_meter(rad, 0.3) == pytest.approx(2.0 / look.SEQUENCE_LEVEL, rel=1e-3)
    assert look.sequence_meter(rad[1:], 0.3) == pytest.approx(0.3)  # no bright part left


def test_a_live_sequence_exposure_goes_through_a_dawn_without_a_jump():
    from orbital_worlds import look

    # the terminator crossing the ground seen, a twilight over 15 % of it between a night at
    # 2e-6 and a sunlit ground at 0.3, the mean Sun cosine growing with the lit part
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 4000)
    texture = rng.uniform(0.6, 1.4, x.size)
    live, still = [], []
    for edge in np.linspace(-0.2, 1.0, 241):
        s = np.clip((edge - x) / 0.15, 0, 1)
        lum = (2e-6 * (0.3 / 2e-6) ** s * texture).astype(np.float32)
        cosine = 0.3 * float(s.mean())
        live.append(math.log2(look.sequence_white(lum, cosine)))
        still.append(math.log2(earth_white(np.repeat(lum[:, None], 3, 1), cosine)))
    live, still = np.array(live), np.array(still)
    assert live[-1] - live[0] > 14  # from the night to the day
    # every frame within 0.75 EV of the one before and the way up almost monotonic, where the
    # still's metering jumps by ~4 EV and overshoots the day by ~2 EV (switching rules)
    assert np.abs(np.diff(live)).max() < 0.75
    assert (np.maximum.accumulate(live) - live).max() < 0.1
    assert np.abs(np.diff(still)).max() > 3 and (np.maximum.accumulate(still) - still).max() > 1.5


def test_a_live_sequence_exposure_follows_the_light_by_day():
    from orbital_worlds import look

    day = sun_white(1.0)
    sea, overcast = np.full(1000, 0.02, np.float32), np.full(1000, 0.6, np.float32)
    # a dark sea opens the exposure by SEQUENCE_OPEN EV at most, an overcast closes it by
    # METER_CAP at most: the content moves it within that band only
    assert look.sequence_white(sea, 1.0) == pytest.approx(day * 2.0**-look.SEQUENCE_OPEN)
    assert earth_white(np.repeat(sea[:, None], 3, 1), 1.0) == pytest.approx(0.02 / MID_GREY)
    assert look.sequence_white(overcast, 1.0) == pytest.approx(METER_CAP * day)
    assert look.sequence_white(sea, 1.0, open_ev=0.5) == pytest.approx(day * 2.0**-0.5)
    # under the night's floor: the night's white; a bright cloud's 0.5 % by day changes nothing
    # (the Earth's highlights rule stays under the band's bottom by day)
    night = np.full(1000, 1e-7, np.float32)
    assert look.sequence_white(night, 0.0) == pytest.approx(look.SEQUENCE_NIGHT_WHITE)
    clouds = sea.copy()
    clouds[:8] = 0.9
    assert look.sequence_white(clouds, 1.0) == pytest.approx(day * 2.0**-look.SEQUENCE_OPEN)
    # a sunlit target: alone (no Earth seen) or covering SEQUENCE_TARGET_SHARE of the Earth
    # seen it sets the exposure (not burnt); a small one moves it by its share of the way; by
    # day the Earth sets it
    target = np.full(200, 0.5, np.float32)
    bound = math.log2(0.5 / TARGET_LEVEL)
    floor = math.log2(look.SEQUENCE_NIGHT_WHITE)
    assert look.sequence_white(night[:0], 0.0, target) == pytest.approx(0.5 / TARGET_LEVEL)
    assert look.sequence_white(night[:600], 0.0, target) == pytest.approx(0.5 / TARGET_LEVEL)
    share = 200 / 1200 / look.SEQUENCE_TARGET_SHARE
    assert math.log2(look.sequence_white(night, 0.0, target)) == pytest.approx(
        floor + share * (bound - floor))  # fmt: skip
    assert look.sequence_white(sea, 1.0, target) == pytest.approx(day * 2.0**-look.SEQUENCE_OPEN)
    assert look.sequence_white(np.zeros(5, np.float32), 0.0, target[:5]) is None  # too few


def test_a_live_sequence_exposure_goes_one_way_through_an_orbital_dawn():
    from orbital_worlds import look

    # an orbital dawn as the server sees it: the arc of the air lit beyond the limb (600 px)
    # brightening from the night to the day's brightness while the ground below (4000 px)
    # is night; then the Sun reaching a small target (60 px, 1.3 % of the Earth seen) at
    # once; then the terminator crossing the ground, the mean Sun cosine growing with it
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 4000)
    texture = rng.uniform(0.6, 1.4, x.size).astype(np.float32)
    glow = rng.uniform(0.3, 1.0, 600).astype(np.float32)
    whites, arcs, target_lit = [], [], 150
    for k in range(400):
        a = min(k / 150, 1.0)  # the arc's way from the night to the day
        edge = -0.2 + 1.2 * max(k - 200, 0) / 200  # the terminator's way over the ground
        s = np.clip((edge - x) / 0.15, 0, 1)
        ground = (1e-7 * (0.3 / 1e-7) ** s * texture).astype(np.float32)
        air = (glow * 1e-7 * (0.6 / 1e-7) ** a).astype(np.float32)
        target = np.full(60, 1.0 if k >= target_lit else 1e-9, np.float32)
        ev = math.log2(look.sequence_white(ground, 0.3 * float(s.mean()), target, air=air))
        whites.append(ev)
        arcs.append(float(np.percentile(np.concatenate([ground, air]), 99.5)))
    ev = np.array(whites)
    assert ev[-1] - ev[0] > 15  # from the night to the day
    # the white only rises (the image never goes dark and comes back), frame by frame by
    # less than 0.4 EV; the Sun reaching the small target moves it by 5 % of the way to its
    # exposure, under 0.2 EV (the target burns, the Earth does not go dark). It falls back by
    # under 0.2 EV once, late,
    # as the band takes over from the arc and the target, while the ground brightens 20 EV
    assert (np.maximum.accumulate(ev[:300]) - ev[:300]).max() < 1e-6
    assert (np.maximum.accumulate(ev) - ev).max() < 0.2
    assert np.abs(np.diff(ev)).max() < 0.4
    assert ev[target_lit] - ev[target_lit - 1] < 0.2
    # the arc is not burnt: its brightest 0.5 % stay under SEQUENCE_LEVEL times the white
    # until the white reaches the day's band at the lowest Sun
    top = math.log2(METER_CAP * sun_white(look.MIN_SUN_COSINE))
    below = ev < top - 1e-6
    assert below[:120].all()
    assert (np.log2(arcs)[below] - ev[below] <= math.log2(look.SEQUENCE_LEVEL) + 1e-6).all()


def test_a_live_sequence_exposure_moves_by_steps_in_a_time_lapse():
    from orbital_worlds import look

    # at real speed (30 steps a second) the camera's lag of 0.3 s; in a time-lapse whose
    # steps are 0.774 s apart, still a time constant of SEQUENCE_LAG_STEPS steps (2 when the
    # white rises), not a lag of 0.3 s that a step outlasts (the frame's content followed)
    down = look.follow_exposure(0.0, -1.0, 0.774)
    up = look.follow_exposure(0.0, 1.0, 0.774)
    assert down == pytest.approx(-(1 - math.exp(-1 / look.SEQUENCE_LAG_STEPS)))
    assert up == pytest.approx(1 - math.exp(-1 / look.SEQUENCE_LAG_STEPS_UP))
    for target in (-1.0, 1.0):
        assert look.follow_exposure(0.0, target, 1 / 30) == pytest.approx(
            target * (1 - math.exp(-(1 / 30) / 0.3)))  # fmt: skip
    # the old rule: lag alone (0 steps), and the first frame or no lag set it directly
    assert look.follow_exposure(0.0, -1.0, 0.774, 0.3, 0, 0) == pytest.approx(
        -(1 - math.exp(-0.774 / 0.3)))  # fmt: skip
    assert look.follow_exposure(None, 2.0, 0.774) == 2.0
    assert look.follow_exposure(0.0, 2.0, 0.774, 0.0, 0, 0) == 2.0


# --- the tensor look against its first implementation ------------------------------------------
# A frozen copy of the first PyTorch look (spatial blurs; metering by selecting and sorting the
# pixels): the fast one (FFT blurs, fused passes, metering from one sort) must give the same
# whites and the same images within an 8-bit level.


def _old_quantile(x, q):
    import torch

    n = x.numel()
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    s = torch.sort(x).values
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def _old_blur(x, sigma):
    import torch
    import torch.nn.functional as F

    r = math.ceil(7 * sigma)
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()

    def reflect(n):
        i = torch.arange(-r, n + r, device=x.device)
        if n == 1:
            return torch.zeros_like(i)
        i = torch.remainder(i, 2 * (n - 1))
        return torch.where(i < n, i, 2 * (n - 1) - i)

    y = x.permute(2, 0, 1)[:, None]
    h, w = y.shape[-2:]
    y = F.conv2d(y.index_select(3, reflect(w)), k.view(1, 1, 1, -1))
    y = F.conv2d(y.index_select(2, reflect(h)), k.view(1, 1, -1, 1))
    return y[:, 0].permute(1, 2, 0)


def _old_camera_look(radiance, white, exposure=1.0, toe=TOE, balance=WHITE_BALANCE, blur=0.0):
    import torch
    import torch.nn.functional as F

    x = radiance.to(torch.float32) / float(white) * float(exposure)
    x = x * torch.tensor(balance, dtype=torch.float32, device=x.device)
    if blur > 0 and blur * 7 >= 1:
        x = _old_blur(x, float(blur))
    if toe:
        x = x * x / (x + toe) * (1 + toe)
    # the glare's sources split by luminance (look.glare_parts)
    lum = x @ torch.tensor(LUMA, dtype=torch.float32, device=x.device)
    over = torch.clamp(lum - 1.0, min=0.0)
    bright = x * (over / torch.clamp(lum, min=1e-30))[..., None]
    normal = bright * torch.clamp(GLARE_KNEE / torch.clamp(over, min=1e-30), max=1.0)[..., None]
    x = x + 0.25 * (0.6 * _old_blur(normal, 6) + 0.4 * _old_blur(normal, 30))
    extra = bright - normal
    if float(extra.max()) > 0:
        h, w = extra.shape[:2]
        small = F.interpolate(extra.permute(2, 0, 1)[None], size=(max(h // 4, 1), max(w // 4, 1)),
                              mode="area")[0].permute(1, 2, 0)  # fmt: skip
        for sigma, weight in GLARE_WINGS:
            if sigma < 10:
                x = x + weight * _old_blur(extra, sigma)
            else:
                wide = F.interpolate(_old_blur(small, sigma / 4).permute(2, 0, 1)[None],
                                     size=(h, w), mode="bilinear", align_corners=False)[0]
                x = x + weight * wide.permute(1, 2, 0)
    h, w = x.shape[:2]
    yy = torch.arange(h, dtype=torch.float32, device=x.device)[:, None]
    xx = torch.arange(w, dtype=torch.float32, device=x.device)[None, :]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    x = x * (1 - 0.18 * r2)[..., None]
    # the ACES curve on the luminance, the chromaticity kept (look.tone)
    lum = x @ torch.tensor(LUMA, dtype=torch.float32, device=x.device)
    a = torch.clamp(lum * (2.51 * lum + 0.03) / (lum * (2.43 * lum + 0.59) + 0.14), 0, 1)
    y = torch.clamp(x * (a / torch.clamp(lum, min=1e-9))[..., None], 0, 1)
    srgb = torch.where(y <= 0.0031308, 12.92 * y, 1.055 * torch.pow(y, 1 / 2.4) - 0.055)
    # look.quantise with look.dither
    d = torch.from_numpy(dither(h, w)).to(x.device)
    v = torch.clamp(srgb, 0, 1) * 255.0
    amp = torch.clamp(torch.minimum(v, 255.0 - v), 0.0, 1.0)
    return torch.clamp(torch.floor(v + 0.5 + amp * d[..., None]), 0, 255).to(torch.uint8)


def _old_meter(radiance, alpha=None, balance=WHITE_BALANCE):
    import torch

    rgb = radiance.to(torch.float32).reshape(-1, 3)
    luminance = rgb @ torch.tensor(LUMA, device=rgb.device)
    target = luminance[:0]
    mask = None
    if alpha is not None:
        mask = torch.as_tensor(alpha, device=rgb.device).reshape(-1) > 0.5
        target, luminance = luminance[mask], luminance[~mask]
    peak = _old_quantile(target, 0.99) if target.numel() >= MIN_TARGET_PX else 0.0
    reference = peak if peak > 0 else (_old_quantile(luminance, 0.995)
                                       if luminance.numel() else 0.0)  # fmt: skip
    if reference <= 0:
        return None
    lit = luminance[luminance > 1e-2 * reference]
    if lit.numel() < MIN_LIT_FRACTION * luminance.numel():
        return peak / TARGET_LEVEL if peak > 0 else None
    white = _old_quantile(lit, 0.5) / MID_GREY
    rgb = rgb if mask is None else rgb[~mask]
    x = rgb * (torch.tensor(balance, dtype=torch.float32, device=rgb.device) / white)
    high = x.max(dim=1).values
    coloured = ((high > COLOUR_FLOOR) & (high < GLARE_KNEE)
                & (high > COLOUR_RATIO * x.min(dim=1).values))  # fmt: skip
    if float(coloured.float().mean()) < COLOUR_AREA:
        return white
    return white * max(1.0, _old_quantile(high[coloured], 0.995) / COLOUR_LEVEL)


def _assert_within_a_level(a, b, off_by_one=1e-4):
    """Every pixel within an 8-bit level, and few off by one (a value at a level's edge)."""
    d = (a.to(int) - b.to(int)).abs()
    assert int(d.max()) <= 1
    assert float((d > 0).float().mean()) <= off_by_one


def _hdr_scenes(rng, h, w):
    """Synthetic extremes: a dark sea under black space, bright clouds above the white, a
    twilight band of saturated orange, a solar disc at 1e5 times the white, city lights."""
    base = (rng.random((h, w, 3)) ** 3).astype(np.float32) * 0.1
    base[: h // 5] = 0.0
    clouds = base.copy()
    clouds[h // 2 :, : w // 2] = 0.3 + 2.0 * rng.random((h - h // 2, w // 2, 1))
    twilight = base.copy()
    twilight[h // 5 : h // 5 + max(h // 8, 1)] = (0.6, 0.15, 0.02)
    sun = twilight.copy()
    sun[h // 8 : h // 8 + 3, w // 3 : w // 3 + 3] = 1e5
    night = (rng.random((h, w, 3)) ** 8).astype(np.float32) * 1e-6
    return {"clouds": clouds, "twilight": twilight, "sun": sun, "night": night}


def _devices():
    import importlib.util

    import torch

    # "cpu-warp": the CPU with orbital_worlds.fast.look's Warp kernels (Warp's CPU backend; the
    # look takes them on CUDA only), for the CI without a GPU
    warp = importlib.util.find_spec("warp") is not None
    return (["cpu"] + (["cpu-warp"] if warp else [])
            + (["cuda"] if torch.cuda.is_available() else []))  # fmt: skip


def _on(device, monkeypatch):
    """The torch device of `device` (see _devices), the look's Warp kernels taken on the CPU
    for "cpu-warp"."""
    if device != "cpu-warp":
        return device
    from orbital_worlds import _look_torch
    from orbital_worlds.fast import look

    monkeypatch.setattr(_look_torch, "_fast_look", lambda dev: look)
    return "cpu"


@pytest.mark.parametrize("device", _devices())
def test_the_fast_tensor_look_matches_its_first_implementation(device, monkeypatch):
    import torch

    from orbital_worlds import _look_torch

    device = _on(device, monkeypatch)
    rng = np.random.default_rng(7)
    for h, w in ((120, 216), (37, 53), (3, 4), (1, 9)):
        for name, image in _hdr_scenes(rng, h, w).items():
            rad = torch.from_numpy(image).to(device)
            # the solar disc also under a night's exposure: 1e10 times the white
            whites = {"night": (2e-7,), "sun": (0.05, 1e-5)}.get(name, (0.05,))
            for white in whites:
                for kw in ({}, {"blur": 1.5}, {"toe": 0.7, "exposure": 2.0},
                           {"balance": (0.9, 1.0, 1.2)}):  # fmt: skip
                    a = _old_camera_look(rad, white, **kw)
                    b = _look_torch.camera_look(rad, white, **kw)
                    assert b.dtype == torch.uint8 and b.shape == a.shape
                    # the dither puts a pixel's rounding edge anywhere in a code: a few
                    # thousandths of the codes lie within the implementations' float
                    # differences (<0.02 code) of it
                    _assert_within_a_level(a, b, 4e-3)


@pytest.mark.parametrize("device", _devices())
def test_the_fast_metering_gives_the_same_whites(device, monkeypatch):
    import torch

    from orbital_worlds import _look_torch

    device = _on(device, monkeypatch)
    rng = np.random.default_rng(11)
    for name, image in _hdr_scenes(rng, 96, 160).items():
        rad = torch.from_numpy(image).to(device)
        target = torch.zeros(rad.shape[:2], device=device)
        target[40:60, 70:100] = 1.0
        lit_target = rad.clone()
        lit_target[target > 0.5] = 0.9
        for r, alpha in ((rad, None), (rad, torch.zeros_like(target)), (lit_target, target)):
            assert _look_torch.meter(r, alpha) == _old_meter(r, alpha), name
    assert _look_torch.meter(torch.zeros((8, 8, 3), device=device)) is None
    alone = torch.full((50, 50, 3), 0.5, device=device)  # the target alone, no background
    assert _look_torch.meter(alone, torch.ones((50, 50), device=device)) == pytest.approx(
        0.5 / TARGET_LEVEL, rel=1e-6)


@pytest.mark.gpu
@pytest.mark.data
@pytest.mark.skipif(not os.environ.get("ORBITAL_WORLDS_GLOBE"), reason="ORBITAL_WORLDS_GLOBE unset")
def test_the_fast_look_on_rendered_frames():
    """1080p views of the global product (day, limb, dawn terminator, twilight limb, the solar
    disc in the frame, the city lights of Europe at night): the same white, the same image
    within an 8-bit level on 99.99 % of the pixels."""
    import torch

    from orbital_worlds import Camera, EarthRenderer, _look_torch
    from orbital_worlds.frames import geodetic_to_ecef, intrinsics, look_at, sun_direction

    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    r = EarthRenderer(os.environ["ORBITAL_WORLDS_GLOBE"])
    day, dawn = "2026-09-22T22:30:00Z", "2026-09-22T16:00:00Z"
    pos = geodetic_to_ecef(0.0, -160.0, 420e3)
    up = pos / np.linalg.norm(pos)
    s = sun_direction(dawn)
    horizontal = (s - (s @ up) * up) / np.linalg.norm(s - (s @ up) * up)
    to_sun = math.cos(math.radians(15)) * horizontal - math.sin(math.radians(15)) * up
    oblique = Camera.over(23.0, -160.0, 420e3, 19.5, -155.5, 1920, 1080, 39.6)
    limb = Camera.over(23.0, -160.0, 420e3, 5.0, -140.0, 1920, 1080, 73.7)
    views = [
        (oblique, day),
        (limb, day),
        (oblique, "2026-09-22T16:40:00Z"),
        (limb, "2026-09-22T16:20:00Z"),
        (Camera(pos, look_at(pos, pos + 1e6 * to_sun, up=up), intrinsics(1920, 1080, 73.7),
                1920, 1080), dawn),  # fmt: skip
        (Camera.over(46.0, 2.0, 420e3, 49.0, 5.0, 1920, 1080, 39.6), "2026-09-22T22:00:00Z"),
    ]
    for camera, when in views:
        rad = r.render(camera, when, as_tensor=True)
        alpha = torch.zeros(rad.shape[:2], device=rad.device)
        white = r.white(rad, camera, when, alpha)
        assert _look_torch.meter(rad, alpha) == _old_meter(rad, alpha)
        _assert_within_a_level(_old_camera_look(rad, white), _look_torch.camera_look(rad, white))
