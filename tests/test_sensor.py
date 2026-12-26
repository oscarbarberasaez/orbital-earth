import math

import numpy as np
import pytest
import torch

from orbital_worlds import sensor as S
from orbital_worlds.frames import Camera, as_utc, sun_direction
from orbital_worlds.radiometry import CameraModel
from orbital_worlds.render import sunlight
from orbital_worlds.sensor import (
    AutoExposure,
    Sensor,
    batch_of,
    body_seen,
    ideal,
    navcam,
    rigid_flow,
    sun_seen,
)

K_RGB = np.asarray(CameraModel().k)
SUN_E_S = float(S.electron_rates(navcam()).sum())  # a white panel in the Sun, monochrome


def has_warp():
    try:
        import warp  # noqa: F401
    except ImportError:
        return False
    return True


BACKENDS = ["torch", pytest.param("warp", marks=pytest.mark.skipif(
    not has_warp(), reason="needs warp-lang"))]  # fmt: skip


def panel(albedo, b=1, h=32, w=32):
    """A white panel's radiance over the whole image."""
    x = torch.tensor(K_RGB * albedo, dtype=torch.float32)
    return x[None, :, None, None].expand(b, 3, h, w).clone()


def cpu(profile, b=1, **kw):
    return Sensor(profile, b, device="cpu", **{"backend": "torch", **kw})


def intrinsics(f, h, w):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def noiseless(**changes):
    """An ideal sensor whose DN are electrons."""
    return ideal(e_per_dn=1.0, **changes)


# --- radiometry and linearity -----------------------------------------------------------------


def test_the_electrons_are_those_of_the_radiometric_chain():
    # by hand, for the green: the 5772 K Sun's photon irradiance over 500-580 nm by a sum over 0.1
    # nm, the irradiance pi T L / (4 N^2) of a Lambertian panel's image, the pixel and its QE
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    w = (np.arange(500.0, 580.0, 0.1) + 0.05) * 1e-9
    exitance = 2 * math.pi * h * c**2 / w**5 / np.expm1(h * c / (w * k * 5772.0))
    at_1au = exitance * (6.957e8 / 1.495978707e11) ** 2
    photons = (at_1au * w / (h * c)).sum() * 0.1e-9
    expected = photons * 0.85 / (4 * 5.6**2) * (5.5e-6) ** 2 * 0.6
    assert S.electron_rates(navcam())[1] == pytest.approx(expected, rel=1e-5)


def test_an_ideal_sensor_is_linear_in_the_radiance_and_the_exposure():
    s = cpu(noiseless())
    one = s.capture(panel(0.2), exposure_s=1e-3).image
    assert one.shape == (1, 1, 32, 32)
    assert float(one.mean()) == pytest.approx(0.2 * SUN_E_S * 1e-3, rel=1e-5)
    for albedo, t in ((0.4, 1e-3), (0.2, 7e-3), (20.0, 0.5), (1e-6, 1e-5)):
        ratio = s.capture(panel(albedo), exposure_s=t).image / one
        assert torch.allclose(ratio, torch.tensor(albedo / 0.2 * t / 1e-3), rtol=1e-5)


def test_a_grey_image_and_a_colour_one_of_the_same_panel_agree():
    grey = torch.full((1, 1, 8, 8), 0.3 * float(CameraModel().k_luminance))
    for mono in (True, False):
        s = cpu(noiseless(mono=mono))
        assert s.channels == (1 if mono else 3)
        a, b = s.capture(panel(0.3, h=8, w=8)).image, s.capture(grey).image
        assert torch.allclose(a, b, rtol=1e-5)


def test_the_renderers_image_becomes_a_batch():
    x = torch.rand(5, 7, 3)
    assert batch_of(x).shape == (1, 3, 5, 7)
    assert torch.equal(batch_of([x, x + 1])[1, 2], x[..., 2] + 1)


# --- optics -----------------------------------------------------------------------------------


def test_the_psf_keeps_the_light_and_has_the_width_of_the_lens_and_the_diffraction():
    p = noiseless(psf=True, psf_sigma_px=0.9, f_number=8.0)
    x = panel(0.0, h=65, w=65)
    x[:, :, 32, 32] = torch.tensor(K_RGB, dtype=torch.float32)
    y = cpu(p).capture(x).image[0, 0].double()
    assert float(y.sum()) == pytest.approx(
        S.electron_rates(p).sum() * p.exposure_s, rel=1e-5)  # fmt: skip
    r = torch.arange(65) - 32.0
    variance = float((y.sum(0) * r**2).sum() / y.sum())
    rates = S.electron_rates(p)
    um = (rates @ [0.64, 0.54, 0.45]) / rates.sum()
    airy = math.sqrt(2) / math.pi * um * 8.0 / 5.5
    # (a pixel's own width adds 1/12)
    assert variance == pytest.approx(0.9**2 + airy**2 + 1 / 12, rel=5e-3)


def test_the_diffractions_gaussian_has_the_light_and_the_peak_of_the_airy_pattern():
    # J1 by its integral, the pattern's flux by rings; the rest lies beyond 60 wavelength N
    r = (np.arange(60000) + 0.5) * 1e-3
    a = (np.arange(400) + 0.5) * math.pi / 400
    x = math.pi * r
    j1 = np.concatenate([np.cos(a - q[:, None] * np.sin(a)).mean(1) for q in np.split(x, 60)])
    flux = ((2 * j1 / x) ** 2 * 2 * math.pi * r).sum() * 1e-3
    assert 2 * math.pi * S.AIRY_SIGMA**2 == pytest.approx(flux, rel=5e-3)


def test_a_halo_keeps_the_light():
    x = panel(0.0, h=65, w=65)
    x[:, :, 32, 32] = 1.0
    plain = cpu(noiseless()).capture(x).image
    halo = cpu(noiseless(psf=True, halo_sigma_px=5.0, halo_share=0.1)).capture(x).image
    assert float(halo.sum()) == pytest.approx(float(plain.sum()), rel=1e-4)
    assert float(halo[0, 0, 32, 42] / halo.sum()) == pytest.approx(
        0.1 * math.exp(-0.5 * 4) / (2 * math.pi * 25), rel=0.03)  # fmt: skip


def test_stray_light_is_the_suns_irradiance_times_the_pst():
    p = noiseless(stray_light=True)
    s = cpu(p, 4)
    a = np.radians([5.0, 45.0, 67.5, 180.0])
    sun = torch.tensor(np.stack([np.sin(a), 0 * a, np.cos(a)], 1), dtype=torch.float32)
    veil = s.capture(panel(0.0, 4), sun_dir=sun).image[:, 0, 0, 0] / p.exposure_s
    # the electrons of the Sun's own light on the bare sensor, without a lens: the panel's image has
    # T / (4 N^2) of the irradiance
    bare = SUN_E_S * 4 * p.f_number**2 / p.transmittance
    pst = np.array([1e-4, 1e-6, 1e-7, 1e-10])  # (67.5 deg: halfway from 1e-6 to 1e-8, in log)
    assert np.allclose(veil.numpy(), bare * pst, rtol=2e-3, atol=0)
    # none in the shadow; linear in the light; the Earth's is added to the Sun's
    dark = s.capture(panel(0.0, 4), sun_dir=sun, sun_light=0.0).image
    assert float(dark.max()) == 0
    half = s.veil(sun, torch.full((4, 3), 0.5))
    assert torch.allclose(half, 0.5 * s.veil(sun), rtol=1e-5)
    both = s.capture(panel(0.0, 4), sun_dir=sun, earth_dir=sun, earth_light=0.5).image
    assert np.allclose(both[:, 0, 0, 0] / p.exposure_s, 1.5 * bare * pst, rtol=2e-3, atol=0)


def renderer_of(body):
    """What `sun_seen` and `body_seen` use of a renderer: its module and its Sun's light."""
    where = {"earth": "render", "moon": "moon.render", "mars": "mars.render"}[body]
    r = type("Renderer", (), {"__module__": f"orbital_worlds.{where}"})()
    r.sunlight = sunlight
    return r


def bodies():
    from orbital_worlds import frames as earth
    from orbital_worlds.mars import frames as mars
    from orbital_worlds.moon import frames as moon

    return {"earth": (earth, earth.eci_to_ecef, earth.EARTH_RADIUS),
            "moon": (moon, moon.eci_to_moon, moon.MOON_RADIUS),
            "mars": (mars, mars.eci_to_mars, mars.MARS_RADIUS)}  # fmt: skip


WHEN = "2026-09-22T11:17:00+00:00"


@pytest.mark.parametrize("body", ["earth", "moon", "mars"])
def test_the_light_is_the_same_in_the_inertial_and_in_the_fixed_frame(body):
    frames, to_fixed, radius = bodies()[body]
    r, m = renderer_of(body), to_fixed(as_utc(WHEN))
    sun = np.asarray(frames.sun_direction(WHEN))
    across = np.cross(sun, [0, 0, 1.0]) / np.linalg.norm(np.cross(sun, [0, 0, 1.0]))
    for place, lit in ((sun + across, True), (0.1 * across - sun, False)):  # day, the umbra
        position = 1.07 * radius * place / np.linalg.norm(place)
        fixed = Camera.looking_at(position, position + 1e6 * across, 64, 48, 60.0)
        eci = Camera(m.T @ fixed.position, m.T @ fixed.rotation, fixed.K, 64, 48, "eci")
        (a, light), (b, same) = sun_seen(r, fixed, WHEN), sun_seen(r, eci, WHEN)
        assert np.allclose(a, fixed.rotation.T @ sun, atol=1e-9)
        assert np.allclose(a, b, atol=1e-9) and np.allclose(light, same, atol=1e-6)
        assert np.all(light > 0.3) if lit else np.all(light < 1e-3)
        for x, y in zip(body_seen(r, fixed, WHEN), body_seen(r, eci, WHEN), strict=True):
            assert np.allclose(x, y, atol=1e-9)


def test_the_body_out_of_the_image_is_a_lambert_sphere():
    frames, _, radius = bodies()["earth"]
    r, sun = renderer_of("earth"), np.asarray(sun_direction(WHEN))
    irradiance = frames.sun_irradiance(WHEN)
    side = np.cross(sun, [0, 0, 1.0]) / np.linalg.norm(np.cross(sun, [0, 0, 1.0]))

    def total(place, look, fov=20.0, **kw):
        d, light = body_seen(r, Camera.looking_at(place, place + look, 64, 64, fov), WHEN,
                             reflectance=(0.3, 0.2, 0.1), **kw)  # fmt: skip
        assert np.allclose(np.linalg.norm(d, axis=1), 1)
        return d, light, light.sum(0)

    # far over the subsolar point: 2/3 of the reflectance times (R / r)^2; none from behind; and at
    # a phase angle a, that times (sin a + (pi - a) cos a) / pi
    far = 50 * radius
    full = np.array([0.3, 0.2, 0.1]) * 2 / 3 / 50**2 * irradiance
    assert np.allclose(total(far * sun, sun)[2], full, rtol=0.02)
    assert np.allclose(total(-far * sun, -sun)[2], 0, atol=1e-3 * full)
    assert np.allclose(total(far * side, side)[2], full / math.pi, rtol=0.03)
    # near the ground at noon the cap fills the hemisphere under it: its light is that of the
    # directions of a half sphere, each of the panel's radiance (2 pi / pi)
    near = total(1.0001 * radius * sun, sun)
    assert np.allclose(near[2], np.array([0.3, 0.2, 0.1]) * 2 * irradiance, rtol=0.05)
    # what is inside the image is not counted, and what is left lies out of it
    place = 1.07 * radius * sun
    d, light, seen = total(place, -sun, 60.0)
    angle = np.degrees(np.arccos(np.clip(d[:, 2], -1, 1)))
    assert angle[light[:, 0] > 0].min() > 29.9
    assert np.all(seen < 0.9 * total(place, sun, 60.0)[2])


@pytest.mark.parametrize("mono", [True, False])
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_source_in_parts_is_the_sum_of_their_veils(mono, backend):
    s = cpu(noiseless(stray_light=True, mono=mono), 2, backend=backend)
    g = torch.Generator().manual_seed(1)
    d = torch.nn.functional.normalize(torch.randn(2, 5, 3, generator=g), dim=2)
    colour, grey = torch.rand(2, 5, 3, generator=g), torch.rand(2, 5, generator=g)
    for light in (colour, grey):
        one = sum(s.veil(d[:, i], light[:, i]) for i in range(5))
        assert torch.allclose(s.veil(d, light), one, rtol=1e-5)
    image = s.capture(panel(0.0, 2), earth_dir=d, earth_light=colour).image[:, :, 0, 0]
    assert torch.allclose(image / s.profile.exposure_s, s.veil(d, colour), rtol=1e-4)


# --- motion blur ------------------------------------------------------------------------------


def line(h=41, w=121, at=60):
    x = panel(0.0, h=h, w=w)
    x[:, :, :, at] = 1.0
    return x


def test_a_turning_camera_smears_a_line_over_its_turn():
    p = noiseless(motion_blur=True, blur_samples=64)
    s = cpu(p, K=intrinsics(400.0, 41, 121))
    still = s.capture(line(), exposure_s=0.05).image
    y = s.capture(line(), exposure_s=0.05, omega_cam=torch.tensor([[0.0, 1.0, 0.0]])).image
    row = y[0, 0, 20] / still[0, 0, 20, 60]
    assert float(row.sum()) == pytest.approx(1.0, rel=0.01)  # the light is kept
    smear = 400 * 1.0 * 0.05  # f omega t = 20 px, centred on the line
    assert float(row[55:66].mean()) == pytest.approx(1 / smear, rel=0.03)
    x = torch.arange(121) - 60.0
    assert abs(float((row * x).sum())) < 0.05
    assert float((row * x**2).sum()) == pytest.approx(smear**2 / 12, rel=0.03)


def test_what_the_camera_follows_stays_sharp():
    # turned about y (down) by a positive rate, what is ahead goes to the left by f omega: a thing
    # that moves to the right as fast stays where it is, and one to the left smears twice as much
    s = cpu(noiseless(motion_blur=True, blur_samples=32), K=intrinsics(400.0, 41, 121))
    omega, flow = torch.tensor([[0.0, 1.0, 0.0]]), torch.zeros(1, 2, 41, 121)
    still = float(s.capture(line(), exposure_s=0.02).image.max())
    peaks = []
    for speed in (400.0, 0.0, -400.0):
        flow[:, 0] = speed
        y = s.capture(line(), exposure_s=0.02, omega_cam=omega, flow_px_s=flow).image
        peaks.append(float(y[0, 0, 20].max()) / still)
    assert peaks[0] > 0.97
    assert peaks[1] == pytest.approx(1 / 8, rel=0.1) and peaks[2] == pytest.approx(1 / 16, rel=0.1)


def test_a_moving_thing_leaves_a_ramp_on_both_sides_of_its_edges():
    h, w = 40, 120
    x = panel(0.0, h=h, w=w)
    x[:, :, 10:30, 40:80] = 1.0
    flow = torch.zeros(1, 2, h, w)
    flow[:, 0, 10:30, 40:80] = 100.0
    s = cpu(noiseless(motion_blur=True, blur_samples=64))
    still = s.capture(x, exposure_s=0.1).image[0, 0, 20]
    row = s.capture(x, exposure_s=0.1, flow_px_s=flow).image[0, 0, 20] / still[60]
    expected = np.clip((np.arange(w) + 0.5 - 35) / 10, 0, 1) * np.clip(
        (85 - np.arange(w) - 0.5) / 10, 0, 1)  # fmt: skip
    assert np.abs(row.numpy() - expected).max() < 0.06
    assert float(row.sum()) == pytest.approx(40.0, rel=0.01)


def test_no_blur_without_motion():
    s = cpu(noiseless(motion_blur=True), 2, K=intrinsics(400.0, 32, 32))
    x = torch.rand(2, 1, 32, 32)
    # known on the host to be too small to show: the very same tensor, with no work
    slow = torch.full((2, 3), 1e-4)
    assert s._blur(x, s.exposure_s, 1e-3, slow, torch.zeros(2, 2, 32, 32)) is x
    # one camera turning does not touch the others
    y = s._blur(x, s.exposure_s, 1e-3, torch.tensor([[0.0, 0, 0], [0, 50.0, 0]]), None)
    assert torch.equal(y[0], x[0]) and not torch.equal(y[1], x[1])
    with pytest.raises(ValueError, match="needs the sensor's K"):
        cpu(navcam()).capture(panel(0.1), omega_cam=torch.zeros(1, 3))


def test_the_flow_of_a_rigid_body_is_its_points_motion():
    h, w = 24, 32
    K = np.array([[50.0, 0, 15], [0, 55.0, 13], [0, 0, 1]])
    depth = 5 + torch.rand(1, h, w, generator=torch.Generator().manual_seed(1))
    omega, v = np.array([0.1, -0.2, 0.3]), np.array([0.05, 0.02, -0.1])
    centre = np.array([0.2, 0.1, 5.5])
    flow = rigid_flow(depth, K, *(torch.tensor(a[None], dtype=torch.float32)
                                  for a in (omega, v, centre)))  # fmt: skip
    y, x = np.mgrid[0:h, 0:w] + 0.5
    p = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T * depth[0].numpy()[..., None]

    def seen(dt):
        q = p + dt * (v + np.cross(omega, p - centre))
        q = q @ K.T
        return q[..., :2] / q[..., 2:]

    expected = (seen(1e-4) - seen(-1e-4)) / 2e-4
    assert np.allclose(flow[0].permute(1, 2, 0).numpy(), expected, atol=1e-3)
    assert float(rigid_flow(depth, K, velocity=torch.ones(1, 3),
                            mask=torch.zeros(1, h, w)).abs().max()) == 0  # fmt: skip


# --- noise ------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mean", [0.05, 0.5, 5.0, 15.9, 16.1, 100.0, 5000.0])
def test_the_shot_noise_is_poissons(mean, backend):
    s = cpu(noiseless(shot_noise=True), 4, backend=backend, seed=3)
    n = s.capture(panel(mean / (SUN_E_S * 1e-3), 4, 256, 256)).image.double()
    assert torch.equal(n, n.round())
    size = n.numel()
    assert abs(float(n.mean()) - mean) < 5 * math.sqrt(mean / size)
    # (the variance of a Poisson's sample variance: (mean + 2 mean^2) / size)
    assert abs(float(n.var()) - mean) < 5 * math.sqrt((mean + 2 * mean**2) / size)
    skew = float(((n - mean) ** 3).mean()) / mean**1.5
    assert abs(skew - mean**-0.5) < 0.02 + 5 * math.sqrt(15 / size) * (1 + mean**-0.5)
    # its whole distribution: chi-squared over the counts with 20 expected pixels or more
    if mean < 200:
        k = np.arange(int(mean + 12 * math.sqrt(mean) + 12))
        pmf = np.exp(k * math.log(mean) - mean - np.array([math.lgamma(i + 1) for i in k]))
        seen = np.bincount(n.numpy().astype(int).ravel(), minlength=len(k))[: len(k)]
        use = pmf * size > 20
        chi2 = ((seen - pmf * size) ** 2 / (pmf * size))[use].sum()
        dof = use.sum() - 1
        # (above the exact one's limit it is an approximation: 0.3 % of the counts at most)
        room = 0 if mean <= S.POISSON_EXACT else 0.003**2 * size
        assert chi2 < dof + 5 * math.sqrt(2 * dof) + 1 + room


@pytest.mark.parametrize("backend", BACKENDS)
def test_in_the_dark_there_is_the_read_noise_and_the_dark_current(backend):
    p = noiseless(read_noise=True, read_e=7.0, black_level_dn=100.0)
    d = cpu(p, backend=backend).capture(panel(0.0, h=400, w=400)).image.double() - 100
    assert abs(float(d.mean())) < 5 * 7 / 400
    assert float(d.std()) == pytest.approx(7.0, rel=0.01)
    # neighbours, and one frame and the next, have nothing to do with each other
    assert abs(float((d[..., 1:] * d[..., :-1]).mean())) / 49 < 0.0125
    s = cpu(p, backend=backend)
    a, b = (s.capture(panel(0.0, h=400, w=400)).image.double() - 100 for _ in range(2))
    assert abs(float((a * b).mean())) / 49 < 0.0125
    s = cpu(p.with_(dark=True, dark_e_s=200.0, shot_noise=True), backend=backend)
    for t in (0.1, 1.0):
        d = s.capture(panel(0.0, h=400, w=400), exposure_s=t).image.double() - 100
        assert float(d.mean()) == pytest.approx(200 * t, abs=5 * 15.8 / 400)
        assert float(d.var()) == pytest.approx(49 + 200 * t, rel=0.02)


def test_the_fixed_pattern_stays_and_is_each_cameras_own():
    s = cpu(noiseless(fixed_pattern=True, prnu=0.02), 2)
    a, b = s.capture(panel(0.3, 2, 128, 128)).image, s.capture(panel(0.3, 2, 128, 128)).image
    assert torch.equal(a, b)
    assert float(a[0].std() / a[0].mean()) == pytest.approx(0.02, rel=0.03)
    assert not torch.equal(a[0], a[1])


# --- saturation, blooming, ADC ----------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mono", [True, False])
def test_a_saturated_pixel_is_told(mono, backend):
    p = navcam(mono, auto_exposure=None)
    x = panel(0.0, h=64, w=64)
    x[:, :, :, 32:] = 1000.0
    f = cpu(p, backend=backend).capture(x)
    assert f.saturation_dn == p.saturation_dn < 2**p.bits
    assert bool(f.saturated[..., 40:].all()) and not bool(f.saturated[..., :20].any())
    assert torch.equal(f.saturated, f.image >= f.saturation_dn)
    assert float(f.image.max()) <= 4095 and float(f.image.min()) >= 0
    assert torch.equal(f.image, f.image.round())
    assert f.black_level_dn == 64 and float(f.image[..., :20].mean()) == pytest.approx(64, abs=1)
    assert float(f.saturated_share[0]) == pytest.approx(0.5, abs=0.15)


def test_the_photon_transfer_gives_the_gain_back():
    # the variance of the DN over their mean in a flat field: 1 / (electrons a DN)
    p = navcam(auto_exposure=None, fixed_pattern=False, read_noise=False, dark=False)
    f = cpu(p).capture(panel(0.15, h=400, w=400))
    signal = f.image.double() - f.black_level_dn
    assert float(signal.mean() / (signal.var() - 1 / 12)) == pytest.approx(f.e_per_dn, rel=0.02)
    assert f.e_per_dn == pytest.approx(12000 / (4095 - 64))


def test_a_ccds_blooming_runs_along_the_column_and_keeps_the_charge():
    charge = torch.full((1, 1, 101, 5), 10.0)
    charge[0, 0, 50, 2] = 1000.0
    y = S._bleed_column(charge.clone(), 100.0)
    assert float(y.sum()) == pytest.approx(float(charge.sum()), rel=1e-6)
    assert torch.equal(y[..., [0, 1, 3, 4]], charge[..., [0, 1, 3, 4]])
    column = y[0, 0, :, 2]
    assert float(column.max()) <= 100
    # 900 over, room for 90 in each: 5 full pixels up and 5 down
    assert torch.allclose(column[45:56], torch.tensor(100.0))
    assert torch.allclose(column[[44, 56]], torch.tensor(10.0))
    # what a full column cannot hold is lost at its ends; nothing under the well moves
    assert torch.allclose(S._bleed_column(charge * 1e6, 100.0)[0, 0, :, 2], torch.tensor(100.0))
    assert torch.equal(S._bleed_column(charge.clamp(max=99.0), 100.0), charge.clamp(max=99.0))


def test_isotropic_blooming_spreads_evenly_and_takes_no_charge_from_nowhere():
    charge = torch.full((1, 1, 41, 41), 10.0)
    charge[0, 0, 20, 20] = 600.0
    y = S._bleed_around(charge.clone(), 100.0, 30)
    assert float(y.max()) <= 100
    assert float(y.sum()) == pytest.approx(float(charge.sum()), rel=1e-4)
    assert torch.allclose(y, y.flip(2)) and torch.allclose(y, y.transpose(2, 3))
    assert float(y[0, 0, 20, 21]) > 90
    few = S._bleed_around(charge * 1e3, 100.0, 4)
    assert float(few[0, 0, 20, 26]) == 100 and float(few.sum()) < 1e3 * float(charge.sum())


# --- automatic exposure -----------------------------------------------------------------------


def scene(target, limb=0.0, b=1, size=20, h=96, w=96):
    """A target of size x size px in black space, and a limb over the lowest quarter."""
    x = panel(0.0, b, h, w)
    k = torch.tensor(K_RGB, dtype=torch.float32)[None, :, None, None]
    x[:, :, 72:] = k * limb
    x[:, :, 30 : 30 + size, 30 : 30 + size] = k * target
    mask = torch.zeros(b, h, w)
    mask[:, 30 : 30 + size, 30 : 30 + size] = 1
    return x, mask


def run(s, x, steps, **kw):
    return [s.capture(x, **kw) for _ in range(steps)]


def on_target(frame, size=20):
    t = frame.image[0, 0, 33 : 27 + size, 33 : 27 + size]
    return (float(t.mean()) - frame.black_level_dn) / (4095 - 64)


def test_the_exposure_settles_from_any_start_and_rests():
    x, _ = scene(0.3)
    for start in (2e-5, 1e-3, 0.1):
        s = cpu(navcam(exposure_s=start))
        frames = run(s, x, 25)
        assert on_target(frames[14]) == pytest.approx(0.5, rel=0.2)
        # at rest the noise does not move it
        assert len({float(f.exposure_s) for f in frames[15:]}) == 1


def test_the_exposure_follows_an_eclipse():
    s = cpu(navcam())
    lit, dim = scene(0.3)[0], scene(0.3 / 200)[0]
    run(s, lit, 15)
    before = float(s.exposure_s)
    entry = run(s, dim, 15)
    assert on_target(entry[-1]) == pytest.approx(0.5, rel=0.2)
    assert float(s.exposure_s) == pytest.approx(200 * before, rel=0.3)
    out = run(s, lit, 15)
    assert float(out[0].saturated_share) > 0  # (the first frame out is burnt)
    levels = [on_target(f) for f in out]
    assert levels[-1] == pytest.approx(0.5, rel=0.2)
    # it comes down without going past: never under a third of the level
    assert min(levels) > 0.5 / 3


def test_black_space_does_not_burn_the_target_and_a_black_image_opens_to_the_limit():
    s = cpu(navcam())
    frames = run(s, scene(0.3, size=8)[0], 20)  # 0.7 % of the image
    assert on_target(frames[-1], 8) == pytest.approx(0.5, rel=0.2)
    black = run(s, panel(0.0, h=96, w=96), 20)
    assert float(s.exposure_s) == pytest.approx(0.1)
    assert float(black[-1].level) == 0 and float(black[-1].lit_share) < 2e-4


def test_the_targets_mask_keeps_a_dim_target_when_the_limb_comes_in():
    target, limb = 0.02, 0.8
    alone, mask = scene(target)
    both, _ = scene(target, limb)
    s = cpu(navcam())
    run(s, alone, 15, target_mask=mask)
    kept = run(s, both, 20, target_mask=mask)
    # with the mask the target alone decides...
    weighed = cpu(navcam(auto_exposure=AutoExposure(target_weight=1.0)))
    held = run(weighed, both, 20, target_mask=mask)
    assert on_target(held[-1]) == pytest.approx(0.5, rel=0.2)
    # ...or, at 0.9, the limb has its say but the target stays well over the noise
    assert on_target(kept[-1]) > 0.05
    # without it the limb takes the exposure
    blind = run(cpu(navcam()), both, 20)
    assert on_target(blind[-1]) < 0.03
    assert float(blind[-1].saturated_share) < 0.01


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_far_target_of_a_few_pixels_needs_a_smaller_min_lit(backend):
    x = panel(0.0, 2, 480, 640)
    for i, (h, w) in enumerate(((2, 2), (3, 5))):  # 4 and 15 pixels of 307200
        x[i, :, 240 : 240 + h, 320 : 320 + w] = torch.tensor(K_RGB * 0.3)[:, None, None]

    def settled(**auto):
        s = cpu(navcam(auto_exposure=AutoExposure(**auto)), 2, backend=backend)
        return run(s, x, 25)[-10:]

    # under the default's 61 pixels they are taken for an empty scene: it opens until they burn and
    # spread, closes, and again
    burnt = torch.stack([f.saturated.flatten(1).any(1) for f in settled()]).float().mean(0)
    assert float(burnt.min()) > 0.5
    frames = settled(min_lit=1e-5)
    for frame in frames:
        assert not bool(frame.saturated.any())
        assert torch.equal(frame.exposure_s, frames[0].exposure_s)
        signal = (frame.image.amax((1, 2, 3)) - 64) / (4095 - 64)
        assert float(signal.min()) > 0.2


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start", [2e-4, 0.02])
def test_after_burning_the_exposure_follows_a_target_that_dims(start, backend):
    """Out of an eclipse it burns; then the target alone gets darker, and the limb does not."""
    falls = (4, 8, 30, 100)
    for weight in (0.9, 1.0):
        auto = AutoExposure(target_weight=weight)
        s = cpu(navcam(exposure_s=start, auto_exposure=auto), len(falls), backend=backend)
        x, mask = scene(0.3, limb=0.3, b=len(falls))
        run(s, x / 500, 25, target_mask=mask)
        run(s, x, 25, target_mask=mask)
        for i, fall in enumerate(falls):
            x[i, :, 30:50, 30:50] /= fall
        frame = run(s, x, 60, target_mask=mask)[-1]
        level = (frame.image[:, 0, 33:47, 33:47].mean((1, 2)) - 64) / (4095 - 64)
        assert torch.allclose(level, torch.tensor(0.5), rtol=0.3), level


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start", [2e-4, 0.02])
def test_after_burning_the_exposure_follows_a_far_target_that_dims(start, backend):
    s = cpu(navcam(exposure_s=start, auto_exposure=AutoExposure(min_lit=4e-5)), 4, backend=backend)
    x = panel(0.0, 4, 240, 320)
    x[:, :, 120:123, 160:165] = torch.tensor(K_RGB * 0.3, dtype=torch.float32)[:, None, None]
    # in black space, and under a veil that does not change
    veil = {"sun_dir": torch.tensor([[1.0, 0, 1.0]] * 4),
            "sun_light": torch.tensor([0.0, 1.0, 0.0, 1.0])}  # fmt: skip
    run(s, x / 500, 20, **veil)
    run(s, x, 20, **veil)
    x[:2] /= 16
    x[2:] /= 60
    peak = (run(s, x, 30, **veil)[-1].image.amax((1, 2, 3)) - 64) / (4095 - 64)
    assert float(peak.min()) > 0.35 and float(peak.max()) < 0.95, peak


def test_the_exposure_stays_within_its_limits_and_the_fixed_one_does_not_move():
    s = cpu(navcam())
    run(s, panel(1e5), 10)
    assert float(s.exposure_s) == pytest.approx(2e-5)
    f = run(cpu(navcam(auto_exposure=None, exposure_s=3e-4)), panel(0.3), 3)
    assert {float(x.exposure_s) for x in f} == {float(torch.tensor(3e-4))}
    assert f[0].level is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_suns_veil_over_black_space_does_not_burn_the_target(backend):
    for albedo in (0.3, 0.05):
        angles = np.radians([5.0, 10.0, 15.0, 20.0, 30.0, 60.0])
        sun = torch.tensor(np.stack([np.sin(angles), 0 * angles, np.cos(angles)], 1)).float()
        x, _ = scene(albedo, b=6)
        frame = run(cpu(navcam(), 6, backend=backend), x, 30, sun_dir=sun)[-1]
        target = (frame.image[:, 0, 33:47, 33:47].mean((1, 2)) - 64) / (4095 - 64)
        assert torch.allclose(target, torch.tensor(0.5), rtol=0.25), (albedo, target)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("blooming", ["isotropic", "column"])
def test_the_exposure_does_not_swing_with_the_blooming(blooming, backend):
    # bright squares over a dim ground, their share of it through that of `burnt`
    cases = [(side, rows, ground, bright) for side in (4, 8, 16, 24, 32) for rows in (0, 40, 80)
             for ground in (0.01, 0.1) for bright in (0.3, 1.0, 20.0)]  # fmt: skip
    k = torch.tensor(K_RGB, dtype=torch.float32)[:, None, None]
    x = panel(0.0, len(cases), 96, 96)
    for i, (side, rows, ground, bright) in enumerate(cases):
        x[i, :, 96 - rows :] = k * ground
        x[i, :, 30 : 30 + side, 30 : 30 + side] = k * bright
    s = cpu(navcam(blooming=blooming), len(cases), backend=backend)
    run(s, x, 40)
    t = torch.stack([f.exposure_s for f in run(s, x, 30)])
    swing = torch.log2(t.amax(0) / t.amin(0))
    assert float(swing.max()) < 0.5, [c for c, v in zip(cases, swing, strict=True) if v >= 0.5]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_nan_or_an_infinity_in_the_image_breaks_nothing(backend):
    s = cpu(navcam(), 3, backend=backend)
    x = panel(0.2, 3, 64, 64)
    x[0, :, 20, 20], x[1, :, 20, 20], x[2] = math.nan, math.inf, math.inf
    clean = cpu(navcam(), 3, backend=backend).capture(panel(0.2, 3, 64, 64))
    f = s.capture(x)
    assert bool(torch.isfinite(f.image).all())
    assert bool(f.saturated[2].all()) and bool(f.saturated[1, 0, 20, 20])
    assert not bool(f.saturated[0].any())
    assert torch.equal(f.image[0, 0, 40:], clean.image[0, 0, 40:])
    assert bool(torch.isfinite(torch.stack([g.exposure_s for g in run(s, x, 5)])).all())


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_nan_in_the_light_or_the_motion_breaks_nothing(backend):
    bad = torch.tensor([[math.nan, 0, 1.0], [0, 0, 1.0]])
    s = cpu(navcam(), 2, K=intrinsics(60.0, 32, 32), backend=backend)
    for kw in ({"sun_dir": bad}, {"sun_dir": bad[1:], "sun_light": torch.tensor([math.nan, 1.0])},
               {"sun_dir": bad[1:], "sun_light": torch.tensor([math.inf, 1.0])},
               {"omega_cam": bad}):  # fmt: skip
        f = s.capture(panel(0.2, 2), **kw)
        assert bool(torch.isfinite(f.image).all()) and bool(torch.isfinite(s.exposure_s).all())
    for wrong in (0.0, -1.0, math.nan, math.inf, torch.tensor([1e-3, math.nan])):
        with pytest.raises(ValueError, match="exposure_s"):
            s.capture(panel(0.2, 2), exposure_s=wrong)


def test_the_adcs_last_code_is_not_a_measure_without_the_full_well_either():
    f = cpu(navcam(saturate=False)).capture(panel(1000.0))
    assert f.saturation_dn == 4095 and bool(f.saturated.all())
    assert cpu(ideal()).capture(panel(1000.0)).saturation_dn == math.inf


@pytest.mark.parametrize("backend", BACKENDS)
def test_without_the_adc_only_the_full_well_saturates(backend):
    # a full well that reads 64 + 12000 DN, far over the 4095 of the ADC that is not there
    p = navcam(quantise=False, e_per_dn=1.0, read_noise=False, auto_exposure=None)
    assert p.saturation_dn == pytest.approx(12064, rel=2e-6)
    # a normalised output, the full well at 1: no whole number of DN
    unit = navcam(quantise=False, black_level_dn=0.0, e_per_dn=12000.0, auto_exposure=None)
    assert unit.saturation_dn == pytest.approx((12000 - 50) / 12000, rel=2e-6)
    assert not bool(cpu(unit, backend=backend).capture(panel(0.1)).saturated.any())
    assert bool(cpu(unit, backend=backend).capture(panel(1000.0)).saturated.all())
    x = panel(0.1, 2)
    x[1] *= 1000
    f = cpu(p.with_(exposure_s=8000 / (0.1 * SUN_E_S)), 2, backend=backend).capture(x)
    assert float(f.image[0].min()) > 4095 and not bool(f.saturated[0].any())
    assert bool(f.saturated[1].all())
    # and the automatic exposure takes it there: half the full well, not half the ADC's range
    s = cpu(p.with_(auto_exposure=AutoExposure()), 2, backend=backend)
    assert float(run(s, panel(0.1, 2), 25)[-1].image.mean()) == pytest.approx(6064, rel=0.25)


def test_the_flow_is_finite_over_an_empty_background():
    h, w = 24, 32
    depth = torch.full((1, h, w), math.inf)
    depth[:, 8:16, 8:16] = 5.0
    mask = (depth < 10).float()
    v = {"omega": torch.tensor([[0.1, 0.2, 0.3]]), "centre": torch.tensor([[0.0, 0.0, 5.0]])}
    K = intrinsics(50.0, h, w)
    flow = rigid_flow(depth, K, mask=mask, **v)
    near = rigid_flow(torch.full((1, h, w), 5.0), K, mask=mask, **v)
    assert torch.equal(flow, near) and float(flow.abs().max()) > 0
    # without the mask, what is infinitely far only turns: at the axis by f omega
    far = rigid_flow(torch.full((1, h, w), math.inf), K, **v)
    assert far[0, :, 12, 16].tolist() == pytest.approx([50 * 0.2, -50 * 0.1], abs=0.6)


def test_a_long_smear_does_not_depend_on_where_the_thing_is():
    rows = []
    for at in (96, 100, 104, 111):
        x, flow = panel(0.0, h=8, w=256), torch.zeros(1, 2, 8, 256)
        x[..., at : at + 40], flow[:, 0, :, at : at + 40] = 1.0, 600.0
        s = cpu(noiseless(motion_blur=True, blur_samples=60))
        rows.append(s.capture(x, exposure_s=0.1, flow_px_s=flow).image[0, 0, 4, at - 40 : at + 80])
    for row in rows[1:]:
        assert torch.allclose(row, rows[0], atol=0.02 * float(rows[0].max()))


def test_seeds_do_not_repeat_and_ambiguous_calls_are_refused():
    keys = {int(cpu(navcam(), seed=n)._env_key[0]) for n in (-2, -1, 0, 1, 2**32, 2**32 + 1)}
    assert len(keys) == 6
    with pytest.raises(ValueError, match="bool mask"):
        cpu(navcam(), 2).reset(torch.tensor([0, 1], dtype=torch.uint8))
    with pytest.raises(ValueError, match="earth_light"):
        cpu(navcam()).capture(panel(0.1), earth_dir=torch.ones(1, 3))


# --- batches and determinism ------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mono", [True, False])
def test_an_environment_does_not_depend_on_its_batch(mono, backend):
    b, h, w = 5, 48, 64
    K = intrinsics(100.0, h, w)
    x = torch.rand(b, 3, h, w, generator=torch.Generator().manual_seed(0)) ** 6 * 3
    omega = torch.tensor([[0.0, i, 0.3] for i in range(b)])
    sun = torch.tensor([[1.0, 0, i - 1] for i in range(b)])
    flow = torch.zeros(b, 2, h, w)
    flow[3, 0, 10:20, 10:20] = 500.0
    mask = (x[:, 0] > 0.5).float()

    def frames(s, i):
        out = [s.capture(x[i], omega_cam=omega[i], sun_dir=sun[i], flow_px_s=flow[i],
                         target_mask=mask[i]) for _ in range(3)]  # fmt: skip
        return torch.stack([f.image for f in out]), torch.stack([f.exposure_s for f in out])

    p = navcam(mono)
    every, times = frames(cpu(p, b, K=K, seed=9, backend=backend), slice(None))
    again, _ = frames(cpu(p, b, K=K, seed=9, backend=backend), slice(None))
    assert torch.equal(every, again)
    other, _ = frames(cpu(p, b, K=K, seed=10, backend=backend), slice(None))
    assert not torch.equal(every, other)
    for i in range(b):
        s = cpu(p, 1, K=K, seed=9, first_env=i, backend=backend)
        one, t = frames(s, slice(i, i + 1))
        # (a convolution's last bit may change with the batch's size: a DN here and there)
        assert float((one[:, 0] != every[:, i]).float().mean()) < 1e-3
        assert torch.allclose(t[:, 0], times[:, i], rtol=1e-6)


def test_a_reset_starts_an_episode_that_can_be_drawn_again():
    s, x = cpu(navcam(), 3), panel(0.2, 3)
    first = run(s, x, 4)
    s.reset(torch.tensor([False, True, False]))
    assert s.step.tolist() == [4, 0, 4] and s.episode.tolist() == [0, 1, 0]
    assert float(s.exposure_s[1]) == pytest.approx(2e-4)
    new = s.capture(x)
    assert not torch.equal(new.image[1], first[0].image[1])  # other noise
    s.reset([1], episode=0)
    assert torch.equal(s.capture(x).image[1], first[0].image[1])
    state = s.state()
    a = s.capture(x)
    s.load_state(state)
    assert torch.equal(s.capture(x).image, a.image)


def test_wrong_profiles_and_images_are_refused():
    with pytest.raises(ValueError, match="blooming"):
        navcam(blooming="sideways")
    with pytest.raises(ValueError, match="pst"):
        navcam(pst=((10.0, 1e-3), (5.0, 1e-4)))
    wrong = {"bloom_steps": -1, "e_per_dn": 0.0, "halo_share": 1.5, "psf_sigma_px": -0.1,
             "halo_sigma_px": -1.0, "dark_e_s": -1.0, "read_e": -1.0, "prnu": -0.01,
             "dsnu": math.nan, "qe": (0.5, -0.1, 0.5)}  # fmt: skip
    for name, value in wrong.items():
        with pytest.raises(ValueError, match=name):
            navcam(**{name: value})
    navcam(psf_sigma_px=0, read_e=0, dark_e_s=0, prnu=0, dsnu=0, bloom_steps=0, halo_share=1)
    whole = navcam(bits=12.0, blur_samples=8.0, blur_reach_px=32.0, bloom_steps=8.0)
    for name in ("bits", "blur_samples", "blur_reach_px", "bloom_steps"):  # as from a JSON
        assert type(getattr(whole, name)) is int, name
    for name, value in {"bits": 12.5, "blur_samples": 8.5, "exposure_s": math.inf,
                        "read_e": 5000.0}.items():  # fmt: skip
        with pytest.raises(ValueError, match=name):
            navcam(**{name: value})
    for name, value in {"max_up": -1, "max_down": -3, "burnt": -1, "min_lit": 2,
                        "contrast": math.inf, "target_weight": 5,
                        "exposure_max_s": math.inf}.items():  # fmt: skip
        with pytest.raises(ValueError, match=name):
            AutoExposure(**{name: value})
    s = cpu(navcam(), 2)
    s.reset([])
    assert s.episode.tolist() == [0, 0]
    with pytest.raises(ValueError, match="mask"):
        s.reset(torch.ones(2, 1, dtype=torch.bool))
    with pytest.raises(ValueError, match="exposure_min_s"):
        AutoExposure(exposure_min_s=1.0, exposure_max_s=0.1)
    with pytest.raises(ValueError, match="radiance"):
        cpu(navcam(), 2).capture(panel(0.1))
    with pytest.raises(ValueError, match="backend"):
        cpu(navcam(), backend="cuda")


# --- Warp and the GPU -------------------------------------------------------------------------


def everything(device, backend, frames=3, only=None):
    b, h, w = 3, 64, 80
    p = navcam(False, halo_sigma_px=3.0, halo_share=0.05, blooming="column")
    s = Sensor(p, b, K=intrinsics(100.0, h, w), device=device, backend=backend, seed=4)
    x = (torch.rand(b, 3, h, w, generator=torch.Generator().manual_seed(2)) ** 8 * 4).to(device)
    omega = torch.tensor([[0.0, i, 0.3] for i in range(b)]).to(device)
    flow = torch.zeros(b, 2, h, w, device=device)
    flow[:, 1, 20:40, 20:40] = 800.0
    sun = torch.tensor([[1.0, 0, 0.5]] * b).to(device)
    parts, shares = torch.stack([-sun, sun], dim=1), torch.full((b, 2), 0.3, device=device)
    mask = (x[:, 0] > 0.3).float()
    if only is not None:
        s = Sensor(p, 1, K=s.K[only].cpu(), device=device, backend=backend, seed=4, first_env=only)
        x, omega, flow, sun, parts, shares, mask = (
            v[only : only + 1] for v in (x, omega, flow, sun, parts, shares, mask))  # fmt: skip

    def go():
        return [s.capture(x, omega_cam=omega, flow_px_s=flow, sun_dir=sun, earth_dir=parts,
                          earth_light=shares, target_mask=mask) for _ in range(frames)]  # fmt: skip

    return s, go


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_an_image_on_the_host_is_taken_to_the_gpu():
    x = panel(0.2)
    a, b = (Sensor(navcam(), 1, device="cuda").capture(v).image for v in (x, x.cuda()))
    assert a.device.type == "cuda" and torch.equal(a, b)


@pytest.mark.skipif(not has_warp(), reason="needs warp-lang")
def test_warp_draws_what_torch_draws():
    a, b = (everything("cpu", backend)[1]() for backend in ("torch", "warp"))
    for x, y in zip(a, b, strict=True):
        differ = (x.image - y.image).abs()
        assert float((differ > 0).float().mean()) < 2e-3
        assert torch.allclose(x.exposure_s, y.exposure_s, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_step_on_the_gpu_never_waits_for_it_and_draws_what_the_cpu_draws(backend):
    s, go = everything("cuda", backend)
    go()  # (the first one makes the constants)
    s.reset(episode=0)
    before = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        rigid_flow(torch.ones(3, 8, 8, device="cuda"), s.K, omega=torch.ones(3, 3, device="cuda"))
        rigid_flow(torch.ones(3, 8, 8, device="cuda"), intrinsics(9.0, 8, 8))
        frames = go()
        s.reset(torch.ones(3, dtype=torch.bool))
    finally:
        torch.cuda.set_sync_debug_mode(before)
    for x, y in zip(frames, everything("cpu", "torch")[1](), strict=True):
        assert float(((x.image.cpu() - y.image).abs() > 1).float().mean()) < 5e-3
        assert torch.allclose(x.exposure_s.cpu(), y.exposure_s, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", BACKENDS)
def test_on_the_gpu_the_noise_is_the_seeds_whatever_the_batch(backend):
    first, second = (everything("cuda", backend)[1]() for _ in range(2))
    for x, y in zip(first, second, strict=True):
        assert torch.equal(x.image, y.image) and torch.equal(x.exposure_s, y.exposure_s)
    for i in range(3):
        for x, y in zip(first, everything("cuda", backend, only=i)[1](), strict=True):
            assert float((x.image[i] != y.image[0]).float().mean()) < 1e-3
            assert torch.allclose(x.exposure_s[i], y.exposure_s[0], rtol=1e-6)
