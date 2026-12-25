import math

import pytest
import torch

from orbital_worlds._core import EARTH_RADIUS as R0
from orbital_worlds.atmosphere import Atmosphere, slope_normal

CPU = torch.device("cpu")


def elevation_deg(direction, point):
    up = point / torch.linalg.norm(point)
    return math.degrees(math.asin(float(direction @ up)))


def test_background_aerosol_off_is_the_boundary_layer_alone():
    h = torch.tensor([0.0, 1000.0, 5000.0, 12000.0])
    off = Atmosphere({"aerosol_background_scattering": 0.0, "multiple_scattering": False}, CPU)
    assert torch.equal(off.mie_density(h), torch.exp(-h / off.h_mie))
    on = Atmosphere({"multiple_scattering": False}, CPU)
    ratio = on.bg_scattering / on.mie_scattering
    assert float(on.mie_density(h)[3]) > 100 * float(off.mie_density(h)[3])
    assert math.isclose(float(on.mie_density(h)[0]), 1 + ratio, rel_tol=1e-6)


def bending_of(atm, point, sun, d):
    """(delta, f(delta)): the bending of the returned direction and the one its own tangent
    height gives (the fixed point of refracted_sun_direction)."""
    r = float(torch.linalg.norm(point))
    up = point / r
    e0, e = math.asin(float(sun @ up)), math.asin(float(d @ up))
    h, h_t = r - R0, r * math.cos(e) - R0
    part = math.erf(math.sqrt(max(h - h_t, 0.0) / 8000.0))
    sign = 1.0 if e < 0 else -1.0
    f = atm.refraction * math.exp(-max(h_t, 0.0) / 8000.0) * (1 + sign * part)
    return e - e0, f


def test_the_ray_to_the_sun_is_bent_by_the_horizon_refraction():
    atm = Atmosphere({"multiple_scattering": False}, CPU)
    # from the ground, the Sun on the geometric horizon: its ray leaves ~0.5 deg higher
    ground = torch.tensor([[R0 + 1.0, 0.0, 0.0]], dtype=torch.float64)
    sun = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    d = atm.refracted_sun_direction(ground, sun, torch.linalg.norm(ground, dim=1))[0]
    assert 0.4 < elevation_deg(d, ground[0]) < 0.6
    # from 400 km, the Sun's line grazing the ground: the refracted ray passes ~11 km up,
    # bent ~0.3 deg; a fixed point
    high = torch.tensor([[R0 + 400e3, 0.0, 0.0]], dtype=torch.float64)
    dip = math.acos(R0 / (R0 + 400e3))
    grazing = torch.tensor([-math.sin(dip), math.cos(dip), 0.0], dtype=torch.float64)
    d = atm.refracted_sun_direction(high, grazing, torch.linalg.norm(high, dim=1))[0]
    delta, f = bending_of(atm, high[0], grazing, d)
    assert 0.2 < math.degrees(delta) < 0.4
    assert abs(delta - f) < 1e-5
    for depth_km in (5.0, 20.0, 60.0):
        p = torch.tensor([[R0 + depth_km * 1e3, 0.0, 0.0]], dtype=torch.float64)
        dip = math.acos(R0 / (R0 + depth_km * 1e3))
        s = torch.tensor([-math.sin(dip), math.cos(dip), 0.0], dtype=torch.float64)
        d = atm.refracted_sun_direction(p, s, torch.linalg.norm(p, dim=1))[0]
        delta, f = bending_of(atm, p[0], s, d)
        assert abs(delta - f) < 1e-5
    # far above the air, a ray going up goes straight
    away = torch.tensor([[R0 + 400e3, 0.0, 0.0]], dtype=torch.float64)
    d = atm.refracted_sun_direction(away, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
                                    torch.linalg.norm(away, dim=1))[0]  # fmt: skip
    assert float(d[0]) > 1 - 1e-9


def test_the_solar_disc_integrates_to_the_solar_irradiance():
    # radiance k / r^2 with limb darkening over the disc: its integral over the solid angle is
    # pi k, the solar irradiance of the renderer's units
    atm = Atmosphere({"multiple_scattering": False}, CPU)
    r = atm.sun_radius
    n = 801
    t = torch.linspace(-1.2 * r, 1.2 * r, n, dtype=torch.float64)
    yy, zz = torch.meshgrid(t, t, indexing="ij")
    rays = torch.stack([torch.ones_like(yy), yy, zz], dim=-1).reshape(-1, 3)
    rays = rays / torch.linalg.norm(rays, dim=1, keepdim=True)
    sun = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    disc = atm.sun_disc(rays, sun, (1.0, 1.0, 1.0)).double()
    step = float(t[1] - t[0])
    for c in range(3):  # each channel's limb darkening keeps the disc's flux
        assert math.isclose(float(disc[:, c].sum()) * step * step, math.pi, rel_tol=0.01)
    # the centre is brighter than the mean by 1 / (1 - u / 3), most in the blue
    centre = atm.sun_disc(torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64), sun,
                          (1.0, 1.0, 1.0))[0] * r * r  # fmt: skip
    for c, u in enumerate((0.53, 0.60, 0.69)):
        assert math.isclose(float(centre[c]), 1 / (1 - u / 3), rel_tol=1e-5)


def test_vertical_transmittance_matches_the_column_optical_depths():
    # Sun at the zenith of a ground point: the direct transmittance is exp(-tau) with tau the
    # analytic vertical optical depth of the exponential and tent profiles
    atm = Atmosphere({"multiple_scattering": False, "sun_steps": 256}, CPU)
    point = torch.tensor([[R0 + 0.5, 0.0, 0.0]], dtype=torch.float64)
    sun = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    t = atm.sun_transmittance(point, sun)[0]
    top = atm.top
    tau = (atm.rayleigh * atm.h_rayleigh * (1 - math.exp(-top / atm.h_rayleigh))
           + atm.mie_extinction * (atm.h_mie + atm.bg_ratio * atm.h_bg) + atm.ozone * 15000.0)
    assert torch.allclose(t, torch.exp(-tau), rtol=2e-3)
    # the global light (direct plus forward-scattered) is larger, and bluer light is lost more
    g = atm.light_transmittance(point, sun)[0]
    assert torch.all(g > t) and g[0] > g[2]


def test_the_multiple_scattering_table_is_positive_and_grows_towards_the_sun():
    atm = Atmosphere({"steps": 8}, CPU)
    lut = atm.ms_lut
    assert torch.isfinite(lut).all() and (lut >= 0).all()
    assert float(lut[0, -1, 2]) > float(lut[0, 0, 2])  # Sun overhead brighter than below
    # linear in the ground's albedo: the table of another albedo is the ground part rescaled
    other = Atmosphere({"steps": 8, "ms_ground_albedo": 0.4}, CPU)
    h = torch.tensor([0.0, 3000.0, 20000.0])
    mu = torch.tensor([0.9, 0.5, -0.2])
    a = torch.full((3, 3), 0.4)
    assert torch.allclose(atm.psi_ms(h, mu, a), other.psi_ms(h, mu), rtol=1e-4, atol=1e-9)
    dark, bright = atm.psi_ms(h, mu, torch.zeros(3, 3)), atm.psi_ms(h, mu, a)
    assert torch.all(dark[:2] < bright[:2])  # the Sun up: a brighter ground adds light
    assert torch.allclose(dark[2], bright[2])  # the Sun set on the ground: nothing


def test_a_slope_rising_eastwards_faces_west():
    # at the equator on the x axis: east is +y, north is +z
    up = torch.tensor([[1.0, 0.0, 0.0]])
    axis = torch.tensor([0.0, 0.0, 1.0])
    n = slope_normal(up, axis, torch.tensor([0.5]), torch.tensor([0.0]))
    assert n[0, 1] < -0.4 and abs(float(n[0, 2])) < 1e-6
    west_sun = torch.tensor([0.6, -0.8, 0.0])
    flat = slope_normal(up, axis, torch.tensor([0.0]), torch.tensor([0.0]))
    assert float(n[0] @ west_sun) > float(flat[0] @ west_sun)
    n = slope_normal(up, axis, torch.tensor([0.0]), torch.tensor([0.5]))
    assert n[0, 2] < -0.4  # rising northwards: faces south


def test_glint_peaks_at_the_specular_direction():
    atm = Atmosphere({"multiple_scattering": False}, CPU)
    normal = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    s = math.sin(math.radians(30))
    sun = torch.tensor([s, 0.0, math.cos(math.radians(30))])
    specular = torch.tensor([s, 0.0, -math.cos(math.radians(30))])  # ray going down
    off = torch.tensor([-s, 0.0, -math.cos(math.radians(30))])
    g = atm.glint(torch.stack([specular, off]), normal, sun)
    assert float(g[0]) > 100 * float(g[1]) and float(g[1]) >= 0
    # the local wind: a calmer sea is brighter at the mirror point and fainter 40 deg off it
    tilt = math.radians(40)
    far = torch.tensor([math.sin(math.radians(30) + tilt), 0.0,
                        -math.cos(math.radians(30) + tilt)])  # fmt: skip
    rays = torch.stack([specular, far])
    calm = atm.glint(rays, normal, sun, torch.tensor([2.0, 2.0]))
    windy = atm.glint(rays, normal, sun, torch.tensor([12.0, 12.0]))
    assert float(calm[0]) > 2 * float(windy[0]) and float(calm[1]) < 0.5 * float(windy[1])
    # the uniform setting is the map's value everywhere; the map's floor is 0.5 m/s
    assert torch.allclose(atm.glint(rays, normal, sun), atm.glint(rays, normal, sun,
                                                                  torch.full((2,), 7.0)))
    assert torch.allclose(atm.glint(rays, normal, sun, torch.zeros(2)),
                          atm.glint(rays, normal, sun, torch.full((2,), 0.5)))


def test_the_aerosol_forward_peak_is_left_out_of_the_higher_orders():
    on = Atmosphere({"steps": 8}, CPU)
    off = Atmosphere({"steps": 8, "ms_delta_scaling": False}, CPU)
    h = torch.tensor([0.0, 1000.0, 30000.0])
    mie = on.mie_density(h)[:, None] * on.sca_rgb
    assert torch.allclose(on.ms_scattering(h), off.ms_scattering(h) - on.g * mie)
    assert torch.allclose(on.ms_extinction(h), off.ms_extinction(h) - on.g * mie)
    # less aerosol light in the higher orders near the ground, the same high up (no aerosol)
    mu = torch.full((3,), 0.7)
    lo, hi = on.psi_ms(h, mu) * on.ms_scattering(h), off.psi_ms(h, mu) * off.ms_scattering(h)
    assert torch.all(lo[:2] < hi[:2])
    assert torch.allclose(on.ms_scattering(h)[2], off.ms_scattering(h)[2], rtol=1e-3)


def test_the_aerosol_table_is_opacs_maritime_clean():
    # orbital_worlds/aerosol_table.json against Hess et al. (1998), Table 3, maritime clean at
    # 80 % relative humidity: g = 0.772, omega = 0.997, alpha (0.5-0.8 um) = 0.08
    from orbital_worlds.atmosphere import aerosol_table

    t = aerosol_table()
    assert abs(t["at_550nm"]["g"] - 0.772) <= 0.001
    assert abs(t["at_550nm"]["ssa"] - 0.997) <= 0.001
    assert abs(t["at_550nm"]["angstrom_05_08"] - 0.08) <= 0.005
    assert abs(t["at_550nm"]["g"] - t["at_550nm"]["g_opac"]) < 0.001  # OPAC's own g
    # per channel: a mean of 1 over the sphere and the same g as read by the renderer
    atm = Atmosphere({"multiple_scattering": False}, CPU)
    theta = torch.linspace(0, math.pi, 400001, dtype=torch.float64)
    _, p = atm.phase(torch.cos(theta).float())
    w = (p.double() * torch.sin(theta)[:, None]) * 2 * math.pi
    norm = torch.trapezoid(w, theta, dim=0)
    g = torch.trapezoid(w * torch.cos(theta)[:, None], theta, dim=0) / norm
    assert torch.allclose(norm, torch.ones(3, dtype=torch.float64), atol=2e-4), norm
    assert torch.allclose(g, torch.tensor(t["g"], dtype=torch.float64), atol=5e-4), g
    # the forward peak and the back lobe of a sea-salt and sulphate mixture
    assert float(p[0, 1]) * 4 * math.pi > 200 and 0.2 < float(p[-1, 1]) * 4 * math.pi < 0.6


def test_the_continental_table_is_opacs_continental_average():
    # the second table, against Hess et al. (1998), Table 3, continental average at 80 %
    # relative humidity: g = 0.703, omega = 0.925, alpha (0.5-0.8 um) = 1.42
    from orbital_worlds.atmosphere import aerosol_table

    c = aerosol_table()["continental_average"]["at_550nm"]
    assert abs(c["g"] - 0.703) <= 0.002 and abs(c["g"] - c["g_opac"]) < 0.001
    assert abs(c["ssa"] - 0.925) <= 0.002
    assert abs(c["angstrom_05_08"] - 1.42) <= 0.01


def test_the_aerosol_phase_mixes_the_two_tables_by_the_continental_share():
    atm = Atmosphere({"multiple_scattering": False}, CPU)
    assert atm.phase_continental is not None and atm.phase_continental.shape == (3, 721)
    mu = torch.cos(torch.linspace(0, math.pi, 37))
    _, sea = atm.phase(mu)
    _, none = atm.phase(mu, torch.zeros(37))
    _, land = atm.phase(mu, torch.ones(37))
    _, half = atm.phase(mu, torch.full((37,), 0.5))
    assert torch.equal(none, sea) and not torch.allclose(land, sea, rtol=0.05)
    assert torch.allclose(half, 0.5 * (sea + land), rtol=1e-6)
    # off ("aerosol_mix": False, or "hg"): no second table, the share ignored
    for config in ({"aerosol_mix": False}, {"aerosol_phase": "hg"}):
        other = Atmosphere({"multiple_scattering": False, **config}, CPU)
        assert other.phase_continental is None
        assert torch.equal(other.phase(mu, torch.ones(37))[1], other.phase(mu)[1])
    # march: aerosol (N, 2), the scale and the share; a share of 0 the maritime table
    f64 = torch.float64
    cam = torch.tensor([0.0, 0.0, R0 + 420e3], dtype=f64)
    rays = torch.nn.functional.normalize(torch.tensor([[0.0, 0.0, -1.0], [0.5, 0.0, -1.0]],
                                                      dtype=f64), dim=1)  # fmt: skip
    b = rays @ cam
    end = -b - torch.sqrt(b * b - (cam @ cam - R0 * R0))
    sun = torch.tensor([0.6, 0.0, 0.8], dtype=f64)
    k = torch.tensor([0.5, 2.0])
    one = atm.march(cam, rays, end, sun, aerosol=k)
    zero = atm.march(cam, rays, end, sun, aerosol=torch.stack([k, torch.zeros(2)], 1))
    mixed = atm.march(cam, rays, end, sun, aerosol=torch.stack([k, torch.ones(2)], 1))
    for x, y in zip(one, zero, strict=True):
        assert torch.allclose(x, y, rtol=1e-6, atol=0)
    assert not torch.allclose(mixed[0], one[0], rtol=1e-3)
    assert torch.allclose(mixed[1], one[1], rtol=1e-6)  # the phase alone: the same extinction


def test_the_default_aerosol_is_opacs_and_hg_is_the_model_before():
    mie = Atmosphere({"multiple_scattering": False}, CPU)
    t = mie.phase_table
    assert mie.aerosol_phase == "mie" and t is not None and t.shape == (3, 721)
    assert math.isclose(mie.g, 0.772193, abs_tol=1e-6)  # the table's green channel
    ssa = mie.sca_rgb / mie.ext_rgb
    assert torch.allclose(ssa, torch.tensor([0.997649, 0.997593, 0.997475]), atol=1e-6)
    assert math.isclose(float(mie.ext_rgb[1]), 7.0e-5, rel_tol=1e-6)
    assert float(mie.ext_rgb[2]) > float(mie.ext_rgb[1]) > float(mie.ext_rgb[0])
    assert 0.12 < mie.tau550 < 0.13
    # "hg": Henyey-Greenstein of g = 0.8, grey, omega = 6.5 / 7, as before
    grey = Atmosphere({"aerosol_phase": "hg", "multiple_scattering": False}, CPU)
    assert grey.g == 0.8 and grey.phase_table is None
    assert torch.all(grey.ext_rgb == grey.ext_rgb[1]) and torch.all(grey.sca_rgb == grey.sca_rgb[1])
    assert math.isclose(float(grey.sca_rgb[1]), 6.5e-5, rel_tol=1e-6)
    mu = torch.tensor([1.0, 0.5, 0.0, -1.0])
    _, p = grey.phase(mu)
    g = 0.8
    hg = (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * mu) ** 1.5)
    assert p.shape == (4, 3) and torch.allclose(p, hg[:, None].expand(-1, 3))
    with pytest.raises(ValueError):
        Atmosphere({"aerosol_phase": "rayleigh"}, CPU)


def test_the_days_aerosol_scales_the_profile_along_each_ray():
    # march(aerosol=k): the aerosol's optical depth of each ray times k (its transmittance's
    # logarithm linear in k), k = 1 the profile itself, k = 0 no aerosol scattering
    atm = Atmosphere({"multiple_scattering": False, "steps": 16}, CPU)
    f64 = torch.float64
    cam = torch.tensor([0.0, 0.0, R0 + 420e3], dtype=f64)
    rays = torch.nn.functional.normalize(torch.tensor([[0.0, 0.0, -1.0], [0.5, 0.0, -1.0]],
                                                      dtype=f64), dim=1)  # fmt: skip
    b = rays @ cam
    end = -b - torch.sqrt(b * b - (cam @ cam - R0 * R0))  # to the ground
    sun = torch.tensor([0.6, 0.0, 0.8], dtype=f64)
    base = atm.march(cam, rays, end, sun, beam=True)
    one = atm.march(cam, rays, end, sun, beam=True, aerosol=torch.ones(2))
    for x, y in zip(base, one, strict=True):
        assert torch.allclose(x, y, rtol=1e-6, atol=0)
    logs = [torch.log(atm.march(cam, rays, end, sun, beam=True, aerosol=torch.full((2,), k))[i])
            for i in (1, 2) for k in (0.0, 1.0, 2.0)]  # fmt: skip
    for i in (0, 3):
        assert torch.allclose(logs[i + 2] - logs[i + 1], logs[i + 1] - logs[i], rtol=1e-4)
    # more aerosol: a brighter path over a black ground; per ray, independently
    light = [atm.march(cam, rays, end, sun, aerosol=torch.tensor([k, 1.0]))[0] for k in (0, 3)]
    assert torch.all(light[1][0] > light[0][0])
    assert torch.allclose(light[1][1], light[0][1], rtol=1e-6)


def test_dust_absorbs_the_blue():
    grey = Atmosphere({"multiple_scattering": False}, CPU)
    dust = Atmosphere({"aerosol": "dust", "multiple_scattering": False}, CPU)
    assert dust.aerosol_phase == "hg" and dust.g == 0.68  # (pending: a table of its own)
    # Angstrom law across the channels (620, 540, 465 nm) and the albedo per channel
    ratio = float(dust.ext_rgb[2] / dust.ext_rgb[0])
    assert math.isclose(ratio, (465.0 / 620.0) ** -0.3, rel_tol=1e-5)
    ssa = dust.sca_rgb / dust.ext_rgb
    assert torch.allclose(ssa, torch.tensor([0.95, 0.94, 0.92]), atol=1e-6)
    # vertical optical depth at 550 nm ~0.35 with the background
    tau = float(dust.ext_rgb[1]) * (dust.h_mie + dust.bg_ratio * dust.h_bg)
    assert 0.3 < tau < 0.4
    # the Sun through the dust from the ground: dimmer and redder than through the sea air
    point = torch.tensor([[R0 + 0.5, 0.0, 0.0]], dtype=torch.float64)
    sun = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    t_grey, t_dust = (a.light_transmittance(point, sun)[0] for a in (grey, dust))
    assert torch.all(t_dust < t_grey)
    assert float(t_dust[0] / t_dust[2]) > float(t_grey[0] / t_grey[2])
    # explicit settings override the preset
    assert Atmosphere({"aerosol": "dust", "mie_g": 0.6, "multiple_scattering": False}, CPU).g == 0.6
    with pytest.raises(ValueError):
        Atmosphere({"aerosol": "volcanic"}, CPU)


def _tangent_ray(altitude, tangent_height):
    """Camera at `altitude` and a unit ray from it whose closest approach to the Earth's centre
    is at `tangent_height` (float64)."""
    r0, rt = R0 + altitude, R0 + tangent_height
    down = math.asin(rt / r0)  # angle between the ray and the local nadir
    origin = torch.tensor([[r0, 0.0, 0.0]], dtype=torch.float64)[0]
    ray = torch.tensor([[-math.cos(down), math.sin(down), 0.0]], dtype=torch.float64)
    return origin, ray


def test_the_airglow_is_its_zenith_radiance_at_nadir_and_brightens_edge_on():
    atm = Atmosphere(device="cpu")
    one = torch.ones(3, dtype=torch.float32)
    origin = torch.tensor([R0 + 420e3, 0.0, 0.0], dtype=torch.float64)
    nadir = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    end = torch.tensor([420e3], dtype=torch.float64)
    assert float(atm.airglow(origin, nadir, end, one)[0, 1]) == pytest.approx(1.0, rel=1e-3)
    # tangent at the layer's peak: int exp(-s^4 / (8 R^2 sigma^2)) ds / (sigma sqrt(2 pi))
    sigma, r = 5e3, R0 + 95e3
    column = sigma * math.sqrt(2 * math.pi)
    expected = 2 * math.gamma(1.25) * (8 * r * r * sigma * sigma) ** 0.25 / column
    origin, ray = _tangent_ray(420e3, 95e3)
    far = torch.tensor([1e12], dtype=torch.float64)
    peak = float(atm.airglow(origin, ray, far, one)[0, 1])
    assert peak == pytest.approx(expected, rel=0.02)  # ~43
    # tangent 30 km lower: two oblique crossings, each sigma R / sqrt(2 R dh) sqrt(2 pi) long
    origin, ray = _tangent_ray(420e3, 65e3)
    rt = R0 + 65e3
    crossing = column * (R0 + 95e3) / math.sqrt((R0 + 95e3) ** 2 - rt * rt)
    two = float(atm.airglow(origin, ray, far, one)[0, 1])
    assert two == pytest.approx(2 * crossing / column, rel=0.03)
    # grazing the ground: the far crossing is behind the whole lower air, nearly all lost
    origin, ray = _tangent_ray(420e3, 2e3)
    low = atm.airglow(origin, ray, far, one)[0]
    rt = R0 + 2e3
    near = (R0 + 95e3) / math.sqrt((R0 + 95e3) ** 2 - rt * rt)
    assert float(low[1]) == pytest.approx(near, rel=0.03)


def test_the_red_airglow_layer_is_thick_and_high():
    # the red oxygen lines: a layer at 250 km, sigma 40 km, below a camera at 420 km
    atm = Atmosphere(device="cpu")
    one = torch.ones(3, dtype=torch.float32)
    origin = torch.tensor([R0 + 420e3, 0.0, 0.0], dtype=torch.float64)
    nadir = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    end = torch.tensor([420e3], dtype=torch.float64)
    zenith = float(atm.airglow(origin, nadir, end, one, 250e3, 40e3)[0, 1])
    assert zenith == pytest.approx(1.0, rel=1e-3)
    sigma, r = 40e3, R0 + 250e3
    column = sigma * math.sqrt(2 * math.pi)
    expected = 2 * math.gamma(1.25) * (8 * r * r * sigma * sigma) ** 0.25 / column  # ~15
    origin, ray = _tangent_ray(420e3, 250e3)
    far = torch.tensor([1e12], dtype=torch.float64)
    limb = float(atm.airglow(origin, ray, far, one, 250e3, 40e3)[0, 1])
    assert limb == pytest.approx(expected, rel=0.03)


def _observer_at_separation(altitude, theta):
    """A point `altitude` above the sphere and the Sun direction at angle `theta` (rad) from
    the direction of the Earth's centre seen from it (in the x-y plane)."""
    o = torch.tensor([R0 + altitude, 0.0, 0.0], dtype=torch.float64)
    sun = torch.tensor([-math.cos(theta), math.sin(theta), 0.0], dtype=torch.float64)
    return o, sun


def test_sunlight_without_air_is_the_part_of_the_disc_the_earth_leaves():
    # no air, no refraction, no limb darkening: the visible share of a uniform disc cut by the
    # Earth's limb (locally straight: the sagitta over the disc is 0.2 % of its radius)
    atm = Atmosphere({"rayleigh_scattering": [0, 0, 0], "mie_scattering": 0.0,
                      "mie_extinction": 0.0, "aerosol_background_scattering": 0.0,
                      "ozone_absorption": [0, 0, 0], "horizon_refraction_deg": 0.0,
                      "multiple_scattering": False}, "cpu")  # fmt: skip
    h = 420e3
    rho_e = math.asin(R0 / (R0 + h))  # the Earth's angular radius
    r_s = atm.sun_radius
    for x in (-1.5, -0.9, -0.5, 0.0, 0.3, 0.8, 1.5):  # Sun centre beyond the limb, in radii
        o, sun = _observer_at_separation(h, rho_e + x * r_s)
        got = atm.sunlight(o, sun, limb=0.0, cloud_top=0.0)
        xx = min(max(x, -1.0), 1.0)
        expected = (math.acos(-xx) + xx * math.sqrt(1 - xx * xx)) / math.pi
        assert float(got[1]) == pytest.approx(expected, abs=0.01), x
        assert torch.allclose(got, got[1].expand(3))


def test_sunlight_through_the_air_reddens_dims_and_reaches_into_the_umbra():
    atm = Atmosphere(device="cpu")
    h = 420e3
    rho_e = math.asin(R0 / (R0 + h))
    r_s = atm.sun_radius
    far = atm.sunlight(*_observer_at_separation(h, rho_e + math.radians(10)))
    assert torch.allclose(far, torch.ones(3), atol=1e-4)  # full sun
    # the Sun's centre 0.8 deg above the limb: its light grazes the air at ~32 km (a Rayleigh
    # optical depth ~0.14 and the ozone's Chappuis band, stronger in red and green)
    grazing = atm.sunlight(*_observer_at_separation(h, rho_e + 3 * r_s))
    assert 0.4 < float(grazing[1]) < 0.9
    deep = atm.sunlight(*_observer_at_separation(h, rho_e - 5 * math.radians(1.2)))
    assert float(deep.max()) < 1e-6  # umbra
    # the Sun's centre on the geometric limb: dimmed below half, reddened
    edge = atm.sunlight(*_observer_at_separation(h, rho_e))
    assert float(edge[1]) < 0.5 and edge[0] > edge[2]
    # light refracted into the geometric umbra (the whole disc behind the solid Earth) under a
    # clear limb; the limb's clouds (opaque below 6 km by default) take most of it
    inside = atm.sunlight(*_observer_at_separation(h, rho_e - 2 * r_s), cloud_top=0.0)
    assert 0 < float(inside[0]) < 0.05
    clouded = atm.sunlight(*_observer_at_separation(h, rho_e - 2 * r_s))
    assert float(clouded[0]) < float(inside[0])
    # on the shadow's axis, far out but within the limit: no NaN, in the shadow
    o = torch.tensor([0.0, 0.0, -1.5e8], dtype=torch.float64)
    on_axis = atm.sunlight(o, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
    assert torch.isfinite(on_axis).all() and float(on_axis.max()) < 0.01
    # monotonic through the sunset
    values = [float(atm.sunlight(*_observer_at_separation(h, rho_e + k * r_s))[1])
              for k in (-3, -2, -1, 0, 1, 2)]  # fmt: skip
    assert all(a <= b + 1e-6 for a, b in zip(values[:-1], values[1:], strict=True))


def test_the_top_of_atmosphere_radiance_matches_a_monte_carlo():
    # tests/data/mc_toa.json: a backward Monte Carlo of the default atmosphere seen from 420 km
    # (written independently of the renderer); the march with its multiple-scattering table,
    # plus the ground lit through the air (as `surface`), within ~4 % on average and 20 % at
    # worst (measured: -3.2 to -3.8 % on average, 18.7 % at worst, red, a view at 65 deg with
    # a Sun at 60 deg behind it), over black, sea-like and mean-Earth grounds alike
    import json
    from pathlib import Path

    ref = json.loads((Path(__file__).parent / "data" / "mc_toa.json").read_text())["runs"]
    atm = Atmosphere({}, CPU)
    f64 = torch.float64
    errors = {0.0: [], 0.05: [], 0.15: []}
    for run in ref:
        tv, ts, pa = (math.radians(run[k]) for k in ("vza", "sza", "raz"))
        v = torch.tensor([math.sin(tv), 0.0, math.cos(tv)], dtype=f64)
        ground = torch.tensor([0.0, 0.0, R0], dtype=f64)
        b = float(ground @ v)
        dist = -b + math.sqrt(b * b - (R0 * R0 - (R0 + 420e3) ** 2))
        cam = ground + dist * v
        sun = torch.tensor([math.sin(ts) * math.cos(pa), math.sin(ts) * math.sin(pa),
                            math.cos(ts)], dtype=f64)  # fmt: skip
        lit = atm.light_transmittance(ground[None], sun)[0]
        for a in errors:
            albedo = torch.full((1, 3), a)
            path, trans = atm.march(cam, -v[None], torch.tensor([dist], dtype=f64), sun, albedo)
            total = path[0] + a / math.pi * math.cos(ts) * lit * trans[0]
            c = run["channel"]
            errors[a].append(float(total[c]) / run[f"total_A{a}"] - 1)
    for a, e in errors.items():
        e = torch.tensor(e)
        assert float(e.abs().mean()) < 0.05, (a, e)
        assert float(e.abs().max()) < 0.2, (a, e)


def test_the_sunlight_table_matches_the_integral_inside_and_above_the_air():
    atm = Atmosphere({"steps": 8}, CPU)
    heights = torch.tensor([0.0, 2e3, 30e3, 99e3, 120e3, 486e3], dtype=torch.float64)
    pts = torch.stack([torch.zeros(6), torch.zeros(6), R0 + heights], 1).double()
    for elevation in (-20.8, -2.0, -0.3, 0.5, 10.0, 60.0):
        e = math.radians(elevation)
        sun = torch.tensor([math.cos(e), 0.0, math.sin(e)], dtype=torch.float64)
        for coefficient in (None, atm.lost_light, atm.ms_extinction):
            table = atm.sun_transmittance(pts, sun, coefficient)
            exact = atm.sun_transmittance_exact(pts, sun, coefficient)
            assert float((table - exact).abs().max()) < 3e-3, (elevation, coefficient)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled kernels on CUDA")
def test_the_compiled_airglow_and_march_in_any_order():
    atm = Atmosphere({"steps": 8}, torch.device("cuda"))
    o = torch.tensor([0.0, 0.0, R0 + 420e3], dtype=torch.float64, device="cuda")
    rays = torch.nn.functional.normalize(torch.randn(8, 3, dtype=torch.float64, device="cuda"),
                                         dim=1)  # fmt: skip
    end = torch.full((8,), 1e12, dtype=torch.float64, device="cuda")
    atm.airglow(o, rays, end, torch.full((3,), 1e-9, device="cuda"))
    sun = torch.tensor([0.0, 0.6, 0.8], dtype=torch.float64, device="cuda")
    light, trans = atm.march(o, rays, end, sun)
    assert torch.isfinite(light).all() and torch.isfinite(trans).all()


def test_the_ground_and_the_glint_fade_with_the_refracted_sun_not_at_the_geometric_horizon():
    """No cut at the geometric terminator (mu0 = 0): the light on the ground and the glint are
    continuous there, because the refracted solar disc still shines, and fade to nothing as the
    light transmittance takes away the disc's visible share (~0.8 deg below the horizon)."""
    atm = Atmosphere({"multiple_scattering": False}, CPU)
    point = torch.tensor([R0, 0.0, 0.0], dtype=torch.float64)  # the equator at 0 E: up is +x
    view_elev = math.radians(5.0)  # the camera low in the west, 600 km away, sees the mirror
    out = torch.tensor([math.sin(view_elev), -math.cos(view_elev), 0.0], dtype=torch.float64)
    origin = point + 600e3 * out
    ray = -out[None]
    albedo = torch.tensor([[0.01, 0.02, 0.05], [0.2, 0.2, 0.2]])  # water, land
    turn = torch.eye(3, dtype=torch.float64)

    def light(elev_deg):
        e = math.radians(elev_deg)
        sun = torch.tensor([math.sin(e), math.cos(e), 0.0], dtype=torch.float64)  # in the east
        out = atm.surface(albedo, ray.expand(2, 3).contiguous(), torch.tensor([True, True]),
                          torch.full((2,), 600e3, dtype=torch.float64), origin, sun,
                          (1.0, 1.0, 1.0), turn)  # fmt: skip
        return out.sum(dim=1)  # water (glint), land

    above, below = light(0.01), light(-0.01)
    assert float(above[0]) > 0
    assert torch.allclose(above, below, rtol=0.05, atol=1e-4)  # the glint was 0 just below
    steps = torch.stack([light(e) for e in (0.3, 0.0, -0.3, -0.6, -0.9)])
    assert torch.all(steps[1:, 0] <= steps[:-1, 0] * 1.0001)  # the glint fades monotonically
    assert float(light(-1.2)[0]) == 0.0 and float(light(-1.2)[1]) == 0.0  # the disc has set
    assert float(light(-0.3)[0]) > 0  # the refracted Sun still lights the sea
