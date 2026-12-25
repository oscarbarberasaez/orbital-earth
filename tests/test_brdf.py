"""The land's bidirectional reflectance (orbital_worlds.brdf): the MODIS kernels against the
ATBD, the anchor at the NBAR's geometry, the Warp kernels against the PyTorch code and the
switch of the renderer."""

import importlib.util
import math

import numpy as np
import pytest
import torch

from orbital_worlds import brdf
from orbital_worlds.atmosphere import Atmosphere

HAS_WARP = importlib.util.find_spec("warp") is not None


def _cosines(ts_deg, tv_deg, phi_deg):
    ts, tv, phi = (torch.as_tensor(np.radians(x), dtype=torch.float64)
                   for x in (ts_deg, tv_deg, phi_deg))  # fmt: skip
    cos_xi = torch.cos(ts) * torch.cos(tv) + torch.sin(ts) * torch.sin(tv) * torch.cos(phi)
    return torch.cos(ts), torch.cos(tv), cos_xi


def test_the_kernels_give_the_white_sky_integrals_of_the_atbd():
    # Strahler et al. (1999), MODIS BRDF/Albedo ATBD v5.0, Table I: the kernels integrated
    # over both hemispheres, H = 2 int [(1/pi) int int K sin tv cos tv dtv dphi] sin ts cos ts
    # dts: 0.189184 (RossThick) and -1.377622 (LiSparse-R). Midpoint rule, the kernels
    # evaluated up to 90 deg (no limit)
    n = 160
    x = (np.arange(n) + 0.5) / n * np.pi / 2
    phi = (np.arange(2 * n) + 0.5) / (2 * n) * 2 * np.pi
    tv, ph = np.meshgrid(x, phi, indexing="ij")
    w_v = torch.as_tensor(np.sin(tv) * np.cos(tv)) * (np.pi / 2 / n) * (2 * np.pi / (2 * n))
    h = np.zeros(2)
    for ts in x:  # by solar zenith angle (memory)
        mu_s, mu_v, cos_xi = _cosines(np.full_like(tv, np.degrees(ts)), np.degrees(tv),
                                      np.degrees(ph))  # fmt: skip
        kernels = brdf.kernels(mu_s, mu_v, cos_xi, cos_max=0.0)
        w = 2 * np.sin(ts) * np.cos(ts) * (np.pi / 2 / n) / np.pi
        h += [float((kern * w_v).sum()) * w for kern in kernels]
    assert h[0] == pytest.approx(0.189184, abs=2e-4)
    assert h[1] == pytest.approx(-1.377622, abs=2e-3)


def test_the_kernels_at_known_geometries():
    # the ATBD's kernels evaluated independently (the NumPy prototype of the fit, whose
    # integrals match Table I); at the nadir with the Sun overhead both kernels are 0
    cases = [(0, 0, 0, 0.0, 0.0), (30, 30, 0, 0.121502, 0.178633),
             (30, 30, 180, -0.134248, -1.309401), (45, 0, 0, -0.045862, -1.106819),
             (45, 45, 0, 0.325323, 0.585786), (45, 45, 90, 0.012094, -1.328427),
             (60, 30, 180, -0.053347, -2.0)]  # fmt: skip
    for ts, tv, phi, k_vol0, k_geo0 in cases:
        k_vol, k_geo = brdf.kernels(*_cosines(ts, tv, phi))
        assert float(k_vol) == pytest.approx(k_vol0, abs=1e-5), (ts, tv, phi)
        assert float(k_geo) == pytest.approx(k_geo0, abs=1e-5), (ts, tv, phi)


def test_the_factor_is_one_at_the_nadir_at_noon():
    mu_noon = torch.cos(torch.deg2rad(torch.linspace(0.0, 79.0, 80, dtype=torch.float64)))
    f = brdf.factor(mu_noon, torch.ones_like(mu_noon), mu_noon, mu_noon, 0.62, 0.19)
    assert float((f - 1).abs().max()) < 1e-12
    # elsewhere it moves: brighter towards the backscattering than forward
    mu_s, mu_v, cos_xi = _cosines(np.array([40.0, 40.0]), np.array([30.0, 30.0]),
                                  np.array([0.0, 180.0]))  # fmt: skip
    f = brdf.factor(mu_s, mu_v, cos_xi, torch.full_like(mu_s, math.cos(math.radians(40.0))),
                    0.62, 0.19)  # fmt: skip
    assert float(f[0]) > 1.1 and float(f[1]) < 0.95


def test_the_factor_holds_its_value_beyond_80_degrees():
    # Lucht et al. (2000), sec. IV.B: no extrapolation past 80 deg of either zenith angle
    mu_s, mu_v, cos_xi = _cosines(np.array([80.0, 85.0, 89.0]), np.full(3, 30.0), np.zeros(3))
    for kernel in brdf.kernels(mu_s, mu_v, cos_xi):
        assert float((kernel - kernel[0]).abs().max()) < 1e-9
    mu_s, mu_v, cos_xi = _cosines(np.full(3, 30.0), np.array([80.0, 85.0, 89.0]),
                                  np.full(3, 120.0))  # fmt: skip
    for kernel in brdf.kernels(mu_s, mu_v, cos_xi):
        assert float((kernel - kernel[0]).abs().max()) < 1e-9


def test_the_declination():
    assert brdf.declination(None) == 0.0
    assert math.degrees(brdf.declination("2026-06-21")) == pytest.approx(23.44, abs=0.05)
    assert math.degrees(brdf.declination("2026-09-22")) == pytest.approx(0.0, abs=0.3)


def test_the_switch_follows_the_product():
    class Product:
        day = "2026-09-22"
        meta = {"nbar": {"source": "MCD43A4"}}

    class Old:
        day = "2026-09-22"
        meta = {}

    auto = Atmosphere({"multiple_scattering": False})
    assert auto.brdf_declination(Product()) is not None
    assert auto.brdf_declination(Old()) is None  # the GIBS albedo: Lambertian
    assert Atmosphere({"multiple_scattering": False, "surface_brdf": False}
                      ).brdf_declination(Product()) is None  # fmt: skip
    assert Atmosphere({"multiple_scattering": False, "surface_brdf": True}
                      ).brdf_declination(Old()) is not None  # fmt: skip
    with pytest.raises(ValueError):
        Atmosphere({"multiple_scattering": False, "surface_brdf": "yes"})


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
def test_the_warp_kernel_matches_the_torch_code():
    import warp as wp

    from orbital_worlds.fast import kernels as k

    @wp.kernel
    def run(g: wp.array(dtype=wp.vec4), out: wp.array(dtype=float)):
        i = wp.tid()
        q = g[i]
        out[i] = k.brdf_factor(q[0], q[1], q[2], q[3], 0.62, 0.19)

    rng = np.random.default_rng(1)
    n = 20000
    ts = rng.uniform(0, 89.5, n)
    tv = rng.uniform(0, 89.5, n)
    phi = rng.uniform(0, 360, n)
    tn = rng.uniform(0, 85, n)
    mu_s, mu_v, cos_xi = _cosines(ts, tv, phi)
    mu_noon = torch.cos(torch.as_tensor(np.radians(tn)))
    ref = brdf.factor(mu_s.float(), mu_v.float(), cos_xi.float(), mu_noon.float(), 0.62, 0.19)
    g = np.stack([x.float().numpy() for x in (mu_s, mu_v, cos_xi, mu_noon)], 1)
    out = wp.zeros(n, dtype=float, device="cpu")
    wp.launch(run, n, [wp.array(g, dtype=wp.vec4, device="cpu"), out], device="cpu")
    got = torch.as_tensor(out.numpy())
    assert float(((got - ref) / ref).abs().max()) < 1e-4


def test_the_renderer_applies_it_to_the_land_only():
    # the synthetic globe of test_fast: ocean west of 0 E, land east. With the factor on, a
    # view of the sea (its glint included) stays to the bit; one of the land changes
    from orbital_worlds import Camera
    from test_fast import SUN, WHEN, _renderer

    off, on = _renderer("cpu"), _renderer("cpu", aod="brdf")
    sea = Camera.over(-5.0, -60.0, 700e3, -5.0, -59.0, 24, 16, 20.0)
    land = Camera.over(-5.0, 60.0, 700e3, -5.0, 55.0, 24, 16, 20.0)
    a, b = (r.render(sea, WHEN, sun=SUN, as_tensor=True) for r in (off, on))
    assert torch.equal(a, b)
    a, b = (r.render(land, WHEN, sun=SUN, as_tensor=True).double() for r in (off, on))
    assert float((b / a.clamp(min=1e-9) - 1).abs().mean()) > 0.02


def test_ice_stays_lambertian_and_the_factor_is_held_at_its_fitted_range():
    # the hot spot near the limb (the Sun and the view both ~80 deg from the zenith, the Sun
    # behind the viewer) under a noon Sun of 80 deg: F / F_noon is ~21 there (8.5 / 0.41); it
    # is held at brdf_max (3, the most the fit's geometries reached), and ice and snow (white
    # and bright: Atmosphere.ice_share) take none of it, as the sea
    from orbital_worlds._core import EARTH_RADIUS as R0

    atm = Atmosphere({"multiple_scattering": False}, torch.device("cpu"))
    point = torch.tensor([R0, 0.0, 0.0], dtype=torch.float64)
    e = math.radians(10.0)
    out = torch.tensor([math.sin(e), -math.cos(e), 0.0], dtype=torch.float64)
    sun = torch.tensor([math.sin(e + 1e-3), -math.cos(e + 1e-3), 0.0], dtype=torch.float64)
    origin = point + 3000e3 * out
    albedo = torch.tensor([[0.20, 0.15, 0.10], [0.80, 0.80, 0.82]])  # land, ice
    args = (albedo, (-out)[None].expand(2, 3).contiguous(), torch.tensor([True, True]),
            torch.full((2,), 3000e3, dtype=torch.float64), origin, sun, (1.0, 1.0, 1.0),
            torch.eye(3, dtype=torch.float64))  # fmt: skip
    lambert = atm.surface(*args)
    noon = math.radians(80.0)  # the declination giving a noon Sun 80 deg from the zenith
    with_brdf = atm.surface(*args, brdf=noon)
    ratio = with_brdf / lambert
    assert float(ratio[0].min()) == pytest.approx(3.0, rel=1e-4)  # held
    assert torch.allclose(ratio[1], torch.ones(3), atol=1e-5)  # ice: Lambertian
    assert float(atm.ice_share(albedo)[0]) == 0.0 and float(atm.ice_share(albedo)[1]) == 1.0
    unheld = Atmosphere({"multiple_scattering": False, "brdf_max": 1e9}, torch.device("cpu"))
    assert float((unheld.surface(*args, brdf=noon) / lambert)[0].min()) > 10
