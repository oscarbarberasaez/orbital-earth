"""The clouds' reflectance table (orbital_worlds.cloud_optics): its reads against DISORT, the
exact inverse of the own reflectance, the factor on the march and the legacy switch."""

import math

import pytest
import torch

from orbital_worlds.atmosphere import Atmosphere
from orbital_worlds.cloud_optics import CloudOptics, solar_declination, viirs_mu0

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# DISORT (PythonicDISORT, 128 streams, the table's own Mie moments) at geometries that are not
# nodes of the table: tau, Sun zenith, view zenith, relative azimuth (deg, 0 forward), rho R G B
HELD_OUT = [
    (0.0702, 36.178, 47.822, 117.661, (0.00689, 0.00653, 0.00601)),
    (0.1501, 29.783, 40.403, 165.872, (0.00698, 0.00689, 0.00661)),
    (0.453, 53.443, 79.24, 168.129, (0.14097, 0.1432, 0.14347)),
    (4.2639, 43.794, 49.562, 160.203, (0.31551, 0.31183, 0.31054)),
    (15.3116, 61.395, 50.358, 20.692, (0.88135, 0.88084, 0.88148)),
    (125.9082, 24.838, 11.786, 135.563, (1.0284, 1.02648, 1.02616)),
]


@pytest.fixture(scope="module")
def optics():
    return CloudOptics(DEV)


def _t(x):
    return torch.tensor(x, dtype=torch.float32, device=DEV)


def test_the_table_reads_disort_at_held_out_geometries(optics):
    for tau, t0, tv, phi, rho in HELD_OUT:
        mu0, mu = math.cos(math.radians(t0)), math.cos(math.radians(tv))
        cos_s = -mu0 * mu + math.sin(math.radians(t0)) * math.sin(math.radians(tv)) * math.cos(
            math.radians(phi))  # fmt: skip
        got = optics.radiance(_t([tau]), _t([mu0]), _t([mu]), _t([cos_s]))[0] / mu0
        for c in range(3):
            # the interpolation's error at 2160 held-out points: median 0.7 %, p95 4.4 %
            assert abs(float(got[c]) - rho[c]) < 0.08 * rho[c], (tau, t0, tv, phi, c)


def test_the_own_reflectance_inverts_exactly(optics):
    gen = torch.Generator(device=DEV).manual_seed(1)
    n = 4096
    tau = 2 ** (torch.rand(n, generator=gen, device=DEV) * 12.5 - 3.5)
    mu0 = 0.05 + 0.95 * torch.rand(n, generator=gen, device=DEV)
    r = optics.viirs_reflectance(tau, mu0)
    back, colour = optics.own_tau(r, mu0)
    assert float(((back - tau).abs() / tau).max()) < 2e-3
    assert float((colour - 1).abs().max()) < 1e-3
    # brighter than any tau: the thickest node, white (C = min(r / rho, 1))
    back, colour = optics.own_tau(torch.full_like(r, optics.r_max * 1.2), mu0)
    assert bool((colour == 1).all()) and bool((back > 500).all())


def test_the_factor_makes_the_marchs_slab_the_tables(optics):
    gen = torch.Generator(device=DEV).manual_seed(2)
    n = 4096
    tau = 2 ** (torch.rand(n, generator=gen, device=DEV) * 12 - 4)
    mu0 = 0.03 + 0.97 * torch.rand(n, generator=gen, device=DEV)
    mu = 0.06 + 0.94 * torch.rand(n, generator=gen, device=DEV)
    cos_s = 2 * torch.rand(n, generator=gen, device=DEV) - 1
    g1 = 1 - optics.g[1]
    a = 1 / mu + g1 / mu0
    closed = mu0 * (1 + g1 * mu / mu0) / mu * -torch.expm1(-tau * a) / a  # clouds._step's slab
    k = optics.factor(tau, mu0, mu, cos_s, g1)
    want = optics.radiance(tau, mu0, mu, cos_s)
    keep = (k < 49.0).all(dim=1)
    assert float(keep.float().mean()) > 0.99
    rel = ((k * closed[:, None] - want).abs() / want)[keep]
    assert float(rel.max()) < 1e-4


def test_the_satellites_sun():
    assert solar_declination(None) == 0.0
    assert abs(math.degrees(solar_declination("2026-06-21")) - 23.44) < 0.1
    mu0 = viirs_mu0(torch.tensor([0.0]), "2026-03-20")
    assert abs(float(mu0[0]) - math.cos(math.radians(22.5))) < 0.01  # equator, 13:30


def test_the_shading_switch():
    assert Atmosphere({"cloud_shading": "two_stream"}, "cpu").cloud_optics is None
    assert Atmosphere({}, "cpu").cloud_optics is not None  # the table, by default
    with pytest.raises(ValueError):
        Atmosphere({"cloud_shading": "phase"}, "cpu")
