"""The clouds' reflectance from a radiative-transfer table (cloud_table.npz, built by
orbital_worlds.data.cloud_table): liquid water droplets (Mie, effective radius 10 um), solved
with DISORT per camera channel.

The volume march (clouds._step) stays as it is: it places the light in the cloud's volume,
its self-shadowing and its transmittance. What it lacks is the angular shape of the light a
cloud sends: its closed form for a uniform slab, mu0 rho_m(tau, mu0, mu) with

    rho_m = (1 + g1 mu / mu0) / mu (1 - exp(-tau a)) / a,   a = 1 / mu + g1 / mu0,  g1 = 1 - g,

has no phase function (no forward peak, no glory, no cloudbow) and the reflectance of a thin
cloud does not grow at a low Sun. Each ray's cloud light is multiplied by

    K = I_table(tau, mu0, mu, phi) / (mu0 rho_m(tau, mu0, mu)),

I_table = mu0 rho the table's reflectance as a radiance (pi I / F), so that a uniform slab
sends what DISORT gives for it, and a cloud of any shape keeps the march's distribution with
the slab's angular factor of its own optical depth (the independent column approximation of
the rest of the model). tau = -ln(T) mu, T the ray's transmittance through the cloud, mu the
cosine of the ray with the local vertical where it reaches the cloud; mu0 the Sun's there.

I_table = mu0 P(Theta) (1 - exp(-tau (1/mu0 + 1/mu))) / (4 (mu0 + mu)) + I_ms: the single
scattering in closed form from the phase function at 0.25 degrees (the glory and the cloudbow
are a few degrees wide), the rest quadrilinear in (log2 tau, theta0, theta, phi).

The optical depth of the clouds comes from the own reflectance r of the day's image: the tau
whose reflectance as VIIRS saw it (the table's `viirs`: the Sun of the satellite's 13:30
overpass at the texel's latitude and day, averaged over the scan's view angles and the
relative azimuth) is r; the colour C = r / rho_viirs(tau) is 1 except where r is above what
any tau gives (clamped to 1).
"""

import math
from datetime import date
from pathlib import Path

import numpy as np
import torch

from ._core import pace

TABLE = Path(__file__).with_name("cloud_table.npz")
MU0_MIN, MU_MIN = 0.02, 0.05  # the table's floors (clouds.MU_MIN and the march's view floor)
K_MAX = 50.0  # the factor's ceiling (a guard: it stays below ~10 on the table's range)
VIIRS_HOUR_ANGLE = math.radians(22.5)  # 13:30 local solar time (the overpass of NOAA-20/21)
_INV_R = 1024  # the inverse table's own reflectances, 0 .. its maximum


def solar_declination(day):
    """Solar declination (rad) of a date (ISO string, date or None: an equinox): Cooper's (1969,
    eq. 8, p. 336) approximation with the present obliquity 23.44 deg in place of his 23.45."""
    if day is None:
        return 0.0
    if isinstance(day, str):
        day = date.fromisoformat(day[:10])
    n = day.timetuple().tm_yday
    return math.radians(23.44) * math.sin(2 * math.pi * (284 + n) / 365)


def viirs_mu0(lat, day):
    """The Sun cosine at the VIIRS overpass (13:30 local solar time) at geodetic latitudes `lat`
    (rad, tensor) on `day`, floored at MU0_MIN."""
    dec = solar_declination(day)
    mu0 = torch.sin(lat) * math.sin(dec) + torch.cos(lat) * math.cos(dec) * math.cos(
        VIIRS_HOUR_ANGLE)  # fmt: skip
    return torch.clamp(mu0, min=MU0_MIN)


class CloudOptics:
    """The table on a device and its reads."""

    def __init__(self, device, path=TABLE):
        z = np.load(path)
        f32 = dict(dtype=torch.float32, device=device)
        self.device = device
        self.phase = torch.as_tensor(z["phase"], **f32).contiguous()  # (3, n)
        self.phase_step = math.radians(float(z["phase_step_deg"]))
        self.ms = torch.as_tensor(z["ms"], **f32).contiguous()  # (3, nt, n0, nv, np)
        lo, step, n = (float(x) for x in z["log2_tau"])
        self.log2_lo, self.log2_step, self.n_tau = lo, step, int(n)
        self.theta0_max, self.theta_max = float(z["theta0"][-1]), float(z["theta"][-1])
        self.n0, self.nv, self.np = len(z["theta0"]), len(z["theta"]), len(z["phi"])
        self.g = tuple(float(x) for x in z["g"])
        # the own reflectance's inverse, a first guess: the log2 tau node coordinate on
        # (theta0 node, r) for r in [0, r_max] (refined by own_tau's Newton steps)
        viirs = np.maximum.accumulate(z["viirs"].astype(np.float64), axis=0)  # (nt, n0)
        viirs = viirs + 1e-7 * np.arange(int(n))[:, None]  # strictly increasing in tau
        self.r_max = float(viirs.max())
        r = np.linspace(0.0, self.r_max, _INV_R)
        inv = np.empty((self.n0, _INV_R))
        for j in range(self.n0):
            inv[j] = np.interp(r, viirs[:, j], np.arange(int(n), dtype=np.float64))
        self.inv_x = torch.as_tensor(inv, **f32)
        self.viirs = torch.as_tensor(viirs, **f32)

    def _theta0_coord(self, mu0):
        return torch.arccos(torch.clamp(mu0, MU0_MIN, 1.0)) / self.theta0_max * (self.n0 - 1)

    def _theta0_cell(self, mu0_ref):
        x0 = torch.clamp(self._theta0_coord(mu0_ref), 0, self.n0 - 1)
        j = torch.clamp(x0.floor().long(), max=self.n0 - 2)
        return j, x0 - j

    def _viirs_at(self, xt, j, b):
        """The VIIRS reflectance at the log2 tau node coordinate xt (in [0, nt - 1]) and the
        theta0 cell (j, b), and its slope in xt (piecewise linear)."""
        i = torch.clamp(xt.floor().long(), 0, self.n_tau - 2)
        a = xt - i
        v = self.viirs
        lo = v[i, j] + b * (v[i, j + 1] - v[i, j])
        hi = v[i + 1, j] + b * (v[i + 1, j + 1] - v[i + 1, j])
        return lo + a * (hi - lo), hi - lo

    def own_tau(self, r, mu0_ref):
        """Optical depth (float32) and colour factor C of own reflectances `r` (any shape) seen
        by VIIRS with the Sun cosine `mu0_ref` (broadcast to r): the exact inverse of
        viirs_reflectance (a table guess and Newton steps on its piecewise-linear curve)."""
        j, b = self._theta0_cell(mu0_ref)
        xr = torch.clamp(r / self.r_max * (_INV_R - 1), 0, _INV_R - 1)
        i = torch.clamp(xr.floor().long(), max=_INV_R - 2)
        h = xr - i
        inv = self.inv_x
        lo = inv[j, i] + h * (inv[j, i + 1] - inv[j, i])
        hi = inv[j + 1, i] + h * (inv[j + 1, i + 1] - inv[j + 1, i])
        xt = torch.clamp(lo + b * (hi - lo), 0, self.n_tau - 1)
        pace()
        for _ in range(4):  # exact once in the right cell (a piecewise-linear curve)
            f, slope = self._viirs_at(xt, j, b)
            xt = torch.clamp(xt + (r - f) / torch.clamp(slope, min=1e-7), 0, self.n_tau - 1)
            pace()
        tau = 2.0 ** (self.log2_lo + self.log2_step * xt)
        f0, _ = self._viirs_at(torch.zeros_like(xt), j, b)
        thin = r < f0  # below the thinnest node: linear in tau (viirs_reflectance's)
        tau = torch.where(thin, 2.0**self.log2_lo * r / torch.clamp(f0, min=1e-9), tau)
        seen = self.viirs_reflectance(tau, mu0_ref)
        colour = torch.clamp(r / torch.clamp(seen, min=1e-6), max=1.0)
        return tau, colour

    def viirs_reflectance(self, tau, mu0_ref):
        """The table's reflectance as VIIRS saw a cloud of optical depth tau."""
        xt = (torch.log2(torch.clamp(tau, min=1e-12)) - self.log2_lo) / self.log2_step
        thin = torch.clamp(tau / 2.0**self.log2_lo, max=1.0)
        j, b = self._theta0_cell(mu0_ref)
        f, _ = self._viirs_at(torch.clamp(xt, 0, self.n_tau - 1), j, b)
        return f * thin

    # --- the rendering -------------------------------------------------------------------

    def radiance(self, tau, mu0, mu, cos_theta):
        """I_table = mu0 rho of the table (N, 3) at optical depths, Sun and view cosines and
        scattering-angle cosines (N,)."""
        mu0 = torch.clamp(mu0, MU0_MIN, 1.0)
        mu = torch.clamp(mu, MU_MIN, 1.0)
        tau = torch.clamp(tau, min=0.0)
        # the single scattering, closed form
        theta = torch.arccos(torch.clamp(cos_theta, -1.0, 1.0)) / self.phase_step
        k = torch.clamp(theta.floor().long(), max=self.phase.shape[1] - 2)
        w = theta - k
        p = self.phase[:, k] + w * (self.phase[:, k + 1] - self.phase[:, k])  # (3, N)
        path = -torch.expm1(-tau * (1 / mu0 + 1 / mu))
        single = p * (mu0 * path / (4 * (mu0 + mu)))[None, :]
        # the rest, quadrilinear
        s0 = torch.sqrt(torch.clamp(1 - mu0 * mu0, min=0.0))
        s = torch.sqrt(torch.clamp(1 - mu * mu, min=0.0))
        cos_phi = torch.clamp((cos_theta + mu0 * mu) / torch.clamp(s0 * s, min=1e-6), -1, 1)
        xs = [
            torch.clamp((torch.log2(torch.clamp(tau, min=1e-12)) - self.log2_lo)
                        / self.log2_step, 0, self.n_tau - 1),  # fmt: skip
            self._theta0_coord(mu0),
            torch.arccos(mu) / self.theta_max * (self.nv - 1),
            torch.arccos(cos_phi) / math.pi * (self.np - 1),
        ]
        dims = (self.n_tau, self.n0, self.nv, self.np)
        idx, frac = [], []
        for x, n in zip(xs, dims, strict=True):
            x = torch.clamp(x, 0, n - 1)
            i = torch.clamp(x.floor().long(), max=n - 2)
            idx.append(i)
            frac.append(x - i)
        strides = (dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1)
        table = self.ms.reshape(3, -1)
        ms = torch.zeros((3, len(tau)), dtype=torch.float32, device=tau.device)
        for corner in range(16):
            weight = torch.ones_like(tau)
            flat = torch.zeros_like(idx[0])
            for d in range(4):
                bit = (corner >> d) & 1
                weight = weight * (frac[d] if bit else 1 - frac[d])
                flat = flat + (idx[d] + bit) * strides[d]
            ms = ms + weight[None, :] * table[:, flat]
        thin = torch.clamp(tau / 2.0**self.log2_lo, max=1.0)  # below the thinnest node
        return (single + ms * thin[None, :]).T

    def factor(self, tau, mu0, mu, cos_theta, g1):
        """K (N, 3): the table's radiance over the march's closed form for a uniform slab."""
        mu0c = torch.clamp(mu0, MU0_MIN, 1.0)
        muv = torch.clamp(mu, MU_MIN, 1.0)
        a = 1 / muv + g1 / mu0c
        tau_c = torch.clamp(tau, min=1e-6)
        closed = mu0c * (1 + g1 * muv / mu0c) / muv * -torch.expm1(-tau_c * a) / a
        k = self.radiance(tau_c, mu0c, muv, cos_theta) / closed[:, None]
        return torch.clamp(k, 0.0, K_MAX)


_CACHE = {}


def cloud_optics(device, path=TABLE):
    """The table on `device` (loaded once per device)."""
    key = (str(device), str(path))
    if key not in _CACHE:
        _CACHE[key] = CloudOptics(device, path)
    return _CACHE[key]
