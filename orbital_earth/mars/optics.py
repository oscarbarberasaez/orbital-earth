"""Mars's air: its dust, its CO2, and the light scattered in it (NumPy: the kernels' tables).

The dust (`phase`, `OMEGA`): the phase function and the single scattering albedo of Vincendon et al.
2015 (Icarus, fig. 2; read off the figure), between the effective radii of 1.2 and 1.8 um. They
are of the kind of Wolff et al. 2009 (JGR 114, E00D04): what that paper retrieves itself, in the
storm of 2007 with 1.8 um, is 0.955, 0.877 and 0.793 (its fig. 10, between its channels: none from
500 to 600 nm); the same indices with the 1.4 - 1.5 um of a clear year (its sec. 5.3) give about
0.963, 0.897 and 0.821. It prints no phase function in the visible. The dust's height: the modified
Conrath profile, with its top by season and latitude (Ball et al. 2021, PSJ 2, 203, eqs. 4 and 5).
Its amount: the daily maps of Montabone et al. 2015 (`product`).

The light: along a ray, the light scattered once is integrated by the kernels with the spherical
planet's sunlight and the phase function as it is; what is scattered more times is tabulated here
(`Field`) from the plane-parallel transfer equation, solved by discrete ordinates with the
spherical beam as its source: the same split as DISORT's (delta-M scaling, Wiscombe 1977, and the
correction of the single scattering of Nakajima and Tanaka 1988). Checks: docs/mars.md.

Units: a white Lambertian panel square to the Sun has radiance 1 (the irradiance is pi)."""

import math
from functools import lru_cache

import numpy as np

from .frames import MARS_RADIUS

CHANNELS = np.array([0.620, 0.540, 0.465])  # um: the camera's R, G and B
P0 = 610.0  # Pa, at the areoid
SCALE_HEIGHT = 10_800.0  # m, of the air (CO2 at 210 K)
RAYLEIGH = np.array([0.0016, 0.0029, 0.0053])  # its vertical depth at P0
BEND = 1.55e-4  # rad (32"): what a ray that grazes the areoid turns
OMEGA = np.array([0.9585, 0.8955, 0.8190])
EXTINCTION = np.array([1.015, 1.0, 0.985])  # over the one of the maps (visible, 0.54 um)
_ANGLES = np.array([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 155, 165, 175, 180.0])
_LOG_P = {0.44: [5.5, 4.3, 1.85, 0.78, 0.15, -0.3, -0.65, -0.95, -1.15, -1.35, -1.55, -1.7, -1.8,
                 -1.87, -1.87, -1.8, -1.72, -1.65],
          0.90: [4.0, 3.65, 2.2, 1.25, 0.6, 0.1, -0.3, -0.65, -0.95, -1.18, -1.4, -1.55, -1.65,
                 -1.68, -1.68, -1.6, -1.5, -1.48]}  # fmt: skip

# The clouds of water ice take no light. Their phase function is the one their maps' depths were
# retrieved with: the droxtals of 3 um of Wolff et al. 2019 (fig. 9, 0.32 um; its line read off the
# figure from 7 deg on). Clancy et al. 2003 (JGR 108, 5098, fig. 10) see the same in the visible
# from orbit in the clouds of the aphelion. Under 7 deg, the line goes on as it comes and what is
# left to a mean of 1 is the light the particles diffract, for the camera's green
_ICE = {7: 12.46, 10: 7.47, 15: 5.04, 20: 3.74, 25: 2.77, 30: 2.01, 35: 1.42, 40: 1.02, 45: 0.709,
        50: 0.500, 55: 0.408, 60: 0.330, 65: 0.290, 70: 0.248, 75: 0.225, 80: 0.204, 85: 0.177,
        90: 0.162, 95: 0.158, 100: 0.169, 105: 0.185, 110: 0.209, 115: 0.223, 120: 0.240,
        130: 0.275, 140: 0.309, 150: 0.338, 160: 0.372, 170: 0.408, 180: 0.440}  # fmt: skip
ICE_PEAK = 0.54 / (math.sqrt(2) * math.pi * 3.0)  # rad: the deviation of the Airy disc's gaussian

NU, REFERENCE = 0.007, 700.0  # Conrath's parameter and its pressure (Pa)
LOW, HIGH = -9_000.0, 110_000.0  # m, the heights of the tables
TOPS = np.linspace(20e3, 90e3, 8)  # m, the tops of the dust tabulated
HEIGHTS = np.linspace(LOW, HIGH, 239)  # every 500 m

STREAMS, ORDERS = 8, 8  # a hemisphere's directions, and the azimuthal modes kept
MOMENTS = 2 * STREAMS
# the ground's dust depth, or the cloud's (its light is no straight line between them)
TAUS = np.array([0.02, 0.05, 0.1, 0.17, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0])
LEVELS = 24  # of the column over the ground
SUNS = np.concatenate([[-0.30, -0.24, -0.19, -0.15, -0.115, -0.085, -0.06, -0.04, -0.02],
                       [0.0, 0.02, 0.045, 0.075, 0.11, 0.155, 0.21, 0.28, 0.37, 0.47, 0.58, 0.7,
                        0.8, 0.9, 1.0]])  # fmt: skip


@lru_cache(maxsize=1)
def ice_phase(n=14401):
    """(angles rad (n,), P (n,)): the ice's phase function, 1 its mean over the sphere."""
    t = np.linspace(0, math.pi, n)
    known = np.log(list(_ICE.values()))
    ahead = known[0] + (known[0] - known[1]) * 7 / 3
    p = np.exp(np.interp(np.degrees(t), [0, *_ICE], [ahead, *known]))
    peak = np.exp(-0.5 * (t / ICE_PEAK) ** 2)
    left = 1 - 0.5 * _integral(p * np.sin(t), t)
    return t, p + peak * left / (0.5 * _integral(peak * np.sin(t), t))


@lru_cache(maxsize=1)
def ice_moments():
    """(MOMENTS + 1,): the Legendre moments of the ice's phase function, chi_0 = 1."""
    t, p = ice_phase()
    legendre = np.polynomial.legendre.legvander(np.cos(t), MOMENTS)
    return 0.5 * _integral(legendre * (p * np.sin(t))[:, None], t, axis=0)


def ice():
    """(the share f of the ice's light in its forward peak, that goes on with the beam and out of
    its depth; the share of that scaled depth that dims the beam for what lies under the cloud:
    what it scatters but little out of its way is still the Sun's, by the mean cosine of its
    turns)."""
    chi = ice_moments()
    f = chi[MOMENTS]
    return f, 1 - (chi[1] - f) / (1 - f)


def phases(n=721):
    """(n, 4): the dust's phase function by channel, and the ice's over its scaled depth."""
    x = np.linspace(0, math.pi, n)
    return np.concatenate([phase(n)[1], (np.interp(x, *ice_phase()) / (1 - ice()[0]))[:, None]], 1)


def _integral(y, x, axis=-1):
    """The trapezoid rule (np.trapezoid is of NumPy 2)."""
    y = np.moveaxis(y, axis, -1)
    return ((y[..., 1:] + y[..., :-1]) / 2 * np.diff(x)).sum(-1)


def dust_top(lat_deg, ls_deg):
    """The top of the dust (m) at a latitude and a season."""
    s = math.sin(math.radians(ls_deg - 158.0))
    f = np.sin(np.radians(lat_deg))
    return 1e3 * (60 + 18 * s - (32 + 18 * s) * f**4 - 8 * s * f**5)


@lru_cache(maxsize=1)
def phase(n=721):
    """(angles rad (n,), P (n, 3)): the dust's phase function, 1 its mean over the sphere."""
    t = np.linspace(0, math.pi, n)
    out = np.zeros((n, 3))
    logs = {k: np.interp(np.degrees(t), _ANGLES, v) for k, v in _LOG_P.items()}
    for c, wave in enumerate(CHANNELS):
        x = math.log(wave / 0.44) / math.log(0.90 / 0.44)
        p = np.exp((1 - x) * logs[0.44] + x * logs[0.90])
        out[:, c] = p / (0.5 * _integral(p * np.sin(t), t))
    return t, out


@lru_cache(maxsize=1)
def moments():
    """(MOMENTS + 1, 3): the Legendre moments of the dust's phase function, chi_0 = 1."""
    t, p = phase()
    legendre = np.polynomial.legendre.legvander(np.cos(t), MOMENTS)
    return 0.5 * _integral(legendre[..., None] * p[:, None] * np.sin(t)[:, None, None], t,
                           axis=0)  # fmt: skip


def spread(n=181):
    """`phase` after a turn in a cloud: the two one after the other, by the product of their
    moments."""
    order = np.arange(MOMENTS + 1)
    f = ice()[0]
    turned = (ice_moments() - f) / (1 - f)
    legendre = np.polynomial.legendre.legvander(np.cos(np.linspace(0, math.pi, n)), MOMENTS)
    out = np.maximum(legendre @ (((2 * order + 1) * turned)[:, None] * moments()), 0.0)
    return np.concatenate([out, 0 * out[:, :1]], 1)


def scaled():
    """(the forward peak's share f (3,), 1 - omega f): the delta-M scaling the tables and the
    kernels share: the light in the peak goes on with the beam."""
    f = moments()[MOMENTS]
    return f, 1 - OMEGA * f


@lru_cache(maxsize=1)
def profiles():
    """(column (tops, heights), density (tops, heights) in 1/m): the dust over a height, and at
    it, for a depth of 1 over the areoid."""
    z = np.linspace(LOW, 150e3, 6400)
    p = P0 * np.exp(-z / SCALE_HEIGHT)
    column, density = [], []
    for top in TOPS:
        q = np.exp(NU * (1 - np.maximum(REFERENCE / p, 1.0) ** (70e3 / top)))
        beta = q * p / P0 / SCALE_HEIGHT
        c = np.concatenate([np.cumsum((beta[1:] + beta[:-1])[::-1] / 2)[::-1], [0]]) * (z[1] - z[0])
        unit = np.interp(0, z, c)
        column.append(np.interp(HEIGHTS, z, c / unit))
        density.append(np.interp(HEIGHTS, z, beta / unit))
    return np.array(column), np.array(density)


COSINES = 128


def cosine_axis():
    """The cosines of the Sun's zenith angle of `sunlit_columns`: finer about the horizon."""
    x = np.linspace(-1, 1, COSINES)
    return np.sign(x) * np.abs(x) ** 2.5


@lru_cache(maxsize=1)
def sunlit_columns():
    """(tops, heights / 2, cosines, 2): the columns of dust and of air (in units of the vertical
    ones at the areoid) from a point towards the Sun, through the whole spherical atmosphere; the
    planet's own shadow is not in it (`lowest`)."""
    column, density = profiles()
    z = HEIGHTS[::2]
    mu = cosine_axis()
    r = MARS_RADIUS + z[:, None]
    # to the top of the air, by quadrature denser about the point and about the tangent one
    top = MARS_RADIUS + HIGH
    end = -r * mu + np.sqrt(np.maximum(top**2 - r**2 * (1 - mu**2), 0))
    near = np.clip(-r * mu, 0, None)  # the distance to the ray's lowest point
    u = np.linspace(0, 1, 97)
    out = np.zeros((len(TOPS), len(z), len(mu), 2))
    for first, last, toward in ((0 * near, near, True), (near, end, False)):
        s = (last - (last - first) * (1 - u[:, None, None]) ** 2 if toward
             else first + (last - first) * u[:, None, None] ** 2)  # fmt: skip
        height = np.sqrt(r**2 + s**2 + 2 * r * s * mu) - MARS_RADIUS
        ds = np.diff(s, axis=0)
        # (a ray through the ground is in the planet's shadow: its column, capped, is not used)
        height = np.clip(height, LOW, HIGH)
        air = np.exp(-height / SCALE_HEIGHT) / SCALE_HEIGHT
        out[..., 1] += ((air[1:] + air[:-1]) / 2 * ds).sum(0)
        for k in range(len(TOPS)):
            d = np.interp(height, HEIGHTS, density[k])
            out[k, ..., 0] += ((d[1:] + d[:-1]) / 2 * ds).sum(0)
    return out


def _gauss():
    x, w = np.polynomial.legendre.leggauss(STREAMS)
    return (x + 1) / 2, w / 2  # (0, 1)


def _legendre(mu, m, count):
    """The associated Legendre functions Pbar_l^m(mu) for l = m .. count - 1, normalised so that
    P_l(cos Theta) = sum_m (2 - d_m0) Pbar_l^m(a) Pbar_l^m(b) cos(m phi): (count, len(mu))."""
    mu = np.asarray(mu, np.float64)
    out = np.zeros((count, len(mu)))
    start = np.ones_like(mu)
    for k in range(1, m + 1):
        start = start * np.sqrt((2 * k - 1) / (2 * k)) * np.sqrt(np.maximum(1 - mu * mu, 0))
    if m < count:
        out[m] = start
    if m + 1 < count:
        out[m + 1] = math.sqrt(2 * m + 1) * mu * start
    for n in range(m + 2, count):
        a = (2 * n - 1) * mu * out[n - 1] - math.sqrt((n - 1) ** 2 - m * m) * out[n - 2]
        out[n] = a / math.sqrt(n * n - m * m)
    return out


def _lambda(tau, mu):
    """The formal solution: the intensity at the levels `tau` (from the top) in the direction whose
    vertical cosine is `mu` (> 0 up) of a source linear between them: (levels, levels)."""
    n = len(tau)
    out = np.zeros((n, n))
    order = range(n - 2, -1, -1) if mu > 0 else range(1, n)
    for i in order:
        j = i + 1 if mu > 0 else i - 1  # the level the light comes from
        d = abs(tau[j] - tau[i]) / abs(mu)
        t = math.exp(-d)
        # the weights of the source at i and at j: int_0^d S e^-s ds
        far = (1 - t * (1 + d)) / d if d > 1e-3 else d / 2 - d * d / 3
        here = (1 - t) - far
        out[i] = t * out[j]
        out[i, i] += here
        out[i, j] += far
    return out


def slant(x, mu_s):
    """The column of dust towards the Sun over the vertical one of the ground, from where the share
    `x` of it is above: exponential air over the sphere (inf: the Sun is behind the planet)."""
    x = np.maximum(np.asarray(x, np.float64), 1e-9)
    z = -SCALE_HEIGHT * np.log(x)
    r = MARS_RADIUS + z
    if mu_s < 0:
        low = r * math.sqrt(1 - mu_s * mu_s) - MARS_RADIUS
        whole = 2 * slant(np.exp(-np.maximum(low, 0) / SCALE_HEIGHT), 0.0)
        return np.where(low > 0, whole - slant(x, -mu_s), np.inf)
    s = np.linspace(0, 1, 400)[:, None] ** 2 * (-r * mu_s + np.sqrt((r * mu_s) ** 2 + 2 * r * 15e4))
    h = np.sqrt(r * r + s * s + 2 * r * s * mu_s) - MARS_RADIUS
    f = np.exp(-h / SCALE_HEIGHT) / SCALE_HEIGHT
    return ((f[1:] + f[:-1]) / 2 * np.diff(s, axis=0)).sum(0)


VIEWS = 25  # the views' vertical cosines


def view_axis():
    """The cosines of the views in the tables: even in the angle over the horizontal."""
    return np.sin(np.linspace(-1, 1, VIEWS) * math.pi / 2)


def level_axis():
    """The share of the column over each level."""
    return np.linspace(0, 1, LEVELS) ** 2


_KINDS = ("dust_", "ice_")
_PARTS = ("source", "flux", "ground", "back", "up", "out")


def field(folder=None):
    """(`solve` for the dust, for the ice), kept in `folder` (a product's) if given. They are made
    in a process of its own with one thread: their many small systems take 5 s there and a minute
    with a thread a core."""
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    key = repr((MOMENTS, ORDERS, VIEWS, LEVELS, TAUS.tolist(), SUNS.tolist(), OMEGA.tolist(),
                EXTINCTION.tolist(), _LOG_P, SCALE_HEIGHT, ice_moments().round(6).tolist(),
                "3"))  # fmt: skip
    path = None if folder is None else Path(folder) / "air.npz"
    if path is not None and path.exists():
        with np.load(path) as f:
            if str(f["key"]) == key:
                return tuple(tuple(f[kind + n] for n in _PARTS) for kind in _KINDS)
    one = {n: "1" for n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, **one, "PYTHONPATH": root}
    code = ("import sys, numpy; from orbital_earth.mars import optics as o; "
            "numpy.savez(sys.argv[1], **{k + n: x for k, dust in zip(o._KINDS, (True, False)) "
            "for n, x in zip(o._PARTS, o.solve(dust))})")  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        made = Path(tmp) / "air.npz"
        subprocess.run([sys.executable, "-c", code, str(made)], env=env, check=True)
        with np.load(made) as f:
            out = {n: np.float32(f[n]) for n in f.files}
    if path is not None:
        np.savez(path, key=key, **out)
    return tuple(tuple(out[kind + n] for n in _PARTS) for kind in _KINDS)


def solve(dust=True):
    """The light scattered more than once in a column of dust, by its depth at the ground, or in a
    cloud of ice (its three channels the same), by its scaled depth:

    - source (taus, levels, suns, views, orders, 3): the source function's azimuthal modes (cos m
      phi, phi 0 the way the Sun's light goes), over the scaled extinction, without the light the
      ground gives back;
    - flux (taus, suns, 3): the scattered irradiance on the ground, over pi (the direct one of the
      scaled beam not in it);
    - ground (taus, levels, views, 3): the source for a ground of radiance 1;
    - back (taus, 3): the irradiance that ground gets back from the air, over pi;
    - up (taus, suns, 3): what leaves the top of the air as `flux`, and out (taus, 3), what leaves
      it of that ground's light."""
    node, weight = _gauss()
    mu = np.concatenate([node, -node])
    w = np.concatenate([weight, weight])
    n, levels, views = len(mu), level_axis(), view_axis()
    if dust:
        f, keep = scaled()
        chi = (moments()[:MOMENTS] - f) / (1 - f)
        omega = OMEGA * (1 - f) / keep
        columns = np.array([slant(np.maximum(levels, 1e-4), s) for s in SUNS])
        over = keep * EXTINCTION
    else:
        f = ice()[0]
        chi = np.repeat((ice_moments()[:MOMENTS, None] - f) / (1 - f), 3, 1)
        omega = over = np.ones(3)
        columns = levels / np.maximum(SUNS, 0.045)[:, None]  # (a layer's: `clouds_to_sun`)
    source = np.zeros((len(TAUS), LEVELS, len(SUNS), VIEWS, ORDERS, 3))
    flux = np.zeros((len(TAUS), len(SUNS), 3))
    ground = np.zeros((len(TAUS), LEVELS, VIEWS, 3))
    back, out = np.zeros((2, len(TAUS), 3))
    up = np.zeros_like(flux)
    degree = 2 * np.arange(MOMENTS) + 1
    for a, depth in enumerate(TAUS):
        for c in range(3 if dust else 1):
            tau = depth * over[c] * levels
            beam = np.exp(-np.minimum(columns * tau[-1], 700.0))  # (suns, levels)
            step = np.array([_lambda(tau, x) for x in mu])  # (directions, levels, levels)
            for m in range(ORDERS):
                at, to = _legendre(mu, m, MOMENTS), _legendre(views, m, MOMENTS)
                sun = _legendre(-SUNS, m, MOMENTS)
                b = degree * chi[:, c] * omega[c]
                # J_i = 1/2 sum_j P_ij w_j I_j + the beam's: with pi of irradiance, omega P / 4
                inner = 0.5 * (at.T * b) @ at * w
                first = 0.25 * (2 - (m == 0)) * (at.T * b) @ sun  # (directions, suns)
                # (I - inner Lambda) J = first
                a_ = np.einsum("ij,jkl->ikjl", inner, step).reshape(n * LEVELS, n * LEVELS)
                rhs = (first[:, None, :] * beam.T[None]).reshape(n * LEVELS, -1)
                if m == 0:
                    rise = np.exp(-(tau[-1] - tau)[None] / node[:, None])
                    lit = np.concatenate([rise, 0 * rise])  # the ground's own light
                    rhs = np.concatenate([rhs, (inner @ lit).reshape(-1, 1)], 1)
                j = np.linalg.solve(np.eye(n * LEVELS) - a_, rhs).reshape(n, LEVELS, -1)
                light = np.einsum("jkl,jls->jks", step, j)
                outer = 0.5 * (to.T * b) @ at * w
                many = np.einsum("ij,jks->iks", outer, light)
                source[a, :, :, :, m, c] = np.moveaxis(many[..., : len(SUNS)], 0, 2)
                if m == 0:
                    ground[a, ..., c] = (many[..., -1] + outer @ lit).T
                    down = 2 * (weight * node) @ light[STREAMS:, -1]
                    flux[a, :, c], back[a, c] = down[:-1], down[-1]
                    light[:STREAMS, 0, -1] += rise[:, 0]
                    leaves = 2 * (weight * node) @ light[:STREAMS, 0]
                    up[a, :, c], out[a, c] = leaves[:-1], leaves[-1]
    if not dust:
        for x in (source, flux, ground, back, up, out):
            x[...] = x[..., :1]
    return source, flux, ground, back, up, out
