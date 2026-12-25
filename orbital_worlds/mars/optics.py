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
(`field`), from the transfer equation solved over the sphere for the dust and the clouds
together (`sphere`): the same split as DISORT's (delta-M scaling, Wiscombe 1977, and the correction
of the single scattering of Nakajima and Tanaka 1988). What is diffracted ahead more than once
broadens the peak around the Sun: `widened`. Checks: docs/mars.md.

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
# The dust of a storm takes more light, its grains being larger (Wolff et al. 2009: 0.955, 0.877 and
# 0.793 in the one of 2007): what is added to OMEGA at a depth of 3 over the ground, from nothing at
# 0.8 by its logarithm (`omega`). From Hubble's visit of September 2001 (docs/mars.md)
STORM, STORM_DEPTHS = np.array([-0.0061, -0.0232, -0.0900]), (0.8, 3.0)
EXTINCTION = np.array([1.015, 1.0, 0.985])  # over the one of the maps (visible, 0.54 um)
_ANGLES = np.array([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 155, 165, 175, 180.0])
_LOG_P = {0.44: [5.5, 4.3, 1.85, 0.78, 0.15, -0.3, -0.65, -0.95, -1.15, -1.35, -1.55, -1.7, -1.8,
                 -1.87, -1.87, -1.8, -1.72, -1.65],
          0.90: [4.0, 3.65, 2.2, 1.25, 0.6, 0.1, -0.3, -0.65, -0.95, -1.18, -1.4, -1.55, -1.65,
                 -1.68, -1.68, -1.6, -1.5, -1.48]}  # fmt: skip
# How much more it scatters back, by channel: the logarithm at 180 deg, from nothing at 90 deg.
# From the rovers' skies the phase function is known to some 150 - 160 deg (Chen-Chen et al. 2019,
# sec. 5; the models that fit them alike differ by 4 at 180 deg: their fig. 3); the Earth sees Mars
# from 140 to 180 deg, and these are what Hubble's visits from 1997 to 2007 ask for (docs/mars.md)
BACK = np.array([1.03, 0.84, 0.23])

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

STREAMS = 16  # a hemisphere's directions, vertical
MOMENTS = 2 * STREAMS  # of the phase functions
SUNS = np.concatenate([[-0.30, -0.25, -0.21, -0.18, -0.155, -0.135, -0.115, -0.1, -0.085, -0.07,
                        -0.055, -0.04, -0.027, -0.013],
                       [0.0, 0.025, 0.06, 0.12, 0.2, 0.32, 0.5, 0.75, 1.0]])  # fmt: skip
# m over the ground: the heights of the scattered light
LEVELS = np.concatenate([[0, 2e3], np.arange(4.5e3, 50e3, 2.5e3), np.arange(52e3, 77e3, 5e3)])
AWAY_SUN, ROUND = 21, 9  # its directions about the Sun's
# m, the deviations of the tables' clouds (`atmosphere.ICE_DEEP`)
DEEPS = (5e3, 7.5e3, 11e3)
# What the scattered light is tabulated for: the tops of the dust (m), its depth over the ground,
# the clouds' depth and their height (m)
AXES = {"tops": (20e3, 30e3, 40e3, 50e3, 60e3, 80e3), "dusts": (0.05, 0.15, 0.35, 0.8, 1.8, 4.0),
        "ices": (0.0, 0.05, 0.14, 0.35, 0.8, 1.6), "heights": (10e3, 16e3, 24e3, 36e3)}  # fmt: skip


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
    """The share f of the ice's light in its forward peak, that goes on with the beam and out of
    its depth."""
    return ice_moments()[MOMENTS]


def phases(n=721):
    """(n, 4): the dust's phase function by channel, and the ice's over its scaled depth."""
    x = np.linspace(0, math.pi, n)
    return np.concatenate([phase(n)[1], (np.interp(x, *ice_phase()) / (1 - ice()))[:, None]], 1)


WIDEST, WIDTHS, AWAY = 12.0, 25, 121  # the axes of `widened`


@lru_cache(maxsize=1)
def widened(orders=700, n=7201):
    """(WIDTHS, AWAY, 4): what the light scattered once is multiplied by for the turns in the
    forward peak before and after it, by the depth X of those turns (even in its root, to WIDEST)
    and the angle (even in its root, to pi): the dust's three channels, the ice.

    The scaling (`scaled`) lets the light in the peak go on with the beam, and the light scattered
    once has the whole phase function, P = (1 - f) P' + f F: F the peak, whose moments F_l are 1
    under MOMENTS and chi_l / f from there on. A turn of P' is no broader for those of F, all of
    whose moments that it has are 1. The turns of F alone are, all together, exp(-X) (exp(X F_l) -
    1) and not X F_l (the first of them is what Nakajima and Tanaka 1988 correct)."""
    t = np.linspace(0, math.pi, n)
    p = np.concatenate([phase(n)[1], np.interp(t, *ice_phase())[:, None]], 1)
    f = np.append(moments()[MOMENTS], ice())
    weight = p * np.sin(t)[:, None]
    away = np.linspace(0, 1, AWAY) ** 2 * math.pi
    x = np.linspace(0, 1, WIDTHS)[1:, None] ** 2 * WIDEST
    out = np.zeros((WIDTHS, AWAY, 4))
    before, here, b0, b1 = 0 * t, 1 + 0 * t, 0 * away, 1 + 0 * away
    c, c1 = np.cos(t), np.cos(away)
    for k in range(orders):
        peak = f if k < MOMENTS else 0.5 * _integral(weight * here[:, None], t, axis=0)
        q = peak / f
        change = f * (np.exp(-x) * np.expm1(x * q) / x - q)
        out[1:] += (2 * k + 1) * change[:, None] * b1[:, None]
        before, here = here, ((2 * k + 1) * c * here - k * before) / (k + 1)
        b0, b1 = b1, ((2 * k + 1) * c1 * b1 - k * b0) / (k + 1)
    whole = np.stack([np.interp(away, t, y) for y in p.T], 1)
    return np.clip(1 + out / whole, 0.02, 5.0)


LAYER_LOW, LAYER_STEP = -6.0, 0.125  # the first height of `layer` and between two


def layer(n=153, cosines=41):
    """What a ray crosses of a gaussian layer over the sphere, of depth 1 and deviation D: the
    logarithm of its depth times sqrt(mu^2 + D / R), by the height of the layer's middle over the
    ray's start (in D, `LAYER_STEP` apart) and by m / (1 + m), m = mu sqrt(R / D), mu its cosine
    there. A ray's height is z + mu s + s^2 / 2 R, and with s in sqrt(R D) nothing else is left."""
    u = LAYER_LOW + LAYER_STEP * np.arange(n)[:, None, None]
    x = np.linspace(0, 1, cosines)[:-1]
    m = (x / (1 - x))[:, None]
    w = np.linspace(0, 1, 2001) * np.sqrt(np.maximum(u, 0) + 8)  # (the root of the height)
    y = np.exp(-0.5 * (w * w - u) ** 2) / math.sqrt(2 * math.pi)
    # 2 w / sqrt(m^2 + 2 w^2) dw is ds
    with np.errstate(invalid="ignore"):
        way = np.where(w + m > 0, 2 * w / np.sqrt(m * m + 2 * w * w), math.sqrt(2))
    out = _integral(y * way, w) * np.sqrt(1 + m[:, 0] ** 2)
    return np.log(np.concatenate([out, _integral(y * 2 * w, w)], 1) + 1e-12)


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
    behind = np.clip(2 * t / math.pi - 1, 0, 1)
    behind = behind * behind * (3 - 2 * behind)
    for c, wave in enumerate(CHANNELS):
        x = math.log(wave / 0.44) / math.log(0.90 / 0.44)
        p = np.exp((1 - x) * logs[0.44] + x * logs[0.90] + BACK[c] * behind)
        out[:, c] = p / (0.5 * _integral(p * np.sin(t), t))
    return t, out


@lru_cache(maxsize=1)
def moments():
    """(MOMENTS + 1, 3): the Legendre moments of the dust's phase function, chi_0 = 1."""
    t, p = phase()
    legendre = np.polynomial.legendre.legvander(np.cos(t), MOMENTS)
    return 0.5 * _integral(legendre[..., None] * p[:, None] * np.sin(t)[:, None, None], t,
                           axis=0)  # fmt: skip


def scaled():
    """(the forward peak's share f (3,), 1 - omega f): the delta-M scaling the tables and the
    kernels share: the light in the peak goes on with the beam."""
    f = moments()[MOMENTS]
    return f, 1 - OMEGA * f


def omega(depth):
    """(3,): the dust's single scattering albedo where its depth over the ground is `depth`."""
    a, b = STORM_DEPTHS
    return OMEGA + STORM * min(max(math.log(max(depth, 1e-6) / a) / math.log(b / a), 0.0), 1.2)


# The thin haze over the dust, of fine grains (most of them ice), by the top of the dust: how much
# of it there is at its heights, 1/m for a depth of 1. The medians of NOMAD-UVIS's occultations by
# the share of them that see any (docs/mars.md): it begins between HAZE_LOW, and goes away about
# 48 km where the dust's top is there and higher as it rises
HAZE_TOPS, HAZE = (20e3, 30e3, 50e3, 70e3), (0.0, 0.7e-6, 3.5e-6, 5.0e-6)
HAZE_LOW = 25e3, 42e3
# Its phase function, the logarithm by angle and channel: Mie's for spheres of ice (1.31) of 0.5 um
# (their effective variance, 0.2), NOMAD-UVIS's median at 60 km. It takes no light
_FINE_ANGLES = np.array([0, 2, 4, 7, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 105, 120, 135, 150,
                         165, 180.0])
_FINE = [[3.48, 3.46, 3.41, 3.27, 3.07, 2.66, 2.2, 1.71, 1.22, 0.32, -0.45, -1.09, -1.86,
          -2.39, -2.71, -2.79, -2.67, -2.43, -2.35, -2.37],
         [3.62, 3.6, 3.53, 3.36, 3.13, 2.67, 2.16, 1.64, 1.14, 0.25, -0.5, -1.12, -1.88, -2.4,
          -2.7, -2.75, -2.59, -2.34, -2.22, -2.33],
         [3.78, 3.75, 3.66, 3.45, 3.18, 2.64, 2.09, 1.56, 1.07, 0.22, -0.51, -1.12, -1.87,
          -2.39, -2.67, -2.69, -2.48, -2.22, -2.04, -2.19]]


@lru_cache(maxsize=1)
def fine(n=721):
    """(n, 3): the haze's phase function, 1 its mean over the sphere."""
    t = np.linspace(0, math.pi, n)
    p = np.exp([np.interp(np.degrees(t), _FINE_ANGLES, v) for v in _FINE]).T
    return p / (0.5 * _integral(p * np.sin(t)[:, None], t, axis=0))


@lru_cache(maxsize=1)
def fine_moments():
    """(MOMENTS + 1, 3): the Legendre moments of the haze's phase function, chi_0 = 1."""
    t, p = np.linspace(0, math.pi, 721), fine()
    legendre = np.polynomial.legendre.legvander(np.cos(t), MOMENTS)
    return 0.5 * _integral(legendre[..., None] * p[:, None] * np.sin(t)[:, None, None], t,
                           axis=0)  # fmt: skip


def finer(n=721):
    """(n, 4): the light the haze scatters once over what as much dust would (and 1)."""
    dust = OMEGA * EXTINCTION * phase(n)[1]
    return np.concatenate([fine(n) / dust, np.ones((n, 1))], 1)


def hazed(depth):
    """What is left of the haze's share where the dust's depth over the ground is `depth`: from a
    storm's on, the haze is what it was and what is over it is the storm's dust."""
    return min(1.0, STORM_DEPTHS[0] / max(depth, 1e-6))


def haze(top, z):
    """The haze at the heights `z` for a depth of 1 of Conrath's dust."""
    x = np.clip((z - HAZE_LOW[0]) / (HAZE_LOW[1] - HAZE_LOW[0]), 0, 1)
    half = 48e3 + 0.55 * (top - 48e3)
    ends = 1 / (1 + np.exp(np.clip((z - half) / 3.5e3, -50, 50)))
    return np.interp(top, HAZE_TOPS, HAZE) * x * x * (3 - 2 * x) * ends


@lru_cache(maxsize=1)
def profiles():
    """(column (tops, heights), density (tops, heights) in 1/m, share (tops, heights)): the dust and
    its haze over a height, and at it, for a depth of 1 over the areoid; what of it is the haze."""
    z = np.linspace(LOW, 150e3, 6400)
    p = P0 * np.exp(-z / SCALE_HEIGHT)
    column, density, share = [], [], []
    for top in TOPS:
        q = np.exp(NU * (1 - np.maximum(REFERENCE / p, 1.0) ** (70e3 / top)))
        beta = q * p / P0 / SCALE_HEIGHT
        beta = beta / (((beta[1:] + beta[:-1]) / 2 * (z[1] - z[0]))[z[1:] > 0].sum())
        thin = haze(top, z)
        beta = beta + thin
        c = np.concatenate([np.cumsum((beta[1:] + beta[:-1])[::-1] / 2)[::-1], [0]]) * (z[1] - z[0])
        unit = np.interp(0, z, c)
        column.append(np.interp(HEIGHTS, z, c / unit))
        density.append(np.interp(HEIGHTS, z, beta / unit))
        share.append(np.interp(HEIGHTS, z, thin / np.maximum(beta, 1e-30)))
    return np.array(column), np.array(density), np.array(share)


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
    _, density, _ = profiles()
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


THIN = 0.3  # between them the source goes as the logarithm of the ice and this


def away_axis():
    """The angles from the Sun's direction of the source's: finer about it."""
    return np.linspace(0, 1, AWAY_SUN) ** 1.5 * math.pi


FLOOR = 1e-7  # the least of a source: its logarithm is kept
_PARTS = ("source", "ground", "flux", "back", "deep")


def field(folder=None, device="cpu", axes=AXES):
    """The light scattered more than once, `sphere.Solver.solve` for each of `axes`: a dict of them
    and of its tables, whose first axis is `slots`'s: `Solver.solve`'s for a cloud of the middle one
    of `DEEPS`, the source as its logarithm; and `deep`, how much the other two's is over it at
    `stretched`: (LEVELS, SUNS, 2 x 2, 3), a share for all directions and one that goes as `ahead`.
    Kept in `folder` (a product's) if given, and there it is taken with the axes it has. Three
    minutes on a GPU; hours on a CPU."""
    from pathlib import Path

    key = repr((MOMENTS, AWAY_SUN, ROUND, LEVELS.tolist(), SUNS.tolist(), DEEPS, OMEGA.tolist(),
                STORM.tolist(), STORM_DEPTHS, HAZE_TOPS, HAZE, HAZE_LOW,
                EXTINCTION.tolist(), _LOG_P, _FINE, BACK.tolist(), SCALE_HEIGHT,
                ice_moments().round(6).tolist(), "12"))  # fmt: skip
    names = (*axes, *_PARTS)
    path = None if folder is None else Path(folder) / "air.npz"
    if path is not None and path.exists():
        with np.load(path) as f:
            if str(f["key"]) == key:
                return {n: f[n] for n in names}
    from .sphere import Solver

    solver = Solver(device)
    parts = []
    for top, dust, ice, at in slots(axes):
        light, *rest = solver.solve(top, dust, ice, at, DEEPS[1])
        source, deep = np.log(np.maximum(light, FLOOR)), np.zeros((len(LEVELS), len(SUNS), 4, 3))
        for k in range(2 if ice > 0 else 0):
            other = solver.solve(top, dust, ice, at, DEEPS[2 * k], alone=True)
            other = np.log(np.maximum(other, FLOOR))
            x = np.interp(stretched(LEVELS, at, DEEPS[2 * k]), LEVELS, np.arange(len(LEVELS)))
            i = np.minimum(x.astype(int), len(LEVELS) - 2)
            x = (x - i)[:, None, None, None, None]
            same = source[i] * (1 - x) + source[i + 1] * x
            deep[:, :, 2 * k : 2 * k + 2] = thicker(other - same)
        parts.append((np.float16(source), *rest, np.float32(deep)))
    out = dict(zip(_PARTS, (np.array(x) for x in zip(*parts, strict=True)), strict=True))
    out |= {n: np.array(x) for n, x in axes.items()}
    if path is not None:
        np.savez(path, key=key, **out)
    return out


def stretched(z, at, deep):
    """The heights that are to a cloud `at` a height of the middle of `DEEPS` as `z` are to one of
    `deep`: as many deviations from it, up to three over it; the ground at the ground."""
    x, k = z - at, DEEPS[1] / deep
    y, low = -x / at, min(k, 1.9)
    return np.where(x > 0, at + x + (k - 1) * np.minimum(x, 3 * deep),
                    at * (1 - y * (low + (1 - low) * y)))  # fmt: skip


def ahead(c):
    """How the light under and in a cloud changes with its deviation by the cosine from the Sun."""
    return ((1 + c) / 2) ** 6


def thicker(more):
    """(LEVELS, SUNS, 2, 3): the least squares' `deep` of a change of the source's logarithm."""
    x = ahead(np.cos(np.linspace(0, 1, AWAY_SUN) ** 1.5 * math.pi))
    y = more.reshape(*more.shape[:2], AWAY_SUN, ROUND * 2, 3).mean(3)
    return np.einsum("ka,lsac->lskc", np.linalg.pinv(np.stack([1 + 0 * x, x], 1)), y)


def slots(axes):
    """The (top, dust, ice, height) of each solution, in the tables' order: with no cloud, one for
    all the heights."""
    return [(t, d, i, h) for t in axes["tops"] for d in axes["dusts"] for i in axes["ices"]
            for h in (axes["heights"] if i > 0 else axes["heights"][:1])]  # fmt: skip
