"""What Mars's air holds on a date (NumPy): the dust, its top, the haze of ice, and the Sun's light
left for a satellite.

- The dust: Montabone et al. 2015's maps (every sol, 3 x 3 deg; Icarus 251, 65; the product keeps
  them, `sources`), the date's where it was measured, its global storms with it, and those of a
  typical year without one, Mars year 33, in any other. Their absorption at 9.3 um times 2.6 is
  the extinction in the visible.
- The clouds of water ice: MARCI's daily maps of the same year (Wolff et al. 2019, Icarus 332,
  24), a day of every 10 deg of Ls, at the heights CRISM saw at the limb (Smith et al. 2013, JGR
  118, 321). A product without them has the belt of the aphelion as a haze without structure.
- The frost of CO2 on the ground, by season: ASU's maps of where it is likely (Diniega et al. 2025,
  PSJ 6, 209)."""

import math
from pathlib import Path

import numpy as np

from .frames import (
    AU,
    MARS_RADIUS,
    STRETCH,
    SUN_RADIUS,
    season,
    seasons,
    sun_direction,
    sun_irradiance,
)
from .optics import EXTINCTION, HEIGHTS, RAYLEIGH, SCALE_HEIGHT, TOPS, dust_top, profiles
from .photometry import FROST, FROST_LIGHT

SEMIMAJOR = 1.52368 * AU  # of Mars's orbit
VISIBLE = 2.6  # the depth in the visible over the absorption's at 9.3 um
ICE_DEPTH = 0.15  # the belt's, at its middle, at its peak
# km: the ice's median height and its deviation in CRISM's profiles by latitude (rows of `_LATS`)
# and season (every 30 deg of Ls from 15), the medians of those of each box; the empty ones, from
# their neighbours
_LATS = np.array([-75, -50, -30, -10, 10, 30, 50, 75.0])
ICE_AT = np.array([
    [11, 15, 27, 27, 29, 32, 20, 9], [10, 10, 13, 21, 24, 22, 22, 11],
    [10, 8, 8, 19, 23, 23, 18, 14], [9, 5, 11, 22, 25, 26, 16, 17],
    [9, 8, 10, 24, 27, 30, 33, 22], [12, 22, 26, 27, 29, 28, 26, 15],
    [14, 17, 30, 29, 31, 30, 29, 22], [24, 33, 34, 34, 35, 26, 22, 20],
    [33, 45, 38, 40, 39, 21, 16, 16], [29, 45, 35, 32, 29, 24, 10, 14],
    [15, 30, 40, 28, 30, 26, 13, 14], [18, 19, 34, 26, 29, 27, 11, 17.0],
])  # fmt: skip
ICE_DEEP = np.array([
    [4, 4, 6, 7, 6, 5, 5, 7], [4, 4, 5, 6, 5, 6, 5, 6],
    [4, 4, 9, 7, 5, 6, 9, 6], [4, 4, 8, 5, 6, 9, 9, 9],
    [4, 4, 8, 6, 5, 9, 10, 11], [4, 6, 8, 7, 5, 9, 11, 7],
    [5, 10, 5, 7, 5, 4, 8, 4], [4, 7, 6, 5, 4, 8, 9, 6],
    [4, 6, 7, 4, 4, 9, 10, 8], [4, 5, 8, 7, 3, 9, 10, 8],
    [5, 6, 8, 5, 6, 11, 10, 8], [6, 4, 5, 9, 4, 8, 10, 5.0],
])  # fmt: skip
# The chance of frost at its edge, by season (every 10 deg of Ls from 5), north and south: the one
# that leaves the caps the areas of Piqueux et al. 2015 (Icarus 251, 164, fig. 10). But where the
# south's withdraws, Ls 180 - 330, a half: it is within a degree of the edge seen in the visible
# (Cantor's line, in Wolff et al. 2019, sec. 3.1), and theirs, thermal, is up to 4 deg inside
FROST_EDGE = np.array([
    [0.18, 0.18, 0.19, 0.20, 0.33, 0.46, 0.42, 0.18, *9 * [0.5], 0.34, 0.45, 0.42, 0.40,
     0.47, 0.46, 0.42, 0.40, 0.38, 0.38, 0.36, 0.33, 0.33, 0.36, 0.33, 0.28, 0.26, 0.28, 0.26],
    [0.85, 0.90, 0.89, 0.89, 0.86, 0.85, 0.89, 0.89, 0.88, 0.87, 0.86, 0.84, 0.84, 0.82, 0.75,
     0.76, 0.75, 0.76, *15 * [0.5], 0.55, 0.58, 0.69],
])  # fmt: skip


YEARS_FROM, YEARS_STEP = 24 * 360, 1.5  # deg of `seasons`: the first map of dust_years.npy, each


def dust_map(product, when, folder=None):
    """(lat, lon): the depth of the dust in the visible at the areoid's pressure, texels' centres
    from 90 N and 0 E."""
    years = None if folder is None else _maps(folder, "dust_years.npy")
    if years is not None:
        x = (seasons(when) - YEARS_FROM) / YEARS_STEP
        i, f = math.floor(x), x - math.floor(x)
        if 0 <= i < len(years) - 1:
            here = VISIBLE * ((1 - f) * np.float32(years[i]) + f * np.float32(years[i + 1]))
            if np.isfinite(here).all():
                return here
    ls, maps = product
    at = season(when)
    x = np.interp(at, np.r_[ls[-1] - 360, ls, ls[0] + 360], np.arange(-1, len(ls) + 1))
    i, f = math.floor(x), x - math.floor(x)
    a, b = (np.asarray(maps[k % len(ls)], np.float32) for k in (i, i + 1))
    return VISIBLE * ((1 - f) * a + f * b)


def dust_tops(when, count=181):
    """(count,): the top of the dust (m) from 90 S to 90 N."""
    lat = np.linspace(-90, 90, count)
    return np.clip(dust_top(lat, season(when)), TOPS[0], TOPS[-1])


def _maps(folder, name):
    path = Path(folder) / name
    return np.load(path, mmap_mode="r") if path.exists() else None


CHANGE = 0.05  # the clouds' maps give way to the next in half a degree of season: a day


def ice_map(folder, when, shape=(60, 120)):
    """(lat, lon): the depth of the clouds of water ice: the map of the season's day (not a mean of
    two, that would wash their shapes out: only for a day, as one gives way to the next)."""
    maps = _maps(folder, "ice.npy")
    if maps is not None:
        x = season(when) / 10
        i = round(x)  # (the nearest change, from the map i - 1 to the map i)
        w = min(max((x - i) / CHANGE + 0.5, 0.0), 1.0)
        depth = [4 * (maps[(i - 1 + k) % 36] / np.float32(255)) ** 2 if part else 0.0
                 for k, part in enumerate((1 - w, w))]  # fmt: skip
        return np.float32((1 - w) * depth[0] + w * depth[1])
    # the aphelion's belt alone: 10 S - 30 N, Ls 40 - 150
    lat = 90 - (np.arange(shape[0]) + 0.5) * 180 / shape[0]
    ls = (season(when) - 95 + 180) % 360 - 180
    belt = ICE_DEPTH * math.exp(-((ls / 32) ** 2)) * np.exp(-(((lat - 10) / 13) ** 2))
    return np.float32(np.repeat(belt[:, None], shape[1], 1))


def ice_heights(when, count=181):
    """(the height of the clouds of ice, its deviation), m, from 90 S to 90 N."""
    x = (season(when) - 15) / 30
    i, f = math.floor(x), x - math.floor(x)
    lat = np.linspace(-90, 90, count)
    return tuple(1e3 * np.interp(lat, _LATS, (1 - f) * t[i % 12] + f * t[(i + 1) % 12])
                 # (no thinner than what the steps of a ray can see)
                 for t in (ICE_AT, np.maximum(ICE_DEEP, 5)))  # fmt: skip


def frost_map(folder, when):
    """(lat, lon): the share of the ground under the season's frost."""
    return frost_cover(folder, season(when))


def frost_factor(when, rows):
    """(rows, 3): the frost's factor by latitude, from 90 N: the more sunlight its day has, the
    brighter it is."""
    lat = np.radians(90 - (np.arange(rows) + 0.5) * 180 / rows)
    sin = float(sun_direction(when)[2])
    cos = math.sqrt(1 - sin * sin)
    half = np.arccos(np.clip(-np.tan(lat) * sin / cos, -1, 1))  # the day's half, as an angle
    day = (half * np.sin(lat) * sin + np.cos(lat) * cos * np.sin(half)) / math.pi
    day = day * sun_irradiance(when) * (SEMIMAJOR / AU) ** 2
    dim, bright = FROST_LIGHT
    x = np.clip((day - dim) / (bright - dim), 0, 1)[:, None]
    return FROST[0] * (1 - x) + FROST[1] * x


def frost_cover(folder, ls):
    """`frost_map` at a season (deg)."""
    maps = _maps(folder, "frost.npy")
    if maps is None:
        return np.zeros((60, 120), np.float32)
    x = ls / 10 - 0.5
    i, f = math.floor(x), x - math.floor(x)
    p = ((1 - f) * maps[i % 36] + f * maps[(i + 1) % 36]) / 255
    edge = (1 - f) * FROST_EDGE[:, i % 36] + f * FROST_EDGE[:, (i + 1) % 36]
    edge = np.repeat(edge, len(p) // 2)[:, None]
    wide = np.minimum(np.minimum(edge, 1 - edge), 0.15)
    x = np.clip((p - edge + wide) / (2 * wide), 0, 1)
    return np.float32(x * x * (3 - 2 * x))


def _typical_dust(when):
    """The planet's mean depth by season (the same maps')."""
    ls = np.arange(0, 361, 30)
    mean = [0.34, 0.23, 0.20, 0.20, 0.20, 0.25, 0.35, 0.43, 0.62, 0.54, 0.38, 0.77, 0.34]
    return float(np.interp(season(when), ls, mean))


def sunlight(position, when, sun=None):
    """The share (3,) of the Sun's light that reaches `position` (m, fixed frame), out of the air:
    0 in the umbra, reddened by the dust at its edge (its planet's mean, over the ellipsoid)."""
    squash = np.array([1, 1, STRETCH])
    p = np.asarray(position, np.float64) * squash
    d = sun_direction(when) if sun is None else np.asarray(sun, np.float64)
    d = d * squash
    d /= np.linalg.norm(d)
    along = float(p @ d)
    low = float(np.linalg.norm(p - along * d)) - MARS_RADIUS
    if along >= 0 or low > 150e3 + 0.01 * -along:
        return np.ones(3)
    radius = SUN_RADIUS / AU * math.sqrt(sun_irradiance(when))
    # over the disc: the rays' lowest heights, the disc's chords as weights
    x = np.linspace(-1, 1, 65)
    weight = np.sqrt(np.maximum(1 - x * x, 0))
    heights = low + x * radius * -along
    # (on the shadow's axis itself no side is the nearest one: the equator's)
    sine = (p - along * d)[2] / max(MARS_RADIUS + low, 1.0)
    lat = math.degrees(math.asin(np.clip(sine, -1, 1)))
    top = np.clip(dust_top(lat, season(when)), TOPS[0], TOPS[-1])
    f = np.interp(top, TOPS, np.arange(len(TOPS)))
    k = min(int(f), len(TOPS) - 2)
    density = profiles()[1]
    density = density[k] * (1 - f + k) + density[k + 1] * (f - k)
    s = np.linspace(-9e5, 9e5, 361)[:, None]
    z = np.sqrt((MARS_RADIUS + heights) ** 2 + s * s) - MARS_RADIUS
    air = np.exp(-z / SCALE_HEIGHT) / SCALE_HEIGHT
    dust = np.interp(z, HEIGHTS, density, right=0.0)
    step = s[1, 0] - s[0, 0]
    tau = _typical_dust(when) * dust.sum(0) * step, air.sum(0) * step
    # (what the dust sends forward within the disc's own width stays: 1 % at most, left out)
    left = np.exp(-(tau[0][:, None] * EXTINCTION + tau[1][:, None] * RAYLEIGH))
    left = np.where((heights > 0)[:, None], left, 0)
    return (weight[:, None] * left).sum(0) / weight.sum()


