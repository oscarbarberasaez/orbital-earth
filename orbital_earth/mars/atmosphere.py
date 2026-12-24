"""What Mars's air holds on a date (NumPy): the dust, its top, the haze of ice, and the Sun's light
left for a satellite.

- The dust of a typical year, without a global storm: Montabone et al. 2015's maps of Mars year 33
  (every sol, 3 x 3 deg; Icarus 251, 65; the product keeps them, `sources`): no map exists for a
  date to come. Their absorption at 9.3 um times 2.6 is the extinction in the visible.
- The ice: the belt of clouds of the aphelion alone, as a haze without structure."""

import math

import numpy as np

from .frames import (
    AU,
    MARS_RADIUS,
    STRETCH,
    SUN_RADIUS,
    season,
    sun_direction,
    sun_irradiance,
)
from .optics import EXTINCTION, HEIGHTS, RAYLEIGH, SCALE_HEIGHT, TOPS, dust_top, profiles

VISIBLE = 2.6  # the depth in the visible over the absorption's at 9.3 um
ICE_AT, ICE_DEEP = 25e3, 6e3  # m: the belt's height and depth
ICE_DEPTH = 0.15  # at its middle, at its peak


def dust_map(product, when):
    """(lat, lon): the depth of the dust in the visible at the areoid's pressure, texels' centres
    from 90 N and 0 E."""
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


def ice_map(when, shape=(60, 120)):
    """(lat, lon): the depth of the aphelion's belt of clouds: 10 S - 30 N, Ls 40 - 150."""
    lat = 90 - (np.arange(shape[0]) + 0.5) * 180 / shape[0]
    ls = (season(when) - 95 + 180) % 360 - 180
    belt = ICE_DEPTH * math.exp(-((ls / 32) ** 2)) * np.exp(-(((lat - 10) / 13) ** 2))
    return np.float32(np.repeat(belt[:, None], shape[1], 1))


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
    lat = math.degrees(math.asin(np.clip((p - along * d)[2] / (MARS_RADIUS + low), -1, 1)))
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


