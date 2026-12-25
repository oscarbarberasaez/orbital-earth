"""The Earth's shadow on an object in orbit, with NumPy alone: for the Python of Blender, MuJoCo
or any engine without PyTorch, to switch its sun off in an eclipse.

`sunlight_approx(position, sun)` reads a table of `orbital_worlds.sunlight` (the solar disc,
limb-darkened, through the refracting and absorbing air, the limb's clouds; on the WGS84
ellipsoid): the penumbra, its reddening and the light refracted into the umbra, to within ~0.005
of the full model (tests/test_eclipse.py). The table (eclipse_table.json, beside this module)
is indexed by the orbit's altitude and by the height at which the line to the Sun's centre
passes the Earth, in radii of the solar disc as projected there; `build_table` makes it again.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import EARTH_RADIUS, POLAR_RADIUS

TABLE = Path(__file__).with_name("eclipse_table.json")
SUN_RADIUS = math.radians(0.267)  # the Atmosphere's default
ALTITUDES_KM = (150, 175, 200, 225, 250, 275, 300, 350, 420, 500, 600, 700, 800, 1000, 1250,
                1500, 2000, 2500, 3000, 3500, 4250, 5000, 6000, 7500, 10000, 13000, 20000, 28000,
                36000, 60000, 100000)  # fmt: skip
U = np.round(np.arange(-6.0, 14.0001, 0.1), 6)  # tangent height in projected solar radii

__all__ = ["sunlight_approx", "build_table"]


def _geometry(position, sun):
    """Distance to the centre (m), and the height above the sphere (m) at which the line to
    the Sun passes the Earth (+inf when the Sun is not behind the Earth), on the ellipsoid
    stretched into a sphere of the equatorial radius."""
    s = np.array([1.0, 1.0, EARTH_RADIUS / POLAR_RADIUS])
    p = np.asarray(position, np.float64) * s
    d = np.asarray(sun, np.float64) * s
    d = d / np.linalg.norm(d)
    dist = float(np.linalg.norm(p))
    ahead = float(-(p @ d))  # the Earth's centre along the Sun's direction
    if ahead <= 0:  # the Earth behind the object, seen from the Sun
        return dist, math.inf
    impact = math.sqrt(max(0.0, dist * dist - ahead * ahead))
    return dist, impact - EARTH_RADIUS


def _projected_radius(dist):
    """The solar disc's radius (m) projected at the Earth's limb, seen from `dist`."""
    return math.sqrt(max(dist * dist - EARTH_RADIUS**2, 0.0)) * SUN_RADIUS


@lru_cache(maxsize=1)
def _table():
    data = json.loads(TABLE.read_text(encoding="utf-8"))
    return (np.log(np.asarray(data["altitudes_km"], np.float64)),
            np.asarray(data["u"], np.float64), np.asarray(data["rgb"], np.float64))  # fmt: skip


def sunlight_approx(position, sun):
    """Sunlight (3,) at a point (ECEF, m) relative to the unobstructed Sun from the unit
    direction `sun` (ECEF): 1 in full sun, 0 in the umbra, dimmed and reddened in between, as
    `orbital_worlds.sunlight` with its defaults (to ~0.005), without PyTorch."""
    dist, height = _geometry(position, sun)
    if height == math.inf:
        return np.ones(3)
    log_alt, u, rgb = _table()
    a = math.log(min(max((dist - EARTH_RADIUS) / 1e3, math.exp(log_alt[0])),
                     math.exp(log_alt[-1])))  # fmt: skip
    x = height / _projected_radius(dist)
    if x >= u[-1]:
        return np.ones(3)
    i = int(np.clip(np.searchsorted(log_alt, a) - 1, 0, len(log_alt) - 2))
    fa = (a - log_alt[i]) / (log_alt[i + 1] - log_alt[i])
    out = [np.array([np.interp(x, u, rgb[k, :, c]) for c in range(3)]) for k in (i, i + 1)]
    return np.clip((1 - fa) * out[0] + fa * out[1], 0.0, 1.0)


def build_table(path=TABLE):
    """Tabulate `orbital_worlds.sunlight` (needs PyTorch) over ALTITUDES_KM and U, at points on
    the equator (where the ellipsoid's stretch leaves the geometry as it is); a few minutes on
    the CPU."""
    from .render import sunlight

    rgb = np.zeros((len(ALTITUDES_KM), len(U), 3))
    for k, alt in enumerate(ALTITUDES_KM):
        dist = EARTH_RADIUS + 1e3 * alt
        width = _projected_radius(dist)
        for j, x in enumerate(U):
            impact = EARTH_RADIUS + x * width
            theta = math.asin(min(1.0, max(impact, 0.0) / dist))  # from the centre's way
            sun = np.array([-math.cos(theta), math.sin(theta), 0.0])
            rgb[k, j] = sunlight([dist, 0.0, 0.0], "2026-01-01T00:00:00Z", sun=sun)
    data = {"source": "orbital_worlds.sunlight (Atmosphere defaults, cloud top 6 km)",
            "altitudes_km": list(ALTITUDES_KM), "u": U.tolist(),
            "rgb": np.round(rgb, 5).tolist()}  # fmt: skip
    Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    _table.cache_clear()
    return rgb


if __name__ == "__main__":
    build_table()
    print("written", TABLE)
