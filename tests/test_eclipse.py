import math

import numpy as np
import pytest

from orbital_worlds.constants import EARTH_RADIUS
from orbital_worlds.eclipse import sunlight_approx


def test_full_sun_on_the_day_side_and_none_behind_the_earth():
    p = np.array([EARTH_RADIUS + 420e3, 0.0, 0.0])
    assert np.allclose(sunlight_approx(p, np.array([1.0, 0.0, 0.0])), 1.0)  # Sun overhead
    assert np.allclose(sunlight_approx(p, np.array([0.0, 1.0, 0.0])), 1.0)  # on the horizon
    assert np.allclose(sunlight_approx(p, np.array([-1.0, 0.0, 0.0])), 0.0, atol=1e-4)
    # deep in the shadow of geostationary orbit, and in its full sun beside it
    g = np.array([42164e3, 0.0, 0.0])
    assert np.allclose(sunlight_approx(g, np.array([-1.0, 0.0, 0.0])), 0.0, atol=1e-4)
    assert np.allclose(sunlight_approx(g, np.array([-0.98, 0.2, 0.0])), 1.0)


def _grazing(rng, altitude, height):
    """A point at `altitude` above the ellipsoid, at a random place, and a Sun direction whose
    line from it passes the (stretched) Earth at about `height` above it."""
    from orbital_worlds.constants import POLAR_RADIUS
    from orbital_worlds.frames import geodetic_to_ecef

    lat, lon = rng.uniform(-80, 80), rng.uniform(-180, 180)
    p = np.asarray(geodetic_to_ecef(lat, lon, altitude), np.float64)
    s = np.array([1.0, 1.0, EARTH_RADIUS / POLAR_RADIUS])
    q = p * s  # in the stretched (spherical) space
    dist = np.linalg.norm(q)
    theta = math.asin(min(1.0, (EARTH_RADIUS + height) / dist))
    down = -q / dist
    side = np.cross(down, rng.normal(size=3))
    side /= np.linalg.norm(side)
    d = math.cos(theta) * down + math.sin(theta) * side  # stretched Sun direction
    sun = d / s
    return p, sun / np.linalg.norm(sun)


def test_the_table_follows_the_full_model_through_the_penumbra():
    pytest.importorskip("torch")
    from orbital_worlds.render import sunlight

    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(120):
        altitude = math.exp(rng.uniform(math.log(180e3), math.log(40000e3)))
        width = math.sqrt((EARTH_RADIUS + altitude) ** 2 - EARTH_RADIUS**2) * math.radians(0.267)
        p, sun = _grazing(rng, altitude, rng.uniform(-4, 12) * width)
        full = sunlight(p, "2026-01-01T00:00:00Z", sun=sun)
        worst = max(worst, float(np.abs(sunlight_approx(p, sun) - full).max()))
    assert worst < 0.02, worst
