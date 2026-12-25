"""Mars's frames, the Sun in its sky, and stages placed over it.

The body-fixed frame is the IAU Working Group's (the pole and prime meridian of 2015, as in NAIF's
pck00011.tpc, BODY499; x towards the prime meridian, z the north pole, longitudes east): it takes
the place of ECEF in the cameras, the server and the engines ("ecef" there: the body's fixed
frame). Latitudes are geodetic (planetographic) over the ellipsoid of 3396.19 x 3376.20 km, the
altitudes from it. Mars's heliocentric place comes from Standish's Keplerian elements (JPL,
1800-2050), the Earth's from `orbital_worlds.frames`' Sun.

It needs NumPy alone (the Python of Blender, MuJoCo or Isaac Sim)."""

import math
from dataclasses import dataclass

import numpy as np

from .. import frames as _earth
from ..frames import as_utc, enu_axes, julian_date
from ..moon.frames import circle, rotation
from ..stage import StageFrame

MARS_RADIUS = 3_396_190.0  # m, the maps' sphere and the ellipsoid's equator (BODY499_RADII)
POLAR_RADIUS = 3_376_200.0
E2 = 1 - (POLAR_RADIUS / MARS_RADIUS) ** 2
STRETCH = MARS_RADIUS / POLAR_RADIUS  # of the z axis: the ellipsoid becomes the sphere
MARS_GM = 4.282837e13  # m^3/s^2
AU = 1.495978707e11  # m
SUN_RADIUS = 6.957e8

_T0 = 69.184 / 86400.0  # TDB - UTC (days; TAI - UTC = 37 s)


def _days(when):
    return julian_date(when) - _earth.J2000 + _T0


def eci_to_mars(when):
    """Rotation matrix taking ECI (J2000) vectors to Mars's fixed frame at `when` (UTC)."""
    days = _days(when)
    t = days / 36525.0
    # (the terms of a century alone: the rest are under 0.0003 deg)
    slow = 0.5042615 * t
    ra = 317.269202 - 0.10927547 * t + 0.419057 * math.sin(math.radians(79.398797 + slow))
    dec = 54.432516 - 0.05827105 * t + 1.591274 * math.cos(math.radians(166.325722 + slow))
    w = (176.049863 + 350.891982443297 * days
         + 0.584542 * math.sin(math.radians(95.391654 + slow))) % 360.0  # fmt: skip
    return rotation(math.radians(ra), math.radians(dec), math.radians(w))


def _to(frame, when):
    if frame in ("mars", "ecef"):  # ("ecef": the fixed frame, as the cameras name it)
        return eci_to_mars(when)
    if frame == "eci":
        return np.eye(3)
    raise ValueError(f"unknown frame {frame!r}")


def sun_vector(when):
    """The Sun from Mars's centre (m, ECI)."""
    # (the Sun seen now left it 11 minutes ago; Mars's own place is now's)
    t = _days(when) / 36525.0
    a, e = 1.52371034 + 1.847e-5 * t, 0.09339410 + 7.882e-5 * t
    inclination, mean = 1.84969142 - 0.00813131 * t, -4.55343205 + 19140.30268499 * t
    perihelion, node = -23.94362959 + 0.44441088 * t, 49.55953891 - 0.29257343 * t
    m = math.radians((mean - perihelion) % 360.0)
    x = m
    for _ in range(12):
        x -= (x - e * math.sin(x) - m) / (1 - e * math.cos(x))
    p, q = a * (math.cos(x) - e), a * math.sqrt(1 - e * e) * math.sin(x)
    w, o, i = (math.radians(v) for v in (perihelion - node, node, inclination))
    cw, sw, co, so, ci, si = (f(v) for v in (w, o, i) for f in (math.cos, math.sin))
    v = np.array([(cw * co - sw * so * ci) * p + (-sw * co - cw * so * ci) * q,
                  (cw * so + sw * co * ci) * p + (-sw * so + cw * co * ci) * q,
                  sw * si * p + cw * si * q])  # fmt: skip
    c, s = math.cos(math.radians(23.43928)), math.sin(math.radians(23.43928))
    return -AU * np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]])


def sun_direction(when, frame="mars"):
    """Unit vector from Mars to the Sun at `when`, in "mars" (the fixed frame) or "eci"."""
    v = sun_vector(when)
    return _to(frame, when) @ (v / np.linalg.norm(v))


def sun_irradiance(when):
    """The Sun's irradiance at Mars relative to its value at 1 AU (0.36 to 0.52)."""
    return (AU / float(np.linalg.norm(sun_vector(when)))) ** 2


def season(when):
    """The areocentric longitude of the Sun, Ls (deg): 0 the north's spring (Allison and McEwen
    2000, without the planets' terms, 0.01 deg)."""
    return seasons(when) % 360.0


def seasons(when):
    """360 deg a Mars year and `season`: the year 1 began in April 1955 (Clancy et al. 2000)."""
    d = _days(when)
    m = math.radians(19.3871 + 0.52402073 * d)
    centre = ((10.691 + 3.0e-7 * d) * math.sin(m) + 0.623 * math.sin(2 * m)
              + 0.050 * math.sin(3 * m) + 0.005 * math.sin(4 * m))  # fmt: skip
    return 24 * 360 + 270.3871 + 0.524038496 * d + centre


def geodetic_to_mars(lat_deg, lon_deg, altitude_m=0.0):
    """The point (m, fixed frame) at a geodetic latitude and an east longitude (deg) and an
    altitude over the ellipsoid."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = MARS_RADIUS / math.sqrt(1 - E2 * math.sin(lat) ** 2)
    return np.array([(n + altitude_m) * math.cos(lat) * math.cos(lon),
                     (n + altitude_m) * math.cos(lat) * math.sin(lon),
                     (n * (1 - E2) + altitude_m) * math.sin(lat)])  # fmt: skip


def leo_equivalent(altitude_m, body_radius=_earth.EARTH_RADIUS):
    """The altitude over Mars that sees it as `altitude_m` over the Earth sees the Earth: the same
    share of the radius (420 km -> 224 km)."""
    return altitude_m * MARS_RADIUS / body_radius


@dataclass
class MarsStage(StageFrame):
    """`stage.StageFrame` over Mars: its "ecef" is Mars's fixed frame."""

    @classmethod
    def enu(cls, lat_deg, lon_deg, altitude_m):
        return cls(geodetic_to_mars(lat_deg, lon_deg, altitude_m),
                   np.asarray(enu_axes(lat_deg, lon_deg), np.float64))  # fmt: skip

    def sun(self, when):
        return self.axes.T @ sun_direction(as_utc(when))

    def sunlight(self, when):
        """Dimmed and reddened by Mars's air at its shadow's edge."""
        from .atmosphere import sunlight

        return sunlight(self.origin, when) * sun_irradiance(when)

    @staticmethod
    def from_eci(when):
        return eci_to_mars(when)


def circular_orbit(start, lat, lon, altitude_m, inclination_deg):
    """`stage.circular_orbit` around Mars."""
    return circle(start, geodetic_to_mars(lat, lon, altitude_m), lat, lon, inclination_deg,
                  MARS_GM, eci_to_mars)  # fmt: skip
