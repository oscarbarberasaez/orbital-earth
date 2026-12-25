"""The Moon's frames, the Sun and the Earth in its sky, and stages placed over it.

The body-fixed frame is the Moon's mean Earth / polar axis frame (x towards the mean Earth, z the
north pole), that of its maps, on a sphere of 1737.4 km (the reference of the LOLA elevations): it
takes the place of ECEF in the cameras, the server and the engines ("ecef" there: the body's fixed
frame). Its orientation is the IAU Working Group's series (the pole and prime meridian of 2009, kept
in the 2015 report, as in NAIF's pck00011.tpc, BODY301): ~150 m on the ground from the ephemerides'
one. The Earth comes from Meeus's lunar theory (`ephemeris`), the Sun from the low-precision
formulae of `orbital_worlds.frames`.

It needs NumPy alone (the Python of Blender, MuJoCo or Isaac Sim)."""

import math
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from .. import frames as _earth
from ..frames import as_utc, enu_axes, julian_date
from ..stage import StageFrame
from . import eclipse
from .ephemeris import moon_ecliptic

MOON_RADIUS = 1_737_400.0  # m, the maps' sphere (LOLA's reference; BODY301_RADII)
MOON_GM = 4.902800e12  # m^3/s^2 (GRAIL)
AU = 1.495978707e11  # m

# BODY3_NUT_PREC_ANGLES of pck00011.tpc: (deg, deg per Julian century of TDB)
_E = np.array([[125.045, -1935.5364525], [250.089, -3871.072905], [260.008, 475263.3328725],
               [176.625, 487269.629985], [357.529, 35999.0509575], [311.589, 964468.49931],
               [134.963, 477198.869325], [276.617, 12006.300765], [34.226, 63863.5132425],
               [15.134, -5806.6093575], [119.743, 131.84064], [239.961, 6003.1503825],
               [25.053, 473327.79642]])  # fmt: skip
_RA = np.array([-3.8787, -0.1204, 0.0700, -0.0172, 0, 0.0072, 0, 0, 0, -0.0052, 0, 0, 0.0043])
_DEC = np.array([1.5419, 0.0239, -0.0278, 0.0068, 0, -0.0029, 0.0009, 0, 0, 0.0008, 0, 0, -0.0009])
_PM = np.array([3.5610, 0.1208, -0.0642, 0.0158, 0.0252, -0.0066, -0.0047, -0.0046, 0.0028, 0.0052,
                0.0040, 0.0019, -0.0044])  # fmt: skip


def rotation(ra, dec, w):
    """From ECI to the fixed frame of a body with its pole at (ra, dec) and its prime meridian at w
    (rad), as the IAU gives them."""
    a = math.pi / 2 - dec
    r1 = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    return _earth._r3(w) @ r1 @ _earth._r3(math.pi / 2 + ra)


def eci_to_moon(when):
    """Rotation matrix taking ECI (J2000) vectors to the Moon's fixed frame at `when` (UTC)."""
    days = julian_date(when) - _earth.J2000 + 69.184 / 86400.0  # TDB (TAI - UTC = 37 s)
    t = days / 36525.0
    e = np.radians(_E[:, 0] + _E[:, 1] * t)
    ra = math.radians(269.9949 + 0.0031 * t + float(_RA @ np.sin(e)))
    dec = math.radians(66.5392 + 0.0130 * t + float(_DEC @ np.cos(e)))
    w = math.radians((38.3213 + 13.17635815 * days - 1.4e-12 * days**2 + float(_PM @ np.sin(e)))
                     % 360.0)  # fmt: skip
    return rotation(ra, dec, w)


def _to(frame, when):
    if frame in ("moon", "ecef"):  # ("ecef": the fixed frame, as the cameras name it)
        return eci_to_moon(when)
    if frame == "eci":
        return np.eye(3)
    raise ValueError(f"unknown frame {frame!r}")


def moon_position(when):
    """(unit vector from the Earth to the Moon, ECI (J2000); distance in m)."""
    lon, lat, distance = moon_ecliptic(julian_date(when) + 69.184 / 86400.0)
    lon, lat = math.radians(lon), math.radians(lat)
    obliquity = math.radians(23.4392911 - 0.0130042 * (julian_date(when) - _earth.J2000) / 36525.0)
    x, y, z = math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)
    c, s = math.cos(obliquity), math.sin(obliquity)
    of_date = np.array([x, c * y - s * z, s * y + c * z])
    return _earth.precession(when).T @ of_date, 1e3 * distance


def _sun_vector(when):
    """The Sun from the Moon's centre (m, ECI)."""
    moon, distance = moon_position(when)
    return _earth.sun_direction(when, "eci") * _earth.sun_distance(when) * AU - moon * distance


def sun_direction(when, frame="moon"):
    """Unit vector from the Moon to the Sun at `when`, in "moon" (the fixed frame) or "eci"."""
    v = _sun_vector(when)
    return _to(frame, when) @ (v / np.linalg.norm(v))


def sun_irradiance(when):
    """The Sun's irradiance at the Moon relative to its value at 1 AU."""
    return (AU / float(np.linalg.norm(_sun_vector(when)))) ** 2


def earth_from_moon(when, frame="moon"):
    """(unit vector from the Moon to the Earth, distance in m)."""
    moon, distance = moon_position(when)
    return _to(frame, when) @ -moon, distance


def earth_albedo():
    """The Earth's geometric albedo in the camera's R, G and B: Robinson 2026 (PSJ 7, 12, secs. 5
    and 6: R 0.221, V 0.226, B 0.277)."""
    return np.array([0.221, 0.226, 0.277])


def earthlight(when):
    """The Earth's irradiance (3,) at the Moon relative to the Sun's: its geometric albedo in the
    camera's channels and the phase function of Robinson 2026 (eq. 14); beyond 110 deg, where that
    fit no longer falls towards the new Earth's 0, it goes on as a Lambert sphere's."""
    to_earth, distance = earth_from_moon(when, "eci")
    cos = float(np.clip(sun_direction(when, "eci") @ -to_earth, -1, 1))  # of the phase angle
    fit = lambda x: 0.23 * 0.67**3 / (1.1089 - 0.66 * x) ** 1.5 / 0.242  # noqa: E731
    sphere = lambda x: math.sin(a := math.acos(x)) + (math.pi - a) * x  # noqa: E731
    last = math.cos(math.radians(110))
    phase = fit(cos) if cos > last else fit(last) * sphere(cos) / sphere(last)
    return earth_albedo() * (_earth.EARTH_RADIUS / distance) ** 2 * phase


def earth_shadow(position, when, frame="moon"):
    """The Sun's light (3,) left by the Earth's shadow at `position` (m from the Moon's centre): 1
    but in an eclipse, see `eclipse`."""
    m = _to(frame, when)
    earth, distance = earth_from_moon(when, "eci")
    return eclipse.shadow(np.asarray(position, np.float64), m @ (earth * distance),
                          m @ _sun_vector(when))  # fmt: skip


def sunlight(position, when, frame="moon"):
    """The visible share (0 to 1) of the Sun's disc at `position` (m from the Moon's centre):
    0 in the Moon's umbra, over the sphere (no relief)."""
    p = np.asarray(position, np.float64)
    r = float(np.linalg.norm(p))
    v = _sun_vector(when)
    sun = _to(frame, when) @ (v / np.linalg.norm(v))
    radius = math.asin(6.957e8 / float(np.linalg.norm(v)))
    above = math.pi / 2 - math.acos(float(np.clip(p @ sun / r, -1, 1)))  # over the horizontal
    x = (above + math.acos(min(1.0, MOON_RADIUS / r))) / radius
    if x >= 1:
        return 1.0
    return 0.0 if x <= -1 else 0.5 + (x * math.sqrt(1 - x * x) + math.asin(x)) / math.pi


def spherical_to_moon(lat_deg, lon_deg, altitude_m=0.0):
    """The point (m, fixed frame) at a selenographic latitude and longitude (deg, east) and an
    altitude over the sphere of 1737.4 km."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    return (MOON_RADIUS + altitude_m) * np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])  # fmt: skip


def leo_equivalent(altitude_m, body_radius=_earth.EARTH_RADIUS):
    """The altitude over the Moon that sees it as `altitude_m` over the Earth sees the Earth: the
    same share of the radius (420 km -> 114 km), so the same horizon and the same curvature."""
    return altitude_m * MOON_RADIUS / body_radius


@dataclass
class MoonStage(StageFrame):
    """`stage.StageFrame` over the Moon: its "ecef" is the Moon's fixed frame."""

    @classmethod
    def enu(cls, lat_deg, lon_deg, altitude_m):
        return cls(spherical_to_moon(lat_deg, lon_deg, altitude_m),
                   np.asarray(enu_axes(lat_deg, lon_deg), np.float64))  # fmt: skip

    def sun(self, when):
        return self.axes.T @ sun_direction(as_utc(when))

    def sunlight(self, when):
        """In the Moon's shadow and in the Earth's."""
        share = sunlight(self.origin, when) * sun_irradiance(when)
        return share * earth_shadow(self.origin, when)

    @staticmethod
    def from_eci(when):
        return eci_to_moon(when)


def circular_orbit(start, lat, lon, altitude_m, inclination_deg):
    """`stage.circular_orbit` around the Moon: a function of the time from `start` (s) giving the
    position (m) and the inertial velocity (m/s), in the axes of the Moon's fixed frame."""
    return circle(start, spherical_to_moon(lat, lon, altitude_m), lat, lon, inclination_deg,
                  MOON_GM, eci_to_moon)  # fmt: skip


def circle(start, p0, lat, lon, inclination_deg, gm, to_fixed):
    """The circular orbit through `p0` (over lat, lon) at `start` around a body of `gm` whose fixed
    frame is `to_fixed(when)` from ECI."""
    start = as_utc(start)
    r = float(np.linalg.norm(p0))
    east, north, _ = enu_axes(lat, lon).T
    sin_az = np.clip(math.cos(math.radians(inclination_deg)) / math.cos(math.radians(lat)), -1, 1)
    heading = sin_az * east + math.sqrt(1 - sin_az**2) * north
    to_eci = to_fixed(start).T
    r0, v0 = to_eci @ p0, to_eci @ heading
    h = np.cross(r0, v0)
    along = np.cross(h / np.linalg.norm(h), r0)
    n = math.sqrt(gm / r**3)

    def state(t):
        c, s = math.cos(n * t), math.sin(n * t)
        m = to_fixed(start + timedelta(seconds=t))
        return m @ (r0 * c + along * s), m @ ((-r0 * s + along * c) * n)

    return state
