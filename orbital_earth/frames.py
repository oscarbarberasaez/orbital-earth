"""Time, reference frames, the Sun and the camera.

Frames:

- ECEF: Earth-centred, Earth-fixed (x through 0 N 0 E, z through the North Pole). The renderer
  works in it. The Earth is the WGS84 ellipsoid: latitudes are geodetic and altitudes are above
  the ellipsoid (`geodetic_to_ecef`), as GPS and orbit tools give them. A spherical Earth of
  the equatorial radius remains available (`spherical_to_ecef`, `EarthRenderer(shape="sphere")`).
- ECI: the J2000 mean equator and equinox (GCRF to the accuracy here). ECI -> ECEF applies
  the IAU 1976 precession (Lieske et al. 1977) and the Earth's rotation by the IAU 1982
  Greenwich mean sidereal time (Aoki et al. 1982); nutation (< 20 arcsec), polar motion and
  UT1 - UTC (< 0.9 s, < 14 arcsec) are neglected: against ERFA's IAU 2006/2000A rotation
  (UT1 = UTC, no polar motion) the rotation is within 0.0042 deg for 1972-2050
  (validation/frames_vs_erfa.py), and UT1 - UTC adds up to 0.004 deg: ~0.01 deg in all, ~1 km
  on the ground from 400 km and much less than a pixel of most cameras that see the whole Earth.

The Sun's direction and distance come from the low-precision formulae of the Astronomical Almanac
(2019, p. C5, which gives them as better than 1' in direction and 0.0003 AU in distance for
1950-2050; the US Naval Observatory's "Computing Approximate Solar Coordinates" uses slightly
different constants): against ERFA (the apparent direction from `epv00`) within 0.011 deg (median
0.002) and 8.5e-5 AU for 1950-2050. The renderer's units are set at 1 AU; the Sun's irradiance on
the date is `sun_irradiance(when)` times that (0.967 in early July to 1.034 in early January).

Cameras use the computer-vision convention: optical axes x right, y down, z forward, pixel
(0, 0) at the top-left corner of the top-left pixel; `K` the 3 x 3 intrinsic matrix.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .constants import EARTH_RADIUS, POLAR_RADIUS

E2 = 1 - (POLAR_RADIUS / EARTH_RADIUS) ** 2  # WGS84 first eccentricity squared

J2000 = 2451545.0


def as_utc(when):
    """A datetime (naive: UTC) or ISO 8601 string as an aware UTC datetime."""
    if isinstance(when, str):
        when = datetime.fromisoformat(when.replace("Z", "+00:00"))
    if when.tzinfo is None:
        return when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def julian_date(when):
    """Julian date of a UTC instant."""
    return as_utc(when).timestamp() / 86400.0 + 2440587.5


def gmst(when):
    """Greenwich mean sidereal time (rad), IAU 1982."""
    t = (julian_date(when) - J2000) / 36525.0
    seconds = (67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t * t
               - 6.2e-6 * t**3)  # fmt: skip
    return math.radians((seconds % 86400) / 240.0)


def _r2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _r3(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def precession(when):
    """IAU 1976 precession matrix: vectors from J2000 to the mean equator of date."""
    t = (julian_date(when) - J2000) / 36525.0
    arcsec = math.pi / (180 * 3600)
    zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t**3) * arcsec
    z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t**3) * arcsec
    theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t**3) * arcsec
    return _r3(-z) @ _r2(theta) @ _r3(-zeta)


def eci_to_ecef(when):
    """Rotation matrix taking ECI (J2000) vectors to ECEF at `when`."""
    return _r3(gmst(when)) @ precession(when)


def sun_direction(when, frame="ecef"):
    """Unit vector to the Sun at `when` in "ecef" or "eci" (J2000)."""
    n = julian_date(when) - J2000
    mean_longitude = math.radians((280.460 + 0.9856474 * n) % 360.0)
    anomaly = math.radians((357.528 + 0.9856003 * n) % 360.0)
    longitude = mean_longitude + math.radians(1.915 * math.sin(anomaly)
                                              + 0.020 * math.sin(2 * anomaly))  # fmt: skip
    obliquity = math.radians(23.439 - 0.0000004 * n)
    of_date = np.array([math.cos(longitude), math.cos(obliquity) * math.sin(longitude),
                        math.sin(obliquity) * math.sin(longitude)])  # fmt: skip
    if frame == "ecef":
        return _r3(gmst(when)) @ of_date
    if frame == "eci":
        return precession(when).T @ of_date
    raise ValueError(f"unknown frame {frame!r}")


def sun_distance(when):
    """The Earth-Sun distance (AU) at `when`: R = 1.00014 - 0.01671 cos g - 0.00014 cos 2g,
    g the Sun's mean anomaly (the Astronomical Almanac's low-precision formula)."""
    n = julian_date(when) - J2000
    anomaly = math.radians((357.528 + 0.9856003 * n) % 360.0)
    return 1.00014 - 0.01671 * math.cos(anomaly) - 0.00014 * math.cos(2 * anomaly)


def sun_irradiance(when):
    """The Sun's irradiance at `when` relative to its value at 1 AU: (1 AU / R)^2."""
    return 1.0 / sun_distance(when) ** 2


def moon_position(when, frame="ecef"):
    """(unit vector to the Moon, distance in m) at `when` in "ecef" or "eci" (J2000), from the
    low-precision formulae of the Astronomical Almanac (2019, p. D22: ~0.3 deg in ecliptic
    longitude, 0.2 Earth radii, ~0.3 %, in distance)."""
    n = julian_date(when) - J2000
    t = n / 36525.0
    d = math.radians
    lon = (218.32 + 481267.881 * t + 6.29 * math.sin(d(135.0 + 477198.87 * t))
           - 1.27 * math.sin(d(259.3 - 413335.36 * t)) + 0.66 * math.sin(d(235.7 + 890534.22 * t))
           + 0.21 * math.sin(d(269.9 + 954397.74 * t)) - 0.19 * math.sin(d(357.5 + 35999.05 * t))
           - 0.11 * math.sin(d(186.5 + 966404.03 * t)))  # fmt: skip
    lat = (5.13 * math.sin(d(93.3 + 483202.02 * t)) + 0.28 * math.sin(d(228.2 + 960400.89 * t))
           - 0.28 * math.sin(d(318.3 + 6003.15 * t)) - 0.17 * math.sin(d(217.6 - 407332.21 * t)))
    parallax = (0.9508 + 0.0518 * math.cos(d(135.0 + 477198.87 * t))
                + 0.0095 * math.cos(d(259.3 - 413335.36 * t))
                + 0.0078 * math.cos(d(235.7 + 890534.22 * t))
                + 0.0028 * math.cos(d(269.9 + 954397.74 * t)))  # fmt: skip
    distance = EARTH_RADIUS / math.sin(d(parallax))
    lon, lat = d(lon), d(lat)
    obliquity = d(23.439 - 0.0000004 * n)
    ecl = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    of_date = np.array([ecl[0], math.cos(obliquity) * ecl[1] - math.sin(obliquity) * ecl[2],
                        math.sin(obliquity) * ecl[1] + math.cos(obliquity) * ecl[2]])  # fmt: skip
    if frame == "ecef":
        return _r3(gmst(when)) @ of_date, distance
    if frame == "eci":
        return precession(when).T @ of_date, distance
    raise ValueError(f"unknown frame {frame!r}")


def moonlight(when):
    """The Moon's irradiance at the Earth relative to the Sun's: 2.5e-6 at full Moon and mean
    distance (a difference of 14.01 magnitudes: Allen 1973 gives V = -12.73 for the Moon at
    opposition, sec. 66, p. 144, and -26.74 for the Sun, sec. 75), dimmed with the phase
    angle alpha (deg) by Allen's law 0.026 alpha + 4e-9 alpha^4 magnitudes and by the distance
    squared."""
    moon, distance = moon_position(when)
    sun = sun_direction(when)
    alpha = math.degrees(math.acos(float(np.clip(-moon @ sun, -1, 1))))  # Sun-Moon-Earth
    magnitude = 0.026 * alpha + 4e-9 * alpha**4
    return 10 ** (-0.4 * (14.01 + magnitude)) * (384_400e3 / distance) ** 2


def spherical_to_ecef(lat_deg, lon_deg, altitude_m=0.0):
    """ECEF point (m) at a geocentric latitude and longitude (deg) and an altitude above the
    renderer's sphere."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    r = EARTH_RADIUS + altitude_m
    return r * np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon),
                         math.sin(lat)])  # fmt: skip


def geodetic_to_ecef(lat_deg, lon_deg, altitude_m=0.0):
    """ECEF point (m) at a WGS84 geodetic latitude and longitude (deg) and an altitude above
    the ellipsoid."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = EARTH_RADIUS / math.sqrt(1 - E2 * math.sin(lat) ** 2)
    return np.array([(n + altitude_m) * math.cos(lat) * math.cos(lon),
                     (n + altitude_m) * math.cos(lat) * math.sin(lon),
                     (n * (1 - E2) + altitude_m) * math.sin(lat)])  # fmt: skip


def ecef_to_geodetic(point, iterations=8):
    """(geodetic latitude, longitude, altitude above WGS84) (deg, deg, m) of an ECEF point."""
    x, y, z = (float(v) for v in point)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - E2))
    h = 0.0
    for _ in range(iterations):
        n = EARTH_RADIUS / math.sqrt(1 - E2 * math.sin(lat) ** 2)
        polar = abs(lat) >= 1.4  # near the poles h from z (cos lat -> 0)
        h = abs(z) / abs(math.sin(lat)) - n * (1 - E2) if polar else p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - E2 * n / (n + h)))
    return math.degrees(lat), math.degrees(math.atan2(y, x)), h


def ecef_to_spherical(point):
    """(latitude, longitude, altitude) (deg, deg, m) of an ECEF point on the renderer's
    sphere."""
    x, y, z = (float(v) for v in point)
    r = math.sqrt(x * x + y * y + z * z)
    return math.degrees(math.asin(z / r)), math.degrees(math.atan2(y, x)), r - EARTH_RADIUS


def enu_axes(lat_deg, lon_deg):
    """ECEF rotation (3 x 3) whose columns are the local East, North and Up at a latitude and
    longitude (deg): the axes of a local East-North-Up scene there. With a geodetic latitude, Up
    is the ellipsoid's normal (the geodetic zenith)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    return np.stack([east, np.cross(up, east), up], axis=1)


def latlong_directions(width):
    """Unit directions (H, W, 3), H = width / 2, of the pixel centres of an equirectangular
    (latitude-longitude) environment map, in its own axes: row 0 at the top (elevation +90 deg,
    +Z), the last row at the bottom (-Z); the centre column looks along +X and the azimuth
    (from +X towards +Y) decreases to the right: column j at pi - 2 pi (j + 0.5) / W, so the
    left edge looks along -X, a quarter of the width along +Y."""
    height = width // 2
    elevation = math.pi / 2 - (np.arange(height) + 0.5) * math.pi / height
    azimuth = math.pi - (np.arange(width) + 0.5) * 2 * math.pi / width
    el, az = np.meshgrid(elevation, azimuth, indexing="ij")
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)


def look_at(position, target, up=None):
    """Camera rotation (3 x 3, optical axes as columns) at `position` looking at `target`, with
    the image's up towards `up` (default: away from the Earth's centre; looking straight down
    or up, towards the north, as a map)."""
    position = np.asarray(position, np.float64)
    z = np.asarray(target, np.float64) - position
    z /= np.linalg.norm(z)
    if up is None:
        up = position / np.linalg.norm(position)
        if np.linalg.norm(np.cross(up, z)) < 1e-9:  # along the vertical: the Earth's axis
            up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.5 else np.array([-1.0, 0.0, 0.0])
    up = np.asarray(up, np.float64)
    y = -up + (up @ z) * z  # image down: away from `up`, square to the view
    if np.linalg.norm(y) < 1e-9:
        raise ValueError("`up` is parallel to the view direction")
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def intrinsics(width, height, horizontal_fov_deg, cx=None, cy=None):
    """Pinhole K of square pixels for a horizontal field of view (deg)."""
    f = width / 2 / math.tan(math.radians(horizontal_fov_deg) / 2)
    cx = width / 2 if cx is None else cx
    cy = height / 2 if cy is None else cy
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


# OpenCV optical axes in a USD camera's axes (USD cameras look along -Z with +Y up)
USD_FROM_OPTICAL = np.diag([1.0, -1.0, -1.0])


@dataclass
class Camera:
    """A pinhole camera: `position` (3,) m and `rotation` (3 x 3, its optical axes x right,
    y down, z forward as columns) in `frame` ("ecef" or "eci"), intrinsics `K`, image size."""

    position: np.ndarray
    rotation: np.ndarray
    K: np.ndarray
    width: int
    height: int
    frame: str = "ecef"

    def __post_init__(self):
        self.position = np.asarray(self.position, np.float64).reshape(3)
        self.rotation = np.asarray(self.rotation, np.float64).reshape(3, 3)
        self.K = np.asarray(self.K, np.float64).reshape(3, 3)
        if self.frame not in ("ecef", "eci"):
            raise ValueError(f"unknown frame {self.frame!r}")

    @classmethod
    def looking_at(cls, position, target, width, height, horizontal_fov_deg, up=None,
                   frame="ecef"):  # fmt: skip
        return cls(position, look_at(position, target, up),
                   intrinsics(width, height, horizontal_fov_deg), width, height, frame)

    @classmethod
    def over(cls, lat_deg, lon_deg, altitude_m, look_lat_deg, look_lon_deg, width, height,
             horizontal_fov_deg, spherical=False):  # fmt: skip
        """A camera above (lat, lon) at an altitude, looking at the ground point (look_lat,
        look_lon), the horizon level (ECEF); looking straight down, the north up, as a map.
        WGS84 geodetic coordinates (`spherical`: on the sphere of the equatorial radius, for
        EarthRenderer(shape="sphere"))."""
        to_ecef = spherical_to_ecef if spherical else geodetic_to_ecef
        position = to_ecef(lat_deg, lon_deg, altitude_m)
        target = to_ecef(look_lat_deg, look_lon_deg)
        up = position / np.linalg.norm(position)
        if not spherical:  # the geodetic zenith
            up = enu_axes(lat_deg, lon_deg)[:, 2]
        view = (target - position) / np.linalg.norm(target - position)
        if np.linalg.norm(np.cross(up, view)) < 1e-9:  # the nadir: no horizon to level
            up = enu_axes(lat_deg, lon_deg)[:, 1]
        return cls.looking_at(position, target, width, height, horizontal_fov_deg, up=up)

    @classmethod
    def from_usd(cls, world_from_camera, K, width, height, world_to_frame=None, frame="ecef"):
        """A camera from a USD (Isaac Sim) camera pose: `world_from_camera` (4 x 4, the camera
        prim's world transform, column-vector convention; transpose a USD row-major matrix),
        and `world_to_frame` (4 x 4) placing the stage's world in `frame` (default identity:
        the stage is in metres in that frame)."""
        m = np.asarray(world_from_camera, np.float64)
        rotation = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)  # without the prim's scale
        position = m[:3, 3]
        if world_to_frame is not None:
            w = np.asarray(world_to_frame, np.float64)
            position = w[:3, :3] @ position + w[:3, 3]
            rotation = w[:3, :3] @ rotation
        return cls(position, rotation @ USD_FROM_OPTICAL, K, width, height, frame)

    def in_ecef(self, when):
        """(position, rotation) in ECEF at `when`."""
        if self.frame == "ecef":
            return self.position, self.rotation
        m = eci_to_ecef(when)
        return m @ self.position, m @ self.rotation
