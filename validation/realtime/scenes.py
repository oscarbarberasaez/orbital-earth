"""The views and clips of the realtime comparison: what each one stresses and its inputs.

Stills (1920 x 1080): twelve views, each rendered with the global product and, the low-orbit
ones, also with the tiled product. Clips: a camera on the circular orbit of
examples/render_orbit.py (420 km, 50 deg, looking ahead 32 deg below the horizontal, 24 mm),
60 frames at the real speed (1 / 30 s of orbit per frame) over the day, the terminator and the
night, plus a fast clip (1 s of orbit per frame) that crosses a change of the tiled patch.

Everything here is geometry: the cameras and instants are written to the manifest
(`refs.camera_to_json`), so a candidate is called with exactly the reference's inputs.
"""

import math
from datetime import timedelta

import numpy as np

from orbital_worlds import Camera
from orbital_worlds.frames import (
    as_utc,
    ecef_to_geodetic,
    eci_to_ecef,
    geodetic_to_ecef,
    sun_direction,
)

WIDTH, HEIGHT = 1920, 1080
LENS_50MM = 39.6  # horizontal field of view (deg) of a 50 mm lens on full frame
LENS_24MM = 73.7
LEO_M = 420e3
DAY = "2026-09-22T22:30:00Z"  # the products are meant for 22:20Z; local noon near 159 W
NIGHT = "2026-09-22T10:30:00Z"  # the benchmark's night: Hawaii at local midnight, the Moon up
GREENLAND_DAY = "2026-09-22T14:40:00Z"  # local noon over Greenland

# the orbit of examples/render_orbit.py (its defaults)
MU = 3.986004418e14  # m^3 s^-2
EQUATORIAL_RADIUS = 6378137.0
ORBIT = {"start": "2026-09-22T21:34:00Z", "altitude_m": 420e3, "inclination_deg": 50.0,
         "node_lon_deg": -150.0, "pitch_deg": 32.0, "hfov_deg": LENS_24MM}  # fmt: skip


def glint_point(position, when, search_deg=40.0, step_deg=0.05):
    """(lat, lon) (geodetic, deg) of the Sun's specular point on the sphere seen from `position`
    (ECEF, m) at `when`: the ground point whose normal bisects the directions to the camera and
    to the Sun (a coarse-to-fine grid search around the sub-camera point)."""
    sun = sun_direction(when, "ecef")
    lat0, lon0, _ = ecef_to_geodetic(position)
    best, span, step = (lat0, lon0), search_deg, 1.0
    while step >= step_deg:
        lat = np.arange(best[0] - span, best[0] + span + step / 2, step)
        lon = np.arange(best[1] - span, best[1] + span + step / 2, step)
        la, lo = np.meshgrid(np.radians(np.clip(lat, -89.9, 89.9)), np.radians(lon), indexing="ij")
        n = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
        p = n * EQUATORIAL_RADIUS
        v = position - p
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        h = v + sun
        h /= np.linalg.norm(h, axis=-1, keepdims=True)
        score = (h * n).sum(-1)
        score[(v * n).sum(-1) <= 0] = -2.0  # the camera below the horizon there
        i, j = np.unravel_index(np.argmax(score), score.shape)
        best = (float(np.clip(lat[i], -89.9, 89.9)), float(lon[j]))
        span, step = 2 * step, step / 5
    return best


def _over(lat, lon, alt, look_lat, look_lon, hfov):
    return Camera.over(lat, lon, alt, look_lat, look_lon, WIDTH, HEIGHT, hfov)


def _glint_camera():
    position = geodetic_to_ecef(15.0, -159.0, LEO_M)
    lat, lon = glint_point(position, DAY)
    return _over(15.0, -159.0, LEO_M, lat, lon, LENS_50MM)


def _geo_camera():
    """A geostationary-like camera over the sub-solar longitude, the whole disc in the frame."""
    position = geodetic_to_ecef(0.0, -159.0, 35_786e3)
    return Camera.looking_at(position, np.zeros(3), WIDTH, HEIGHT, 36.0,
                             up=np.array([0.0, 0.0, 1.0]))  # fmt: skip


# id -> (description, what it stresses, camera factory, UTC, rendered also with the tiled product)
STILLS = {
    "nadir_ocean": ("50 mm straight down from 420 km over the ocean north-east of Hawaii, with "
                    "clouds", "cloud texture and edges at full resolution, ocean",
                    lambda: _over(27.0, -152.0, LEO_M, 26.98, -152.0, LENS_50MM), DAY, True),
    "oblique_hawaii": ("50 mm from 420 km towards Hawaii and the horizon (the benchmark's "
                       "oblique)", "land, relief, haze growing with distance",
                       lambda: _over(23.0, -160.0, LEO_M, 19.5, -155.5, LENS_50MM), DAY, True),
    "limb_day": ("24 mm along the day horizon (the benchmark's limb)",
                 "the limb's blue layers, clouds at grazing angles, stair-steps at the limb",
                 lambda: _over(23.0, -160.0, LEO_M, 5.0, -140.0, LENS_24MM), DAY, True),
    "sun_glint": ("50 mm from 420 km centred on the Sun's specular point on the ocean",
                  "the glint's highlight, glare of the look, ocean roughness",
                  _glint_camera, DAY, True),
    "terminator_dusk": ("50 mm from 420 km over the Andes towards the evening terminator",
                        "Sun a few degrees high: long shadows, reddened light, the terminator",
                        lambda: _over(0.0, -80.0, LEO_M, -1.0, -71.0, LENS_50MM), DAY, True),
    "limb_twilight": ("24 mm towards the western horizon from the night side, the Sun ~1 deg "
                      "below the camera's horizon", "the twilight limb's orange and blue bands",
                      lambda: _over(0.0, -47.5, LEO_M, 0.0, -66.0, LENS_24MM), DAY, True),
    "night_lights": ("50 mm from 420 km over northern India at 04:00 local, no Moon",
                     "city lights, airglow, a dark exposure",
                     lambda: _over(26.0, 76.0, LEO_M, 24.0, 80.0, LENS_50MM), DAY, True),
    "night_moon": ("the benchmark's night: the oblique view of Hawaii at local midnight, the "
                   "Moon up", "the moonlit second pass, clouds by moonlight, lights",
                   lambda: _over(23.0, -160.0, LEO_M, 19.5, -155.5, LENS_50MM), NIGHT, True),
    "airglow_limb": ("50 mm along the night horizon over the Indian Ocean, no Moon",
                     "the airglow's thin green layer and red glow above the limb",
                     lambda: _over(-10.0, 75.0, LEO_M, -27.0, 81.0, LENS_50MM), DAY, True),
    "polar_ice": ("50 mm from 420 km over west Greenland's coast at local noon",
                  "the ice sheet's edge, fjords, sea, a low Sun at high latitude",
                  lambda: _over(67.0, -50.0, LEO_M, 69.5, -52.0, LENS_50MM), GREENLAND_DAY,
                  True),
    "far_3000km": ("the README's quick start: the Pacific from 3000 km, 50 deg wide",
                   "a high view: the global product's texel, the whole limb",
                   lambda: Camera.over(30.0, -165.0, 3000e3, 15.0, -140.0, WIDTH, HEIGHT, 50.0),
                   DAY, False),
    "geo_full_disc": ("the whole disc from geostationary altitude over the sub-solar longitude",
                      "minification: many texels per pixel, the thin limb",
                      _geo_camera, DAY, False),
}


# --- the orbit of examples/render_orbit.py --------------------------------------------------------


def orbit_state(t, a, inclination, raan, u0=0.0):
    """ECI position and velocity (m, m/s) at t seconds on the circular orbit (as
    examples/render_orbit.py)."""
    n = math.sqrt(MU / a**3)
    u = u0 + n * t
    ci, si, co, so = math.cos(inclination), math.sin(inclination), math.cos(raan), math.sin(raan)
    p = np.array([co * math.cos(u) - so * math.sin(u) * ci,
                  so * math.cos(u) + co * math.sin(u) * ci,
                  math.sin(u) * si])  # fmt: skip
    q = np.array([-co * math.sin(u) - so * math.cos(u) * ci,
                  -so * math.sin(u) + co * math.cos(u) * ci,
                  math.cos(u) * si])  # fmt: skip
    return a * p, a * n * q


def orbit_camera(position, velocity, pitch, width, height, hfov):
    """A camera (ECI) at `position` looking along `velocity` pitched down by `pitch` (rad), as
    examples/render_orbit.py."""
    up = position / np.linalg.norm(position)
    ahead = velocity - (velocity @ up) * up
    ahead /= np.linalg.norm(ahead)
    z = math.cos(pitch) * ahead - math.sin(pitch) * up
    down = -(up - (up @ z) * z)
    down /= np.linalg.norm(down)
    x = np.cross(down, z)
    f = width / 2 / math.tan(math.radians(hfov) / 2)
    k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    return Camera(position, np.stack([x, down, z], axis=1), k, width, height, frame="eci")


def orbit_frames(offset_s, step_s, frames, orbit=ORBIT, width=WIDTH, height=HEIGHT):
    """[(camera, utc datetime)] of `frames` frames every `step_s` s of the orbit from `offset_s`
    after its ascending node."""
    start = as_utc(orbit["start"])
    radius = EQUATORIAL_RADIUS + orbit["altitude_m"]
    lon = math.radians(orbit["node_lon_deg"])
    node = eci_to_ecef(start).T @ np.array([math.cos(lon), math.sin(lon), 0.0])
    raan = math.atan2(node[1], node[0])
    inclination = math.radians(orbit["inclination_deg"])
    out = []
    for i in range(frames):
        t = offset_s + i * step_s
        pos, vel = orbit_state(t, radius, inclination, raan)
        cam = orbit_camera(pos, vel, math.radians(orbit["pitch_deg"]), width, height,
                           orbit["hfov_deg"])  # fmt: skip
        out.append((cam, start + timedelta(seconds=t)))
    return out


# id -> (description, what it stresses, offset_s, step_s, frames); the offsets were chosen with
# a scouting script (the Sun's cosine at the image centre, a patch change inside
# the fast clip)
SEQUENCES = {
    "day": ("real speed over the sunlit Pacific with clouds", "boiling clouds, the limb's "
            "stair-steps while moving, cloud edges", 330.0, 1 / 30, 60),
    "terminator": ("real speed across the evening terminator", "long shadows and the "
                   "terminator moving, the twilight limb", 1310.0, 1 / 30, 60),
    "night": ("real speed over the night side", "lights, airglow and moonlit clouds moving; "
              "flicker in a dark exposure", 1980.0, 1 / 30, 60),
    "fast_patch": ("1 s of orbit per frame across a change of the tiled patch",
                   "pops when the tiled patch changes, larger motion per frame",
                   600.0, 1.0, 60),
}
SEQUENCE_PREFETCH = 8  # frames ahead whose tiled patch is assembled meanwhile (render_orbit)

