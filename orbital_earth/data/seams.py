"""Seams of a VIIRS daily mosaic (NASA GIBS Corrected Reflectance) from the orbit.

A GIBS daily image joins the day-side passes of one satellite; where two swaths overlap one is
drawn over the other, and where that changes the clouds jump by the ~100 minutes between the
passes (straight seams). From a TLE (SGP4) the sub-satellite track of every ascending (day)
pass of the UTC day is sampled; a grid point is seen by a pass when its great-circle distance
to the track is under half the swath (VIIRS: +-56.06 deg of scan, ~1530 km on the ground). The
pass drawn is the one seeing it nearest its track (the smallest view angle; measured on the
images, the jump across the predicted line peaks there); the seams are where that changes.
Requires the `data` extra (sgp4, scipy).
"""

import functools
import math
from datetime import datetime, timedelta, timezone

import numpy as np

EARTH_RADIUS_KM = 6371.0
HALF_SWATH_KM = 1530.0
VIIRS_ALTITUDE_KM = 830.0  # Suomi NPP, NOAA-20 and NOAA-21 (~824-834 km)


def gmst(when):
    """Greenwich mean sidereal angle (rad), IAU 1982."""
    jd = when.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    seconds = (67310.54841 + (876600 * 3600 + 8640184.812866) * t + 0.093104 * t * t
               - 6.2e-6 * t**3)  # fmt: skip
    return math.radians((seconds % 86400) / 240.0)


def day_seam(day, when, pass_hour=13.5):
    """Where another day's mosaic should take over, for a render at UTC `when` of the VIIRS
    `day` (ISO): (that day, ISO; the longitude of the seam; "east" or "west", the side taken
    from it), or None.

    A day's mosaic (GIBS joins its days at the antimeridian) holds at each longitude L the pass
    of the afternoon (`pass_hour` local, 13:30 for the VIIRS) of that local date, at
    pass_hour - L / 15 h UTC: from 1:30 UTC at +180 to 1:30 UTC of the next day at -180, a jump
    of a day at the antimeridian. The pass nearest the render is within 12 h of it everywhere
    if the next day's mosaic is taken east of 15 (pass_hour + 12 - T) deg (T the hours of
    `when` from the start of `day`; for a render after the day's passes over 180 deg) or the
    previous day's west of 15 (pass_hour - 12 - T) deg (before them). The jump then lies where
    the local time is pass_hour - 12 (1:30): on the night side of the render."""
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    hours = (when - start).total_seconds() / 3600.0
    if hours > pass_hour:
        lon, other, side = 15.0 * (pass_hour + 12.0 - hours), start + timedelta(days=1), "east"
    elif hours < pass_hour:
        lon, other, side = 15.0 * (pass_hour - 12.0 - hours), start - timedelta(days=1), "west"
    else:
        return None
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"{when} is more than a day from the passes of {day}: use another day")
    return other.date().isoformat(), lon, side


def passes(tle, day, step_s=2.0):
    """Ascending passes of `tle` (two lines) of the `day`'s mosaic: a list of (times (N,) in
    seconds from 00:00 UTC of the day, unit vectors (N, 3) of the sub-satellite point,
    Earth-fixed). GIBS joins its days at the antimeridian: a mosaic holds at each longitude the
    pass of that local date, so the passes are sampled from 3 h before the UTC day to 3 h after
    it and kept where the sub-satellite point's mean solar time is of the day (west of ~157 W
    the afternoon passes of the local day are early the next UTC day)."""
    from sgp4.api import Satrec, jday

    sat = Satrec.twoline2rv(*tle)
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    secs = np.arange(-3 * 3600.0, 27 * 3600.0 + step_s, step_s)
    units, z_rate = [], []
    for s in secs:
        when = start + timedelta(seconds=float(s))
        jd, fr = jday(when.year, when.month, when.day, when.hour, when.minute,
                      when.second + when.microsecond * 1e-6)  # fmt: skip
        err, r, v = sat.sgp4(jd, fr)
        if err:
            raise RuntimeError(f"sgp4 error {err} at {when}")
        th = gmst(when)
        c, s_ = math.cos(th), math.sin(th)
        x, y, z = c * r[0] + s_ * r[1], -s_ * r[0] + c * r[1], r[2]  # TEME -> Earth-fixed
        n = math.sqrt(x * x + y * y + z * z)
        units.append((x / n, y / n, z / n))
        z_rate.append(v[2])
    units = np.array(units)
    local_h = secs / 3600.0 + np.degrees(np.arctan2(units[:, 1], units[:, 0])) / 15.0
    ascending = (np.array(z_rate) > 0) & (local_h >= 0.0) & (local_h < 24.0)
    out, i = [], 0
    while i < len(secs):
        if not ascending[i]:
            i += 1
            continue
        j = i
        while j < len(secs) and ascending[j]:
            j += 1
        if j - i > 10:
            out.append((secs[i:j], units[i:j]))
        i = j
    return out


def drawn_pass(lat, lon, tracks, sub_point=False):
    """Index (-1: none) and time of the pass drawn at grid points (lat, lon in deg, any shape):
    of the passes that see them, the nearest to their track; with `sub_point`, also the unit
    vector of the satellite's sub-point when it saw them (..., 3; NaN where none)."""
    from scipy.spatial import cKDTree

    la, lo = np.radians(lat).ravel(), np.radians(lon).ravel()
    pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
    limit = 2 * math.sin(HALF_SWATH_KM / EARTH_RADIUS_KM / 2)  # chord of half the swath
    best = np.full(len(pts), -1)
    best_t = np.full(len(pts), np.nan)
    best_d = np.full(len(pts), np.inf)
    best_u = np.full((len(pts), 3), np.nan)
    for k, (times, units) in enumerate(tracks):
        tree = cKDTree(units)
        d, idx = tree.query(pts, distance_upper_bound=limit)
        seen = np.isfinite(d) & (idx > 0) & (idx < len(units) - 1)  # not past the pass's end
        t = np.where(seen, times[np.minimum(idx, len(times) - 1)], np.nan)
        better = seen & (d < best_d)
        best = np.where(better, k, best)
        best_t = np.where(better, t, best_t)
        best_d = np.where(better, d, best_d)
        if sub_point:
            best_u[better] = units[idx[better]]
    if sub_point:
        return (best.reshape(np.shape(lat)), best_t.reshape(np.shape(lat)),
                best_u.reshape(np.shape(lat) + (3,)))  # fmt: skip
    return best.reshape(np.shape(lat)), best_t.reshape(np.shape(lat))


def seam_distance(label, deg):
    """Distance (km) from each grid point to the nearest change of `label` (a grid of `deg`
    degrees; the east-west size of a cell taken as the north-south one)."""
    import cv2

    edge = np.zeros(label.shape, bool)
    edge[:, 1:] |= label[:, 1:] != label[:, :-1]
    edge[1:, :] |= label[1:, :] != label[:-1, :]
    dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
    # no seam at all: the transform's "infinite" distance, made finite (it was resized to NaN)
    return np.minimum(dist, 1e6) * math.radians(deg) * EARTH_RADIUS_KM


@functools.lru_cache(maxsize=16)
def _drawn_grid(tle, day, lat_max, lon_min, height_deg, width_deg, coarse):
    """drawn_pass (with the sub-points) on a coarse grid of a box, shared by `seam_km_grid` and
    `glint_tilt_grid` (one tracking of the passes per satellite and day)."""
    coarse = max(coarse, math.sqrt(height_deg * width_deg / 2e6))
    tracks = passes(tle, day, step_s=4.0)
    n_lat = max(2, round(height_deg / coarse))
    n_lon = max(2, round(width_deg / coarse))
    lat = lat_max - (np.arange(n_lat) + 0.5) * height_deg / n_lat
    lon = lon_min + (np.arange(n_lon) + 0.5) * width_deg / n_lon
    lon_g, lat_g = np.meshgrid(lon, lat)
    label, t, sub = drawn_pass(lat_g, lon_g, tracks, sub_point=True)
    return lat_g, lon_g, label, t, sub, height_deg / n_lat


def seam_km_grid(tle, day, lat_max, lon_min, height, width, deg, coarse=0.05):
    """Distance (km) to the nearest seam of the daily mosaic of the satellite of `tle` on a patch
    grid (rows from `lat_max` down, columns from `lon_min`, `deg` per pixel), computed on a
    `coarse` grid (made coarser for a large box: at most ~2 million points) and resized."""
    import cv2

    _, _, label, _, _, step = _drawn_grid(tuple(tle), day, lat_max, lon_min, height * deg,
                                          width * deg, coarse)  # fmt: skip
    dist = seam_distance(label, step).astype(np.float32)
    return cv2.resize(dist, (width, height), interpolation=cv2.INTER_LINEAR)


def glint_tilt_grid(tle, day, lat_max, lon_min, height, width, deg, coarse=0.05):
    """The tilt (deg) of the sea facet that would mirror the Sun into the satellite of `tle`
    when the pass drawn in its daily mosaic saw each point of a patch grid (as `seam_km_grid`):
    the sun glint's angle. A smooth sea mirrors the Sun at tilt 0; wind-roughened, its glint
    fades as exp(-tan^2(tilt) / sigma^2), sigma^2 = 0.003 + 0.00512 wind (Cox and Munk 1954):
    beyond ~30 deg there is none. 90 where no pass saw the point or the Sun was down."""
    import cv2

    from ..frames import sun_direction

    lat_g, lon_g, _, t, sub, _ = _drawn_grid(tuple(tle), day, lat_max, lon_min, height * deg,
                                             width * deg, coarse)  # fmt: skip
    la, lo = np.radians(lat_g), np.radians(lon_g)
    p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    sun = np.full(p.shape, np.nan)
    minutes = np.round(t / 60.0)
    for m in np.unique(minutes[np.isfinite(minutes)]):
        sun[minutes == m] = sun_direction(start + timedelta(minutes=float(m)))
    r = (EARTH_RADIUS_KM + VIIRS_ALTITUDE_KM) / EARTH_RADIUS_KM
    view = r * sub - p
    view /= np.linalg.norm(view, axis=-1, keepdims=True)
    half = view + sun
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    tilt = np.degrees(np.arccos(np.clip((half * p).sum(-1), -1.0, 1.0)))
    tilt = np.where(np.isfinite(tilt) & ((sun * p).sum(-1) > 0), tilt, 90.0).astype(np.float32)
    return cv2.resize(tilt, (width, height), interpolation=cv2.INTER_LINEAR)
