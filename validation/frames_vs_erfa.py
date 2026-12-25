"""The Sun's direction and distance and the ECI -> ECEF rotation against ERFA (the IAU SOFA
algorithms: `pip install pyerfa`).

- The Sun: `frames.sun_direction(when, "eci")` (the Astronomical Almanac's low-precision
  formula, ecliptic of date, precessed to J2000) against the Earth's heliocentric position of
  `erfa.epv00` (the VSOP2000-based model of SOFA, ~ 5 km), made apparent with the annual
  aberration (`erfa.ab`); `frames.sun_distance` against that position's length. Weekly
  from 1950 to 2050, at a random hour.
- The frames: `frames.eci_to_ecef` (IAU 1976 precession, IAU 1982 GMST) against
  `erfa.c2t06a` (IAU 2006/2000A precession-nutation, the Earth rotation angle), both with UT1
  = UTC and no polar motion, so the difference is the models' (nutation < 20", the frame bias
  and the equation of the equinoxes); UT1 - UTC (< 0.9 s, < 0.004°) and polar motion (< 0.5")
  add to it in use. Weekly from 1972 (UTC with leap seconds) to 2050 (later leap seconds: none
  assumed).

Claims (orbital_worlds/frames.py): the Sun's direction within 0.011° for 1950-2050 and its
distance within 8.5e-5 AU (the Sun's irradiance within 0.02 %); the rotation within 0.0042°
for 1972-2050. Checked: worst ≤ 0.011°, ≤ 1e-4 AU and ≤ 0.005°. CPU, seconds.

    python validation/frames_vs_erfa.py
"""

import math
import sys
import time
from datetime import datetime, timedelta, timezone

import erfa
import numpy as np
from _common import report

from orbital_worlds.frames import eci_to_ecef, sun_direction, sun_distance

C_AU_PER_DAY = 173.1446326846693  # the speed of light (AU / day)


def angle_deg(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


def rotation_angle_deg(r):
    return math.degrees(math.acos(min(1.0, max(-1.0, (np.trace(r) - 1) / 2))))


def tt_jd(when):
    """(jd1, jd2) of TT and of UTC for a UTC datetime."""
    utc1, utc2 = erfa.dtf2d("UTC", when.year, when.month, when.day, when.hour, when.minute,
                            when.second + when.microsecond * 1e-6)  # fmt: skip
    tai1, tai2 = erfa.utctai(utc1, utc2)
    tt1, tt2 = erfa.taitt(tai1, tai2)
    return (tt1, tt2), (utc1, utc2)


def sun_cases(rng):
    start = datetime(1950, 1, 1, tzinfo=timezone.utc)
    sun_err, dist_err = [], []
    for week in range(int(100 * 365.25 / 7)):
        when = start + timedelta(days=7 * week, seconds=float(rng.uniform(0, 86400)))
        (tt1, tt2), _ = tt_jd(when)
        helio, bary = erfa.epv00(tt1, tt2)
        earth_sun = -np.asarray(helio["p"])  # (AU, BCRS axes: J2000 to ~ 0.02")
        r = float(np.linalg.norm(earth_sun))
        v = np.asarray(bary["v"]) / C_AU_PER_DAY
        apparent = erfa.ab(earth_sun / r, v, r, math.sqrt(1 - float(v @ v)))
        sun_err.append(angle_deg(sun_direction(when, "eci"), np.asarray(apparent)))
        dist_err.append(sun_distance(when) - r)
    return np.array(sun_err), np.array(dist_err)


def frame_cases(rng):
    start = datetime(1972, 1, 1, tzinfo=timezone.utc)
    err = []
    for week in range(int(79 * 365.25 / 7)):
        when = start + timedelta(days=7 * week, seconds=float(rng.uniform(0, 86400)))
        (tt1, tt2), (utc1, utc2) = tt_jd(when)
        ref = np.asarray(erfa.c2t06a(tt1, tt2, utc1, utc2, 0.0, 0.0))  # GCRS -> ITRS
        err.append(rotation_angle_deg(eci_to_ecef(when) @ ref.T))
    return np.array(err)


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261218)
    with np.errstate(all="ignore"):
        import warnings

        warnings.filterwarnings("ignore", category=erfa.ErfaWarning)  # "dubious year" (> 2026)
        sun, dist = sun_cases(rng)
        frames = frame_cases(rng)
    return report(
        "frames_vs_erfa",
        "the Sun's direction within 0.011 deg and distance within 8.5e-5 AU for 1950-2050, "
        "the ECI -> ECEF rotation within 0.0042 deg for 1972-2050, of ERFA "
        "(orbital_worlds/frames.py)",
        {"Sun direction, worst (deg)": (sun.max(), "<=", 0.011),
         "Earth-Sun distance, worst (AU)": (np.abs(dist).max(), "<=", 1e-4),
         "ECI -> ECEF rotation, worst (deg)": (frames.max(), "<=", 0.005)},  # fmt: skip
        {"sun_cases": len(sun), "sun_median_deg": float(np.median(sun)),
         "sun_worst_deg": float(sun.max()), "distance_median_abs_au": float(np.median(np.abs(
             dist))), "distance_worst_au": float(np.abs(dist).max()),
         "frame_cases": len(frames), "frame_median_deg": float(np.median(frames)),
         "frame_worst_deg": float(frames.max())},  # fmt: skip
        time.time() - t0,
    )


if __name__ == "__main__":
    sys.exit(main())
