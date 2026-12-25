"""The WGS84 ellipsoid rendered as a sphere in a stretched space, against the ellipsoid itself.

The renderer carries the camera and its rays into a space stretched by a / b along z, cuts
them with the sphere of radius a there (`orbital_worlds._core.ray_sphere`) and reads the
textures at the geodetic latitude `orbital_worlds._core.geodetic` gives for the stretched
point's latitude. This script cuts the same rays with the ellipsoid in ECEF (the quadratic of
x² / a² + y² / a² + z² / b² = 1, in float64), takes that point's geodetic latitude in closed
form (on the surface, tan φ = z / ((1 − e²) p)), and compares: the ground point (the
renderer's, mapped back out of the stretched space) and its latitude.

Cameras: 2000, at random places and altitudes from 200 km to 36 000 km (log-uniform); each
looks at 50 random points of the ellipsoid it sees at least 1° above their horizon.

Claim (docs/model.md, "Geometry"): the ground point within 0.1 mm and its geodetic latitude
within 1e-10°. CPU, seconds; needs PyTorch.

    python validation/geometry.py
"""

import math
import sys
import time

import numpy as np
import torch
from _common import report

from orbital_worlds._core import earth_shape, geodetic, ray_sphere
from orbital_worlds.constants import EARTH_RADIUS, POLAR_RADIUS
from orbital_worlds.frames import geodetic_to_ecef

A, B = EARTH_RADIUS, POLAR_RADIUS
E2 = 1 - (B / A) ** 2
K = A / B  # the stretch


def ellipsoid_hit(origin, d):
    """First crossing of the ellipsoid along origin + t d (float64): the point."""
    w = np.array([1 / A**2, 1 / A**2, 1 / B**2])
    qa = np.sum(w * d * d, 1)
    qb = 2 * np.sum(w * origin * d, 1)
    qc = np.sum(w * origin * origin, 1) - 1
    disc = qb * qb - 4 * qa * qc
    # the smaller root, written without cancellation: t = 2c / (-b + sqrt(disc))
    t = 2 * qc / (-qb + np.sqrt(disc))
    return origin + t[:, None] * d


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261218)
    cams, per = 2000, 50
    origins, dirs = [], []
    while len(origins) < cams * per:
        lat, lon = rng.uniform(-89, 89), rng.uniform(-180, 180)
        alt = math.exp(rng.uniform(math.log(200e3), math.log(36000e3)))
        o = geodetic_to_ecef(lat, lon, alt)
        found = 0
        while found < per:
            # a random ground point, kept if seen >= 1 deg above its horizon
            glat = math.degrees(math.asin(rng.uniform(-1, 1)))
            g = geodetic_to_ecef(glat, rng.uniform(-180, 180))
            up = np.array([g[0] / A**2, g[1] / A**2, g[2] / B**2])
            up /= np.linalg.norm(up)
            d = o - g
            if d @ up / np.linalg.norm(d) < math.sin(math.radians(1.0)):
                continue
            origins.append(o)
            dirs.append(-d / np.linalg.norm(d))
            found += 1
    origin, d = np.array(origins), np.array(dirs)

    truth = ellipsoid_hit(origin, d)
    p = np.hypot(truth[:, 0], truth[:, 1])
    lat_truth = np.degrees(np.arctan2(truth[:, 2], (1 - E2) * p))

    # the renderer's way: into the stretched space, the sphere of radius a, and back
    s = np.array([1.0, 1.0, K])
    o_s = torch.tensor(origin * s, dtype=torch.float64)
    d_s = torch.tensor(d * s, dtype=torch.float64)
    d_s = d_s / torch.linalg.norm(d_s, dim=1, keepdim=True)
    hits, q = [], []
    for c in range(cams):  # one camera (origin) at a time, as the renderer does
        rows = slice(c * per, (c + 1) * per)
        hit, dist = ray_sphere(o_s[c * per], d_s[rows], A)
        hits.append(hit)
        q.append(o_s[c * per] + dist[:, None] * d_s[rows])
    hit, q = torch.cat(hits), torch.cat(q)
    beta = torch.atan2(q[:, 2], torch.hypot(q[:, 0], q[:, 1]))
    with earth_shape(K):
        lat_render = np.degrees(geodetic(beta).numpy())
    point = q.numpy() / s

    miss = int((~hit).sum())
    gap = np.linalg.norm(point - truth, axis=1)
    dlat = np.abs(lat_render - lat_truth)
    n = len(origin)
    seconds = time.time() - t0
    return report(
        "geometry",
        "the ground point within 0.1 mm and its geodetic latitude within 1e-10 deg "
        "(docs/model.md)",
        {
            "rays the sphere misses": (miss, "<=", 0),
            "ground point, worst (m)": (gap.max(), "<=", 1e-4),
            "geodetic latitude, worst (deg)": (dlat.max(), "<=", 1e-10),
        },
        {"rays": n, "cameras": cams, "ground_point_median_m": float(np.median(gap)),
         "ground_point_worst_m": float(gap.max()),
         "latitude_median_deg": float(np.median(dlat)), "latitude_worst_deg": float(dlat.max())},
        seconds,
    )


if __name__ == "__main__":
    sys.exit(main())
