"""Validate the renderer and the physical camera exposure against astronaut photographs.

For ISS photographs of the day of a global product (NASA's Gateway to Astronaut Photography of
Earth): the photo's time, the ISS nadir point and altitude (from the photo's catalogue page) and
its EXIF (camera, focal length, exposure time, f-number, ISO). The camera's pose is unknown: it
is found by matching the photo to an environment map rendered from the ISS position at that
instant (a search over the boresight's azimuth and depression and the roll, coarse on the GPU,
then refined). The view is then rendered with that pose and compared:

- the camera exposure predicted for each pixel, E = L t S / N^2 (L the rendered luminance in
  cd m^-2, t the exposure time, S the ISO, N the f-number), against the photo's linear
  luminance (its sRGB decoded): one camera curve fitted to all photos together. If the
  rendered radiance and the exposure equation hold, every photo falls on that one curve
  whatever its settings; the spread of the photos' offsets from it (in stops) is the check;
- that curve's mid-grey against the standard output sensitivity of CIPA DC-004, after
  ISO 12232 (E = 10 / q for 18 % grey, q = 0.65).

    python examples/validate_iss.py --globe <globe built --at the photos' time> \\
        --photos <folder with the 640 px JPEGs and photos.json> --output <folder>
        [--tiles <tiled product of that instant>] [--supersample N] [--poses poses.json]

--tiles renders the views from a tiled product (~490 m) of the photographs' instant instead of
the global product alone; --supersample N traces N x N rays a pixel; --poses takes a JSON
{photo ID: [yaw, pitch, roll (deg), corr]} and uses those poses instead of searching for them
(validation/iss_poses.json holds the ones validation/iss_exposure.py uses). --only (photo
IDs, comma-separated), --env-width and --memory-fraction as their help says.

photos.json: {"ISS075-E-150525": {"time": "11:17:15", "date": "2026.09.22", "nadir": [lat, lon],
"alt_km": 419, "exif": {"ExposureTime": ..., "FNumber": ..., "ISOSpeedRatings": ...,
"FocalLength": ...}}, ...}. The sensor width (mm) is that of the camera (Nikon Z 9: 35.9).
An optional "ml_centre": [lat, lon] (the catalogue's photo centre estimated by machine
learning) narrows the coarse search to +-12 deg of azimuth and +-8 of depression around the
direction to it, for telephotos whose few degrees the whole-sky grid would miss.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from orbital_worlds import Camera, EarthRenderer, look
from orbital_worlds.frames import enu_axes, geodetic_to_ecef

SENSOR_WIDTH_MM = {"NIKON Z 9": 35.9, "NIKON D5": 35.9, "NIKON D850": 35.9}


def srgb_to_linear(v):
    v = np.asarray(v, np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def rotation(az, dep, roll):
    """Camera axes (x right, y down, z forward) in ENU: the boresight at azimuth `az` (from
    north, clockwise) and depression `dep` below the horizontal, rolled by `roll` (rad)."""
    z = np.array([math.sin(az) * math.cos(dep), math.cos(az) * math.cos(dep), -math.sin(dep)])
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([math.cos(az), -math.sin(az), 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = math.cos(roll), math.sin(roll)
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=1)


def sample_env(env_t, dirs):
    """Bilinear samples (B, H, W) of an equirectangular map (1, 1, He, We) along directions
    (B, H, W, 3) in its axes (frames.latlong_directions layout)."""
    el = torch.asin(torch.clamp(dirs[..., 2], -1, 1))
    az = torch.atan2(dirs[..., 1], dirs[..., 0])
    gx = -az / math.pi  # column j at azimuth pi - 2 pi (j + 0.5) / W
    gy = -el / (math.pi / 2)
    grid = torch.stack([gx, gy], dim=-1)
    b = dirs.shape[0]
    return torch.nn.functional.grid_sample(
        env_t.expand(b, -1, -1, -1), grid, align_corners=False, padding_mode="border"
    )[:, 0]


def ncc(a, b):
    """Normalised cross-correlation of (B, N) against (N,)."""
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean()
    return (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm() + 1e-9)


def _blur(x, sigma):
    """Gaussian blur of (B, H, W) tensors (separable, reflect padding)."""
    r = max(1, int(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    y = torch.nn.functional.pad(x[:, None], (r, r, 0, 0), mode="reflect")
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1))
    y = torch.nn.functional.pad(y, (0, 0, r, r), mode="reflect")
    return torch.nn.functional.conv2d(y, k.view(1, 1, -1, 1))[:, 0]


def find_pose(env, photo_lin, fx, device, prior=None):
    """(az, dep, roll) of the camera that best matches the photo, and the match. `prior`:
    (az, dep) (rad) to search around (+-12 and +-8 deg in steps of 1 deg) instead of the
    whole sky. Two features,
    over the photo's Earth (not space): the colour log(blue / red) (sea, land and cloud apart,
    whatever the haze: it finds the region) and the band-passed log luminance (coasts, rivers,
    rock: it aligns them). A coarse grid on the colour at an eighth of the photo's size, then
    two finer local searches on both at a quarter of it, from the five best distinct seeds."""

    def features(rgb):
        lum = np.maximum(rgb @ look.LUMA, 1e-5)
        return np.log((rgb[..., 2] + 1e-5) / (rgb[..., 0] + 1e-5)), np.log(lum)

    env_colour, env_lum = features(env)
    env_c = torch.as_tensor(env_colour, dtype=torch.float32, device=device)[None, None]
    env_l = torch.as_tensor(env_lum, dtype=torch.float32, device=device)[None, None]
    env_e = torch.as_tensor((env @ look.LUMA > 1e-3).astype(np.float32), device=device)[None, None]

    def setup(scale, sigma):
        small = cv2.resize(photo_lin, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        colour, lum = features(small)
        earth = (small @ look.LUMA > 0.004).astype(np.uint8)  # not space
        mask = torch.as_tensor(cv2.distanceTransform(earth, cv2.DIST_L2, 5) > 2, device=device)
        lum_t = torch.as_tensor(lum, dtype=torch.float32, device=device)[None]
        band = _blur(lum_t - _blur(lum_t, 4 * sigma), 0.5 * sigma)[0]
        colour_t = torch.as_tensor(colour, dtype=torch.float32, device=device)
        colour_band = _blur(colour_t[None] - _blur(colour_t[None], 4 * sigma), 0.5 * sigma)[0]
        earth_soft = _blur(torch.as_tensor(earth, dtype=torch.float32, device=device)[None],
                           sigma)[0].reshape(-1)  # fmt: skip
        horizon = bool(earth.mean() < 0.98)  # the limb in view: it fixes depression and roll
        v, u = np.mgrid[0:h, 0:w]
        f = fx * scale
        cam = np.stack([(u + 0.5 - w / 2) / f, (v + 0.5 - h / 2) / f, np.ones_like(u, float)], -1)
        cam = torch.as_tensor(cam / np.linalg.norm(cam, axis=-1, keepdims=True),
                              dtype=torch.float32, device=device)  # fmt: skip
        return cam, mask, colour_t[mask], band[mask], sigma, colour_band[mask], earth_soft, horizon

    def score(poses, cfg, use_band, final=False):
        cam, mask, colour, band, sigma, colour_band, earth_soft, horizon = cfg
        out = []
        for k in range(0, len(poses), 256):
            rots = torch.as_tensor(np.stack([rotation(*p) for p in poses[k:k + 256]]),
                                   dtype=torch.float32, device=device)  # fmt: skip
            dirs = torch.einsum("bij,hwj->bhwi", rots, cam)
            sc = ncc(sample_env(env_c, dirs)[:, mask], colour)
            if final:  # colour edges (coasts, rivers) and the limb
                cs = sample_env(env_c, dirs)
                cb = _blur(cs - _blur(cs, 4 * sigma), 0.5 * sigma)
                sc = ncc(cb[:, mask], colour_band)
                if horizon:
                    e = _blur(sample_env(env_e, dirs), sigma).reshape(len(rots), -1)
                    sc = 0.5 * (sc + ncc(e, earth_soft))
            elif use_band:
                lum = sample_env(env_l, dirs)
                lb = _blur(lum - _blur(lum, 4 * sigma), 0.5 * sigma)
                sc = 0.5 * (sc + ncc(lb[:, mask], band))
            out.append(sc)
        return torch.cat(out).cpu().numpy()

    d = np.radians
    coarse = setup(0.125, 2.0)
    if prior is None:
        azs, deps = d(np.arange(0, 360, 3)), d(np.arange(12, 91, 3))
    else:
        azs = prior[0] + d(np.arange(-12, 12.5, 1.0))
        deps = np.clip(prior[1] + d(np.arange(-8, 8.5, 1.0)), d(5), d(90))
    grid = np.array(np.meshgrid(azs, deps, d(np.arange(-180, 180, 3)),
                                indexing="ij")).reshape(3, -1).T  # fmt: skip
    s = score(grid, coarse, False)
    order = np.argsort(-s)
    seeds = [grid[order[0]]]
    for i in order[1:5000]:
        if all(np.abs((grid[i] - q + np.pi) % (2 * np.pi) - np.pi).max() > d(6) for q in seeds):
            seeds.append(grid[i])
        if len(seeds) == 5:
            break
    fine = setup(0.25, 1.5)
    finer = setup(0.5, 1.5)
    best, best_s = None, -2.0
    for seed in seeds:  # the region by the colour, then the edges and the limb
        cur = seed
        r = d(np.arange(-6.0, 6.0 + 1e-9, 1.0))
        local = cur[None, :] + np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
        cur = local[int(np.argmax(score(local, fine, False)))]
        for cfg, step in ((fine, 0.5), (finer, 0.125)):
            r = d(np.arange(-8 * step, 8 * step + 1e-9, step))
            local = cur[None, :] + np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
            s_l = score(local, cfg, False, final=True)
            cur = local[int(np.argmax(s_l))]
        if float(np.max(s_l)) > best_s:
            best, best_s = cur, float(np.max(s_l))
    return best, best_s


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--globe", required=True)
    p.add_argument("--tiles", help="a tiled product of the photographs' instant (~490 m): "
                   "the views assembled from it instead of the global product alone")
    p.add_argument("--supersample", type=int, default=1, help="rays a pixel on a side")
    p.add_argument("--photos", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env-width", type=int, default=4096)
    p.add_argument("--memory-fraction", type=float, default=0.6)
    p.add_argument("--only", help="comma-separated photo IDs (default: all)")
    p.add_argument("--poses", type=Path,
                   help="JSON {photo ID: [yaw, pitch, roll (deg), corr]}: use these poses "
                        "instead of searching for them")  # fmt: skip
    a = p.parse_args()
    fixed = json.loads(a.poses.read_text(encoding="utf-8")) if a.poses else {}
    a.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.photos / "photos.json").read_text())
    if a.only:
        meta = {k: v for k, v in meta.items() if k in a.only.split(",")}
    r = EarthRenderer(a.globe, memory_fraction=a.memory_fraction, tiles=a.tiles)
    device = r.device
    k_lum = r.camera_model.k_luminance
    results = {}
    env_cache = {}
    for pid, m in sorted(meta.items()):
        photo = cv2.imread(str(a.photos / f"{pid}.jpg"))[..., ::-1]
        h, w = photo.shape[:2]
        ex = m["exif"]
        t, n, s, f = ex["ExposureTime"], ex["FNumber"], ex["ISOSpeedRatings"], ex["FocalLength"]
        fx = f / SENSOR_WIDTH_MM.get(ex.get("Model", ""), 35.9) * w
        when = f"{m['date'].replace('.', '-')}T{m['time']}Z"
        lat, lon = m["nadir"]
        position = geodetic_to_ecef(lat, lon, m["alt_km"] * 1000.0)
        axes = enu_axes(lat, lon)
        key = (when, lat, lon)
        if key not in env_cache:
            env = r.environment(position, when, axes=axes, width=a.env_width)
            env_cache = {key: env}
        env = env_cache[key]
        prior = None
        if m.get("ml_centre"):  # the direction to the catalogue's photo centre
            target = geodetic_to_ecef(*m["ml_centre"], 0.0) - position
            east, north, up = (target @ axes[:, i] for i in range(3))
            prior = (math.atan2(east, north), math.atan2(-up, math.hypot(east, north)))
        if pid in fixed:
            pose, corr = np.radians(fixed[pid][:3]), float(fixed[pid][3])
        else:
            pose, corr = find_pose(env, srgb_to_linear(photo), fx, device, prior)
        rot_enu = rotation(*pose)
        k = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])
        cam = Camera(position, axes @ rot_enu, k, w, h)
        rad = r.render(cam, when, supersample=a.supersample, night=False)
        lum = look.luminance_cd_m2(rad, k_lum)
        exposure = lum * t * s / n**2  # lux s x q-free camera exposure units
        np.save(a.output / f"{pid}-radiance.npy", rad.astype(np.float16))
        results[pid] = {"pose_deg": np.degrees(pose).round(2).tolist(), "corr": round(corr, 4),
                        "t": t, "N": n, "S": s, "f_mm": f, "when": when}  # fmt: skip
        np.save(a.output / f"{pid}-exposure.npy", exposure.astype(np.float32))
        print(pid, "pose", results[pid]["pose_deg"], "corr", results[pid]["corr"], flush=True)
    (a.output / "poses.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
