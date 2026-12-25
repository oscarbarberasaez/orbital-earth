"""The warp backend in its exact tier with PyTorch's jitter (`FastRenderer(jitter="exact")`,
`EarthRenderer(backend="warp", jitter="exact")`) against the PyTorch renderer it reproduces.

Global product (texture_bits 16, the global layer at full resolution), 1920 x 1080:

- the benchmark's four views (nadir, oblique, limb by day; the oblique at night, Moon up), the
  oblique at dawn (the terminator) and the limb at night, with the night terms;
- the night view supersampled 2 x 2, the oblique supersampled 3 x 3 over rows 400-640, the
  oblique at scale 0.5 and with 1 M rays per call;
- environment maps from the oblique camera's position: 512 wide by day and by night, 2048 by
  day.

Tiled product, along the orbit of examples/render_orbit.py (420 km, 50 deg, 1800 frames an
orbit, 24 mm pitched 32 deg down): frame 300 by day, frame 440 reached through a prefetched
patch (sitting at frame 300 first: the kernel must read the swapped patch), frame 900 at night.

Per pixel, the relative error is the largest over the channels of |warp - torch| over the
pixel's largest reference channel (floored at 1e-6 of the image's maximum); its 99th percentile
per image is the figure.

Also the hash jitter (the warp backend's default), on the oblique view and on tiled frame 300:
bit-identical whatever the chunk, the split into rows and the call, and its difference from
PyTorch (another realisation of the same dither) beside the exact jitter's.

Claim (README, "Backends and quality tiers"; orbital_worlds/render.py, EarthRenderer): with
jitter="exact" the same image up to rounding, relative p99 < 1e-3. Measured when the kernel
was written: p99 2.1-2.8e-4 on the global product, 6.1e-4 on the tiled one. Needs a CUDA GPU
and warp-lang; ~3 min on an RTX 5080 (longer the first time, while the
kernels compile).

    python validation/exact_vs_torch.py [--globe <globe>] [--tiles <tiles>]

(--globe and --tiles default to $ORBITAL_WORLDS_GLOBE and $ORBITAL_WORLDS_TILES.)
"""

import argparse
import gc
import math
import os
import sys
import time
from datetime import timedelta

import numpy as np
import torch
from _common import report

from orbital_worlds import Camera, EarthRenderer
from orbital_worlds.frames import as_utc, eci_to_ecef

DAY = "2026-09-22T22:30:00Z"
NIGHT = "2026-09-22T10:30:00Z"
DAWN = "2026-09-22T16:30:00Z"
WIDTH, HEIGHT = 1920, 1080
P99_LIMIT = 1e-3

# the orbit of examples/render_orbit.py (its defaults)
MU = 3.986004418e14
EQUATORIAL_RADIUS = 6378137.0
ORBIT_START = "2026-09-22T21:34:00Z"
ORBIT_RADIUS = EQUATORIAL_RADIUS + 420e3


def benchmark_cameras():
    """The views of examples/benchmark.py and two more: (camera, when)."""
    def over(lat, lon, look_lat, look_lon, hfov):
        return Camera.over(lat, lon, 420e3, look_lat, look_lon, WIDTH, HEIGHT, hfov)

    oblique = over(23.0, -160.0, 19.5, -155.5, 39.6)
    limb = over(23.0, -160.0, 5.0, -140.0, 73.7)
    return {"nadir": (over(21.0, -157.0, 20.98, -157.0, 39.6), DAY), "oblique": (oblique, DAY),
            "limb": (limb, DAY), "night": (oblique, NIGHT), "terminator": (oblique, DAWN),
            "night_limb": (limb, NIGHT)}  # fmt: skip


def orbit_view(i):
    """(camera, when) of frame i of examples/render_orbit.py's default orbit."""
    start = as_utc(ORBIT_START)
    period = 2 * math.pi * math.sqrt(ORBIT_RADIUS**3 / MU)
    t = i * period / 1800
    lon = math.radians(-150.0)
    node = eci_to_ecef(start).T @ np.array([math.cos(lon), math.sin(lon), 0.0])
    raan, inc = math.atan2(node[1], node[0]), math.radians(50.0)
    n = math.sqrt(MU / ORBIT_RADIUS**3)
    u = n * t
    ci, si, co, so = math.cos(inc), math.sin(inc), math.cos(raan), math.sin(raan)
    p = np.array([co * math.cos(u) - so * math.sin(u) * ci,
                  so * math.cos(u) + co * math.sin(u) * ci, math.sin(u) * si])  # fmt: skip
    q = np.array([-co * math.sin(u) - so * math.cos(u) * ci,
                  -so * math.sin(u) + co * math.cos(u) * ci, math.cos(u) * si])  # fmt: skip
    position, velocity = ORBIT_RADIUS * p, ORBIT_RADIUS * n * q
    up = position / np.linalg.norm(position)
    ahead = velocity - (velocity @ up) * up
    ahead /= np.linalg.norm(ahead)
    pitch = math.radians(32.0)
    z = math.cos(pitch) * ahead - math.sin(pitch) * up
    down = -(up - (up @ z) * z)
    down /= np.linalg.norm(down)
    f = WIDTH / 2 / math.tan(math.radians(73.7) / 2)
    k = np.array([[f, 0, WIDTH / 2], [0, f, HEIGHT / 2], [0, 0, 1.0]])
    camera = Camera(position, np.stack([np.cross(down, z), down, z], axis=1), k, WIDTH, HEIGHT,
                    frame="eci")  # fmt: skip
    return camera, start + timedelta(seconds=t)


def errors(fast, ref):
    """The relative error's statistics (see the module) of two linear radiances (..., 3)."""
    fast, ref = np.asarray(fast, np.float64), np.asarray(ref, np.float64)
    diff = np.abs(fast - ref).max(axis=-1)
    scale = np.abs(ref).max(axis=-1)
    rel = (diff / np.maximum(scale, 1e-6 * ref.max())).reshape(-1)
    q = np.percentile(rel, [50, 99, 99.9])
    return {"median": float(q[0]), "p99": float(q[1]), "p999": float(q[2]),
            "max": float(rel.max()), "frac_gt_1e-3": float((rel > 1e-3).mean()),
            "frac_gt_1e-2": float((rel > 1e-2).mean()),
            "nan_fast": int(np.isnan(fast).any(axis=-1).sum()),
            "nan_ref": int(np.isnan(ref).any(axis=-1).sum())}  # fmt: skip


def compare(results, name, fast, ref, method, *args, **kwargs):
    """`method` of the warp renderer `fast` and of the PyTorch one `ref`, called with the same
    arguments: the error's statistics into results[name]."""
    t = time.time()
    fast = getattr(fast, method)(*args, **kwargs)
    t_fast = time.time() - t
    t = time.time()
    ref = getattr(ref, method)(*args, **kwargs)
    t_ref = time.time() - t
    assert np.shape(fast) == np.shape(ref), (np.shape(fast), np.shape(ref))
    e = errors(fast, ref)
    e.update({"t_warp_s": round(t_fast, 3), "t_torch_s": round(t_ref, 3)})
    results[name] = e
    print(f"  {name}: p99 {e['p99']:.3g}, median {e['median']:.3g}, max {e['max']:.3g}",
          flush=True)  # fmt: skip


def hash_jitter(r, camera, when):
    """The hash jitter's determinism and its difference from PyTorch's (see the module)."""
    from orbital_worlds.fast import FastRenderer

    h = FastRenderer(r, jitter="hash")
    x = FastRenderer(r, jitter="exact")
    full = h.render(camera, when)
    mid = camera.height // 2 + 37
    parts = np.concatenate([h.render(camera, when, rows=(0, mid)),
                            h.render(camera, when, rows=(mid, camera.height))])  # fmt: skip
    ss = h.render(camera, when, supersample=2)
    out = {"repeat_equal": bool(np.array_equal(full, h.render(camera, when))),
           "chunk_1M_equal": bool(np.array_equal(full, h.render(camera, when, chunk=1 << 20))),
           "rows_split_equal": bool(np.array_equal(full, parts)),
           "ss2_chunk_equal": bool(np.array_equal(ss, h.render(camera, when, supersample=2,
                                                               chunk=1 << 19)))}  # fmt: skip
    ref = r.render(camera, when)
    exact = x.render(camera, when)
    keep = ("median", "p99", "p999", "max", "frac_gt_1e-3")
    out["hash_vs_torch"] = {k: v for k, v in errors(full, ref).items() if k in keep}
    out["exact_vs_torch"] = {k: v for k, v in errors(exact, ref).items() if k in keep}
    out["mean_hash_minus_torch"] = float((full.astype(np.float64) - ref).mean() / ref.mean())
    out["mean_exact_minus_torch"] = float((exact.astype(np.float64) - ref).mean() / ref.mean())
    print(f"  hash jitter: {out}", flush=True)
    return out


def run_global(globe):
    from orbital_worlds.fast import FastRenderer

    t0 = time.time()
    r = EarthRenderer(globe, texture_bits=16, globe_reduce=1)
    f = FastRenderer(r, jitter="exact")
    print(f"global product loaded ({time.time() - t0:.0f} s)", flush=True)
    cams, res = benchmark_cameras(), {}
    for name, (cam, when) in cams.items():
        compare(res, name, f, r, "render", cam, when)
    compare(res, "night_ss2", f, r, "render", *cams["night"], supersample=2)
    cam, when = cams["oblique"]
    compare(res, "oblique_ss3_rows", f, r, "render", cam, when, supersample=3, rows=(400, 640))
    compare(res, "oblique_scale05", f, r, "render", cam, when, scale=0.5)
    compare(res, "oblique_chunk1M", f, r, "render", cam, when, chunk=1_000_000)
    position = cam.in_ecef(DAY)[0]
    axes = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for width, when in ((512, DAY), (512, NIGHT), (2048, DAY)):
        compare(res, f"env{width}_{'day' if when == DAY else 'night'}", f, r, "environment",
                position, when, axes=axes, width=width)
    jitter = hash_jitter(r, *cams["oblique"])
    return res, jitter


def run_tiled(globe, tiles):
    from orbital_worlds.fast import FastRenderer

    t0 = time.time()
    # tiled_px fixed: chosen from the free memory, the patch's box would follow the load
    r = EarthRenderer(globe, tiles=tiles, texture_bits=16, globe_reduce=1, tiled_px=4096)
    f = FastRenderer(r, jitter="exact")
    print(f"tiled product loaded ({time.time() - t0:.0f} s)", flush=True)
    res = {}
    # frame, night terms, the frame sat at before prefetching this one's patch
    for name, i, night, before in (("day", 300, False, None), ("swap", 440, True, 300),
                                   ("night", 900, True, None)):  # fmt: skip
        if before is not None:
            c0, w0 = orbit_view(before)
            r.render(c0, w0, night=night)
            r.prefetch(*orbit_view(i))
        cam, when = orbit_view(i)
        box0 = r.tiled_box
        compare(res, name, f, r, "render", cam, when, night=night)
        res[name].update({"frame": i, "box_before": box0, "box_after": r.tiled_box})
    jitter = hash_jitter(r, *orbit_view(300))
    return res, jitter


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--globe", default=os.environ.get("ORBITAL_WORLDS_GLOBE"))
    p.add_argument("--tiles", default=os.environ.get("ORBITAL_WORLDS_TILES"))
    a = p.parse_args()
    if not a.globe or not a.tiles:
        p.error("--globe and --tiles (or $ORBITAL_WORLDS_GLOBE and $ORBITAL_WORLDS_TILES)")
    t0 = time.time()
    glob_res, glob_jitter = run_global(a.globe)
    gc.collect()  # the global renderer's GPU memory back, for the tiled one's memory plan
    torch.cuda.empty_cache()
    tiled_res, tiled_jitter = run_tiled(a.globe, a.tiles)
    checks = {}
    for prefix, res in (("global", glob_res), ("tiled", tiled_res)):
        for name, e in res.items():
            checks[f"{prefix} {name}: p99"] = (e["p99"], "<=", P99_LIMIT)
            checks[f"{prefix} {name}: NaN pixels"] = (e["nan_fast"], "<=", 0)
    for prefix, j in (("global oblique", glob_jitter), ("tiled day", tiled_jitter)):
        for key in ("repeat_equal", "chunk_1M_equal", "rows_split_equal", "ss2_chunk_equal"):
            checks[f"hash jitter, {prefix}: {key}"] = (float(j[key]), ">=", 1)
    p99 = {"global": [e["p99"] for e in glob_res.values()],
           "tiled": [e["p99"] for e in tiled_res.values()]}
    numbers = {"global": glob_res, "tiled": tiled_res,
               "hash_jitter": {"global_oblique": glob_jitter, "tiled_day": tiled_jitter},
               "p99_range": {k: [min(v), max(v)] for k, v in p99.items()},
               "measured_when_written": {"global_p99": [2.1e-4, 2.8e-4], "tiled_p99": 6.1e-4}}
    return report("exact_vs_torch", "the warp backend with jitter='exact' equals the PyTorch "
                  "renderer up to rounding: relative p99 < 1e-3 (README)", checks, numbers,
                  time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
