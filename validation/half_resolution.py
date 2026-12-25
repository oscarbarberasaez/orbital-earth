"""Rays at a fraction of the resolution (`EarthRenderer.render(..., scale=s)`: the view rendered
with s² of the rays and resampled up, bicubic) against the full resolution.

The tiled product (its texels ~490 m), 1920 x 1080, the PyTorch renderer, the views of
examples/benchmark.py from 420 km: nadir, oblique (50 mm, ~160 m a pixel: the claim's camera)
and the oblique at night (Moon up), by day 2026-09-22T22:30Z; and the limb (24 mm), reported
apart (the claim says more there: the limb's sharp edge).

The figure, per view and scale: the mean over the pixels of |Y_s - Y_1| divided by the mean of
Y_1, Y the linear luminance (0.2126 R + 0.7152 G + 0.0722 B) of the scaled render and of the
full one; and the same after averaging both over 4 x 4 blocks of pixels. The two renders also
differ by the cloud march's sample jitter (other rays, other draws): that noise is part of the
figure, as it is of what a user sees. The time: the least of 3 renders after one to warm up
(the patch assembled, the kernels compiled), between CUDA synchronisations.

Claim (docs/model.md, "Rays at a fraction of the resolution"; README, the tiled product):
against full resolution, 0.75 is 0.4-1.1 % of luminance per pixel on average (0.09-0.2 % over
4 x 4 blocks); 0.5 is 0.7-1.9 % (0.2-0.5 % over 4 x 4 blocks), more at the limb's sharp edge;
0.75 is 1.7 x and 0.5 is 3.1 x faster. Measured on 2026-12-21 on 2.0.0's products (on the
earlier ones of 2026-12-19, 0.3-0.9 % and 0.6-1.7 %). Each bound is the claim's upper figure to
its last digit (1.1 % holds up to 1.15 %); the speed-up at 0.5 from 2.5 x, the time being the least
drawn on a GPU that may be shared. Needs a CUDA GPU; ~1.5 min on an RTX 5080.

    python validation/half_resolution.py [--globe <globe>] [--tiles <tiles>]

(--globe and --tiles default to $ORBITAL_WORLDS_GLOBE and $ORBITAL_WORLDS_TILES.)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from _common import report

from orbital_worlds import Camera, EarthRenderer

DAY = "2026-09-22T22:30:00Z"
NIGHT = "2026-09-22T10:30:00Z"
WIDTH, HEIGHT = 1920, 1080
LUMA = np.array([0.2126, 0.7152, 0.0722])
SCALES = (0.75, 0.5)
# the claim's upper figures, to their last digit: (per pixel, over 4 x 4 blocks)
BOUNDS = {0.75: (0.0115, 0.0025), 0.5: (0.0195, 0.0055)}
SPEEDUP_05 = 2.5  # "3.2 x faster"


def views():
    def over(lat, lon, look_lat, look_lon, hfov):
        return Camera.over(lat, lon, 420e3, look_lat, look_lon, WIDTH, HEIGHT, hfov)

    oblique = over(23.0, -160.0, 19.5, -155.5, 39.6)
    return {"nadir": (over(21.0, -157.0, 20.98, -157.0, 39.6), DAY), "oblique": (oblique, DAY),
            "night": (oblique, NIGHT),
            "limb": (over(23.0, -160.0, 5.0, -140.0, 73.7), DAY)}  # fmt: skip


def luminance_error(scaled, full, block=1):
    ys = scaled.astype(np.float64) @ LUMA
    yf = full.astype(np.float64) @ LUMA
    if block > 1:
        h, w = (ys.shape[0] // block) * block, (ys.shape[1] // block) * block
        ys = ys[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
        yf = yf[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    return float(np.abs(ys - yf).mean() / yf.mean())


def timed(fn, repeats=3):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--globe", default=os.environ.get("ORBITAL_WORLDS_GLOBE"))
    p.add_argument("--tiles", default=os.environ.get("ORBITAL_WORLDS_TILES"))
    a = p.parse_args()
    if not a.globe or not a.tiles:
        p.error("--globe and --tiles (or $ORBITAL_WORLDS_GLOBE and $ORBITAL_WORLDS_TILES)")
    t0 = time.time()
    # tiled_px fixed: chosen from the free memory, the patch's box would follow the load
    r = EarthRenderer(a.globe, tiles=a.tiles, texture_bits=16, globe_reduce=1, tiled_px=4096)
    numbers, checks = {"views": {}}, {}
    for name, (cam, when) in views().items():
        full = r.render(cam, when)
        row = {}
        for s in SCALES:
            scaled = r.render(cam, when, scale=s)
            row[str(s)] = {"per_pixel": luminance_error(scaled, full),
                           "blocks_4x4": luminance_error(scaled, full, 4)}  # fmt: skip
            if name != "limb":
                per_pixel, blocks = BOUNDS[s]
                checks[f"{name}, scale {s}: per pixel"] = (row[str(s)]["per_pixel"], "<=",
                                                           per_pixel)  # fmt: skip
                checks[f"{name}, scale {s}: 4 x 4 blocks"] = (row[str(s)]["blocks_4x4"], "<=",
                                                              blocks)  # fmt: skip
        numbers["views"][name] = row
        print(name, row, flush=True)
    cam, when = views()["oblique"]
    t_full = timed(lambda: r.render(cam, when, as_tensor=True))
    t_half = timed(lambda: r.render(cam, when, as_tensor=True, scale=0.5))
    t_075 = timed(lambda: r.render(cam, when, as_tensor=True, scale=0.75))
    numbers["time_s"] = {"1": t_full, "0.75": t_075, "0.5": t_half}
    numbers["speedup"] = {"0.75": t_full / t_075, "0.5": t_full / t_half}
    print("time", numbers["time_s"], flush=True)
    checks["oblique: speed-up at 0.5"] = (t_full / t_half, ">=", SPEEDUP_05)
    return report("half_resolution", "scale 0.75: 0.4-1.1 % of luminance per pixel (0.09-0.2 "
                  "% over 4 x 4 blocks); 0.5: 0.7-1.9 % (0.2-0.5 %), 3.1 x faster (docs/model.md)",
                  checks, numbers, time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
