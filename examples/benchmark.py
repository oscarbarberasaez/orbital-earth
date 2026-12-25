"""Time and GPU memory of the renderer on a set of views: loading the products, the first render
of each view (kernel compilation included) and the steady one, and the peak of the memory the
renders take on top of the loaded products.

    python examples/benchmark.py --globe <globe> [--patch <patch> | --tiles <tiles>]
        [--backend torch|warp] [--quality exact|realtime] [--output bench.json]

Views from 420 km around Hawaii (the Hawaii patch of docs/data.md covers them): "nadir" (a
50 mm lens straight down), "oblique" (50 mm towards the islands and the horizon), "limb" (24 mm
along the horizon), "night" (the oblique view at local midnight: lights, airglow, the Moon) and
"environment" (the equirectangular map of the earthshine, 2048 x 1024). The images are
1920 x 1080 unless --width/--height say otherwise. With --tiles the first render of a view
also assembles its full-resolution patch; the steady ones reuse it.

Each view's steady time is the median of --repeat renders after the first (10 by default),
with its quartiles, minimum and every sample; the record holds the GPU, its driver and the
package versions, so that a number can be traced to the machine that measured it.
"""

import argparse
import contextlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata

import numpy as np
import torch

from orbital_worlds import Camera, EarthRenderer
from orbital_worlds.frames import enu_axes, geodetic_to_ecef

DAY = "2026-09-22T22:30:00Z"
NIGHT = "2026-09-22T10:30:00Z"


def environment():
    """The machine and software that measured: GPU and driver, Python, the packages."""
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "packages": {}}
    for name in ("orbital-worlds", "torch", "warp-lang", "numpy"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            env["packages"][name] = metadata.version(name)
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
                           check=True)  # fmt: skip
        env["gpu"] = q.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        env["gpu"] = None
    return env


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def views(width, height, **kw):
    return {
        "nadir": (lambda r: r.render(Camera.over(21.0, -157.0, 420e3, 20.98, -157.0, width,
                                                 height, 39.6), DAY, **kw)),  # fmt: skip
        "oblique": (lambda r: r.render(Camera.over(23.0, -160.0, 420e3, 19.5, -155.5, width,
                                                   height, 39.6), DAY, **kw)),  # fmt: skip
        "limb": (lambda r: r.render(Camera.over(23.0, -160.0, 420e3, 5.0, -140.0, width,
                                                height, 73.7), DAY, **kw)),  # fmt: skip
        "night": (lambda r: r.render(Camera.over(23.0, -160.0, 420e3, 19.5, -155.5, width,
                                                 height, 39.6), NIGHT, **kw)),  # fmt: skip
        "environment": (lambda r: r.environment(geodetic_to_ecef(21.0, -157.0, 420e3), DAY,
                                                axes=enu_axes(21.0, -157.0), width=2048,
                                                **kw)),  # fmt: skip
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--tiles", help="a tiled product instead of a patch")
    p.add_argument("--backend", choices=("auto", "torch", "warp"), default="torch")
    p.add_argument("--quality", choices=("exact", "realtime"), default="exact",
                   help="the warp backend's tier")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--views", default="nadir,oblique,limb,night,environment")
    p.add_argument("--repeat", type=int, default=10, help="steady renders after the first")
    p.add_argument("--memory-fraction", type=float)
    p.add_argument("--chunk", type=int, help="rays per call of the marcher (render's chunk)")
    p.add_argument("--texture-bits", type=int, help="16 or 8 (default: the memory plan's)")
    p.add_argument("--globe-reduce", type=int, help="1, 2 or 4 (default: the memory plan's)")
    p.add_argument("--vram", type=float, help="GPU memory budget in GB (default: free)")
    p.add_argument("--output", help="write the results (JSON)")
    p.add_argument("--save", help="folder for the radiance of each view (.npy), to compare")
    a = p.parse_args()
    cuda = torch.cuda.is_available()
    out = {"device": torch.cuda.get_device_name(0) if cuda else "cpu",
           "environment": environment(), "views": {}}
    sync()
    t0 = time.perf_counter()
    r = EarthRenderer(a.globe, a.patch, memory_fraction=a.memory_fraction, vram_gb=a.vram,
                      texture_bits=a.texture_bits, globe_reduce=a.globe_reduce, tiles=a.tiles,
                      backend=a.backend, quality=a.quality)  # fmt: skip
    out["plan"] = r.memory_plan
    out["backend"], out["quality"] = r.backend, a.quality
    sync()
    out["load_s"] = round(time.perf_counter() - t0, 2)
    if cuda:
        out["resident_gb"] = round(torch.cuda.memory_allocated() / 2**30, 3)
        out["load_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    print(json.dumps(out), flush=True)
    table = views(a.width, a.height, **({"chunk": a.chunk} if a.chunk else {}))
    for name in a.views.split(","):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        sync()
        t0 = time.perf_counter()
        image = table[name](r)
        sync()
        first = time.perf_counter() - t0
        steady = []
        for _ in range(a.repeat):
            sync()
            t0 = time.perf_counter()
            image = table[name](r)
            sync()
            steady.append(time.perf_counter() - t0)
        rec = {"first_s": round(first, 2)}
        if steady:
            q1, med, q3 = np.percentile(steady, [25, 50, 75])
            rec.update(steady_s=round(float(med), 4), steady_iqr_s=[round(float(q1), 4),
                       round(float(q3), 4)], steady_min_s=round(min(steady), 4),
                       steady_samples_s=[round(t, 4) for t in steady])  # fmt: skip
        if cuda:
            rec["peak_extra_gb"] = round((torch.cuda.max_memory_allocated() - base) / 2**30, 3)
        if a.save:
            np.save(f"{a.save}/{name}.npy", np.asarray(image, np.float32))
        out["views"][name] = rec
        print(name, rec, flush=True)
    if cuda:
        out["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
