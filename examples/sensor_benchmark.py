"""Time, rate and GPU memory of a step of orbital_worlds.sensor by the size of the batch and of
the image, with every stage of the profile and with what each stage adds.

    python examples/sensor_benchmark.py [--profile navcam|navcam-rgb] [--backend auto|warp|torch]
        [--batches 1 16 64 256] [--sizes 128x128 256x256 640x480] [--stages] [--output out.json]

A step is a capture of every environment from a radiance on the GPU: a target and a limb over black
space at 5 ms, the Sun's veil, the noise and the automatic exposure; `still`, or with 8 px of smear,
the camera's (`turn`) or the camera's and the target's own (`turn and flow`). `ms` is the time of a
step with the GPU kept busy (the median of five runs), `launch` the CPU's to launch it, which is all
a loop that goes on without waiting gives up, and `MiB` the peak of memory the step takes on top of
its input. A batch that does not fit in the free memory (with 2 GiB to spare) is left out and said
so."""

import argparse
import json
import platform
import statistics
import subprocess
import time

import numpy as np
import torch

from orbital_worlds.radiometry import CameraModel
from orbital_worlds.sensor import Sensor, navcam

EXPOSURE_S, SMEAR_PX = 5e-3, 8.0


def scene(b, h, w, device):
    x = torch.zeros((b, 3, h, w), device=device)
    k = torch.tensor(CameraModel().k, dtype=torch.float32, device=device)[None, :, None, None]
    x[:, :, 3 * h // 4 :] = 0.03 * k
    x[:, :, h // 4 : h // 2, w // 3 : 2 * w // 3] = 0.01 * k
    flow = torch.zeros((b, 2, h, w), device=device)
    flow[:, 0, h // 4 : h // 2, w // 3 : 2 * w // 3] = SMEAR_PX / EXPOSURE_S
    return x, flow


def measure(profile, b, h, w, *, turn, moves, backend, device, seconds):
    x, flow = scene(b, h, w, device)
    f = 1.2 * w
    s = Sensor(profile, b, K=np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), device=device,
               backend=backend)  # fmt: skip
    given = {"sun_dir": torch.tensor([[0.8, 0.0, 0.6]], device=device).expand(b, 3),
             "exposure_s": torch.full((b,), EXPOSURE_S, device=device)}  # fmt: skip
    if turn:
        given["omega_cam"] = torch.tensor([[0.0, SMEAR_PX / (f * EXPOSURE_S), 0.0]],
                                          device=device).expand(b, 3)  # fmt: skip
    if moves:
        given["flow_px_s"] = flow
    for _ in range(3):  # (the kernels compiled, the memory taken)
        s.capture(x, **given)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t = time.perf_counter()
    s.capture(x, **given)
    torch.cuda.synchronize()
    once = time.perf_counter() - t
    n = max(3, min(200, int(seconds / 5 / once)))
    launch, step = [], []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            s.capture(x, **given)
        launch.append((time.perf_counter() - t) / n)
        torch.cuda.synchronize()
        step.append((time.perf_counter() - t) / n)
    ms = 1e3 * statistics.median(step)
    return {"batch": b, "height": h, "width": w, "backend": s.backend, "turn": turn, "flow": moves,
            "ms": ms, "ms_min": 1e3 * min(step), "ms_max": 1e3 * max(step),
            "launch_ms": 1e3 * statistics.median(launch), "images_s": 1e3 * b / ms,
            "mpixels_s": b * h * w / ms / 1e3,
            "MiB": (torch.cuda.max_memory_allocated() - base) / 2**20}  # fmt: skip


def line(name, r):
    print(f"{name:26} {r['batch']:4d} x {r['width']}x{r['height']:<5d} {r['ms']:8.2f} ms "
          f"(launch {r['launch_ms']:5.2f})  {r['images_s']:9.0f} images/s "
          f"{r['mpixels_s']:7.0f} Mpx/s {r['MiB']:7.0f} MiB", flush=True)  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--profile", choices=("navcam", "navcam-rgb"), default="navcam")
    ap.add_argument("--backend", choices=("auto", "warp", "torch"), default="auto")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--sizes", nargs="+", default=["128x128", "256x256", "640x480"])
    ap.add_argument("--stages", action="store_true", help="what each stage adds, at 64 x 256x256")
    ap.add_argument("--seconds", type=float, default=1.0, help="of measuring, a case")
    ap.add_argument("--output")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    device = torch.device("cuda")
    p = navcam(args.profile == "navcam")
    record = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "platform": platform.platform(), "profile": p.name, "cases": []}  # fmt: skip
    busy = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                           "--format=csv,noheader"], capture_output=True, text=True)  # fmt: skip
    record["before"] = busy.stdout.strip()
    print(record["gpu"], "| torch", record["torch"], "| before:", record["before"])

    def case(name, profile, b, h, w, turn=False, moves=False):
        torch.cuda.empty_cache()
        try:
            if torch.cuda.mem_get_info()[0] < b * h * w * 4 * 5 + 2 * 2**30:
                raise torch.cuda.OutOfMemoryError
            r = measure(profile, b, h, w, turn=turn, moves=moves, backend=args.backend,
                        device=device, seconds=args.seconds)  # fmt: skip
        except torch.cuda.OutOfMemoryError:
            print(f"{name:26} {b:4d} x {w}x{h}: does not fit", flush=True)
            record["cases"].append({"name": name, "batch": b, "height": h, "width": w, "ms": None})
            return
        record["cases"].append({"name": name, **r})
        line(name, r)

    if args.stages:
        off = {"motion_blur": False, "psf": False, "stray_light": False, "blooming": "none",
               "shot_noise": False, "read_noise": False, "dark": False, "fixed_pattern": False,
               "auto_exposure": None}  # fmt: skip
        bare = p.with_(**off)
        case("electrons and ADC", bare, 64, 256, 256)
        case("+ dark, shot, read", bare.with_(dark=True, shot_noise=True, read_noise=True), 64,
             256, 256)  # fmt: skip
        case("+ PRNU, DSNU alone", bare.with_(dark=True, fixed_pattern=True), 64, 256, 256)
        case("+ psf alone", bare.with_(psf=True), 64, 256, 256)
        case("+ stray light alone", bare.with_(stray_light=True), 64, 256, 256)
        case("+ blooming, isotropic", bare.with_(blooming="isotropic"), 64, 256, 256)
        case("+ blooming, column", bare.with_(blooming="column"), 64, 256, 256)
        case("+ automatic exposure", bare.with_(auto_exposure=p.auto_exposure), 64, 256, 256)
        case("+ blur of the turn", bare.with_(motion_blur=True), 64, 256, 256, turn=True)
        case("+ blur of turn and flow", bare.with_(motion_blur=True), 64, 256, 256, turn=True,
             moves=True)  # fmt: skip
    else:
        for size in args.sizes:
            w, h = (int(v) for v in size.split("x"))
            for b in args.batches:
                case("still", p, b, h, w)
                case("turn", p, b, h, w, turn=True)
                case("turn and flow", p, b, h, w, turn=True, moves=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)


if __name__ == "__main__":
    main()
