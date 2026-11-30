"""A whole low orbit as a video: a camera on a circular orbit looking ahead and down past the
horizon (as from a station's window), one frame every `--step` seconds of the orbit.

    python examples/render_orbit.py --globe <globe> --output <folder> [--frames 1800]

The orbit: circular at `--altitude` km above the equatorial radius, inclined `--inclination`
deg, its ascending node over longitude `--node-lon` at `--start` (UTC). The camera looks
along the velocity pitched `--pitch` deg below the local horizontal (the horizon, 20.4 deg below
it from 420 km, then sits in the top quarter of a 24 mm frame). The exposure is the automatic
one planned over the whole sequence (`look.plan_exposure`, from a fast metering pass of every
frame at `--meter-scale` of the size): smooth, without the lag of a camera that follows it,
the night darker than the day (`--night-white`), metered on the ground only (an Earth
camera: the limb's glow and the rising Sun burn out rather than black out the ground) and
with its brightest 3 % kept below twice the white (`look.sequence_meter`). Frames are written
as JPEGs one by one with the metering in metering.json, so an interrupted run resumes; at the
end ffmpeg (when found) encodes them into orbit.mp4 at `--fps`.
"""

import argparse
import json
import math
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch

from orbital_earth import Camera, EarthRenderer, look
from orbital_earth.frames import as_utc, eci_to_ecef

MU = 3.986004418e14  # m^3 s^-2
EQUATORIAL_RADIUS = 6378137.0
POLAR_RADIUS = 6356752.314245


def orbit_state(t, a, inclination, raan, u0):
    """ECI position and velocity (m, m/s) at t seconds on the circular orbit."""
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


def camera_at(position, velocity, pitch, width, height, hfov):
    """A camera (ECI) at `position` looking along `velocity` pitched down by `pitch` (rad)."""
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


def ground_mask(cam, when):
    """Pixels (H, W) whose ray meets the WGS84 ellipsoid (the limb's glow and the Sun just
    above the horizon are not ground)."""
    position, rotation = cam.in_ecef(when)
    v, u = np.mgrid[0 : cam.height, 0 : cam.width] + 0.5
    rays = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1],
                     np.ones_like(u)], axis=-1) @ rotation.T  # fmt: skip
    squash = np.array([1.0, 1.0, EQUATORIAL_RADIUS / POLAR_RADIUS])  # the ellipsoid: a sphere
    o, d = position * squash, rays * squash
    a2 = (d * d).sum(-1)
    b = (d @ o) / a2
    return (b * b - (o @ o - EQUATORIAL_RADIUS**2) / a2 > 0) & (b < 0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--tiles", help="a tiled product (data.tiles): full resolution where the "
                   "camera looks, instead of a patch")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", default="2026-09-22T21:34:00Z", help="UTC at the ascending node")
    p.add_argument("--altitude", type=float, default=420.0, help="km")
    p.add_argument("--inclination", type=float, default=50.0, help="deg")
    p.add_argument("--node-lon", type=float, default=-150.0, help="deg, the ascending node")
    p.add_argument("--frames", type=int, default=1800)
    p.add_argument("--step-s", type=float,
                   help="orbit seconds between frames (default: the period / frames, a whole "
                   "orbit); 1 / fps for the real speed")
    p.add_argument("--offset-s", type=float, default=0.0,
                   help="orbit seconds after the ascending node of the first frame")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--hfov", type=float, default=73.7, help="deg (24 mm on full frame)")
    p.add_argument("--pitch", type=float, default=32.0, help="deg below the horizontal")
    p.add_argument("--sigma", type=float, default=2.0,
                   help="frames over which the planned exposure is smoothed")
    p.add_argument("--night-white", type=float, default=look.SEQUENCE_NIGHT_WHITE,
                   help="the exposure's floor at night (lower: brighter nights)")
    p.add_argument("--dusk", type=float, default=look.SEQUENCE_DUSK,
                   help="share of a twilight's darkening the exposure follows (1: all of it)")
    p.add_argument("--meter-scale", type=float, default=0.2,
                   help="the metering pass's image size relative to the frames'")
    p.add_argument("--vram", type=float, help="GPU memory budget, GB")
    p.add_argument("--scale", type=float, default=1.0,
                   help="rays at this fraction of the resolution, resampled up (render's scale)")
    p.add_argument("--jpeg-quality", type=int, default=92, help="of the frames")
    p.add_argument("--crf", type=int, default=18, help="x264 quality (lower: better)")
    p.add_argument("--preset", default="medium", help="x264 preset (slow: smaller, better)")
    p.add_argument("--prefetch", type=int, default=8,
                   help="frames ahead whose tiled patch is assembled meanwhile (with --tiles)")
    p.add_argument("--only", help="frames to render now (a smoke test): 'a:b' or 'i,j,k'")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    start = as_utc(a.start)
    radius = EQUATORIAL_RADIUS + 1000.0 * a.altitude
    period = 2 * math.pi * math.sqrt(radius**3 / MU)
    step = period / a.frames if a.step_s is None else a.step_s
    # the ascending node over node_lon at the start: its ECI direction
    node_ecef = np.array([math.cos(math.radians(a.node_lon)),
                          math.sin(math.radians(a.node_lon)), 0.0])  # fmt: skip
    node = eci_to_ecef(start).T @ node_ecef
    raan = math.atan2(node[1], node[0])
    inclination = math.radians(a.inclination)
    log_path = a.output / "frames.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    here = Path(__file__).resolve().parent
    git = ["git", "-C", str(here)]
    meta = {"start": str(start), "period_s": period, "step_s": step, "frames": a.frames,
            "fps": a.fps, "args": {k: str(v) for k, v in vars(a).items()},
            "commit": subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
            "git_dirty": bool(subprocess.run(git + ["status", "--porcelain"],
                                             capture_output=True, text=True).stdout.strip()),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
    (a.output / "run.json").write_text(json.dumps(meta, indent=1))
    t0 = time.time()
    r = EarthRenderer(a.globe, a.patch, vram_gb=a.vram, tiles=a.tiles)
    print(f"loaded in {time.time() - t0:.1f} s; plan {r.memory_plan}; period {period / 60:.1f} "
          f"min, a frame every {step:.2f} s", flush=True)  # fmt: skip
    wanted = list(range(a.frames))
    if a.only:
        wanted = (list(range(*(int(x) for x in a.only.split(":")))) if ":" in a.only
                  else [int(x) for x in a.only.split(",")])  # fmt: skip
    last = wanted[-1]

    def view(i, scale=1.0):
        t = a.offset_s + i * step
        when = start + timedelta(seconds=t)
        pos, vel = orbit_state(t, radius, inclination, raan, 0.0)
        w, h = max(16, round(a.width * scale)), max(16, round(a.height * scale))
        return when, pos, camera_at(pos, vel, math.radians(a.pitch), w, h, a.hfov)

    # the exposure planned over the whole sequence from a fast metering pass of every frame
    # (look.plan_exposure): no lag, so no black dusk nor burnt dawn
    meter_path = a.output / "metering.json"
    metering = json.loads(meter_path.read_text()) if meter_path.exists() else {}
    t0 = time.time()
    tiled, r.tiled = r.tiled, None  # small frames: the global layer is enough to meter
    for i in range(a.frames):
        if str(i) not in metering:
            when, _, cam = view(i, a.meter_scale)
            rad = r.render(cam, when, as_tensor=True)
            ground = ground_mask(cam, when)
            # metered on the ground only: the limb's glow and the Sun do not set the exposure
            # of an Earth camera (at dawn the ground stays seen, the rising Sun burns out)
            on_ground = rad[torch.as_tensor(ground, device=rad.device)]
            metering[str(i)] = (look.sequence_meter(on_ground, r.white(on_ground, cam, when))
                                if ground.any() else None)  # fmt: skip
            if i % 100 == 0:
                meter_path.write_text(json.dumps(metering))
    meter_path.write_text(json.dumps(metering))
    r.tiled = tiled
    whites = look.plan_exposure([metering[str(i)] for i in range(a.frames)], a.sigma,
                                a.night_white, a.dusk)  # fmt: skip
    print(f"metered in {time.time() - t0:.1f} s", flush=True)
    writer = ThreadPoolExecutor(1)  # the JPEG while the GPU renders the next
    pending = None
    times = []
    for i in wanted:
        path = a.output / f"frame_{i:05d}.jpg"
        if path.exists() and str(i) in log:
            continue
        when, pos, cam = view(i)
        t = time.time()
        ahead = min(i + a.prefetch, a.frames - 1)
        if r.tiled is not None and a.prefetch > 0 and ahead > i:
            r.prefetch(view(ahead)[2], view(ahead)[0])  # its patch, while this one renders
        rad = r.render(cam, when, as_tensor=True, scale=a.scale)  # on the GPU for the look
        white, metered = whites[i], metering[str(i)]
        if pending is not None:
            pending.result()

        image = r.to_srgb(rad, cam, when, white=white).cpu().numpy()
        del rad

        def finish(image=image, when=when, white=white, path=path, i=i, metered=metered,
                   pos=pos):  # fmt: skip
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])  # fmt: skip
            ecef = eci_to_ecef(when) @ pos
            lat = math.degrees(math.asin(ecef[2] / np.linalg.norm(ecef)))
            log[str(i)] = {"utc": str(when), "white": white, "metered": metered,
                           "lat": round(lat, 2),
                           "lon": round(math.degrees(math.atan2(ecef[1], ecef[0])), 2)}
            if i % 20 == 0:
                log_path.write_text(json.dumps(log))

        pending = writer.submit(finish)
        times.append(time.time() - t)
        if i % 20 == 0 or i == last:
            mean = sum(times[-20:]) / len(times[-20:])
            left = len(wanted) - len(times)
            print(f"frame {i}/{last}  {mean:.2f} s/frame  ~{mean * left / 60:.1f} min left",
                  flush=True)  # fmt: skip
    if pending is not None:
        pending.result()
    log_path.write_text(json.dumps(log))
    complete = all((a.output / f"frame_{i:05d}.jpg").exists() for i in range(a.frames))
    ffmpeg = shutil.which("ffmpeg")
    if complete and ffmpeg and not a.only:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                        str(a.output / "frame_%05d.jpg"), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", str(a.crf), "-preset", a.preset,
                        str(a.output / "orbit.mp4")], check=True)  # fmt: skip
        print("video", a.output / "orbit.mp4")
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (a.output / "run.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
