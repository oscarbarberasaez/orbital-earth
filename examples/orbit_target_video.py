"""The orbit video's shot (examples/render_orbit.py) with a satellite in front of the camera:
the target flies render_orbit's circular orbit, a servicer's camera flies around it and closes
in on it in its LVLH frame, Blender renders the target step by step with the Earth composed
behind it in the loop (examples/blender_render_target.py --compose), and ffmpeg makes the video.

    python examples/orbit_target_video.py --output runs/orbit-target --asset my_sat.blend \
        --globe ~/earth/globe --tiles ~/earth/tiles --server-python ~/venv/bin/python \
        --video videos/orbit-target.mp4

The defaults are render_orbit's real-speed shot (README, Videos): 1800 frames at 60 fps, 1/60 s
of the orbit a frame (the real 7.66 km/s), from 680 s after the ascending node; its orbit
(420 km, 50 deg, the node over 150 deg W at 2026-09-22T21:34:00Z) and its camera (73.7 deg of
horizontal field, looking along the velocity pitched 32 deg below the horizontal), at
1280 x 720.

The shot. The target is on the orbit, nadir-pointing: its body axes are the LVLH stage's (X
along the velocity, Z the zenith), the asset turned into them by --asset-rotation. The camera
moves around it in the stage, always looking at it: render_orbit's attitude (pitched 32 deg
below the horizontal) turned about the zenith by a yaw, behind the target and above it, the
target seen at the middle of the width and at --frame-v of the height (0.5: the optical axis;
the default 0.6 lowers it below the horizon, which stays clear in the top quarter as in the
reference). Over the shot the yaw goes from --yaw-start-deg to --yaw-end-deg (a fly-around:
the target seen turning, from one side of its V-bar to the other) and the distance from
--distance-start-m to --distance-end-m (an approach), both eased (zero speed at the ends:
0.5 - 0.5 cos(pi t / T)). The defaults: -35 to +35 deg and 12 to 5 m, a 2.9 m satellite growing
from ~17 % of the width to ~40 % (~210 to ~500 px of 1280), the camera's speed relative to it
~0.37 m/s on average (0.59 at the middle; 11 m in 30 s). Yaw 0 is render_orbit's camera.
The Earth seen from a few metres away is the reference's: its ground is 420 km away, only the
yaw turns it.

The Earth is composed at full resolution with 2 x 2 rays a pixel (--compose-scale 1
--compose-supersample 2, part of the shot): at half resolution (--compose-scale 0.5, an option;
the engines' default is 1) its clouds come in soft blocks that boil as the view moves, and with
one ray a pixel the clouds near the limb, where a pixel sees kilometres of them, alias into
stair steps. Blender runs the Blender example's --preset production (results and videos to
keep): EEVEE drawn off screen at 4 samples in the target's box, and the server's realtime Earth
with the shot's 2 x 2 rays in every pixel and, with --tiles, the whole Earth in view at the
tiles' resolution (--server-tiled-px 7168 within the preset's --server-vram 13; --server-vram
given here wins); see docs/assets.md, Choosing a preset. The preset's reuse of the Earth's rays
from frame to frame is left out (--server-reuse none, passed to Blender; --server-reuse world
given here brings it back): this wide view, with the limb across it, makes it slower. The
default shot with --tiles and a model of Jason-3 (9.7 m across its solar arrays), on an RTX
5080, Blender 5.3 on Windows and the server on the warp backend in WSL2, with no change of the
tiled patch in its 1800 frames: 32-35 ms a frame (the medians of four runs; 42-44 with
--server-reuse world, its rays of 4 x 4 a pixel within 5 px of the Earth's edge costing more
than it saves: docs/assets.md, Reuse), after the start of Blender and the server and before the
encoding.

Resumable: the steps are written once (steps.jsonl, with the shot's parameters in shot.json; a
different shot in the same folder is refused), Blender runs with --resume (the steps whose
frame and composed image exist are skipped), and once every frame is there ffmpeg encodes
<output>/composed/frame%05d.png into <output>/video.mp4, copied to --video. Run the same
command again after an interruption. run.json (the run contract of orbital_earth.stage) holds
the provenance: the command, the commit, the asset's hash, the shot and the video.
"""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_earth.frames import as_utc, eci_to_ecef  # noqa: E402
from orbital_earth.steps import matrix_to_quaternion  # noqa: E402

MU = 3.986004418e14  # m^3 s^-2, as examples/render_orbit.py
EQUATORIAL_RADIUS = 6378137.0
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"

# the shot's parameters (shot.json): the defaults are render_orbit's real-speed shot
SHOT = {"start": "2026-09-22T21:34:00Z", "altitude_km": 420.0, "inclination_deg": 50.0,
        "node_lon_deg": -150.0, "frames": 1800, "fps": 60, "step_s": 0.0166667,
        "offset_s": 680.0, "width": 1280, "height": 720, "hfov_deg": 73.7, "pitch_deg": 32.0,
        "frame_v": 0.6, "distance_start_m": 12.0, "distance_end_m": 5.0, "yaw_start_deg": -35.0,
        "yaw_end_deg": 35.0, "compose_scale": 1.0, "compose_supersample": 2}  # fmt: skip


def orbit_state(t, a, inclination, raan, u0=0.0):
    """ECI position and velocity (m, m/s) at t seconds on the circular orbit (render_orbit's)."""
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


def camera_in_stage(pitch_deg, distance_m, hfov_deg=73.7, width=1280, height=720, frame_v=0.5,
                    yaw_deg=0.0):
    """The camera's pose in the stage (4 x 4, OpenGL: it looks along -Z, +Y up): render_orbit's
    attitude (along the velocity, pitched down) turned by `yaw_deg` about the zenith (positive:
    towards the stage's +Y, the camera then to the target's -Y side), placed so that the target
    (the stage's origin) is `distance_m` away and seen at (width / 2, frame_v x height)."""
    c, s = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ahead = yaw @ np.array([c, 0.0, -s])  # the optical axis
    down = yaw @ np.array([-s, 0.0, -c])  # the image's down (render_orbit's)
    right = np.cross(down, ahead)
    f = width / 2 / math.tan(math.radians(hfov_deg) / 2)
    ray = (frame_v * height - height / 2) / f * down + ahead  # through the target's pixel
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = right, -down, -ahead
    pose[:3, 3] = -distance_m * ray / np.linalg.norm(ray)
    return pose


def camera_path(shot, i):
    """The camera at frame i: (yaw in deg, distance in m), eased from the start to the end."""
    x = i / max(shot["frames"] - 1, 1)
    e = 0.5 - 0.5 * math.cos(math.pi * x)
    return (shot["yaw_start_deg"] + e * (shot["yaw_end_deg"] - shot["yaw_start_deg"]),
            shot["distance_start_m"] + e * (shot["distance_end_m"] - shot["distance_start_m"]))


def shot_steps(shot):
    """The steps (dicts, orbital_earth.steps; "frame": "stage", the target's state in ECI) of
    the shot: one a frame."""
    start = as_utc(shot["start"])
    radius = EQUATORIAL_RADIUS + 1000.0 * shot["altitude_km"]
    lon = math.radians(shot["node_lon_deg"])
    node = eci_to_ecef(start).T @ np.array([math.cos(lon), math.sin(lon), 0.0])
    raan = math.atan2(node[1], node[0])
    inclination = math.radians(shot["inclination_deg"])
    for i in range(shot["frames"]):
        yaw, distance = camera_path(shot, i)
        pose = camera_in_stage(shot["pitch_deg"], distance, shot["hfov_deg"], shot["width"],
                               shot["height"], shot["frame_v"], yaw)  # fmt: skip
        t = shot["offset_s"] + i * shot["step_s"]
        when = start + timedelta(seconds=t)
        p, v = orbit_state(t, radius, inclination, raan)
        yield {"name": f"frame{i:05d}", "utc": when.isoformat().replace("+00:00", "Z"),
               "frame": "stage", "target_frame": "eci",
               "target": {"position": p.tolist(), "velocity": v.tolist(),
                          "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},  # nadir-pointing
               "camera": {"position": pose[:3, 3].tolist(),
                          "quaternion_wxyz": matrix_to_quaternion(pose[:3, :3])}}


def git(*cmd):
    out = subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, text=True)
    return out.stdout.strip()


def blender_command(a, shot, out, steps_path):
    """Blender's command for the shot (its options `a`), resumed where it stopped: the Blender
    example's --preset production, the shot's settings, --server-reuse (none by default: the
    preset's reuse left out) and --server-vram and --server-handover when given (they win)."""
    command = [a.blender, "-b", "--factory-startup", "--python",
               str(ROOT / "examples" / "blender_render_target.py"), "--",
               "--output", str(out), "--steps", str(steps_path), "--resume",
               "--preset", "production",
               "--asset", str(a.asset), "--asset-scale", str(a.asset_scale),
               "--asset-rotation", *(str(x) for x in a.asset_rotation),
               "--width", str(shot["width"]), "--height", str(shot["height"]),
               "--hfov-deg", str(shot["hfov_deg"]),
               "--globe", a.globe, "--server-python", a.server_python, "--compose",
               "--compose-scale", str(shot["compose_scale"]),
               "--compose-supersample", str(shot["compose_supersample"]),
               "--environment-every", str(a.environment_every)]  # fmt: skip
    command += ["--server-vram", str(a.server_vram)] if a.server_vram is not None else []
    command += ["--server-handover", a.server_handover] if a.server_handover else []
    command += ["--server-reuse", a.server_reuse]
    command += ["--tiles", a.tiles] if a.tiles else []
    command += [] if a.keep_raw else ["--drop-raw"]
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True, help="the run folder")
    p.add_argument("--video", type=Path, help="where the finished video is copied")
    p.add_argument("--asset", type=Path, required=True, help="the satellite (.blend, ...)")
    p.add_argument("--asset-rotation", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   metavar=("X", "Y", "Z"), help="the asset's axes into the body's (LVLH): "
                   "Euler XYZ, deg")  # fmt: skip
    p.add_argument("--asset-scale", type=float, default=1.0)
    p.add_argument("--globe", required=True, help="the global product, as the server sees it")
    p.add_argument("--tiles", help="the tiled product, as the server sees it")
    p.add_argument("--server-python", required=True, help="the Python of `orbital-earth serve`")
    p.add_argument("--blender", default=BLENDER)
    p.add_argument("--server-vram", type=float, default=None,
                   help="the Earth server's GPU budget, GB, passed to Blender only when given "
                   "(it wins over the preset's; default: --preset production's 13, which fits "
                   "the 7168-texel patch of --tiles: with --frames 24, which changes patch, "
                   "the card's peak was 12.6 GB, the server 9.8 GB, on a 16 GB card)")
    p.add_argument("--server-handover", choices=("prefetch", "single"), default=None,
                   help="the Earth server's handover, passed to Blender only when given "
                   "(default: the server's, prefetch; single holds one patch at a time, for "
                   "when the card's memory falls short: with --frames 24 the card's peak was "
                   "9.9 GB, the server 7.0 GB, for a pause at each change of patch)")
    p.add_argument("--server-reuse", choices=("none", "world"), default="none",
                   help="the Earth server's reuse of the rays from frame to frame, passed to "
                   "Blender (it wins over the preset's world): none (the default), each frame "
                   "its own 2 x 2 rays a pixel, 32-35 ms a frame in the default shot; world, "
                   "--preset production's reuse, 42-44 (docs/assets.md, Reuse)")
    p.add_argument("--environment-every", type=float, default=1.0)
    p.add_argument("--crf", type=int, default=18, help="x264 quality (render_orbit's)")
    p.add_argument("--x264-preset", "--preset", dest="preset", default="medium",
                   help="the video's libx264 preset (render_orbit's --x264-preset); --preset "
                   "is its former name, still accepted (not Blender's --preset: Blender runs "
                   "--preset production, see above)")
    p.add_argument("--keep-raw", action="store_true",
                   help="keep every frame's raw RGBA (.npy, 14.7 MB at 720p) and EXR; by "
                   "default only the composed images (~1 MB) stay")
    p.add_argument("--steps-only", action="store_true", help="write the steps and stop")
    for key, value in SHOT.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    a = p.parse_args()
    shot = {key: getattr(a, key) for key in SHOT}
    out = a.output
    out.mkdir(parents=True, exist_ok=True)

    # the steps, once
    shot_path, steps_path = out / "shot.json", out / "steps.jsonl"
    if shot_path.exists():
        before = json.loads(shot_path.read_text(encoding="utf-8"))
        if before != shot:
            raise SystemExit(f"{out} holds another shot ({shot_path}): use another --output")
    if not (shot_path.exists() and steps_path.exists()):
        lines = [json.dumps(s) for s in shot_steps(shot)]
        steps_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shot_path.write_text(json.dumps(shot, indent=1), encoding="utf-8")
    print(f"{shot['frames']} steps in {steps_path}", flush=True)
    if a.steps_only:
        return

    # Blender, resumed where it stopped
    command = blender_command(a, shot, out, steps_path)
    print(" ".join(command), flush=True)
    t0, count = time.time(), 0
    with open(out / "blender.log", "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} {' '.join(command)}\n")
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")  # fmt: skip
        for line in proc.stdout:
            log.write(line)
            if line.startswith("frame") and " done" in line:
                count += 1
                if count % 60 == 0:
                    rate = (time.time() - t0) / count
                    print(f"{line.split()[0]}: {count} steps in {time.time() - t0:.0f} s "
                          f"({rate:.2f} s a step)", flush=True)  # fmt: skip
            elif not line.startswith("ORBITAL_EARTH_REPLY") and (
                    "resuming" in line or "all the steps" in line or "Error" in line
                    or "Traceback" in line or "k_rgb" in line or line.startswith("warning")):
                print(line.rstrip(), flush=True)
        if proc.wait():
            raise SystemExit(f"Blender ended with {proc.returncode}: see {out / 'blender.log'}"
                             " (run the same command again to resume)")

    # the video, once every frame is there
    frames = [out / "composed" / f"frame{i:05d}.png" for i in range(shot["frames"])]
    missing = [f.name for f in frames if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames missing ({missing[0]} ...): run it again")
    video = out / "video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(shot["fps"]),
                    "-i", str(out / "composed" / "frame%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", str(a.crf), "-preset", a.preset,
                    str(video)], check=True)  # fmt: skip
    if a.video:
        a.video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(video, a.video)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    run["shot"] = shot
    run["video"] = {"path": str(a.video or video), "fps": shot["fps"], "crf": a.crf,
                    "preset": a.preset, "frames": len(frames),
                    "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "commit": git("rev-parse", "HEAD")}  # fmt: skip
    (out / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print("video", a.video or video, flush=True)


if __name__ == "__main__":
    main()
