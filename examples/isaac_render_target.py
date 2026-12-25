"""Render a satellite in Isaac Sim (RTX), step by step, from the states a simulation sends (its
own dynamics, manoeuvres and control), for orbital-worlds to compose the Earth behind it.

Each step (orbital_worlds.steps: the instant, the target's position, velocity and attitude, the
servicer's camera) is rendered in the target's LVLH frame of that step (the stage: X along the
velocity, Z the zenith, the target at its origin): a manoeuvre of the target moves the stage
with it, a manoeuvre of the servicer moves the camera. --steps steps.jsonl reads them from a
file, --steps - from the standard input as the simulation writes them, and every rendered step
is answered on the standard output (a line `ORBITAL_WORLDS_REPLY {...}`), so a simulation can
run Isaac Sim as a subprocess in its loop (orbital_worlds.client.EngineSession). Without
--steps, the examples' trajectory (orbital_worlds.steps.demo_steps) stands in for a simulation.

Light, from the step's state:

- the Sun: a distant light along the ephemeris, its intensity and colour scaled by the Earth's
  shadow (orbital_worlds.eclipse.sunlight_approx: the penumbra through the air, reddened, the
  umbra);
- the Earth's light (earthshine): a dome light whose texture is a map of the light arriving at
  the target from the Earth, made in the loop for the step's state by `orbital-worlds serve`
  (--globe; through WSL on Windows: orbital_worlds.client.EarthServer, several times faster than
  PyTorch on Windows), one every --environment-every seconds of the steps' time (0: every step).

For each step Replicator gives the target's linear HDR radiance with its alpha (`HdrColor`, a
zero-alpha background): the run folder gets it with the camera, the stage's place and the light
(orbital_worlds.stage.RunWriter), and with --compose the server renders the Earth behind it (the
camera look, an automatic exposure following the sequence): the image the loop would see.

The radiometric calibration of the light (a Lambertian panel square to the Sun, rendered
alone) gives the units orbital-worlds renders the Earth and its light in. HdrColor is half
float: in the Earth's shadow, where the light is up to ~10^7 times weaker, every light of the
step is raised by a gain that brings its brightest face back to ~1 (recorded per frame as
`gain`; the composition divides by it).

Run with Isaac Sim's Python (orbital_worlds is imported from this repository):

    C:\\isaacsim\\python.bat examples\\isaac_render_target.py --output runs\\isaac-demo ^
        --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python --compose

--preset iterate (the default, where to start); --preset production (results and videos to keep):
iterate's render with the composed Earth's rays reused from frame to frame (2 x 2 rays a pixel where
they are not) and the tiles' resolution over the whole Earth in view (--server-vram 13, the server's
budget): it needs --compose, and --tiles for the tiles (without them it runs, with a warning saying
what does not apply). Over 1120 steps at 1080p with the tiles, the card's peak was 15.2 GB of its
15.9 with production's reuse (its lattice anchored again whole, one ring of samples) and the
server's handover, prefetch (production's too: the next patch assembled while the current one is
drawn), against 13.8 GB with --server-reuse none (other programs held 1.9 and 1.8 GB of the card
before each run): 0.75 GB of the card free at the peak, which came with the change of patch.
Nothing moved to shared memory. With a heavier scene, --server-handover single, which holds one
patch at a time (without the reuse 10.3-10.7 GB against prefetch's 13.5-13.8) for a pause of
1.8-2.0 s at each change of patch. Which settings for what, the commands at 1080p (--width 1920
--height 1080) and how to tell which renderer ran: docs/assets.md, Choosing a preset.
"""

import argparse
import itertools
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# the other vehicles (the steps' "objects"): isaac_vehicles, beside this file
from isaac_vehicles import (  # noqa: E402
    BUILTIN,
    ErrorAnswer,
    active_ids,
    build_vehicles,
    check_usd,
    drop_domes,
    formation_box,
    frame_lags,
    frame_objects,
    model_key,
    object_plan,
    pose_vehicles,
    run_objects,
    satellite,
    satellite_materials,
    shape_corners,
)
from orbital_worlds.steps import ObjectRoster, Step, demo_steps, read_steps, reply  # noqa: E402

# --preset: iterate measured at 1080p on an RTX 5080 against 64 subframes with DLAA
# (docs/assets.md)
PRESETS = {"iterate": {"subframes": 2, "spp": 4, "earth_quality": "realtime"}}
# iterate's render with the Earth of results and videos to keep: 2 x 2 rays in every pixel (one
# ray a pixel reads clouds finer than the pixel as they come: they flicker as the camera moves)
# and the whole Earth in view from the tiles (a 31.5 deg patch: no change of resolution in sight);
# the server's handover its default, prefetch (--server-handover single where the card is short);
# the rays reused from frame to frame (--server-reuse world), the lattice anchored again in
# one frame (--server-reanchor whole: one ring of samples, the card's memory beside an engine)
PRESETS["production"] = dict(PRESETS["iterate"], compose_supersample=2,
                             compose_supersample_where="all", server_tiled_px=7168,
                             server_vram=13.0, server_reuse="world",
                             server_reanchor="whole")  # fmt: skip

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--preset", choices=tuple(PRESETS), default="iterate",
                    help="defaults for a use (any option given wins): iterate (the default, "
                    "where to start: " + ", ".join(f"--{k.replace('_', '-')} {v}"
                                          for k, v in PRESETS["iterate"].items())
                    + ", and --drop-raw with --compose); production (results and videos to "
                    "keep: iterate's render, --drop-raw with --compose too, with the composed "
                    "Earth's rays reused from frame to frame, --server-reuse world "
                    "--server-reanchor whole, and "
                    "--compose-supersample 2 where they are not, the Earth stable from frame "
                    "to frame, which needs --compose, and with --tiles --server-tiled-px 7168 "
                    "--server-vram 13, the whole Earth in view at the tiles' resolution). 16 "
                    "subframes of 1 sample with the exact Earth: "
                    "--subframes 16 --spp 1 --earth-quality exact (with --compose, "
                    "--no-drop-raw keeps the raw RGBA)")
parser.add_argument("--steps", help="the steps (JSON lines) to render: a file, or - (the "
                    "standard input); default: the examples' trajectory")
parser.add_argument("--utc", default="2026-09-22T22:20:00Z", help="(examples' trajectory)")
parser.add_argument("--lat", type=float, default=21.0, help="(examples' trajectory)")
parser.add_argument("--lon", type=float, default=-157.5, help="(examples' trajectory)")
parser.add_argument("--seconds", type=float, default=10.0, help="(examples' trajectory)")
parser.add_argument("--fps", type=float, default=10.0, help="(examples' trajectory)")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--hfov-deg", type=float, default=50.0)
parser.add_argument("--target-usd", help="a USD asset to use as the target (metres)")
parser.add_argument("--sun-intensity", type=float, default=1000.0)
parser.add_argument("--subframes", type=int, default=16,
                    help="RTX subframes per capture (the real-time renderer, --capture direct: "
                    "an app update each, ~4.5 ms at 1080p on an RTX 5080 nearly whatever the "
                    "resolution, and 2 more until the last reaches the annotator)")
parser.add_argument("--renderer", choices=("realtime", "pathtracing"), default="realtime",
                    help="realtime (default): RTX's real-time path tracer; pathtracing: its "
                    "reference path tracer (seconds a frame: a reference, not a loop)")
parser.add_argument("--aa", choices=("dlss", "dlaa", "taa", "fxaa", "none"), default="dlss",
                    help="the real-time renderer's antialiasing and upscaling: dlss (default, "
                    "Isaac's: rendered at a lower resolution and upscaled, --dlss-mode), dlaa "
                    "(DLSS at the full resolution: ~1.6 x the time a subframe; at 1 subframe "
                    "its frame lags one update), taa, fxaa or none")
parser.add_argument("--dlss-mode", choices=("performance", "balanced", "quality", "auto"),
                    default="performance",
                    help="DLSS's resolution (default performance, Isaac's: half a side)")
parser.add_argument("--spp", type=int, default=None,
                    help="samples a pixel per subframe: --renderer realtime (default 1; its "
                    "/rtx/rtpt/spp: at 4 an update costs about as much as at 1 here, the fixed "
                    "cost of a frame dominating) or pathtracing (default 32; --subframes x --spp "
                    "in all, its OptiX denoiser on)")
parser.add_argument("--capture-steps", choices=("auto", "1", "2"), default="auto",
                    help="Replicator updates per capture: 1 when the frame they give is the "
                    "step's own, 2 when it can still be the step before; auto (default): 1 if "
                    "the stale-frame test at the start (the target moved, one update, its "
                    "alpha's box against the settled one) finds the frame current, else 2. With "
                    "1, each frame is checked too (its alpha's box against the target's bounds "
                    "projected for its step and the one before) and one more update taken when "
                    "it lags (at 1 subframe, DLSS's frame lagged on some steps after a test "
                    "that passed)")
parser.add_argument("--capture", choices=("direct", "replicator"), default="direct",
                    help="how a step's frame is rendered: direct (default): --subframes app "
                    "updates and the few more by which the annotator's frame trails its render "
                    "(measured at the start: 2 with Isaac's zero-delay settings, set then), every "
                    "frame checked (as --capture-steps 1); replicator: Replicator's orchestrator "
                    "steps (--subframes + 3 updates, --capture-steps)")
parser.add_argument("--globe", help="orbital-worlds's global product, as the server sees it: "
                    "the Earth's light made in the loop (without it, no earthshine)")
parser.add_argument("--tiles", help="a tiled product, as the server sees it (for --compose)")
parser.add_argument("--sky-earth", help="with the Moon's product as --globe: the Earth's, for its "
                    "disc in the sky")
parser.add_argument("--server-python", default="python3",
                    help="the Python that runs `orbital-worlds serve` (Windows path runs natively "
                    "with SharedMemory; POSIX path runs through WSL on Windows)")
parser.add_argument("--server-vram", type=float, default=8.0,
                    help="the GPU memory the server may take (GB): the rest stays the engine's "
                    "(without a bound it takes what is free and the engine falls back slowly)")
parser.add_argument("--server-tiled-px", type=int, default=None,
                    help="the side (texels) of the server's full-resolution patch of --tiles "
                    "(default: the largest of 4096, 3072, 2048, 1024 that fits --server-vram; "
                    "7168: the whole Earth a camera in low orbit sees at the tiles' "
                    "resolution, with --server-vram 13)")
parser.add_argument("--server-handover", choices=("prefetch", "single"), default="prefetch",
                    help="how the server's patch of --tiles gives way to the next as the view "
                    "moves: assembled meanwhile in a thread, two patches held then, the one given "
                    "up let go (prefetch, the default, --preset production's too), or one patch at "
                    "a time, its margin drawn while it holds the view and the next assembled in "
                    "the step that needs it (single, for when the card's memory falls short: about "
                    "3 GB less at the peak at 7168 px for a pause of 1.8-2.0 s at each change of "
                    "patch, the same Earth from run to run; at 1080p over 1120 steps beside Isaac "
                    "Sim, without --server-reuse, the card's peak 10.3-10.7 GB against "
                    "prefetch's 13.5-13.8 of its 15.9, and with production's reuse prefetch's "
                    "15.2: docs/assets.md, Choosing a preset)")
parser.add_argument("--server-reuse", choices=("none", "world"), default="none",
                    help="the server's composed Earth from frame to frame (its warp backend): "
                    "each frame its own --compose-supersample rays (none, the default), or the "
                    "rays of the last 32 frames reused (world, --preset production's): one ray "
                    "for two pixels on a lattice anchored to the ground, each frame's own rays "
                    "at the Earth's edge and on the ground just uncovered, and each frame its own "
                    "rays where the view jumps or the Earth fills little of it "
                    "(orbital_worlds.fast.reuse; docs/assets.md, Reuse)")
parser.add_argument("--server-reanchor", choices=("spread", "whole"), default=None,
                    help="how the samples of --server-reuse world start afresh after a cut: "
                    "whole, in one frame of the full render (--preset production's: one ring "
                    "of samples), or spread, two of their 32 classes a frame into a second "
                    "ring, production's render meanwhile (the server's default without the "
                    "preset; ~630 MiB more at 1920 x 1080). docs/assets.md, Reuse")
parser.add_argument("--environment-every", type=float, default=1.0,
                    help="seconds of the steps' time between maps of the Earth's light (0: "
                    "every step)")
parser.add_argument("--environment-width", type=int, default=1024,
                    help="the maps' width (pixels; RTX blurs a narrow light at 512: the lit limb "
                    "at sunset)")
parser.add_argument("--compose", action="store_true",
                    help="also the Earth behind every frame, in the loop (<output>/composed)")
parser.add_argument("--compose-scale", type=float, default=1.0,
                    help="the composed Earth's rays at this fraction of the resolution (1: "
                    "all; 0.5: 4 x fewer, faster, the limb in steps that change in a video)")
parser.add_argument("--compose-supersample", type=int, default=1,
                    help="the composed Earth's rays a pixel side (2 with --compose-scale 1: "
                    "a video's quality, no blocks nor stair steps on the clouds near the limb)")
parser.add_argument("--compose-supersample-where", choices=("all", "grazing"), default="all",
                    help="where --compose-supersample's rays go: every pixel (all), or only "
                    "where the Earth is seen grazing, near the limb (grazing: one ray elsewhere, "
                    "faster; see orbital_worlds.server)")
parser.add_argument("--compose-png", action="store_true",
                    help="the composed PNG written before the step is answered (its encoding, "
                    "~20 ms at 1080p, then on every step's time); by default the server writes "
                    "it behind the answer (complete when it appears; all of them before the "
                    "run ends)")
parser.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=None,
                    help="overlap the server's compose of step N with Isaac Sim's render of "
                    "step N+1 (1-frame pipeline; default: on in batch mode, off with --steps -)")
parser.add_argument("--drop-raw", action=argparse.BooleanOptionalAction, default=None,
                    help="with --compose: no raw RGBA (.npy), run.json's entries alone and the "
                    "composed images (a video's frames); each step is answered without waiting "
                    "for its files (all written before the run ends). Default: on with --compose "
                    "(--preset iterate's and production's), else off")
parser.add_argument("--environment-raw", action=argparse.BooleanOptionalAction, default=True,
                    help="ask the server for each map's floats in its answer (default; the "
                    "texture is its file, used once written; a server that cannot sends none "
                    "and the file is read): --no-environment-raw reads every map's file")
parser.add_argument("--earth-quality", choices=("exact", "realtime"), default="exact",
                    help="the server's estimator for the Earth and its light: exact (default) "
                    "or realtime (its faster tier)")
parser.add_argument("--read", choices=("auto", "gpu", "cpu"), default="auto",
                    help="where the frame is read: gpu (HdrColor on the GPU, through PyTorch: "
                    "the alpha's box found there, ~1 ms against ~3.5 at 1080p, and only the "
                    "box copied to the CPU), cpu (the whole frame copied); auto (default): gpu "
                    "with --drop-raw (no whole frame to copy), else cpu")
parser.add_argument("--timing", action="store_true",
                    help="each step's answer carries the time of its stages (ms), the server's "
                    "too")
parser.add_argument("--max-gain", type=float, default=1e8,
                    help="the largest gain on a step's lights in the Earth's shadow (1: none)")
preset = parser.parse_known_args()[0].preset
parser.set_defaults(**PRESETS[preset])
args = parser.parse_args()
if args.drop_raw is None:  # iterate, production: the composed images alone, when there are some
    args.drop_raw = preset in ("iterate", "production") and args.compose
if args.compose and not args.globe:
    parser.error("--compose needs --globe")
if args.renderer == "pathtracing":  # its accumulation is Replicator's (only that one measured)
    args.capture = "replicator"
if args.spp is None:
    args.spp = 32 if args.renderer == "pathtracing" else 1
if args.drop_raw and not args.compose:
    parser.error("--drop-raw keeps only the composed images: it needs --compose")
if preset == "production" and not (args.compose and args.tiles):  # it runs all the same
    print("warning: --preset production is a composed Earth to keep: "
          + ("without --compose there is no composed Earth (its rays reused, its 2 x 2 rays "
             "and its whole-Earth patch do nothing): the frames are iterate's render, though "
             f"with --globe the Earth server still starts with --server-vram {args.server_vram:g}"
             if not args.compose else
             "without --tiles there is no tiled patch (--server-tiled-px "
             f"{args.server_tiled_px} and --server-handover {args.server_handover} do "
             "nothing): the composed Earth is the global layer's"), file=sys.stderr, flush=True)
# the steps' stream and the answers, on the process's own standard input and output (Kit takes
# over Python's sys.stdin and sys.stdout once started)
import io  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

_steps_in = (io.TextIOWrapper(os.fdopen(os.dup(0), "rb"), encoding="utf-8")
             if args.steps == "-" else args.steps)  # fmt: skip
_replies = io.TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8", line_buffering=True)
# from here an uncaught error is answered (a line `ORBITAL_WORLDS_REPLY {"error": ...}`, which
# orbital_worlds.client.EngineSession raises), what was started is closed (the run's files, the
# server, Kit) and the process ends with 1
errors = ErrorAnswer(_replies).install()

# the steps: the first, read before Kit starts (a wrong step or model costs no start), sets up
# the scene: the target and every other vehicle of the run (its "objects": ObjectRoster)
steps = (read_steps(_steps_in) if args.steps else
         (Step.from_dict(d, i) for i, d in enumerate(demo_steps(
             args.utc, args.lat, args.lon, seconds=args.seconds, fps=args.fps))))  # fmt: skip
first = next(steps, None)
if first is None:
    raise ValueError("no steps: the first step sets up the scene")
steps = itertools.chain([first], steps)
roster = ObjectRoster(first)
plan = object_plan(roster, args.target_usd)  # each one's model: "builtin" or a USD file
target_model = model_key(None, args.target_usd)

from isaacsim import SimulationApp  # noqa: E402

# headless, the app's own viewport not rendering: its camera's frame, at the app's size, cost
# ~1.5-2 ms an update at 1080p (an RTX 5080) and nothing reads it. With --capture direct, Isaac's
# zero-delay settings (its app isaacsim.exp.base.zero_delay: an update waits for its render): a
# render reaches the annotator 2 updates later, against 3
app = SimulationApp({"headless": True, "width": args.width, "height": args.height,
                     "disable_viewport_updates": True,
                     "extra_args": ["--/app/hydraEngine/waitIdle=true",
                                    "--/app/updateOrder/checkForHydraRenderComplete=1000"]
                     if args.capture == "direct" else []})  # fmt: skip
errors.app = app

import carb  # noqa: E402
import cv2  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

from orbital_worlds.client import EarthLightLoop, EarthServer, covered_box  # noqa: E402
from orbital_worlds.frames import latlong_directions  # noqa: E402
from orbital_worlds.stage import RunWriter, look_at_gl, read_hdr  # noqa: E402

errors.install()  # again: Kit's start may have set a hook of its own


def set_transform(prim, m):
    """Set a prim's local transform from a column-convention 4 x 4 (USD stores rows)."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(m, float).T.ravel().tolist()))


def facing(z):
    """A 4 x 4 rotation whose +Z is the unit vector `z` (a distant light shines along -Z)."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.cross((0.0, 0.0, 1.0) if abs(z[2]) < 0.99 else (1.0, 0.0, 0.0), z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    return m


torch, wp = None, None
if args.read == "auto":
    args.read = "gpu" if args.drop_raw else "cpu"
if args.read == "gpu":
    try:
        import torch
        import warp as wp
    except ImportError:
        print("WARNING: reading on the GPU needs PyTorch and Warp in Isaac's Python: read on "
              "the CPU", flush=True)  # fmt: skip
        args.read = "cpu"


def read(annotator):
    """The annotator's current HdrColor (H, W, 4), half floats as RTX gives them (None before
    a new render product has data): a NumPy array, or with an annotator on the GPU a PyTorch
    tensor there (the annotator's own buffer: copied before the next update if kept)."""
    data = annotator.get_data()
    data = data["data"] if isinstance(data, dict) else data
    if wp is not None and isinstance(data, wp.array):
        if not data.size:
            return None
        data = wp.to_torch(data)
        if data.dtype == torch.uint8:  # a raw buffer of half floats
            data = data.view(torch.float16)
        return data.reshape(args.height, args.width, -1)
    data = np.asarray(data)
    if not data.size:
        return None
    if data.ndim == 1 and data.dtype == np.uint8:  # a raw buffer of half floats
        data = data.view(np.float16)
    return data.reshape(args.height, args.width, -1)


capture_steps = 2  # updates per capture, until the stale-frame test (below) has run


def capture(annotator, steps=None):
    """One RTX capture of an HdrColor annotator as (H, W, 4) half floats (linear RGB, alpha;
    kept in half floats: the server takes them so, the run's .npy is written in float32 off the
    step): `steps` updates of --subframes subframes (default: capture_steps; with 2, the first
    update's frame can still be the scene before the change)."""
    for _ in range(steps or capture_steps):
        rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0)
    for _ in range(20):  # a new render product needs a few updates before it has data
        data = read(annotator)
        if data is not None:
            return data
        rep.orchestrator.step(rt_subframes=args.subframes, delta_time=0.0)
    raise RuntimeError("the HdrColor annotator returned no data")


latency = 3  # --capture direct: updates by which the annotator's frame trails its render


def take(annotator, updates=None):
    """A step's capture: with --capture direct `updates` app updates (default: --subframes, and
    `latency` more for the last subframe's render to reach the annotator), else `capture`."""
    if args.capture == "replicator":
        return capture(annotator, None if updates is None else 1)
    kit = omni.kit.app.get_app()
    for _ in range(args.subframes + latency if updates is None else updates):
        kit.update()
    data = read(annotator)
    return data if data is not None else capture(annotator)


def frame_box(rgba):
    """covered_box of a frame as `read` gives it (on the GPU: found there, ~1 ms at 1080p
    against ~3.5 on the CPU)."""
    if isinstance(rgba, np.ndarray):
        return covered_box(rgba)
    covered = rgba[..., 3] > 0
    rows = torch.nonzero(covered.any(dim=1)).flatten()
    cols = torch.nonzero(covered.any(dim=0)).flatten()
    if not rows.numel():
        return (0, 0, 0, 0)
    return tuple(int(v) for v in torch.stack([cols[0], rows[0], cols[-1] + 1,
                                              rows[-1] + 1]).tolist())  # fmt: skip


def on_cpu(rgba):
    """A frame or part of one as a NumPy array."""
    return rgba if isinstance(rgba, np.ndarray) else rgba.cpu().numpy()


def stale_frame_test(first, trials=3):
    """Whether one update gives the frame of the scene as it was just set: the target moved
    sideways by a tenth of its distance and back, `trials` times each way; each time the box
    its alpha covers after one update must be nearer (by 3 x) the box after two more updates
    (the settled frame) than the box before the move (a stale frame: the reverse). Box edges
    can jump by some pixels between updates (thin parts at grazing angles, the upscaler's
    jitter), against a move of ~1/10 of the width. Returns (current, the trials): current None
    when the test cannot tell (the target out of the frame, or moving less than 1/40 of it)."""
    cam = first.world_from_camera
    pose_a = np.asarray(first.target_pose, float)
    pose_b = pose_a.copy()
    pose_b[:3, 3] += cam[:3, 0] * 0.1 * np.linalg.norm(pose_a[:3, 3] - cam[:3, 3])
    set_transform(main_cam.GetPrim(), cam)
    set_transform(target.GetPrim(), pose_a)
    before = frame_box(capture(hdr, 2))
    trials_out, current = [], True
    for i in range(2 * trials):
        set_transform(target.GetPrim(), pose_b if i % 2 == 0 else pose_a)
        once = frame_box(capture(hdr, 1))
        settled = frame_box(capture(hdr, 2))
        moved = int(np.abs(np.subtract(settled, before)).max())
        error = int(np.abs(np.subtract(once, settled)).max())  # from the settled frame
        stale = int(np.abs(np.subtract(once, before)).max())  # from the frame before
        trials_out.append({"once": once, "settled": settled, "moved_px": moved,
                           "error_px": error, "from_before_px": stale})  # fmt: skip
        if settled == (0, 0, 0, 0) or moved < args.width / 40:
            current = None
        elif current is not None and 3 * error >= stale:
            current = False
        before = settled
    return current, trials_out


def frame_latency(first, trials=3, most=6):
    """How many app updates after a render its frame reaches the annotator: the target moved
    sideways by a tenth of its distance and back, `trials` times each way, the frame read after
    each single update; the first update whose box is nearer (by 3 x) the settled frame's than
    the box before the move is the one after the first render of the move, `latency` updates
    later. Returns (the largest over the trials, the updates each needed); None when the test
    cannot tell (the target out of the frame, moving less than 1/40 of it, or no update of
    `most` giving the new frame)."""
    cam = first.world_from_camera
    pose_a = np.asarray(first.target_pose, float)
    pose_b = pose_a.copy()
    pose_b[:3, 3] += cam[:3, 0] * 0.1 * np.linalg.norm(pose_a[:3, 3] - cam[:3, 3])
    set_transform(main_cam.GetPrim(), cam)
    set_transform(target.GetPrim(), pose_a)
    before = frame_box(capture(hdr, 2))
    kit = omni.kit.app.get_app()
    needed, found = [], True
    for i in range(2 * trials):
        set_transform(target.GetPrim(), pose_b if i % 2 == 0 else pose_a)
        boxes = []
        for _ in range(most):
            kit.update()
            boxes.append(frame_box(read(hdr)))
        settled = frame_box(capture(hdr, 2))
        if settled == (0, 0, 0, 0) or np.abs(np.subtract(settled, before)).max() < args.width / 40:
            found = False
        new = [3 * np.abs(np.subtract(b, settled)).max() < np.abs(np.subtract(b, before)).max()
               for b in boxes]  # fmt: skip
        needed.append(new.index(True) + 1 if any(new) else None)
        before = settled
    if not found or None in needed:
        return None, needed
    return max(needed) - 1, needed


def transparent(render_product):
    """Alpha 0 where no geometry is hit and no background composited (the Earth goes there),
    colour not premultiplied: the render product's compositing attributes (the global
    /rtx/post/backgroundZeroAlpha settings alone leave alpha at 1 in HdrColor)."""
    path = render_product.path if hasattr(render_product, "path") else str(render_product)
    prim = stage.GetPrimAtPath(path)
    for name, value in (("omni:rtx:post:compositing:enabled", True),
                        ("omni:rtx:post:compositing:doComposite", False),
                        ("omni:rtx:post:compositing:outputAlpha", True),
                        ("omni:rtx:post:compositing:premultiply", False)):  # fmt: skip
        attr = prim.GetAttribute(name) or prim.CreateAttribute(name, Sdf.ValueTypeNames.Bool)
        attr.Set(value)


settings = carb.settings.get_settings()
settings.set("/rtx/post/backgroundZeroAlpha/enabled", True)
settings.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", False)
settings.set("/rtx/post/backgroundZeroAlpha/outputAlphaInComposite", True)
# a dark scene lit by one light: no auto exposure, no tone mapping on the HDR output
settings.set("/rtx/post/histogram/enabled", False)
settings.set("/rtx/sceneDb/ambientLightIntensity", 0.0)
settings.set("/rtx/indirectDiffuse/enabled", True)
# the renderer and its antialiasing (Isaac Sim 6.1's settings; set again once the camera's
# render product exists: Isaac sets the antialiasing back when one is made)
if args.renderer == "pathtracing":
    RENDER_SETTINGS = {"/rtx/rendermode": "PathTracing", "/rtx/pathtracing/spp": args.spp,
                       "/rtx/pathtracing/totalSpp": args.spp * args.subframes,
                       "/rtx/pathtracing/optixDenoiser/enabled": True}  # fmt: skip
else:
    RENDER_SETTINGS = {
        "/rtx/rendermode": "RealTimePathTracing",
        "/rtx/post/aa/op": {"none": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}[args.aa],
        "/rtx/post/dlss/execMode": {"performance": 0, "balanced": 1, "quality": 2,
                                    "auto": 3}[args.dlss_mode],
        "/rtx/rtpt/spp": args.spp}  # fmt: skip


def render_settings():
    """Set the renderer's settings; those that did not hold (none expected)."""
    for key, value in RENDER_SETTINGS.items():
        settings.set(key, value)
    return {k: settings.get(k) for k, v in RENDER_SETTINGS.items() if settings.get(k) != v}


render_settings()

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.Xform.Define(stage, "/World")

# the first step sets up the scene and its calibrations
stage0 = first.stage
sun0 = stage0.sun(first.when)

# the Sun: a distant light shines along its -Z; a 5772 K blackbody colour (the camera model)
light = UsdLux.DistantLight.Define(stage, "/World/Sun")
light.CreateIntensityAttr(args.sun_intensity)
light.CreateAngleAttr(0.53)
light.CreateEnableColorTemperatureAttr(True)
light.CreateColorTemperatureAttr(5772.0)
light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
set_transform(light.GetPrim(), facing(sun0))

# the USD models checked before any is referenced (refused: no default prim, a reference to
# it bringing nothing; a reset of the transform stack, which would not follow the pose; no
# visible render geometry)
for model in sorted(({e["model"] for e in plan} | {target_model}) - {BUILTIN}):
    print(f"model {model}: {check_usd(model)}", flush=True)
# the target: a box bus with two solar panels, or a given asset, under a prim that moves
gold, panel, white = satellite_materials(stage, "/World/Looks")
target = UsdGeom.Xform.Define(stage, "/World/Target")
if args.target_usd:  # its child untyped: the file's default prim keeps its own type (a Mesh too)
    asset = stage.DefinePrim("/World/Target/Asset")
    asset.GetReferences().AddReference(target_model)
    # RTX draws one dome light, which has to be the Earth's
    for path in drop_domes(asset):
        print(f"the model's dome light {path} is left out: the scene's light is the Sun and the "
              "Earth", flush=True)  # fmt: skip
else:
    satellite(stage, "/World/Target", gold, panel, white)
# the other vehicles: instances of one prototype per model (the built-in satellite, a USD file),
# hidden until the steps pose them (the calibrations and the frame-latency tests without them)
vehicles = build_vehicles(
    stage, plan, [first.object(oid).pose for oid in roster.ids],
    builtin=lambda st, root: satellite(st, root, *satellite_materials(st, f"{root}/Looks")))

# the calibration panel, far from the target's cameras: square to the Sun, albedo 0.5
ALBEDO = 0.5
# RTX's UsdPreviewSurface diffuse is not Lambertian: relative to normal incidence it is weighted
# by (1 - F(theta)) / (1 - F0), F Schlick's Fresnel with F0 = 0.04 (ior 1.5), even with no
# specular colour (measured on Isaac Sim 6.1, any roughness: 0.968, 0.877, 0.615, 0.367 at 60,
# 70, 80, 85 deg, as the formula). Under a uniform dome it gives its cosine-weighted mean, 20/21
F0 = 0.04


def diffuse_weight(cos_theta):
    """RTX's diffuse response at incidence theta relative to a Lambertian one (1 at normal)."""
    c = np.clip(cos_theta, 0.0, 1.0)
    return (1 - (F0 + (1 - F0) * (1 - c) ** 5)) / (1 - F0)


UNIFORM_WEIGHT = (1 - (F0 + (1 - F0) / 21)) / (1 - F0)  # 2 int_0^1 w(mu) mu dmu
cal_centre = np.array([0.0, 0.0, -500.0])
grey = UsdShade.Material.Define(stage, "/World/Looks/Calibration")
shader = UsdShade.Shader.Define(stage, "/World/Looks/Calibration/Surface")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(ALBEDO, ALBEDO,
                                                                            ALBEDO))
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
grey.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
plane = UsdGeom.Mesh.Define(stage, "/World/Calibration")
plane.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
plane.CreateFaceVertexCountsAttr([4])
plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
plane.CreateNormalsAttr([(0, 0, 1)] * 4)
plane.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(grey)
m = facing(sun0)  # the panel's normal along the Sun
m[:3, 3] = cal_centre
set_transform(plane.GetPrim(), m)
x0 = m[:3, 0]

# cameras: USD apertures in mm for a horizontal field of view; the matching pinhole K
focal_mm = 24.0
h_ap = 2 * focal_mm * math.tan(math.radians(args.hfov_deg) / 2)
fx = args.width * focal_mm / h_ap
K = np.array([[fx, 0.0, args.width / 2], [0.0, fx, args.height / 2], [0.0, 0.0, 1.0]])


def camera(path):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal_mm)
    cam.CreateHorizontalApertureAttr(h_ap)
    cam.CreateVerticalApertureAttr(h_ap * args.height / args.width)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1e5))
    return cam


main_cam = camera("/World/Camera")
cal_cam = camera("/World/CalibrationCamera")
# looking at the panel from the Sun's side, its centre filling the image centre
set_transform(cal_cam.GetPrim(), look_at_gl(cal_centre + 3.0 * sun0, cal_centre, up=x0))

args.output.mkdir(parents=True, exist_ok=True)
rp_cal = rep.create.render_product("/World/CalibrationCamera", (args.width, args.height))
hdr_cal = rep.AnnotatorRegistry.get_annotator("HdrColor")
hdr_cal.attach([rp_cal])
h2, w2 = args.height // 2, args.width // 2


def panel_radiance(tolerance=0.01, tries=40, settle=1):
    """HdrColor at the centre of the calibration panel (RGB), once two captures in a row agree
    within `tolerance`, after at least `settle` captures (RTX loads a new dome texture over
    several updates, black meanwhile)."""
    last = None
    for i in range(tries):
        data = capture(hdr_cal, 2)
        value = data[h2 - 8 : h2 + 8, w2 - 8 : w2 + 8, :3].astype(np.float64).reshape(-1, 3)
        value = value.mean(axis=0)
        agree = last is not None and np.all(np.abs(value - last) <= tolerance * np.abs(last)
                                            + 1e-9)  # fmt: skip
        if agree and i + 1 >= settle:
            return value
        last = value
    raise RuntimeError("the calibration panel did not settle")


k_rgb = np.array(panel_radiance() / ALBEDO, np.float64)
print("k_rgb of the light (HdrColor per unit albedo at normal incidence):", k_rgb.round(5),
      flush=True)  # fmt: skip

# --- the Earth's light: maps along the orbit, made when the sequence needs them --------------

FACES = np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1],
                  [1, 0, -1], [0, 1, -1], [-1, 0, -1], [0, -1, -1]], float)  # fmt: skip
FACES /= np.linalg.norm(FACES, axis=1, keepdims=True)
_face_weights = {}


def brightest_face(radiance):
    """The brightest light (per unit albedo, the light's units) a map gives a face facing the
    Earth or the horizon: (1 / pi) max over FACES of the integral of L max(0, n.d) dOmega (the
    weights of a map's size kept: one product a map)."""
    h, w = radiance.shape[:2]
    wt = _face_weights.get((h, w))
    if wt is None:
        dirs = latlong_directions(w)
        el = np.arcsin(np.clip(dirs[..., 2], -1, 1))
        d_omega = (np.pi / h) * (2 * np.pi / w) * np.cos(el)
        weights = np.clip(dirs.reshape(-1, 3) @ FACES.T, 0, None) * (d_omega.reshape(-1, 1)
                                                                     / np.pi)  # fmt: skip
        wt = np.ascontiguousarray(weights.T, dtype=np.float32)
        _face_weights[(h, w)] = wt
    return float((wt @ np.ascontiguousarray(radiance.reshape(-1, 3), dtype=np.float32)).max())


server, earth_light, dome_rgb = None, None, None
textures = args.output / "earthshine"
if args.globe:
    server = EarthServer.start(args.globe, args.server_python, vram=args.server_vram,
                               tiles=args.tiles if args.compose else None,
                               quality=args.earth_quality,
                               tiled_px=args.server_tiled_px,
                               handover=args.server_handover,
                               reuse=args.server_reuse,
                               reanchor=args.server_reanchor,
                               sky_earth=args.sky_earth)  # fmt: skip
    errors.closers.append(server.close)
    # the server's maps are in its units: in this light's, k_rgb / the server's per channel,
    # given by the dome's colour and intensity (the server's file is the texture as it is)
    dome_rgb = k_rgb / np.array(server.k_rgb, np.float64)

    def dome_light(path, radiance):
        """A map as the dome's texture (its path) and the light of the brightest face it
        gives in this light's units; made in a thread as the map arrives (EarthLightLoop)."""
        path = Path(path)
        if radiance is None:  # OpenCV's reader: read_hdr's floats in 1/5 of the time
            radiance = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1]
        elif not path.exists():
            # Write directly on local NTFS instead of waiting for WSL /mnt/c behind PNG backlog
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part" + path.suffix)
            cv2.imwrite(str(part), np.ascontiguousarray(radiance[..., ::-1], np.float32))
            os.replace(part, path)
        return str(path.resolve()), brightest_face(radiance * dome_rgb.astype(np.float32))

    def env_start(frame, utc, width, out, raw=False):
        """Ask the server for raw floats without waiting for WSL /mnt/c .hdr writes; dome_light
        writes the .hdr locally on NTFS in ~2-3 ms."""
        if raw and server.protocol >= 2:
            pending = server.environment_async(frame, utc, width, None, raw=True)
            out_str = str(out)

            class LocalPending:
                def result(self):
                    pending.result()
                    return out_str

                def on_ready(self, fn):
                    pending.on_ready(lambda _p, rad: fn(out_str, rad))

            return LocalPending()
        return server.environment_async(frame, utc, width, out, raw=raw)

    earth_light = EarthLightLoop(server.environment, textures, args.environment_every,
                                 args.environment_width, start=env_start,
                                 prepare=dome_light, raw=args.environment_raw)  # fmt: skip
    errors.closers.append(earth_light.close)


def exposure_gain(sun, earth):
    """The gain on every light that brings the step's brightest face (the Sun's share `sun`
    plus the Earth's brightest face `earth`) back to ~1: 1 in daylight, more in the shadow."""
    budget = sun + earth
    return float(np.clip(1.0 / budget, 1.0, max(args.max_gain, 1.0))) if budget > 0 else 1.0


dome, per_unit, earthshine_check, load_updates, dome_switches = None, None, None, 0, []
if earth_light:
    # the Earth's light as a dome light. Isaac maps a latlong texture with the horizontal
    # directions turned by 180 deg about the stage's Z from orbital-worlds's layout (measured on
    # Isaac Sim 6.1): the dome is turned back. RTX draws a single dome light (with several, the
    # last defined wins): the maps are blended in its texture
    textures.mkdir(parents=True, exist_ok=True)
    uniform = textures / "dome-uniform.hdr"
    cv2.imwrite(str(uniform), np.ones((64, 128, 3), np.float32))
    dome = UsdLux.DomeLight.Define(stage, "/World/Earthshine")
    dome.CreateTextureFormatAttr("latlong")
    UsdGeom.Xformable(dome).AddRotateZOp().Set(180.0)
    # a light, not a background: hidden from the camera (its colour would bleed into the
    # target's antialiased edges)
    dome.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    dome.CreateTextureFileAttr(str(uniform.resolve()))
    dome.CreateIntensityAttr(1000.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    # the dome's radiance per unit of texture and intensity: the panel under a uniform dome,
    # turned away from the Sun (the Sun is never switched off: RTX can miss a light's intensity
    # set back to its value)
    away = facing(-sun0)
    away[:3, 3] = cal_centre
    set_transform(plane.GetPrim(), away)
    set_transform(cal_cam.GetPrim(), look_at_gl(cal_centre - 3.0 * sun0, cal_centre, up=x0))
    per_unit = float(panel_radiance().mean() / ALBEDO / 1000.0 / UNIFORM_WEIGHT)
    # from here the dome's texels are in the server's units: its colour and intensity per unit
    # of gain bring them to this light's (RTX scales a dome's light by its colour per channel
    # as by its texture: measured to 0.1 %)
    dome_scale = float(dome_rgb.max())
    dome.GetColorAttr().Set(Gf.Vec3f(*(float(c) for c in dome_rgb / dome_scale)))
    dome.GetIntensityAttr().Set(dome_scale / per_unit)
    # how many single updates a new texture needs before a capture lights the panel (away from
    # the Sun) as it settles: uniform domes of the maps' size, a new file each time as the maps,
    # alternately twice and once as bright, a capture of one update right after the switch
    # against the settled panel; none when it is within 2 % twice in a row (measured on Isaac
    # Sim 6.1, 1080p: 0.6 % at 16 or 4 subframes, 3 % at 1)
    size = (args.environment_width // 2, args.environment_width, 3)

    def switch_error(i, updates):
        path = textures / f"dome-switch-{i}.hdr"
        cv2.imwrite(str(path), np.full(size, 2.0 if i % 2 == 0 else 1.0, np.float32))
        dome.GetTextureFileAttr().Set(str(path.resolve()))
        for _ in range(updates):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
        once = capture(hdr_cal, 1)[h2 - 8 : h2 + 8, w2 - 8 : w2 + 8, :3].astype(np.float64)
        settled = float(panel_radiance().mean())
        dome_levels[i % 2] = settled
        return float(once.mean() / settled - 1)

    dome_levels = [0.0, 0.0]  # the settled panel under the texture of 2 and that of 1
    panel_radiance()
    for load_updates in range(9):
        switch_errors = [switch_error(2 * load_updates + k, load_updates) for k in (0, 1)]
        dome_switches.append({"updates": load_updates, "errors": switch_errors})
        if max(abs(e) for e in switch_errors) <= 0.02:  # (not `errors`: the error answer's)
            break
    print(f"a new dome texture lights a capture after {load_updates} single updates "
          f"(errors {dome_switches})", flush=True)  # fmt: skip
    # twice the texture has to light the panel twice as much: else the light on it is not this
    # dome's, and neither the calibration nor the Earth's light means anything
    if not 1.8 <= dome_levels[0] / max(dome_levels[1], 1e-30) <= 2.2:
        raise RuntimeError("the Earth's dome light does not light the scene (a texture twice as "
                           f"bright took the panel from {dome_levels[1]:.3g} to "
                           f"{dome_levels[0]:.3g}): is there another dome light in it?")
    # check: the panel facing the Earth (nadir) and each horizontal direction away from the Sun,
    # lit by the first map alone (with its gain), against the irradiance of the map, albedo E/pi
    first_map, new = earth_light.at(first)
    first_texture, peak0 = earth_light.prepared
    check_gain = exposure_gain(0.0, peak0)
    dome.GetTextureFileAttr().Set(first_texture)
    dome.GetIntensityAttr().Set(check_gain * dome_scale / per_unit)
    env = read_hdr(first_map).astype(np.float64) * dome_rgb  # in this light's units
    dirs = latlong_directions(env.shape[1])
    el = np.arcsin(np.clip(dirs[..., 2], -1, 1))
    d_omega = (np.pi / env.shape[0]) * (2 * np.pi / env.shape[1]) * np.cos(el)
    earthshine_check = {}
    for name, normal in (("down", (0.0, 0.0, -1.0)), ("forward", (1.0, 0.0, 0.0)),
                         ("left", (0.0, 1.0, 0.0)), ("back", (-1.0, 0.0, 0.0)),
                         ("right", (0.0, -1.0, 0.0))):  # fmt: skip
        n = np.array(normal)
        if n @ sun0 > -0.05:  # sunlit (the Sun is never switched off)
            continue
        side = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.5 else np.array([1.0, 0.0, 0.0])
        a = np.cross(side, n)
        a /= np.linalg.norm(a)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([a, np.cross(n, a), n], axis=1)  # the panel's normal along n
        pose[:3, 3] = cal_centre
        set_transform(plane.GetPrim(), pose)
        set_transform(cal_cam.GetPrim(), look_at_gl(cal_centre + 3.0 * n, cal_centre, up=side))
        weight = np.clip(dirs @ n, 0, None)
        weight = weight * diffuse_weight(weight)  # the panel as RTX shades it
        predicted = ALBEDO * (env * (weight * d_omega)[..., None]).sum(axis=(0, 1)) / np.pi
        measured = panel_radiance(settle=8) / check_gain
        ratio = measured / np.maximum(predicted, 1e-30)
        earthshine_check[name] = {"predicted": predicted.tolist(), "measured": measured.tolist(),
                                  "ratio": ratio.tolist()}  # fmt: skip
        print(f"earthshine on a panel facing {name} (gain {check_gain:.3g}): predicted "
              f"{predicted.round(8)}, measured {measured.round(8)}, ratio {ratio.round(3)}",
              flush=True)  # fmt: skip
    # RTX's dome sometimes lights at about half for a whole run (Isaac Sim 6.1: 4 runs in 20,
    # the calibration ~17 % low and the check 0.37-0.62); within ~3 % otherwise
    worst = max((abs(r - 1) for c in earthshine_check.values() for r in c["ratio"]), default=0)
    earthshine_check["ok"] = bool(worst <= 0.1)
    if not earthshine_check["ok"]:
        print(f"WARNING: the earthshine check is off by {100 * worst:.0f} %: RTX lit the dome "
              "wrongly in this process, its earthshine is wrong (run it again)", flush=True)
hdr_cal.detach([rp_cal])
rp_cal.destroy()

# --- the steps: render each as it comes --------------------------------------------------
# The Earth is asked for as soon as a step's state is known (the server renders it while RTX
# renders the target); the frame's files are written in a thread while the server composes the
# box its alpha covers, and are on disk when the step is answered

rp = rep.create.render_product("/World/Camera", (args.width, args.height))
transparent(rp)
# on the GPU (--read gpu), its data is not copied to the CPU at every update (~1 ms each)
hdr = (rep.AnnotatorRegistry.get_annotator("HdrColor", device="cuda") if args.read == "gpu"
       else rep.AnnotatorRegistry.get_annotator("HdrColor"))  # fmt: skip
hdr.attach([rp])
capture(hdr, 2)  # the render product's first data
unset = render_settings()
if unset:
    print(f"WARNING: settings that did not hold: {unset}", flush=True)
capture(hdr, 2)
stale, stale_trials, latency_needed = None, [], None
if args.capture == "direct":
    # the latency measured (Isaac Sim 6.1, 1080p, zero-delay settings: 2 in every trial seen);
    # 3, the default app's, when the test cannot tell. Each frame is checked below as well
    measured, latency_needed = frame_latency(first)
    latency = 3 if measured is None else measured
    capture_steps = 1
else:
    stale, stale_trials = stale_frame_test(first)
    # auto: one update when the test finds the frame current (Isaac Sim 6.1, 1080p: no lagging
    # frame seen at 4, 8 and 16 subframes over the probes and runs; at 1 subframe with DLSS, 3
    # of 21 steps of a run lagged although the test had passed: the check of every frame below)
    one = (stale is True if args.capture_steps == "auto"
           else args.capture_steps == "1")  # fmt: skip
    capture_steps = 1 if one else 2
# with one update each frame is checked as well: the bounds of the formation in view (the
# target and the active vehicles) projected for its step and for the step before give how far
# its box should have moved since the last frame; a box that stayed nearer the last frame's than
# where that move puts it lagged, and one more update is taken (at 1 subframe with DLSS: ~1
# frame in 7). The move, not the projected box itself: the bounds' boxes enclose more than the
# silhouette, by an offset that changes little a step. The whole formation's: the alpha box
# covers every vehicle drawn, so the target's alone would find lags that are not
CORNERS = shape_corners(target.GetPrim())  # each shape's box, in the target's frame


def projected_box(world_from_camera, target_pose, poses=()):
    """The box of the bounds of the target's shapes and of the active vehicles' (`poses`: each
    vehicle's pose, None where hidden) in the image for a camera (pixels, clipped to the
    frame; isaac_vehicles.formation_box); None when it cannot be told (a vehicle across the
    camera's plane, none in view)."""
    shapes = [(target_pose, CORNERS)] + [(p, v.corners) for v, p in zip(vehicles, poses,
                                                                         strict=True)
                                         if p is not None]  # fmt: skip
    return formation_box(K, args.width, args.height, world_from_camera, shapes)


def lagging(box, step, poses, last):
    """Whether a frame's alpha box is still the last frame's: `last` is (its alpha box,
    world_from_camera, target_pose, the vehicles' poses) or None. False when the projected move
    is within 4 pixels (nothing to tell apart), a box is empty or cannot be told
    (isaac_vehicles.frame_lags)."""
    if last is None:
        return False
    return frame_lags(box, last[0], projected_box(step.world_from_camera, step.target_pose,
                                                  poses),
                      projected_box(*last[1:]))  # fmt: skip


if args.capture == "direct":
    print(f"frame latency: a render reaches the annotator {latency} updates later (updates to "
          f"the new frame {latency_needed}): {args.subframes + latency} updates a capture",
          flush=True)  # fmt: skip
else:
    print(f"stale-frame test: one update gives "
          f"{ {True: 'the current frame', False: 'the frame before', None: 'no answer'}[stale]} "
          f"(box errors {[t['error_px'] for t in stale_trials]} px, moves "
          f"{[t['moved_px'] for t in stale_trials]} px): {capture_steps} update(s) a capture",
          flush=True)  # fmt: skip
if stale is False and capture_steps == 1:
    print("WARNING: --capture-steps 1 with a frame that lags one update", flush=True)
writer = RunWriter(args.output, args.width, args.height, K, stage0, engine="isaac-sim-rtx",
                   k_rgb=k_rgb.tolist(),
                   extra={"asset": args.target_usd or "built-in",
                          "earthshine": {"dome_per_unit": per_unit, "check": earthshine_check,
                                         "dome_rgb": (dome_rgb.tolist() if dome_rgb is not None
                                                      else None),
                                         "load_updates": load_updates,
                                         "switches": dome_switches},
                          "hdr": "HdrColor: linear RGB and alpha (zero-alpha background)",
                          "capture": {"preset": preset, "subframes": args.subframes,
                                      "updates": capture_steps,
                                      "spp": args.spp, "path": args.capture,
                                      "latency": latency,
                                      "latency_trials": latency_needed,
                                      "renderer": args.renderer, "aa": args.aa,
                                      "dlss_mode": args.dlss_mode, "read": args.read,
                                      "settings": {k: settings.get(k)
                                                   for k in RENDER_SETTINGS},
                                      "stale_frame_test": {"current": stale,
                                                           "trials": stale_trials}},
                          "raw_dropped": args.drop_raw,
                          "earth": {"quality": args.earth_quality,
                                    "environment_raw": args.environment_raw},
                          **run_objects(roster, plan)},
                   background=True, arrays=not args.drop_raw)  # fmt: skip
errors.closers.append(writer.close)  # (on an error: run.json with the frames finished)
files = ThreadPoolExecutor(1)  # the frame's float32 copy and its writing, in order
errors.closers.append(files.shutdown)
# the first step's map is the check's, already on the dome
earth_peak, map_path, last = (peak0, first_map, None) if earth_light else (0.0, None, None)
shown = None  # the last frame taken: its alpha box, camera and poses
pipeline = (args.steps != "-") if args.pipeline is None else args.pipeline
pipeline = bool(pipeline and args.compose and server)
kit_pipe = bool(pipeline and args.capture == "direct" and latency > 0)
in_flight = None
last_done = None


def finish_in_flight():
    global in_flight, last_done
    if in_flight is None:
        return
    (pending, ans, tms, writ, sname, log_line, st0, st1, st2, st3, st_send,
     box_p, new_p, ret_p) = in_flight
    in_flight = None
    tw0 = time.perf_counter()
    composed = pending.result()
    tw1 = time.perf_counter()
    ans["composed"] = composed["out"]
    if args.timing:
        tms["server"] = composed.get("profile")
    if not args.drop_raw:
        writ.result()
        writer.wait(sname)
    tw2 = time.perf_counter()
    if args.timing:
        ref = last_done if last_done is not None else st0
        tms.update(lights=1e3 * (st1 - st0), frame=1e3 * (st2 - st1), files=1e3 * (st3 - st2),
                   compose=1e3 * ((st_send - st3) + (tw1 - tw0)),
                   files_wait=1e3 * (tw2 - tw1), step=1e3 * (tw2 - ref),
                   bbox=list(box_p), new_map=bool(new_p), retakes=ret_p)  # fmt: skip
        ans["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                         for k, v in tms.items()}  # fmt: skip
    last_done = tw2
    reply(stream=_replies, **ans)
    print(log_line, flush=True)


def _request_earth(st, stg):
    return server.earth(st.world_from_camera, K, args.width, args.height, stg,
                        st.utc, scale=args.compose_scale,
                        supersample=args.compose_supersample,
                        supersample_where=args.compose_supersample_where)  # fmt: skip


rtx_queue = deque()
kit_u = 0
kit_app = omni.kit.app.get_app() if kit_pipe else None


def emit_rtx_frame(rec, rgba):
    """Consume a settled HdrColor buffer from Kit's latency ring and submit compose_async."""
    global in_flight, last
    t_got = time.perf_counter()
    st, stg, whn, pos, shn, gn, ep, mp, nw, st0, st1, frame_ms = (
        rec["step"], rec["stage"], rec["when"], rec["poses"], rec["shine"], rec["gain"],
        rec["earth_peak"], rec["map_path"], rec["new"], rec["t0"], rec["t1"], rec["frame_ms"],
    )
    prev_err_name = errors.name
    errors.name = st.name
    try:
        box = frame_box(rgba)
        x0, y0, x1, y1 = box
        part = on_cpu(rgba[y0:y1, x0:x1])
        whole = None if args.drop_raw else rgba if isinstance(rgba, np.ndarray) else rgba.clone()
        writ = files.submit(
            lambda frame_rgba, **entry: writer.add(
                rgba=on_cpu(frame_rgba) if frame_rgba is not None else None, **entry),
            whole, name=st.name, utc=st.utc, world_from_camera=st.world_from_camera,
            frame=stg, target_quaternion_wxyz=st.raw["target"].get("quaternion_wxyz"),
            sunlight_rgb=shn.round(6).tolist(), gain=gn, earthshine_peak=ep,
            earthshine=str(mp) if mp else None,
            updates=args.subframes, **frame_objects(roster.ids, pos))  # fmt: skip
        ans = {"name": st.name,
               "rgba": None if args.drop_raw else str(args.output / f"{st.name}.npy"),
               "k_rgb": k_rgb.tolist(), "gain": gn, "sunlight_rgb": shn.round(6).tolist()}
        if len(roster):
            ans["objects"] = active_ids(roster.ids, pos)
        t3 = time.perf_counter()
        log_line = (f"{st.name} {st.utc} sunlight {shn.round(3)} earthshine {ep:.3g} "
                    f"gain {gn:.3g} box {box}")
        finish_in_flight()
        dt = (whn - last).total_seconds() if last else 0.0
        t_s0 = time.perf_counter()
        pending = server.compose_async(
            st.world_from_camera, K, args.width, args.height, stg, st.utc, part,
            k_rgb, args.output / "composed" / f"{st.name}.png", gain=gn, dt=dt,
            scale=args.compose_scale, supersample=args.compose_supersample, earth=rec["earth"],
            supersample_where=args.compose_supersample_where, bbox=box,
            reply="png" if args.compose_png else "none", profile=args.timing)  # fmt: skip
        t_send = time.perf_counter()
        last = whn
        # Immediately queue Earth for the next frame already rendering in Kit's pipeline
        if rtx_queue and rtx_queue[0]["earth"] is None:
            rtx_queue[0]["earth"] = _request_earth(rtx_queue[0]["step"], rtx_queue[0]["stage"])
        # Store pseudo-timestamps so finish_in_flight computes exact lights/frame/files/compose ms
        in_flight = (pending, ans, {}, writ, st.name, log_line, st0, st1,
                     st1 + 1e-3 * frame_ms, st1 + 1e-3 * frame_ms + (t3 - t_got),
                     st1 + 1e-3 * frame_ms + (t3 - t_got) + (t_send - t_s0), box, nw, 0)
    finally:
        errors.name = prev_err_name


def step_kit(n, rec_for_time=None):
    global kit_u
    for _ in range(n):
        tu0 = time.perf_counter()
        kit_app.update()
        tu1 = time.perf_counter()
        if rec_for_time is not None:
            rec_for_time["frame_ms"] += 1e3 * (tu1 - tu0)
        kit_u += 1
        if rtx_queue and rtx_queue[0]["ready_at"] == kit_u:
            rec = rtx_queue.popleft()
            data = read(hdr)
            if data is None:
                data = capture(hdr)
            emit_rtx_frame(rec, data)


def drain_rtx():
    while rtx_queue:
        step_kit(1)


errors.install()  # (again: in case Kit set a hook of its own during the calibrations)
for step in steps:
    t0 = time.perf_counter()
    times = {}
    errors.name = step.name  # (an error answered with the step's name)
    poses = roster.poses(step)  # the other vehicles' (None: hidden); a new id is an error
    stage, when = step.stage, step.when
    earth = None
    if args.compose and server and not kit_pipe:  # rendered by the server while RTX renders
        earth = _request_earth(step, stage)
    # the Sun along the ephemeris, dimmed and reddened by the Earth's shadow
    sun = stage.sun(when)
    # (its intensity set at 1 AU, scaled to the date's Earth-Sun distance, as the Earth's light)
    shine = stage.sunlight(when)
    peak = float(shine.max())
    new = False
    if earth_light:  # the Earth's light for this step's state
        map_path, new = earth_light.at(step)
        if new:  # its texture and brightest face, made as it arrived
            if kit_pipe and rtx_queue:
                drain_rtx()  # flush frames still lit by the previous dome texture
            texture, earth_peak = earth_light.prepared
            dome.GetTextureFileAttr().Set(texture)
    set_transform(light.GetPrim(), facing(sun))
    gain = exposure_gain(peak * float(k_rgb.max()), earth_peak)
    light.GetIntensityAttr().Set(args.sun_intensity * peak * gain)
    light.GetColorAttr().Set(Gf.Vec3f(*(float(c) for c in (shine / peak if peak > 0 else
                                                            np.ones(3)))))  # fmt: skip
    if earth_light:
        dome.GetIntensityAttr().Set(gain * dome_scale / per_unit)
        for _ in range(load_updates if new else 0):  # until RTX lights with the new texture
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
    set_transform(target.GetPrim(), step.target_pose)
    set_transform(main_cam.GetPrim(), step.world_from_camera)
    pose_vehicles(vehicles, poses)
    t1 = time.perf_counter()
    if kit_pipe:
        rec = {
            "step": step, "stage": stage, "when": when, "poses": poses, "shine": shine,
            "gain": gain, "earth_peak": earth_peak, "map_path": map_path, "new": new,
            "t0": t0, "t1": t1, "frame_ms": 0.0,
            "earth": _request_earth(step, stage) if not rtx_queue else None,
            "ready_at": kit_u + args.subframes + latency,
        }
        rtx_queue.append(rec)
        step_kit(args.subframes, rec)
        errors.name = None
        continue
    rgba = take(hdr)
    box = frame_box(rgba)
    retakes = 0
    lags = capture_steps == 1 and lagging(box, step, poses, shown)
    while lags and retakes < 2:
        rgba = take(hdr, 1)  # the frame lagged: one more update
        box = frame_box(rgba)
        retakes += 1
        lags = lagging(box, step, poses, shown)
    # a frame still lagging is no reference for the next step's
    shown = None if lags else (box, step.world_from_camera, step.target_pose, poses)
    t2 = time.perf_counter()
    x0, y0, x1, y1 = box
    part = on_cpu(rgba[y0:y1, x0:x1])  # what the server composes
    # the whole frame for the .npy: on the GPU a copy there (the annotator's buffer is the next
    # update's), brought to the CPU in the files' thread
    whole = None if args.drop_raw else rgba if isinstance(rgba, np.ndarray) else rgba.clone()
    written = files.submit(
        lambda frame_rgba, **entry: writer.add(rgba=on_cpu(frame_rgba) if frame_rgba is not None
                                               else None, **entry),
        whole, name=step.name, utc=step.utc, world_from_camera=step.world_from_camera,
        frame=stage, target_quaternion_wxyz=step.raw["target"].get("quaternion_wxyz"),
        sunlight_rgb=shine.round(6).tolist(), gain=gain, earthshine_peak=earth_peak,
        earthshine=str(map_path) if map_path else None,
        updates=(args.subframes + latency if args.capture == "direct" else capture_steps)
        + retakes, **frame_objects(roster.ids, poses))  # fmt: skip
    answer = {"name": step.name,
              "rgba": None if args.drop_raw else str(args.output / f"{step.name}.npy"),
              "k_rgb": k_rgb.tolist(), "gain": gain, "sunlight_rgb": shine.round(6).tolist()}
    if len(roster):  # the vehicles drawn besides the target
        answer["objects"] = active_ids(roster.ids, poses)
    t3 = time.perf_counter()
    log_line = (f"{step.name} {step.utc} sunlight {shine.round(3)} earthshine {earth_peak:.3g} "
                f"gain {gain:.3g} box {box}")
    if pipeline:
        finish_in_flight()
        dt = (when - last).total_seconds() if last else 0.0
        pending = server.compose_async(
            step.world_from_camera, K, args.width, args.height, stage, step.utc, part,
            k_rgb, args.output / "composed" / f"{step.name}.png", gain=gain, dt=dt,
            scale=args.compose_scale, supersample=args.compose_supersample, earth=earth,
            supersample_where=args.compose_supersample_where, bbox=box,
            reply="png" if args.compose_png else "none", profile=args.timing)  # fmt: skip
        t_send = time.perf_counter()
        last = when
        in_flight = (pending, answer, times, written, step.name, log_line, t0, t1, t2, t3,
                     t_send, box, new, retakes)
        errors.name = None
        continue
    if args.compose and server:
        dt = (when - last).total_seconds() if last else 0.0
        composed = server.compose(
            step.world_from_camera, K, args.width, args.height, stage, step.utc, part,
            k_rgb, args.output / "composed" / f"{step.name}.png", gain=gain, dt=dt,
            scale=args.compose_scale, supersample=args.compose_supersample, earth=earth,
            supersample_where=args.compose_supersample_where, bbox=box,
            reply="png" if args.compose_png else "none", profile=args.timing)  # fmt: skip
        answer["composed"] = composed["out"]
        if args.timing:
            times["server"] = composed.get("profile")
    t4 = time.perf_counter()
    if not args.drop_raw:  # the frame's files on disk before it is answered (none to wait for
        written.result()  # with --drop-raw: run.json's entry is written behind the answer)
        writer.wait(step.name)
    last = when
    if args.timing:
        t5 = time.perf_counter()
        times.update(lights=1e3 * (t1 - t0), frame=1e3 * (t2 - t1), files=1e3 * (t3 - t2),
                     compose=1e3 * (t4 - t3), files_wait=1e3 * (t5 - t4),
                     step=1e3 * (t5 - t0), bbox=list(box), new_map=bool(new),
                     retakes=retakes)  # fmt: skip
        answer["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                            for k, v in times.items()}  # fmt: skip
    reply(stream=_replies, **answer)
    errors.name = None
    print(log_line, flush=True)
drain_rtx()
finish_in_flight()
files.shutdown()  # the frames' entries all handed to the writer, then written
writer.close()
if server:
    earth_light.close()
    server.close()  # once the composed images are all written
print("written", args.output, flush=True)
app.close()
