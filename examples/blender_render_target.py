"""Render a satellite in Blender (Cycles), step by step, from the states a simulation sends (its
own dynamics, manoeuvres and control), for orbital-worlds to compose the Earth behind it.

Each step (orbital_worlds.steps: the instant, the target's position, velocity and attitude, the
servicer's camera) is rendered in the target's LVLH frame of that step (the stage: X along the
velocity, Z the zenith, the target at its origin): a manoeuvre of the target moves the stage
with it, a manoeuvre of the servicer moves the camera. --steps steps.jsonl reads them from a
file, --steps - from the standard input as the simulation writes them, and every rendered step
is answered on the standard output (a line `ORBITAL_WORLDS_REPLY {...}`: the paths of its frame
and composed image), so a simulation can run Blender as a subprocess in its loop
(orbital_worlds.client.EngineSession). Without --steps, the examples' trajectory
(orbital_worlds.steps.demo_steps) stands in for a simulation.

Light, from the step's state: a sun lamp along the ephemeris, dimmed and reddened in the
Earth's penumbra and off in its umbra (orbital_worlds.eclipse.sunlight_approx), and the Earth's
own light as Blender's world: a map of the light arriving at the target from the Earth, made
in the loop for the step's state by `orbital-worlds serve` (--globe; through WSL on Windows:
orbital_worlds.client.EarthServer), one every --environment-every seconds of the steps' time
(0: every step); the earthshine on the faces turned to the Earth, and the Earth in the
reflections of the metal. With --compose the server also renders the Earth behind every frame
(the camera look, an automatic exposure following the sequence). The film is transparent: for
each step the linear radiance and alpha go to the run folder, with the cameras and the light's
radiometric calibration (a white Lambertian panel square to the Sun, rendered alone: the units
orbital-worlds renders the Earth in).

The satellite is a procedural one (a bus wrapped in gold foil, two solar wings, a high-gain
antenna) or your own asset: --asset model.glb|gltf|obj|fbx|stl|usd|usdc|usdz|abc|blend, in
metres (--asset-scale otherwise), placed at the target's origin under an empty, "Body", turned
by --asset-rotation (the asset's axes into the target's body axes of the steps). A .blend is
appended: its objects that render (not its cameras and lights) with their materials and packed
textures as they are in the file.

More vehicles (a formation, a crossing): the steps' "objects" (orbital_worlds.steps;
docs/blender-multisatellite.md), all in this one scene, so that the renderer decides which hides
which and casts their shadows on one another: still one frame and one composition a step. The
steps' first declares them (orbital_worlds.steps.ObjectRoster); each is posed at every step and
is out of the render where it is inactive (not seen, no shadow, in no reflection). An object's
"asset": null (the target's model), "builtin" (the procedural satellite) or a model file as
--asset (relative to the working folder; --asset-scale and --asset-rotation apply to it too).
A model is built once and its copies share its meshes and materials; a copy that would not draw
its model as the model draws itself (a reference the copy cannot take with it) is refused
before the first render. The light (the Sun, the Earth's shadow and its light) is the target's
for every vehicle: a close formation (each step records its radius). What is not supported is
refused with a message, never left out: a vehicle the first step did not declare, a vehicle
beyond the camera's far clip, a resumed run whose vehicles or models changed.

--resume skips the steps already done (their frame and, with --compose, their composed image
written), keeping their entries in run.json, so an interrupted run goes on where it stopped
(the in-loop exposure starts again from the first new frame's metering). --cpu renders and
denoises on the CPU, leaving the GPU alone (a test while it is busy). --drop-raw (with
--compose) keeps only the composed image of each step: its raw RGBA (.npy, 14.7 MB a frame at
1280 x 720) is not written (nor, with --eevee-render, its EXR kept), for a video whose frames are
the composed images (~1 MB each instead of ~16 MB).

Each step's time: with --compose the Earth is asked for as soon as the step's state is known
(the server renders it while Blender renders the target); the frame is read back once, in
memory: Cycles' from its render result, EEVEE's drawn off screen (no file; with --eevee-render
through a 32-bit EXR, RLE: lossless and the fastest Blender writes), only the box its alpha
covers is sent, the colour premultiplied as Cycles renders it, and the frame's .npy (the colour
straight: divided by the alpha) is made and written in a thread while the server composes (on
disk when the step is answered; with --drop-raw it is not written). The server writes the
composed PNG behind its answer (complete when it appears, all of them before the run ends;
--compose-png: before the step is answered). A new map of the Earth's light is copied into the
world's image in place as soon as the server has made it, after the step's answer (before the
next step arrives); Cycles' next render rebuilds the world's importance map, kept at 256 x 128
(~5 ms; AUTOMATIC's 4096 x 2048 took ~0.13-0.2 s). --earth-quality realtime asks the server for
its approximate Earth. --timing adds each stage's time to the answers. --preset production:
iterate's render with the composed Earth of results and videos to keep (2 x 2 rays in every
pixel and the tiles' resolution over the whole Earth in view; --server-vram 13, the server's
budget): it needs --compose, and --tiles for the tiles (without them it runs,
with a warning saying what does not apply).

Cycles denoises with OptiX's denoiser where there is an OptiX GPU (NVIDIA's; --denoiser oidn:
OpenImageDenoise, ~50 ms slower at 1080p, nearly the same image: 48-55 dB apart at 32 samples),
else with OpenImageDenoise. Faster, and approximate (measured against the default in the
comparison the docs point to): --samples (the Cycles samples, denoised), --render-box (only the
box the target's bounds project to is rendered: Cycles' time, the denoiser's and the read-back's
scale with it; the denoiser then sees the box alone), --render-scale 0.5 (the frame rendered at
half the resolution, a quarter of the pixels, and the part the target covers upscaled to it:
Catmull-Rom, premultiplied, the alpha with it; softer edges and texture) and --engine eevee
(Blender's rasteriser: shadow maps instead of traced shadows, the Earth's light unshadowed and
its reflections from a probe; drawn as the viewport draws it, off screen: the same image as its
render, ~3 x faster at 1080p; its render, through an EXR, with --eevee-render).

--preset sets these as a whole (each still overridden by its own option): iterate (the
default, where to start: developing, iterating, closed loops), EEVEE drawn off screen at 4
samples in the target's box and the server's realtime Earth (the satellite 29.5 dB in sunlight
and 36.7 dB in eclipse from Cycles' at 128 samples with the exact Earth: --engine cycles
--samples 128 --no-render-box --earth-quality exact); production (results and videos to keep),
iterate's render with the composed Earth above.

    blender -b --python examples/blender_render_target.py -- --output runs/blender-demo \
        --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python --compose
    blender -b --python examples/blender_render_target.py -- --output runs/sim --steps - ...

(on Windows, `blender` is "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe").
Which preset for what, the commands at 1080p (--width 1920 --height 1080) and how to tell which
renderer ran: docs/assets.md, Choosing a preset.
"""

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

try:
    import OpenImageIO as oiio  # Blender's own (5.x ships it): --render-scale's upscaling
except ImportError:
    oiio = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_worlds.client import EarthLightLoop, EarthServer  # noqa: E402
from orbital_worlds.frames import as_utc, intrinsics  # noqa: E402
from orbital_worlds.stage import RunWriter, look_at_gl  # noqa: E402
from orbital_worlds.steps import ObjectRoster, Step, demo_steps, read_steps, reply  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--steps", help="the steps (JSON lines) to render: a file, or - (the "
                    "standard input); default: the examples' trajectory")
parser.add_argument("--utc", default="2026-09-22T22:20:00Z", help="(examples' trajectory)")
parser.add_argument("--lat", type=float, default=21.0, help="(examples' trajectory)")
parser.add_argument("--lon", type=float, default=-157.5, help="(examples' trajectory)")
parser.add_argument("--seconds", type=float, default=6.0, help="(examples' trajectory)")
parser.add_argument("--fps", type=float, default=30.0, help="(examples' trajectory)")
parser.add_argument("--asset", type=Path, help="your satellite (metres), instead of the built-in")
parser.add_argument("--asset-scale", type=float, default=1.0)
parser.add_argument("--asset-rotation", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    metavar=("X", "Y", "Z"), help="the asset's axes turned into the body's: "
                    "Euler angles XYZ (deg, Blender's order), the Body empty's rotation")
parser.add_argument("--keep-objects", action="store_true",
                    help="keep the asset's objects as they come (else its plain meshes, without "
                    "modifiers, shape keys, animation or children, are joined into one: the same "
                    "image, each step's scene update faster)")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--hfov-deg", type=float, default=50.0)
parser.add_argument("--samples", type=int,
                    help="Cycles' samples a pixel (denoised; default 128), EEVEE's with --engine "
                    "eevee (default 16: more change nothing visible, measured up to 64)")
parser.add_argument("--engine", choices=("cycles", "eevee"), default="cycles",
                    help="eevee: Blender's rasteriser, faster and approximate (see above)")
parser.add_argument("--denoiser", choices=("optix", "oidn"), default="optix",
                    help="Cycles' denoiser: OptiX (an NVIDIA GPU's; OpenImageDenoise where there "
                    "is none: the CPU, other GPUs) or OpenImageDenoise (slower, slightly "
                    "different: see above)")
parser.add_argument("--render-box", action=argparse.BooleanOptionalAction, default=False,
                    help="render only the box the target's bounds cover in the frame (a margin "
                    "around): faster, the denoiser seeing the box alone (see above); "
                    "--no-render-box: the whole frame")
parser.add_argument("--render-scale", type=float, choices=(1.0, 0.5, 0.25), default=1.0,
                    help="render at this fraction of the resolution and upscale the target to it "
                    "(bicubic, the alpha with it): faster, softer (see above)")
parser.add_argument("--sun-strength", type=float, default=math.pi,
                    help="the sun lamp's irradiance in Blender's units (pi: a white panel ~1)")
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
                    "3 GB less at the peak at 7168 px for a pause of 1.7-2.0 s at each change of "
                    "patch, the same Earth from run to run)")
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
parser.add_argument("--earth-quality", choices=("exact", "realtime"), default="exact",
                    help="the server's estimator of the Earth (its warp backend): exact, or "
                    "realtime (approximations, for video)")
parser.add_argument("--environment-every", type=float, default=1.0,
                    help="seconds of the steps' time between maps of the Earth's light (0: "
                    "every step)")
parser.add_argument("--environment-width", type=int, default=1024,
                    help="the maps' width (pixels; they are also seen in reflections)")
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
                    "where the Earth is seen grazing, near the limb (grazing: one ray elsewhere; "
                    "1080p: 3 x faster with no limb in view, 1.5 x with it; see "
                    "orbital_worlds.server)")
parser.add_argument("--compose-exposure", type=json.loads, default=None,
                    help="JSON added to every compose request to tune the automatic exposure, "
                    "e.g. '{\"metering\": {\"open_ev\": 0.5}}' or '{\"exposure\": \"frame\"}' "
                    "(the exposure before the live sequence metering; see orbital_worlds.server)")
parser.add_argument("--compose-png", action="store_true",
                    help="the composed PNG written before the step is answered (its encoding, "
                    "~35 ms at 1080p, then on every step's time); by default the server writes "
                    "it behind the answer (complete when it appears; all of them before the "
                    "run ends)")
parser.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=None,
                    help="overlap the server's compose of step N with Blender's render of "
                    "step N+1 (1-frame pipeline; default: on in batch mode, off with --steps -)")
parser.add_argument("--timing", action="store_true",
                    help="each step's answer carries the time of its stages (ms), the server's "
                    "too")
parser.add_argument("--check-earthshine", action="store_true",
                    help="render a white panel facing the Earth and the four horizontal "
                    "directions, lit by the first map alone, against the irradiance it "
                    "predicts (a map turned or mirrored the wrong way fails)")
parser.add_argument("--resume", action="store_true",
                    help="skip the steps already done in --output (kept in its run.json)")
parser.add_argument("--drop-raw", action="store_true",
                    help="with --compose: no raw RGBA (.npy) (EEVEE: each step's EXR deleted once "
                    "composed, keeping the composed image (a video's frames)")
parser.add_argument("--eevee-render", action="store_true",
                    help="with --engine eevee: Blender's render (bpy.ops.render.render, an EXR "
                    "read back) instead of the viewport's drawing off screen (the same image, "
                    "slower: see above)")
parser.add_argument("--cpu", action="store_true",
                    help="render and denoise on the CPU (the GPU left alone)")
# the render's settings as a whole (each still overridden by its own option)
PRESETS = {"iterate": {"engine": "eevee", "samples": 4, "render_box": True,
                       "earth_quality": "realtime"}}  # fmt: skip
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
parser.add_argument("--preset", choices=PRESETS, default="iterate",
                    help="iterate (the default, where to start: fast, approximate; EEVEE drawn "
                    "off screen, 4 samples, the target's box alone, the server's realtime "
                    "Earth); production (results and videos to keep: iterate's "
                    "render with the composed Earth's rays reused from frame to frame, "
                    "--server-reuse world --server-reanchor whole, and --compose-supersample 2 "
                    "where they are not, "
                    "the Earth stable from frame to frame, which needs --compose, and with "
                    "--tiles --server-tiled-px 7168 --server-vram 13, the whole Earth in view "
                    "at the tiles' resolution). Cycles at 128 samples with the exact Earth: "
                    "--engine cycles --samples 128 --no-render-box --earth-quality exact. See "
                    "above and docs/assets.md, Choosing a preset")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
preset = parser.parse_known_args(argv)[0].preset
parser.set_defaults(**PRESETS[preset])
args = parser.parse_args(argv)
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
SCALE = round(1 / args.render_scale)  # the frame rendered SCALE x smaller along each side
if args.width % SCALE or args.height % SCALE:
    parser.error(f"--render-scale {args.render_scale} needs a size divisible by {SCALE}")


# --- the scene -----------------------------------------------------------------------------

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in () if args.cpu else ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):  # the first GPU
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            break
    except TypeError:
        continue
if args.samples is None:
    args.samples = 16 if args.engine == "eevee" else 128
scene.cycles.samples = args.samples
scene.cycles.use_denoising = True
# OptiX's denoiser (an NVIDIA GPU's): ~50 ms a 1080p frame less than OpenImageDenoise on the GPU
# (~3 s on the CPU), the same look (measured); OpenImageDenoise where there is no OptiX device
optix = scene.cycles.device == "GPU" and prefs.compute_device_type == "OPTIX"
scene.cycles.denoiser = "OPTIX" if args.denoiser == "optix" and optix else "OPENIMAGEDENOISE"
scene.cycles.denoising_use_gpu = not args.cpu
if args.denoiser == "optix" and not optix and args.engine == "cycles":
    print("OptiX's denoiser needs an OptiX GPU: OpenImageDenoise instead", flush=True)
scene.render.use_persistent_data = True  # BVH, kernels and the world kept between frames
scene.render.film_transparent = True  # the Earth is orbital-worlds's: alpha 0 behind the target
scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "Standard"  # (EXR output stays scene-linear)
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
scene.render.image_settings.color_mode = "RGBA"
# lossless: the pixels ZIP gives, written in ~8 ms instead of ~19 at 1080p (measured)
scene.render.image_settings.exr_codec = "RLE"
if args.engine == "eevee":
    engines = {e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else (
        "BLENDER_EEVEE_NEXT")
    eevee = scene.eevee
    eevee.taa_render_samples = args.samples
    eevee.taa_samples = args.samples  # (the viewport's, drawn off screen)
    eevee.use_shadows = True
    eevee.use_raytracing = True  # the metal reflects the target's own parts (screen space)
    eevee.ray_tracing_method = "SCREEN"  # and the Earth (the world's probe) beyond them

steps = iter(read_steps(args.steps) if args.steps else
             (Step.from_dict(d, i) for i, d in enumerate(demo_steps(
                 args.utc, args.lat, args.lon, seconds=args.seconds, fps=args.fps))))  # fmt: skip
_sha256 = {}


def file_sha256(path):
    """A file's SHA-256 (None if it is no file), read once."""
    path = Path(path).resolve()
    if path not in _sha256:
        _sha256[path] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return _sha256[path]


def model_key(asset):
    """What a vehicle draws: "builtin" or its model file, resolved from the working folder (an
    object's null asset: the target's model)."""
    if asset is None:
        asset = str(args.asset) if args.asset else "builtin"
    return "builtin" if asset == "builtin" else str(Path(asset).resolve())


def vehicles_meta(roster):
    """The vehicles besides the target as run.json records them, and the content of the model
    each draws (SHA-256; null: the built-in)."""
    keys = {oid: model_key(roster.assets[oid]) for oid in roster.ids}
    return ([{"id": oid, "asset": roster.assets[oid]} for oid in roster.ids],
            {oid: None if k == "builtin" else file_sha256(k) for oid, k in keys.items()})


# the vehicles besides the target: the steps' first declares them (resumed: the run's first,
# done or not), and the scene is built for them once
try:
    opening = next(steps, None)
    roster = ObjectRoster(opening) if opening is not None else None
except ValueError as error:
    raise SystemExit(f"the steps cannot be rendered: {error}") from None
if opening is not None:
    steps = itertools.chain([opening], steps)
    for oid in roster.ids:
        key = model_key(roster.assets[oid])
        if key != "builtin" and not Path(key).is_file():
            raise SystemExit(f"object {oid!r}: its asset {roster.assets[oid]!r} is no file "
                             f"(relative to the working folder, {Path.cwd()})")  # fmt: skip
done = []  # with --resume: the entries of the steps already done, kept in run.json
if args.resume and (args.output / "run.json").exists():
    previous = json.loads((args.output / "run.json").read_text(encoding="utf-8"))
    if roster is not None:  # the same vehicles drawing the same models, or nothing done
        meta, sha = vehicles_meta(roster)
        recorded_sha = (previous.get("provenance") or {}).get("objects_sha256") or {}
        changed = [oid for oid in sha if oid in recorded_sha and recorded_sha[oid] != sha[oid]]
        why = (f"the vehicles differ ({previous.get('objects', [])} recorded, {meta} given)"
               if previous.get("objects", []) != meta else
               f"the model of {', '.join(map(repr, changed))} changed" if changed else None)
        if why:
            raise SystemExit(f"--resume refused: {why}; nothing in {args.output} was changed "
                             "(render into another --output, or start it again without "
                             "--resume)")  # fmt: skip
    done = [f for f in previous.get("frames", [])
            if (args.drop_raw or (args.output / f"{f['name']}.npy").exists()) and (
                not args.compose or (args.output / "composed" / f"{f['name']}.png").exists())]
    names = {f["name"] for f in done}
    steps = (s for s in steps if s.name not in names)
    print(f"resuming: {len(done)} steps already done", flush=True)
try:
    first = next(steps, None)
except ValueError as error:
    raise SystemExit(f"the steps cannot be rendered: {error}") from None
if first is None:
    print("all the steps are done", flush=True)
    sys.exit(0)
steps = itertools.chain([first], steps)


def material(name, colour, metallic=0.0, roughness=0.5, emission=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return m


def add_box(name, size, location, mat, parent):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)  # metres
    obj.data.materials.append(mat)
    obj.parent = parent
    return obj


def wing_tilt(sun_dir):
    """The built-in satellite's wings turned about their boom (X) so that their cells (normal
    +Y) face the Sun (`sun_dir` in its axes as built)."""
    return math.atan2(sun_dir[2], sun_dir[1]) if abs(sun_dir[0]) < 0.999 else 0.0


def builtin_satellite(root, sun_dir):
    """A generic satellite, ~10 m across: a 1.6 x 1.6 x 2 m bus in gold foil (crumpled by a
    noise bump), two wings of solar cells on booms along X turned to face the Sun, a high-gain
    antenna pointing to the Earth (-Z), thrusters on top. Its wings (a copy turns its own)."""
    gold = material("MLI gold", (1.0, 0.71, 0.29), metallic=1.0, roughness=0.32)
    nodes, links = gold.node_tree.nodes, gold.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], nodes["Principled BSDF"].inputs["Normal"])
    cells = material("Solar cells", (0.01, 0.015, 0.045), metallic=0.0, roughness=0.28)
    nodes, links = cells.node_tree.nodes, cells.node_tree.links
    grid = nodes.new("ShaderNodeTexBrick")  # cells of ~15 cm and their thin silver gaps
    grid.inputs["Scale"].default_value = 3.3
    grid.inputs["Row Height"].default_value = 0.5
    grid.inputs["Mortar Size"].default_value = 0.012
    grid.offset = 0.0
    coords = nodes.new("ShaderNodeTexCoord")  # unconnected, the texture reads (0, 0, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (math.pi / 2, 0.0, 0.0)  # the wing's XZ face
    links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], grid.inputs["Vector"])
    grid.inputs["Color1"].default_value = (0.008, 0.012, 0.04, 1)
    grid.inputs["Color2"].default_value = (0.012, 0.018, 0.055, 1)
    grid.inputs["Mortar"].default_value = (0.35, 0.35, 0.37, 1)
    links.new(grid.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    white = material("White paint", (0.75, 0.75, 0.73), roughness=0.55)
    grey = material("Aluminium", (0.6, 0.6, 0.62), metallic=1.0, roughness=0.4)
    add_box("Bus", (1.6, 1.6, 2.0), (0, 0, 0), gold, root)
    # the wings turn about their boom (X) so that their cells (normal +Y) face the Sun
    tilt = wing_tilt(sun_dir)
    wings = []
    for side in (-1, 1):
        add_box(f"Boom{side}", (1.2, 0.08, 0.08), (side * 1.4, 0, 0.2), grey, root)
        wing = add_box(f"Wing{side}", (4.0, 0.04, 1.8), (side * 4.0, 0, 0.2), cells, root)
        wing.rotation_euler = (tilt, 0.0, 0.0)
        wings.append(wing)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(0, 0, -1.25))  # the dish
    dish = bpy.context.object
    dish.name = "Antenna"
    dish.scale = (1.0, 1.0, 0.25)
    dish.data.materials.append(white)
    dish.parent = root
    for x, y in ((0.6, 0.6), (-0.6, 0.6), (0.6, -0.6), (-0.6, -0.6)):
        bpy.ops.mesh.primitive_cone_add(radius1=0.09, radius2=0.04, depth=0.18,
                                        location=(x, y, 1.08))  # fmt: skip
        bpy.context.object.data.materials.append(grey)
        bpy.context.object.parent = root
    return wings


def import_asset(path, root, scale):
    """Your asset under `root` (the Body empty), scaled to metres."""
    before = set(bpy.data.objects)
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
    elif ext in (".usd", ".usda", ".usdc", ".usdz"):
        bpy.ops.wm.usd_import(filepath=str(path))
    elif ext == ".abc":
        bpy.ops.wm.alembic_import(filepath=str(path))
    elif ext == ".blend":
        # appended (link=False): the objects with their meshes, materials and packed images,
        # independent of the file afterwards; its cameras, lights and the objects it does not
        # render left out (this scene's camera and light are the steps')
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            dst.objects = src.objects
        skipped = 0
        for obj in dst.objects:
            if obj is None:
                continue
            if obj.type in ("CAMERA", "LIGHT", "LIGHT_PROBE", "SPEAKER") or (
                    obj.hide_render and obj.type != "EMPTY"):  # (an empty may carry children)
                bpy.data.objects.remove(obj)
                skipped += 1
                continue
            scene.collection.objects.link(obj)
        print(f"asset {path.name}: {skipped} cameras, lights or unrendered objects left out",
              flush=True)  # fmt: skip
    else:
        raise SystemExit(f"unknown asset format {ext}")
    for obj in set(bpy.data.objects) - before:
        if obj.parent is None:
            obj.parent = root
    root.scale = (scale, scale, scale)
    if not args.keep_objects:
        join_meshes(root)


def join_meshes(root):
    """The plain meshes under `root` (no modifiers, shape keys, constraints, animation or
    children, their mesh their own: its data the geometry rendered) joined into one object, in
    place (their materials kept per face): a step's update of the scene after the target moves
    follows the number of objects (Jason-3's 247 meshes: ~9 ms with EEVEE, ~0.4 ms joined;
    measured) and the image is the same (EEVEE's 47 dB against the parts, its samples' noise)."""
    plain = [o for o in root.children_recursive
             if o.type == "MESH" and not o.modifiers and not o.constraints and not o.children
             and o.animation_data is None and o.data.shape_keys is None
             and o.data.users == 1]  # fmt: skip
    if len(plain) < 2:
        return
    with bpy.context.temp_override(active_object=plain[0], selected_editable_objects=plain,
                                   selected_objects=plain):  # fmt: skip
        bpy.ops.object.join()
    print(f"asset: {len(plain)} meshes joined into one", flush=True)


# --- the vehicles: the target, then the steps' objects ---------------------------------------
# each a root empty posed at every step, its Body (the model's axes) under it and the model under
# that. A model is built once (`models`); the vehicles after the first that draw it get a copy:
# new objects sharing its meshes and materials (linked duplicates: one geometry, instanced)

TURN = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # the body's -> built
models = {}  # model_key -> (the root of the vehicle that built it, its Body, its wings)
vehicles = {}  # id ("target" first) -> its root empty
copies_made = []  # (id, model_key, copies: the model's objects -> the copy's)


def build_model(root, key, sun_built):
    """A model under `root`: the Body empty and, under it, the built-in satellite (its wings
    turned to `sun_built`, the Sun in its axes as built) or the model file `key`; its wings."""
    body = bpy.data.objects.new("Body", None)
    scene.collection.objects.link(body)
    body.parent = root
    if key == "builtin":
        # its wings along the body's Y (as MuJoCo's): built along X under an empty turned 90 deg
        body.rotation_euler = (0.0, 0.0, math.pi / 2)
        return body, builtin_satellite(body, sun_built)
    body.rotation_euler = tuple(math.radians(a) for a in args.asset_rotation)
    import_asset(Path(key), body, args.asset_scale)
    return body, []


def _is_id(value, kind):
    return isinstance(value, getattr(bpy.types, kind))


def node_inputs(modifier):
    """A geometry-nodes modifier's inputs as (name, value, setter): Blender 5.3's
    modifier.properties.inputs.<Socket_n>.value, else (5.0) the modifier's ID properties. A
    Blender with neither stops the run: its copies' inputs could not be turned, nor checked."""
    inputs = getattr(getattr(modifier, "properties", None), "inputs", None)
    if inputs is not None:
        found = []
        for p in inputs.bl_rna.properties:
            item = getattr(inputs, p.identifier) if p.type == "POINTER" and (
                p.identifier != "rna_type") else None  # fmt: skip
            if item is not None and "value" in item.bl_rna.properties:
                found.append((p.identifier, item.value,
                              lambda value, item=item: setattr(item, "value", value)))
        return found
    try:
        names = list(modifier.keys())  # noqa: SIM118 (a bpy struct: no iteration)
    except TypeError as error:
        raise SystemExit(f"the geometry-nodes modifier {modifier.name} of "
                         f"{modifier.id_data.name}: its inputs cannot be read in Blender "
                         f"{bpy.app.version_string} ({error})") from None  # fmt: skip
    return [(name, modifier[name], lambda value, name=name: modifier.__setitem__(name, value))
            for name in names]


def shared_references(objects):
    """What its copies could not take with them: references to the model's `objects` (or to a
    collection holding one) held by what the copies share (meshes, curves, materials, node
    groups, particle settings, collections, drivers on them), not by each object's own
    modifiers, constraints and drivers (copied with it and turned to the copy's objects)."""
    model, found, trees, datas = set(objects), [], set(), set()

    def note(where, value):
        if _is_id(value, "Object") and value in model:
            found.append(f"{where} -> {value.name}")
        elif _is_id(value, "Collection") and any(o in model for o in value.all_objects):
            found.append(f"{where} -> the collection {value.name}")

    def pointers(holder, where):
        for p in holder.bl_rna.properties:
            if p.type == "POINTER" and getattr(p.fixed_type, "identifier", "") in (
                    "Object", "Collection"):  # fmt: skip
                note(where, getattr(holder, p.identifier))

    def drivers(block, where):
        animation = getattr(block, "animation_data", None)
        for fcurve in animation.drivers if animation else ():
            for variable in fcurve.driver.variables:
                for target in variable.targets:
                    note(f"{where}, driver of {fcurve.data_path}", target.id)

    def tree(nodes, where):
        if nodes is None or nodes in trees:
            return
        trees.add(nodes)
        drivers(nodes, where)
        for node in nodes.nodes:
            pointers(node, f"{where}, node {node.name}")
            for socket in node.inputs:
                note(f"{where}, node {node.name}", getattr(socket, "default_value", None))
            if getattr(node, "node_tree", None) is not None:
                tree(node.node_tree, f"node group {node.node_tree.name}")

    for obj in objects:
        note(f"{obj.name}'s instanced collection", obj.instance_collection)
        for slot in obj.material_slots:
            if slot.material is not None:
                drivers(slot.material, f"material {slot.material.name}")
                tree(slot.material.node_tree, f"material {slot.material.name}")
        if obj.data is not None and obj.data not in datas:
            datas.add(obj.data)
            pointers(obj.data, f"{obj.name}'s data")
            drivers(obj.data, f"{obj.name}'s data")
            drivers(getattr(obj.data, "shape_keys", None), f"{obj.name}'s shape keys")
        for modifier in obj.modifiers:
            for p in modifier.bl_rna.properties:
                if p.type == "POINTER" and getattr(p.fixed_type, "identifier", "") == "Collection":
                    note(f"{obj.name}'s modifier {modifier.name}", getattr(modifier, p.identifier))
            if modifier.type == "NODES":
                tree(modifier.node_group, f"node group of {obj.name}'s {modifier.name}")
                for _, value, _ in node_inputs(modifier):
                    if _is_id(value, "Collection"):
                        note(f"{obj.name}'s modifier {modifier.name}", value)
        for system in obj.particle_systems:
            pointers(system.settings, f"{obj.name}'s particles {system.settings.name}")
    return found


def _kept(value):
    return value.copy() if hasattr(value, "copy") else tuple(value) if hasattr(
        value, "__len__") else value  # fmt: skip


def turn_to_copies(holder, copies):
    """`holder`'s (a modifier's, a constraint's, a constraint target's) pointers to the model's
    objects turned to their copies, its inverse matrices (a Hook's, a Child Of's) and a Hook's
    centre kept as they were: Blender recomputes a Hook's inverse when its object is set, from
    the objects' world matrices of that moment (a copy's not placed yet)."""
    turned = [p.identifier for p in holder.bl_rna.properties
              if p.type == "POINTER" and not p.is_readonly
              and getattr(p.fixed_type, "identifier", "") == "Object"
              and getattr(holder, p.identifier) in copies]  # fmt: skip
    if not turned:
        return
    kept = {p.identifier: _kept(getattr(holder, p.identifier))
            for p in holder.bl_rna.properties if p.type == "FLOAT" and not p.is_readonly
            and (p.subtype == "MATRIX" or p.identifier == "center")}  # fmt: skip
    for name in turned:
        setattr(holder, name, copies[getattr(holder, name)])
    for name, value in kept.items():
        setattr(holder, name, value)


def copy_model(body, root):
    """A copy of a model's Body and everything under it, under `root`: new objects, their data
    (meshes, materials) the model's; the copies of the originals. Each copy keeps its
    original's place: its local transform, its parenting (to an object, a bone or vertices) and
    its parent inverse; its modifiers', constraints' and drivers' references to the model's
    objects (a geometry-nodes modifier's object inputs too) turned to the copies."""
    copies = {obj: obj.copy() for obj in [body, *body.children_recursive]}
    for copy in copies.values():
        scene.collection.objects.link(copy)
    for obj, copy in copies.items():
        copy.parent = copies.get(obj.parent, root)
        copy.parent_type = obj.parent_type
        if obj.parent_type == "BONE":
            copy.parent_bone = obj.parent_bone
        elif obj.parent_type in ("VERTEX", "VERTEX_3"):
            copy.parent_vertices = tuple(obj.parent_vertices)
        copy.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        copy.matrix_basis = obj.matrix_basis.copy()
    for copy in copies.values():
        for modifier in copy.modifiers:
            turn_to_copies(modifier, copies)
            if modifier.type == "NODES":  # (its object inputs; read back: turned, or stop)
                for name, value, put in node_inputs(modifier):
                    if _is_id(value, "Object") and value in copies:
                        put(copies[value])
                        now = dict((n, v) for n, v, _ in node_inputs(modifier))[name]
                        if now != copies[value]:
                            raise SystemExit(f"the copy {copy.name}: its modifier "
                                             f"{modifier.name}'s input {name} could not be "
                                             f"turned to {copies[value].name}")  # fmt: skip
                copy.update_tag()
        for constraint in copy.constraints:
            turn_to_copies(constraint, copies)
            for target in getattr(constraint, "targets", ()):  # (the Armature constraint's)
                turn_to_copies(target, copies)
        for fcurve in copy.animation_data.drivers if copy.animation_data else ():
            for variable in fcurve.driver.variables:
                for target in variable.targets:
                    if target.id_type == "OBJECT" and target.id in copies:
                        target.id = copies[target.id]
    return copies


def add_vehicle(vid, root, asset, sun_built):
    """The vehicle `vid` under its `root`: a copy of its model if one was built, else the
    model (`sun_built`: the Sun in the built-in's axes, its wings turned to it)."""
    key = model_key(asset)
    if key in models:
        _, body, wings = models[key]
        found = shared_references([body, *body.children_recursive])
        if found:
            raise SystemExit(f"object {vid!r}: the model {key} cannot be copied, its copies "
                             "would keep these references to the model's own objects: "
                             + "; ".join(found[:5]) + " (give it its own model file, or take "
                             "the reference out of the model)")  # fmt: skip
        copies = copy_model(body, root)
        for wing in wings:
            copies[wing].rotation_euler = (wing_tilt(sun_built), 0.0, 0.0)
        copies_made.append((vid, key, {o: c for o, c in copies.items() if o not in wings}))
    else:
        models[key] = (root, *build_model(root, key, sun_built))
    vehicles[vid] = root


def _geometry(obj, graph):
    """An evaluated object's points in its own axes: its mesh's vertices (its bounds' corners
    for what has no mesh)."""
    evaluated = obj.evaluated_get(graph)
    try:
        mesh = evaluated.to_mesh()
    except RuntimeError:
        mesh = None
    if mesh is None:
        return np.array([tuple(c) for c in evaluated.bound_box], np.float64)
    points = np.empty(3 * len(mesh.vertices), np.float64)
    mesh.vertices.foreach_get("co", points)
    evaluated.to_mesh_clear()
    return points.reshape(-1, 3)


def evaluated(compute):
    """`compute(graph)` on the viewport's evaluated graph, every vehicle's objects in it (those
    hidden in the viewport too, for the while: else not evaluated)."""
    objects = [o for r in vehicles.values() for o in (r, *r.children_recursive)]
    hidden = {o: o.hide_viewport for o in objects}
    for o in objects:
        o.hide_viewport = False
    try:
        bpy.context.view_layer.update()
        return compute(bpy.context.evaluated_depsgraph_get())
    finally:
        for o, h in hidden.items():
            o.hide_viewport = h


def check_copies(tolerance=1e-4):
    """Every copy draws its model as the model draws itself, or the run is refused. The model's
    vehicle at the origin and each copy's moved 45 m and turned 57 deg: each object of a copy
    in its vehicle's axes as its original in the model's (its world matrix, constraints and
    drivers evaluated), and the evaluated geometry of those with modifiers the same, to
    `tolerance` m; a reference left to the model's objects (a Hook, a geometry-nodes input, a
    constraint) or an inverse lost puts it elsewhere. The built-in's wings (each copy's turned
    to the Sun) apart."""
    if not copies_made:
        return
    kept = {vid: r.matrix_world.copy() for vid, r in vehicles.items()}
    moved = Matrix.Translation((37.0, -23.0, 11.0)) @ Matrix.Rotation(1.0, 4, Vector(
        (1.0, 2.0, 3.0)).normalized())  # fmt: skip
    for r in vehicles.values():
        r.matrix_world = Matrix.Identity(4)
    for vid, _, _ in copies_made:
        vehicles[vid].matrix_world = moved
    back = np.array(moved.inverted())

    def compare(graph):
        wrong = []
        for vid, key, copies in copies_made:
            for obj, copy in copies.items():
                a = np.array(obj.evaluated_get(graph).matrix_world)
                b = back @ np.array(copy.evaluated_get(graph).matrix_world)
                if not np.allclose(a, b, atol=tolerance):
                    wrong.append(f"{vid} ({Path(key).name}): {obj.name} placed elsewhere")
                elif obj.modifiers and obj.type in RENDERED:
                    pa, pb = _geometry(obj, graph), _geometry(copy, graph)
                    if pa.shape != pb.shape or not np.allclose(
                            pa @ a[:3, :3].T + a[:3, 3], pb @ a[:3, :3].T + a[:3, 3],
                            atol=tolerance):  # fmt: skip
                        wrong.append(f"{vid} ({Path(key).name}): {obj.name} deformed otherwise")
        return wrong

    wrong = evaluated(compare)
    for vid, r in vehicles.items():
        r.matrix_world = kept[vid]
    bpy.context.view_layer.update()
    if wrong:
        raise SystemExit("a copy of a model does not draw it as the model does (a reference "
                         "to the model's objects or an inverse not kept): " + "; ".join(
                             wrong[:5]) + " (give that vehicle its own model file)")  # fmt: skip


root = bpy.data.objects.new("Target", None)
scene.collection.objects.link(root)
add_vehicle("target", root, None,
            TURN @ first.target_pose[:3, :3].T @ first.stage.sun(first.when))  # fmt: skip
for oid in roster.ids:  # (posed where the steps' first has them; the built-in's wings to the Sun)
    pose = roster.first[oid].pose
    vehicle_root = bpy.data.objects.new(f"Object {oid}", None)
    scene.collection.objects.link(vehicle_root)
    add_vehicle(oid, vehicle_root, roster.assets[oid],
                TURN @ pose[:3, :3].T @ opening.stage.sun(opening.when))  # fmt: skip
    vehicle_root.matrix_world = Matrix(pose.tolist())
own_hidden = {o: o.hide_render for r in vehicles.values() for o in (r, *r.children_recursive)}
shown = dict.fromkeys(vehicles, True)


def show(vid, visible):
    """A vehicle in the render or out of it (each of its objects: hidden from the camera, the
    shadows and the reflections alike; EEVEE's drawing follows, draw_pixels); its objects that
    the model itself hides stay hidden."""
    if shown[vid] != visible:
        r = vehicles[vid]
        for o in (r, *r.children_recursive):
            o.hide_render = own_hidden[o] or not visible
        shown[vid] = visible


def show_vehicles(visible):
    """Every vehicle in the render or out of it (out: the calibration's panels alone)."""
    for vid in vehicles:
        show(vid, visible)

# the Sun: a sun lamp shines along its -Z; the solar disc's 0.53 deg
sun_data = bpy.data.lights.new("Sun", "SUN")
sun_data.energy = args.sun_strength
sun_data.angle = math.radians(0.53)
sun = bpy.data.objects.new("Sun", sun_data)
scene.collection.objects.link(sun)
if args.engine == "eevee" and hasattr(sun_data, "use_shadow_jitter"):
    sun_data.use_shadow_jitter = True  # the disc's soft shadow, over the samples


def point_sun(direction):
    z = np.asarray(direction, float)
    x = np.cross((0.0, 0.0, 1.0) if abs(z[2]) < 0.9 else (1.0, 0.0, 0.0), z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, np.cross(z, x), z
    sun.matrix_world = Matrix(m.tolist())


camera_data = bpy.data.cameras.new("Camera")
camera_data.sensor_fit = "HORIZONTAL"
camera_data.sensor_width = 36.0
camera_data.lens = 18.0 / math.tan(math.radians(args.hfov_deg) / 2)
camera_data.clip_start, camera_data.clip_end = 0.05, 1e4
camera = bpy.data.objects.new("Camera", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
K = intrinsics(args.width, args.height, args.hfov_deg)

world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
background = world.node_tree.nodes["Background"]
background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
if args.engine == "eevee" and hasattr(world, "probe_resolution"):
    world.probe_resolution = "512"  # matches 1024-wide equirectangular map (4x less bake work)
if args.engine == "cycles":
    # the map Cycles samples the world's light by (its importance, rebuilt after each new map of
    # the Earth's light): 256 x 128 instead of AUTOMATIC's, which for an image made in Blender
    # (not loaded from a file) is 4096 x 2048: ~0.13-0.2 s on the render after each new map,
    # against ~5 ms (measured). Where the light comes from is still sampled in proportion to it,
    # on a coarser grid: the same light on average, the noise within it (the comparison's PSNR)
    world.cycles.sampling_method = "MANUAL"
    world.cycles.sample_map_resolution = 256


# Cycles' result read in memory: its RenderEngine (the add-on's CyclesRender) wrapped so that,
# its render done, the result's combined pass is copied out (Blender keeps no render result
# readable in background mode, and the compositor's Viewer stays empty there). The EXR's values
# to the bit, without writing and reading it (measured: ~10 ms a 1080p box, ~30 the frame).
# And the passes Cycles hands Blender without its copy of the frame before denoising (unused here;
# copying it out cost ~35 ms a 1080p frame at 32 samples, ~23 at 128; the denoised frame the same,
# measured).
KEPT = {"on": False}
if args.engine == "cycles":
    try:
        import cycles
        import cycles.engine

        _passes = cycles.engine.list_render_passes

        def _passes_but_noisy(scene, view_layer):
            return (p for p in _passes(scene, view_layer) if not p[0].startswith("Noisy "))

        cycles.engine.list_render_passes = _passes_but_noisy

        _cycles_render = cycles.CyclesRender.render

        def _render_and_keep(self, depsgraph):
            _cycles_render(self, depsgraph)
            if KEPT["on"]:
                result = self.get_result()
                combined = result.layers[0].passes["Combined"]
                pixels = np.empty(result.resolution_x * result.resolution_y * combined.channels,
                                  np.float32)  # fmt: skip
                combined.rect.foreach_get(pixels)
                KEPT["rgba"] = pixels.reshape(result.resolution_y, result.resolution_x,
                                              combined.channels)  # fmt: skip

        cycles.CyclesRender.render = _render_and_keep
        KEPT["on"] = True
    except (ImportError, AttributeError) as error:
        print("Cycles' result not readable in memory (the EXR instead):", error, flush=True)


# EEVEE drawn as the viewport draws it, off screen (gpu.offscreen's draw_view3d; the GPU module
# initialised in background mode): all the viewport's samples in one call, no file. The same
# image as EEVEE's render (measured at 1080p, 16 samples: PSNR 68 dB against it, the alpha's sum
# to 1e-4) in ~40 ms instead of ~110 (+ ~20 writing and reading the EXR). Its border (the box) is
# drawn through a projection narrowed to a part around it the size of the one offscreen kept,
# which only grows, by 64 pixels (each size is a new EEVEE viewport, its buffers and shadow
# pool allocated: 0.1-1 s; one per size kept filled the GPU's memory), and only the border is
# read back.
VIEW = {"on": False}
LEVEL = {"scale": 1.0, "map": 1.0}  # EEVEE's lights scaled (light_scale, below)
if args.engine == "eevee" and not args.eevee_render:
    try:
        import gpu

        gpu.init()
        area = next(a for screen in bpy.data.screens for a in screen.areas
                    if a.type == "VIEW_3D")  # fmt: skip
        VIEW.update(gpu=gpu, space=area.spaces.active, offscreen=None,
                    region=next(r for r in area.regions if r.type == "WINDOW"))  # fmt: skip
        shading = VIEW["space"].shading
        shading.type = "RENDERED"
        shading.use_scene_world_render = shading.use_scene_lights_render = True
        VIEW["space"].overlay.show_overlays = False
        VIEW["space"].show_gizmo = False
        VIEW["on"] = True
    except Exception as error:  # (no GPU module, no 3D view in the startup file)
        print("EEVEE not drawn off screen here (its render instead):", repr(error), flush=True)


def match_viewport(objects):
    """The viewport showing what the render shows (EEVEE draws it; the evaluated graph holds
    it): an object hidden in the viewport is not evaluated, its world matrix left where it was
    when it was hidden."""
    for obj in objects:
        if obj.hide_viewport != obj.hide_render:
            obj.hide_viewport = obj.hide_render


def draw_pixels(read=True, update=True):
    """The frame (its border, with use_border) as EEVEE draws it off screen: RGBA (float32,
    H x W x 4, rows bottom first, the colour premultiplied, linear). With `read=False` draws
    without GPU->CPU readback (used to refresh the world probe)."""
    gpu, r = VIEW["gpu"], scene.render
    lw = r.resolution_x * r.resolution_percentage // 100
    lh = r.resolution_y * r.resolution_percentage // 100
    if r.use_border:  # (Blender's border: the fractions times the size, truncated)
        x0, x1 = int(r.border_min_x * lw), int(r.border_max_x * lw)
        y0, y1 = int(r.border_min_y * lh), int(r.border_max_y * lh)
    else:
        x0, y0, x1, y1 = 0, 0, lw, lh
    off = VIEW["offscreen"]
    dw, dh = (off.width, off.height) if off is not None else (0, 0)
    if dw < min(lw, x1 - x0) or dh < min(lh, y1 - y0) or dw > lw or dh > lh:
        if off is not None:
            off.free()
        dw = min(lw, max(dw if dw <= lw else 0, -(-(x1 - x0) // 64) * 64))
        dh = min(lh, max(dh if dh <= lh else 0, -(-(y1 - y0) // 64) * 64))
        fmt = "RGBA16F" if args.drop_raw else "RGBA32F"
        try:
            off = VIEW["offscreen"] = gpu.types.GPUOffScreen(dw, dh, format=fmt)
        except (ValueError, TypeError):
            off = VIEW["offscreen"] = gpu.types.GPUOffScreen(dw, dh, format="RGBA32F")
    dx = min(max(0, x0 - (dw - x1 + x0) // 2), lw - dw)
    dy = min(max(0, y0 - (dh - y1 + y0) // 2), lh - dh)
    if update:
        match_viewport(scene.objects)  # the viewport shows what is not hidden in it
        bpy.context.view_layer.update()
    projection = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=lw, y=lh)
    sx, sy = lw / dw, lh / dh  # the drawn part's NDC to [-1, 1]
    cx, cy = (2 * dx + dw) / lw - 1, (2 * dy + dh) / lh - 1
    narrowed = Matrix(((sx, 0, 0, -cx * sx), (0, sy, 0, -cy * sy), (0, 0, 1, 0),
                       (0, 0, 0, 1))) @ projection  # fmt: skip
    off.draw_view3d(scene, bpy.context.view_layer, VIEW["space"], VIEW["region"],
                    camera.matrix_world.inverted(), narrowed, do_color_management=False,
                    draw_background=False)  # fmt: skip
    if not read:
        return None
    w, h = x1 - x0, y1 - y0
    with off.bind():
        drawn = gpu.state.active_framebuffer_get().read_color(x0 - dx, y0 - dy, w, h, 4, 0,
                                                              "FLOAT")  # fmt: skip
    drawn.dimensions = w * h * 4
    return np.asarray(drawn, np.float32).reshape(h, w, 4)


def render_pixels(path, update=True):
    """Render the scene: its RGBA (float32, H x W x 4, rows bottom first; the colour
    premultiplied, linear), Cycles' kept in memory, EEVEE's drawn off screen, else (a Cycles
    that keeps none, --eevee-render) written to `path` (a 32-bit EXR) and read back."""
    if args.engine == "eevee":
        rgba = draw_pixels(update=update) if VIEW["on"] else render_file(path)
        f = LEVEL["scale"]
        return rgba if f == 1.0 else rgba * np.float32((1 / f, 1 / f, 1 / f, 1.0))
    if KEPT["on"]:
        KEPT.pop("rgba", None)
        bpy.ops.render.render(write_still=False)
        if "rgba" in KEPT:
            return KEPT.pop("rgba")
        KEPT["on"] = False
        print("Cycles kept no result in memory: the EXR from now on", flush=True)
    return render_file(path)


def render_file(path):
    """Blender's render written to `path` (a 32-bit EXR) and read back (as render_pixels)."""
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    w, h = image.size
    pixels = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(h, w, 4)


def render_rgba(path, width, height):
    """Render (render_pixels) and read back: linear RGBA (H x W x 4, top row first), the
    colour unpremultiplied (Cycles stores it multiplied by the alpha)."""
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.use_border = scene.render.use_crop_to_border = False
    rgba = render_pixels(path)[::-1].copy()
    alpha = rgba[..., 3:4]
    rgba[..., :3] = np.where(alpha > 1e-6, rgba[..., :3] / np.maximum(alpha, 1e-6), 0.0)
    return rgba


RENDERED = {"MESH", "CURVE", "CURVES", "SURFACE", "META", "FONT", "POINTCLOUD", "VOLUME",
            "GREASEPENCIL"}  # fmt: skip
BOX_MARGIN = 8  # pixels around the target's projected bounds (the pixel filter's 1.5)


def target_box(width, height):
    """The box (x0, y0, x1, y1; the ends excluded) the bounds of the target and of the other
    vehicles in the render cover in the camera's frame, BOX_MARGIN around; None when they reach
    behind the camera or something instances more geometry (the whole frame then). Their
    visibility in the viewport first (an object shown again after the drawing hid it: else its
    world matrix of then)."""
    match_viewport(o for r in vehicles.values() for o in (r, *r.children_recursive))
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    to_camera = camera.matrix_world.inverted()
    us, vs = [], []
    for obj in (o for r in vehicles.values() for o in r.children_recursive):
        if obj.hide_render:
            continue
        if obj.instance_type != "NONE" or len(obj.particle_systems):
            return None
        if obj.type not in RENDERED:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        m = to_camera @ evaluated.matrix_world
        for corner in evaluated.bound_box:
            x, y, z = m @ Vector(corner)
            if z > -camera_data.clip_start:
                return None
            us.append(K[0, 0] * x / -z + K[0, 2])
            vs.append(K[1, 1] * -y / -z + K[1, 2])
    if not us:
        return None
    x0 = max(0, math.floor(min(us)) - BOX_MARGIN)
    y0 = max(0, math.floor(min(vs)) - BOX_MARGIN)
    x1 = min(width, math.floor(max(us)) + 1 + BOX_MARGIN)
    y1 = min(height, math.floor(max(vs)) + 1 + BOX_MARGIN)
    if x1 - x0 < 16 or y1 - y0 < 16:  # off the frame, or nearly: the whole frame
        return None
    k = SCALE  # (--render-scale: the ends out to the small frame's pixels)
    return x0 // k * k, y0 // k * k, min(width, -(-x1 // k) * k), min(height, -(-y1 // k) * k)


def straight(crop):
    """The colour divided by the alpha (as render_rgba does, to the bit), in a copy."""
    crop = crop.copy()
    alpha = crop[..., 3:4]
    crop[..., :3] = np.where(alpha > 1e-6, crop[..., :3] / np.maximum(alpha, 1e-6), 0.0)
    return crop


def catmull_rom(x):
    """The Catmull-Rom cubic's weight at a distance x (taps at -1, 0, 1, 2 around a sample)."""
    x = np.abs(x)
    return np.where(x < 1, (1.5 * x - 2.5) * x * x + 1,
                    np.where(x < 2, ((-0.5 * x + 2.5) * x - 4) * x + 2, 0.0))  # fmt: skip


def upscale(rgba, k):
    """`rgba` (H x W x 4, premultiplied) k x larger along both axes: Catmull-Rom, separable, a
    pixel's centre sampled where it falls on the small image (its edges held); negative values
    of the cubic's overshoot clipped, the alpha to 1. Through OpenImageIO (Blender ships it:
    its resize, C++ threads, ~2 ms for a 1080p box against ~8 here) when it is there."""
    if oiio is not None:
        h, w = rgba.shape[:2]
        resized = oiio.ImageBufAlgo.resize(oiio.ImageBuf(np.ascontiguousarray(rgba)),
                                           filtername="catmull-rom",
                                           roi=oiio.ROI(0, w * k, 0, h * k, 0, 1, 0, 4))
        rgba = resized.get_pixels(oiio.FLOAT).reshape(h * k, w * k, 4)
        np.clip(rgba, 0.0, None, out=rgba)
        np.minimum(rgba[..., 3], 1.0, out=rgba[..., 3])
        return rgba
    for axis in (0, 1):
        rgba = np.ascontiguousarray(np.moveaxis(rgba, axis, 0))  # (the rows' axis first)
        n = rgba.shape[0]
        padded = np.concatenate([rgba[:1], rgba[:1], rgba, rgba[-1:], rgba[-1:]])
        out = np.empty((n * k, *rgba.shape[1:]), np.float32)
        for j in range(k):  # the large pixels j, j + k, ...: their centres the same fraction t
            u = (j + 0.5) / k - 0.5  # past the small pixel `o` (o: -1 or 0) of each
            o = math.floor(u)
            t = u - o
            phase = out[j::k]
            phase[:] = 0.0
            for tap in (-1, 0, 1, 2):
                start = 2 + o + tap
                phase += np.float32(catmull_rom(t - tap)) * padded[start:start + n]
        rgba = np.moveaxis(out, 0, axis)
    rgba = np.ascontiguousarray(rgba)
    np.clip(rgba, 0.0, None, out=rgba)
    np.minimum(rgba[..., 3], 1.0, out=rgba[..., 3])
    return rgba


def render_frame(path, box=None, times=None):
    """A step's frame rendered (render_pixels: Cycles' in memory, else an EXR at `path`; `box`: that
    part of the frame alone, cropped to it): the premultiplied colour (Cycles') and alpha of the
    box its alpha covers, rows top first, and that box in the frame (x0, y0, x1, y1); (None, (0,
    0, 0, 0)) if nothing covers the frame. With --render-scale 1/k, rendered k x smaller (the
    box's ends on multiples of k: target_box's) and the part its alpha covers upscaled. `times`
    (a dict) gets the render's (with the read-back), the size check's (`read`: kept for the
    answers' keys) and the crop's ms (with the upscaling)."""
    t0 = time.perf_counter()
    width, height, k = args.width, args.height, SCALE
    r = scene.render
    r.resolution_x, r.resolution_y = width, height
    r.resolution_percentage = 100 // k
    r.use_border = r.use_crop_to_border = box is not None
    x0, y0, x1, y1 = box or (0, 0, width, height)
    if box is not None:  # Blender's border: fractions of the frame from its bottom left,
        # truncated to pixels (half a pixel in: the intended ones)
        lw, lh = width // k, height // k
        r.border_min_x, r.border_max_x = (x0 // k + 0.5) / lw, (x1 // k + 0.5) / lw
        r.border_min_y, r.border_max_y = (lh - y1 // k + 0.5) / lh, (lh - y0 // k + 0.5) / lh
    # rows bottom first (target_box already updated the view layer when box is set)
    rgba = render_pixels(path, update=(box is None))
    t1 = time.perf_counter()
    h, w = rgba.shape[:2]
    if (w * k, h * k) != (x1 - x0, y1 - y0):
        raise RuntimeError(f"Blender rendered {w} x {h} for the box {box} at 1/{k}")
    t2 = time.perf_counter()
    alpha = rgba[..., 3]
    rows = np.flatnonzero(alpha.max(axis=1) > 0)
    if not len(rows):
        if times is not None:
            times.update(render=1e3 * (t1 - t0), read=1e3 * (t2 - t1), crop=0.0)
        return None, (0, 0, 0, 0)
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    cols = np.flatnonzero(alpha[r0:r1].max(axis=0) > 0)
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    if k > 1:  # the covered part and two pixels around it (the cubic's reach), upscaled
        r0, r1, c0, c1 = max(0, r0 - 2), min(h, r1 + 2), max(0, c0 - 2), min(w, c1 + 2)
        rgba = upscale(rgba[r0:r1, c0:c1], k)
        h, oy, ox = h * k, r0 * k, c0 * k  # the upscaled part's place in the box (bottom first)
        alpha = rgba[..., 3]
        rows = np.flatnonzero(alpha.max(axis=1) > 0)
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        cols = np.flatnonzero(alpha[r0:r1].max(axis=0) > 0)
        c0, c1 = int(cols[0]), int(cols[-1]) + 1
        crop = rgba[r0:r1, c0:c1].astype(np.float16)[::-1] if args.drop_raw else (
            rgba[r0:r1, c0:c1][::-1].copy())
        r0, r1, c0, c1 = r0 + oy, r1 + oy, c0 + ox, c1 + ox
    else:  # (contiguous SIMD float32->float16 cast before row flip when no .npy is made)
        crop = rgba[r0:r1, c0:c1].astype(np.float16)[::-1] if args.drop_raw else (
            rgba[r0:r1, c0:c1][::-1].copy())
    if times is not None:
        times.update(render=1e3 * (t1 - t0), read=1e3 * (t2 - t1),
                     crop=1e3 * (time.perf_counter() - t2))  # fmt: skip
    return crop, (x0 + c0, y0 + h - r1, x0 + c1, y0 + h - r0)


# --- the calibration: a white panel square to the Sun, alone -------------------------------

check_copies()  # (before anything is rendered)


def reach(vid, graph):
    """How far a vehicle's geometry reaches from its root (m: its bounds' corners)."""
    to_root = vehicles[vid].matrix_world.inverted()
    far = 0.0
    for obj in vehicles[vid].children_recursive:
        if obj.type in RENDERED:
            evaluated = obj.evaluated_get(graph)
            m = to_root @ evaluated.matrix_world
            far = max([far] + [(m @ Vector(c)).length for c in evaluated.bound_box])
    return far


reaches = evaluated(lambda graph: {oid: reach(oid, graph) for oid in roster.ids}) if (
    roster.ids) else {}  # fmt: skip

ALBEDO = 0.5
sun_dir = first.stage.sun(first.when)
point_sun(sun_dir)
show_vehicles(False)  # (every vehicle: the panel alone)
bpy.ops.mesh.primitive_plane_add(size=2.0)
panel = bpy.context.object
lambert = bpy.data.materials.new("Panel")
lambert.use_nodes = True
nodes = lambert.node_tree.nodes
nodes.remove(nodes["Principled BSDF"])
diffuse = nodes.new("ShaderNodeBsdfDiffuse")  # Lambertian (roughness 0)
diffuse.inputs["Color"].default_value = (ALBEDO, ALBEDO, ALBEDO, 1.0)
lambert.node_tree.links.new(diffuse.outputs["BSDF"], nodes["Material Output"].inputs["Surface"])
panel.data.materials.append(lambert)
panel.matrix_world = Matrix(look_at_gl((1000.0 * sun_dir).tolist(), (0.0, 0.0, 0.0)).tolist())
panel.location = (1000.0, 1000.0, 1000.0)  # far from everything; its normal (+Z) to the Sun
camera.matrix_world = Matrix(look_at_gl(np.array(panel.location) + 3.0 * sun_dir,
                                        np.array(panel.location)).tolist())  # fmt: skip
work = args.output / "blender"
work.mkdir(parents=True, exist_ok=True)
calibration = render_rgba(work / "calibration.exr", 64, 64)
k_rgb = (calibration[24:40, 24:40, :3].reshape(-1, 3).mean(0) / ALBEDO).tolist()
print("k_rgb of the sun lamp (pixel value per unit albedo at normal incidence):", k_rgb,
      flush=True)  # fmt: skip
bpy.data.objects.remove(panel)
show_vehicles(True)

# --- the Earth's light as the world (earthshine), in the units of this sun lamp -------------

class MapsAhead:
    """EarthLightLoop's `start` (the maps made while Blender renders) whose maps can be taken as
    soon as their answer is in: `ready()` after a step's composition (the server answers in
    order: the maps asked for before it are made). With `raw` the answer carries the map's
    floats (kept in `floats` by path until set_map takes them): the server writes its file
    behind the answer instead of in the request (12-25 ms of the step that asks for it)."""

    def __init__(self, start):
        self.start, self.open, self.floats = start, [], {}

    def __call__(self, frame, utc, width, out, raw=False):
        pending = self.start(frame, utc, width, out, raw=raw)
        if raw and hasattr(pending, "on_ready"):

            def keep(path, radiance):  # (called as its answer is read: in order)
                if radiance is not None:
                    self.floats[str(Path(path))] = radiance

            pending.on_ready(keep)

        class Pending:
            path = None

            def result(self):
                if self.path is None:
                    self.path = str(pending.result())
                return self.path

        self.open.append(Pending())
        return self.open[-1]

    def ready(self):
        """The paths of the maps asked for so far (made: none is waited for after a
        composition)."""
        paths = [pending.result() for pending in self.open]
        self.open.clear()
        return paths


# EEVEE keeps its light probes and many buffers in half floats: radiances under ~6e-5 of the
# lamp's units are lost, and the Earth's light from its night side (~1e-7: the target's only light
# in the umbra) with them (the target black in eclipse: 0 in every pixel, measured). With EEVEE
# the lights (the sun lamp and the world) are scaled by a power of two that brings the brighter of
# them to ~1 and its pixels divided by it (LEVEL, render_pixels): the same image (to the float's
# rounding) where the lights are bright, the earthshine where they are not.


def light_scale(peak):
    """The lights' scale for EEVEE (1 for Cycles): a power of two, 1/(the brighter of the sun
    lamp's `peak` and the world map's largest radiance), at least 1."""
    level = max(peak, LEVEL["map"])
    if args.engine != "eevee" or level <= 0:
        return 1.0
    return 2.0 ** min(40, max(0, math.floor(-math.log2(level))))


def refresh_world():
    """EEVEE's viewport after a change of the world: its world probe redone in a draw without
    GPU->CPU readback (8 samples for low-sample iterate runs, 16+ otherwise)."""
    if VIEW["on"]:
        world.update_tag()
        samples = scene.eevee.taa_samples
        scene.eevee.taa_samples = max(8 if samples <= 4 else 16, samples)
        draw_pixels(read=False)
        scene.eevee.taa_samples = samples


def set_map(path, refresh=True):
    """The world's image of the Earth's light holds the map at `path`: its floats as the server
    sent them (MapsAhead's raw maps), else read by Blender's own loader, and copied into the
    image in place (the world's shader untouched; the pixels, and the lighting, those of loading
    the file as the image, up to the file's 8-bit mantissas: ~0.4 %)."""
    global shown_map
    radiance = maps.floats.pop(str(Path(path)), None) if maps is not None else None
    loaded = None
    if radiance is not None:  # (H, W, 3), rows top first
        h, w = radiance.shape[:2]
        pixels = np.ones((h, w, 4), np.float32)
        pixels[..., :3] = radiance[::-1]
        pixels = pixels.ravel()
    else:
        loaded = bpy.data.images.load(str(path))
        w, h = loaded.size
        pixels = np.empty(w * h * 4, np.float32)
        loaded.pixels.foreach_get(pixels)
    image = env.image
    if image is None or tuple(image.size) != (w, h):
        if loaded is None:
            loaded = bpy.data.images.load(str(path))  # (its settings; the file written by now:
            # the first map is made in its request)
        old, image = image, bpy.data.images.new("Earthshine", w, h, alpha=True,
                                                float_buffer=True)  # fmt: skip
        image.colorspace_settings.name = loaded.colorspace_settings.name
        image.alpha_mode = loaded.alpha_mode
        env.image = image
        if old is not None:
            bpy.data.images.remove(old)
    if loaded is not None:
        bpy.data.images.remove(loaded)
    image.pixels.foreach_set(pixels)
    image.update()
    image.update_tag()
    LEVEL["map"] = float(pixels.reshape(-1, 4)[:, :3].max())
    if refresh:
        refresh_world()
    shown_map = str(path)


server, earth_light, maps, shown_map = None, None, None, None
if args.globe:
    server = EarthServer.start(args.globe, args.server_python, vram=args.server_vram,
                               tiles=args.tiles if args.compose else None,
                               quality=args.earth_quality,
                               tiled_px=args.server_tiled_px,
                               handover=args.server_handover,
                               reuse=args.server_reuse,
                               reanchor=args.server_reanchor,
                               sky_earth=args.sky_earth)  # fmt: skip
    maps = MapsAhead(server.environment_async)
    earth_light = EarthLightLoop(server.environment, args.output / "earthshine",
                                 args.environment_every, args.environment_width,
                                 start=maps, raw=True)  # fmt: skip
    earth_light.count = len(list(earth_light.folder.glob("env*.hdr")))  # (resumed: new names)
    first_map, _ = earth_light.at(first)
    env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = None
    set_map(first_map)
    mapping = world.node_tree.nodes.new("ShaderNodeMapping")
    coords = world.node_tree.nodes.new("ShaderNodeTexCoord")
    # orbital-worlds's latlong layout is Blender's own (its centre along +X, a quarter of the
    # width along +Y): no turn (Isaac's dome needs half a turn); --check-earthshine verifies it
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.0)
    scale = world.node_tree.nodes.new("ShaderNodeMixRGB")
    scale.blend_type = "MULTIPLY"
    scale.inputs["Fac"].default_value = 1.0
    gains = np.array([k / e for k, e in zip(k_rgb, server.k_rgb, strict=True)])
    scale.inputs["Color2"].default_value = (*gains.tolist(), 1.0)  # the server's units -> ours
    links = world.node_tree.links
    links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    links.new(env.outputs["Color"], scale.inputs["Color1"])
    links.new(scale.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = 1.0

    if args.check_earthshine:
        # the map's prediction: a Lambertian panel facing n gives rho / pi x the integral of
        # L(d) max(0, n.d) dOmega; the map read here in its own layout (orbital_worlds.frames.
        # latlong_directions: centre +X, a quarter of the width +Y), in the stage's axes
        from orbital_worlds.frames import latlong_directions

        image = bpy.data.images.load(str(first_map))
        w, h = image.size
        values = np.empty(w * h * 4, np.float32)
        image.pixels.foreach_get(values)
        radiance = values.reshape(h, w, 4)[::-1, :, :3] * gains  # top row first
        dirs = latlong_directions(w)
        elevation = math.pi / 2 - (np.arange(h) + 0.5) * math.pi / h
        solid = (2 * math.pi / w) * (math.pi / h) * np.cos(elevation)[:, None]
        sun_data.energy = 0.0  # the environment alone
        show_vehicles(False)
        rows = []
        for label, n in (("nadir", (0, 0, -1)), ("ahead", (1, 0, 0)), ("left", (0, 1, 0)),
                         ("behind", (-1, 0, 0)), ("right", (0, -1, 0))):  # fmt: skip
            n = np.array(n, float)
            cos = np.clip(dirs @ n, 0, None)
            predicted = ALBEDO / math.pi * (radiance * (cos * solid)[..., None]).sum((0, 1))
            bpy.ops.mesh.primitive_plane_add(size=2.0)
            probe = bpy.context.object
            probe.data.materials.append(lambert)
            probe.matrix_world = Matrix(look_at_gl((5000.0 * n).tolist(), (0, 0, 0)).tolist())
            probe.location = (2000.0, 2000.0, 2000.0)
            up = (0, 1, 0) if abs(n[2]) > 0.9 else (0, 0, 1)
            camera.matrix_world = Matrix(look_at_gl(np.array(probe.location) + 2.0 * n,
                                                    np.array(probe.location), up).tolist())
            measured = render_rgba(work / f"probe-{label}.exr", 64, 64)[24:40, 24:40, :3]
            measured = measured.reshape(-1, 3).mean(0)
            bpy.data.objects.remove(probe)
            ratio = measured / np.maximum(predicted, 1e-12)
            rows.append(ratio)
            print(f"earthshine on a panel facing {label:5s}: measured {measured.round(4)}, "
                  f"map {predicted.round(4)}, ratio {ratio.round(3)}", flush=True)
        worst = float(np.abs(np.array(rows) - 1).max())
        print(f"earthshine check: worst deviation {worst * 100:.1f} %", flush=True)
        sun_data.energy = args.sun_strength
        show_vehicles(True)

# --- the steps: render each as it comes ---------------------------------------------------

def provenance():
    """What made this run: the command, the code's commit, the asset's hash."""
    git = ["git", "-C", str(ROOT)]

    def run(*cmd):
        try:
            return subprocess.run(git + list(cmd), capture_output=True, text=True).stdout.strip()
        except OSError:
            return None

    asset_hash = (hashlib.sha256(args.asset.read_bytes()).hexdigest()
                  if args.asset and args.asset.is_file() else None)  # fmt: skip
    out = {"argv": argv, "commit": run("rev-parse", "HEAD"),
           "git_dirty": bool(run("status", "--porcelain")), "asset_sha256": asset_hash,
           "device": "CPU" if scene.cycles.device == "CPU" else "GPU",
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resumed_after": len(done),
           "raw_dropped": args.drop_raw}
    if len(roster):  # (the models the vehicles draw: --resume compares them)
        out["objects_sha256"] = vehicles_meta(roster)[1]
    return out


def scene_counts():
    """The vehicles' objects and the geometry (meshes, curves, ...) and materials they use: the
    copies of a model add objects, neither geometry nor materials."""
    objects = {o for r in vehicles.values() for o in r.children_recursive}
    return {"vehicles": len(vehicles), "objects": len(objects),
            "meshes": len({o.data for o in objects if o.data is not None}),
            "materials": len({s.material for o in objects for s in o.material_slots
                              if s.material is not None})}  # fmt: skip


# the steps: render each as it comes. The Earth is asked for as soon as a step's state is known
# (the server renders it while Blender renders the target) and the frame's box goes to it
# premultiplied, as Cycles renders it; the frame's .npy (the colour straight) is made and
# written in a thread while the server composes, and is on disk when the step is answered
# (--drop-raw: none, the composed images are the frames). The writer keeps run.json's entries.
extra = {"blender": bpy.app.version_string,
         "asset": str(args.asset) if args.asset else "built-in", "provenance": provenance()}
if len(roster):  # (the vehicles besides the target, and how many models they draw)
    extra["objects"] = vehicles_meta(roster)[0]
    extra["scene"] = scene_counts()
    print("scene:", extra["scene"], flush=True)
writer = RunWriter(
    args.output, args.width, args.height, K, first.stage, engine=f"blender-{args.engine}",
    k_rgb=k_rgb, extra=extra, arrays=False)  # fmt: skip
writer.frames = list(done)
raw_files = ThreadPoolExecutor(1, thread_name_prefix="frames")


def stop(why):
    """A step that cannot be rendered as asked: the run stops before it (exit code 1), what is
    written kept (run.json complete), the Earth's server closed."""
    raw_files.shutdown()
    if server:
        earth_light.close()
        server.close()
    writer.frames.sort(key=lambda f: as_utc(f["utc"]))  # (as at the end)
    writer.save()
    writer.close()
    raise SystemExit(why)


def each(steps):
    """The steps, the run stopped at one that cannot be read (stop)."""
    while True:
        try:
            step = next(steps)
        except StopIteration:
            return
        except ValueError as error:
            stop(f"a step cannot be rendered: {error}")
        yield step


def vehicle_poses(step):
    """The other vehicles' poses at `step` (None: out of the render), or the run stopped before
    it: a vehicle the steps' first did not declare, another asset, or one beyond the camera's
    far clip (it would be cut off)."""
    try:
        poses = roster.poses(step)
    except ValueError as error:
        stop(str(error))
    eye = step.world_from_camera[:3, 3]
    for oid, pose in zip(roster.ids, poses, strict=True):
        if pose is not None and np.linalg.norm(pose[:3, 3] - eye) + reaches[oid] > (
                camera_data.clip_end):  # fmt: skip
            stop(f"step {step.name}: object {oid!r} reaches "
                 f"{np.linalg.norm(pose[:3, 3] - eye) + reaches[oid]:.0f} m from the camera, "
                 f"beyond its far clip ({camera_data.clip_end:.0f} m)")  # fmt: skip
    return poses


def write_frame(path, crop, covered):
    """The step's .npy: the whole frame, the colour straight, nothing outside the box."""
    rgba = np.zeros((args.height, args.width, 4), np.float32)
    if crop is not None:
        x0, y0, x1, y1 = covered
        rgba[y0:y1, x0:x1] = straight(crop)
    np.save(path, rgba)


last, after = None, {}
pipeline = (args.steps != "-") if args.pipeline is None else args.pipeline
pipeline = bool(pipeline and args.compose and server)
in_flight = None
last_done = None


def finish_in_flight():
    global in_flight, last_done
    if in_flight is None:
        return
    (pending, ans, tms, raw_f, sname, shine_p, st0, st1, st2, st3, st_send, cov_p,
     box_p) = in_flight
    in_flight = None
    tw0 = time.perf_counter()
    composed = pending.result()
    tw1 = time.perf_counter()
    ans["composed"], ans["white"] = composed["out"], composed.get("white")
    if args.timing:
        tms["server"] = composed.get("profile")
    if raw_f is not None:
        raw_f.result()
    tw2 = time.perf_counter()
    if args.timing:
        ref = last_done if last_done is not None else st0
        tms.update(lights=1e3 * (st1 - st0), frame=1e3 * (st2 - st1), files=1e3 * (st3 - st2),
                   compose=1e3 * ((st_send - st3) + (tw1 - tw0)),
                   files_wait=1e3 * (tw2 - tw1), step=1e3 * (tw2 - ref),
                   bbox=list(cov_p), render_box=list(box_p) if box_p else None)  # fmt: skip
        ans["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                         for k, v in tms.items()}  # fmt: skip
    last_done = tw2
    reply(**ans)
    print(sname, "done, sunlight", shine_p.round(4), flush=True)


for step in each(steps):
    t0 = time.perf_counter()
    times, after = after, {}
    stage, when = step.stage, step.when
    poses = vehicle_poses(step)  # (before anything of the step is asked for)
    earth = None
    if args.compose and server:  # rendered by the server while Blender renders
        earth = server.earth(step.world_from_camera, K, args.width, args.height, stage,
                             step.utc, scale=args.compose_scale,
                             supersample=args.compose_supersample,
                             supersample_where=args.compose_supersample_where)  # fmt: skip
    point_sun(stage.sun(when))
    # the Earth's shadow: the sun lamp dimmed and reddened in the penumbra, off in the umbra;
    # its strength set at 1 AU, scaled to the date's Earth-Sun distance (as the Earth's light)
    shine = stage.sunlight(when)
    peak = float(shine.max())
    sun_data.color = tuple(float(c) for c in shine / peak) if peak > 0 else (1.0, 1.0, 1.0)
    map_path = None
    need_world_refresh = False
    if earth_light:  # the Earth's light for this step's state
        map_path, new = earth_light.at(step)
        if new and str(map_path) != shown_map:  # (else in the world since the last answer)
            tm = time.perf_counter()
            set_map(map_path, refresh=False)
            need_world_refresh = True
            times["new_map"] = 1e3 * (time.perf_counter() - tm)
    scale = light_scale(peak)
    if scale != LEVEL["scale"]:  # (EEVEE: entering or leaving the umbra, a new map's level)
        tm = time.perf_counter()
        LEVEL["scale"] = scale
        background.inputs["Strength"].default_value = scale
        need_world_refresh = True
        times["new_scale"] = 1e3 * (time.perf_counter() - tm)
    if need_world_refresh:
        tm = time.perf_counter()
        refresh_world()
        times["world_refresh"] = 1e3 * (time.perf_counter() - tm)
    sun_data.energy = args.sun_strength * peak * scale
    root.matrix_world = Matrix(step.target_pose.tolist()) @ Matrix.Scale(root.scale[0], 4)
    camera.matrix_world = Matrix(step.world_from_camera.tolist())
    for oid, pose in zip(roster.ids, poses, strict=True):  # (in the target's light: see above)
        if pose is not None:
            vehicles[oid].matrix_world = Matrix(pose.tolist())
        show(oid, pose is not None)
    box = target_box(args.width, args.height) if args.render_box else None
    t1 = time.perf_counter()
    exr = work / f"{step.name}.exr"
    rgba, covered = render_frame(exr, box, times)
    t2 = time.perf_counter()
    raw = None if args.drop_raw else raw_files.submit(
        write_frame, args.output / f"{step.name}.npy", rgba, covered)
    fields = {}
    if roster.ids:  # each vehicle's state and pose, and how far from the target they are
        fields["objects"] = [{"id": oid, "active": pose is not None,
                              **({"pose": pose.tolist()} if pose is not None else {})}
                             for oid, pose in zip(roster.ids, poses, strict=True)]  # fmt: skip
        fields["formation_radius_m"] = round(float(max(
            [np.linalg.norm(p[:3, 3]) for p in poses if p is not None], default=0.0)), 6)
    writer.add(step.name, step.utc, step.world_from_camera, frame=stage,
               target_quaternion_wxyz=step.raw["target"].get("quaternion_wxyz"),
               sunlight_rgb=shine.round(6).tolist(),
               earthshine=str(map_path) if map_path else None, **fields)
    answer = {"name": step.name, "rgba": str(args.output / f"{step.name}.npy"), "k_rgb": k_rgb,
              "gain": 1.0, "sunlight_rgb": shine.round(6).tolist()}  # fmt: skip
    if roster.ids:  # (the vehicles in the frame)
        answer["objects"] = [oid for oid, p in zip(roster.ids, poses, strict=True)
                             if p is not None]  # fmt: skip
    t3 = time.perf_counter()
    if args.drop_raw:  # the composed image is the frame
        exr.unlink(missing_ok=True)
        answer["rgba"] = None
    if pipeline:
        finish_in_flight()
        dt = (when - last).total_seconds() if last else 0.0
        pending = server.compose_async(
            step.world_from_camera, K, args.width, args.height, stage, step.utc, rgba,
            k_rgb, args.output / "composed" / f"{step.name}.png", dt=dt,
            scale=args.compose_scale, supersample=args.compose_supersample, earth=earth,
            supersample_where=args.compose_supersample_where, exposure=args.compose_exposure,
            bbox=covered, premultiplied=True, reply="png" if args.compose_png else "none",
            profile=args.timing)  # fmt: skip
        t_send = time.perf_counter()
        last = when
        in_flight = (pending, answer, times, raw, step.name, shine, t0, t1, t2, t3, t_send,
                     covered, box)
        continue
    if args.compose and server:
        dt = (when - last).total_seconds() if last else 0.0
        composed = server.compose(
            step.world_from_camera, K, args.width, args.height, stage, step.utc, rgba,
            k_rgb, args.output / "composed" / f"{step.name}.png", dt=dt,
            scale=args.compose_scale, supersample=args.compose_supersample, earth=earth,
            supersample_where=args.compose_supersample_where, exposure=args.compose_exposure,
            bbox=covered, premultiplied=True, reply="png" if args.compose_png else "none",
            profile=args.timing)  # fmt: skip
        answer["composed"], answer["white"] = composed["out"], composed.get("white")
        if args.timing:
            times["server"] = composed.get("profile")
    t4 = time.perf_counter()
    if raw is not None:
        raw.result()  # the frame's file on disk before it is answered
    last = when
    if args.timing:
        t5 = time.perf_counter()
        times.update(lights=1e3 * (t1 - t0), frame=1e3 * (t2 - t1), files=1e3 * (t3 - t2),
                     compose=1e3 * (t4 - t3), files_wait=1e3 * (t5 - t4),
                     step=1e3 * (t5 - t0), bbox=list(covered),
                     render_box=list(box) if box else None)  # fmt: skip
        answer["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                            for k, v in times.items()}  # fmt: skip
    reply(**answer)
    print(step.name, "done, sunlight", shine.round(4), flush=True)
    if args.compose and maps is not None:  # a map made by now: into the world before the next
        # step arrives (as EarthLightLoop would give it to that step), off the step's time
        for path in maps.ready():
            tm = time.perf_counter()
            set_map(path)
            after["new_map_after_answer"] = 1e3 * (time.perf_counter() - tm)
finish_in_flight()
raw_files.shutdown()
if server:
    earth_light.close()
    server.close()  # once the composed images are all written
writer.frames.sort(key=lambda f: as_utc(f["utc"]))  # (resumed: in the steps' order)
writer.save()
writer.close()
if VIEW.get("offscreen") is not None:
    VIEW["offscreen"].free()
print("run written to", args.output)
