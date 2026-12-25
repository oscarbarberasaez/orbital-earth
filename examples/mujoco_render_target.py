"""Render a satellite in MuJoCo, step by step, from the states a simulation sends (its own
dynamics, manoeuvres and control), for orbital-worlds to compose the Earth behind it.

Each step (orbital_worlds.steps: the instant, the target's position, velocity and attitude, the
servicer's camera) is rendered in the target's LVLH frame of that step (the stage: X along the
velocity, Z the zenith, the target at its origin): a manoeuvre of the target moves the stage
with it, a manoeuvre of the servicer moves the camera. --steps steps.jsonl reads them from a
file, --steps - from the standard input as the simulation writes them, and every rendered step
is answered on the standard output (a line `ORBITAL_WORLDS_REPLY {...}`: the paths of its frame,
depth and composed image), so a simulation can run it as a subprocess in its loop
(orbital_worlds.client.EngineSession). Without --steps, the examples' trajectory
(orbital_worlds.steps.demo_steps: a circular orbit, a tumbling target, a camera closing in along
the V-bar) stands in for a simulation.

Light, from the step's state: a directional light along the Sun (dimmed and reddened in the Earth's
penumbra, off in its umbra: orbital_worlds.eclipse.sunlight_approx), and the Earth's light
(earthshine) as seven directional lights and an ambient term fitted to the irradiance a map of it
gives a face in every direction (MuJoCo's renderer draws eight lights; --check-earthshine measures
the fit). The maps are made in the loop for the step's state by `orbital-worlds serve` (--globe;
through WSL on Windows: orbital_worlds.client.EarthServer), one every --environment-every seconds of
the steps' time (0: every step). With --compose the server also renders the Earth behind every frame
(the camera look, an automatic exposure following the sequence): the image the loop would see.
MuJoCo's rasteriser is linear in the light and 8 bits deep: in the Earth's shadow every light of the
step is raised by a gain that brings its brightest face back to --sun-diffuse (recorded per frame as
`gain`; the composition divides by it). --preset iterate (the default, where to start: developing,
iterating, closed loops) asks the server for its realtime Earth (--earth-quality realtime:
approximate, faster); --earth-quality exact for the exact one. --preset production (results and
videos to keep): iterate's render with the composed Earth's rays reused from frame to frame (2 x 2
rays a pixel where they are not) and the tiles' resolution over the whole Earth in view
(--server-vram 13, the server's budget): it needs --compose, and --tiles for the tiles (without them
it runs, with a warning saying what does not apply).

For each step the run folder gets the linear colour and alpha (<name>.npy, 2x2 supersampled by
default, the alpha from the segmentation), the depth (<name>-depth.npy, metres along the view,
inf where nothing is), and in run.json the camera, the stage's place and the light. With
--drop-raw (and --compose) the composed images are the frames: no .npy is written, the answer's
`rgba` and `depth` are null, and only the box the target covers is reduced and sent. With
--ids, also the vehicle seen in each pixel (<name>-ids.npy, uint16: 0 nothing, 1 the target,
then the objects' labels in run.json; of a pixel's subpixels, the nearest one's: the depth's;
0 also where that nearest is a tendon, skin or flex of the target's MJCF, drawn and covering
but neither a geom nor a site).

Your satellite: --asset model.xml (an MJCF: its bodies are attached to the target, with their
meshes and materials) or --asset mesh.obj|stl (one mesh, --asset-scale to metres).

More vehicles: the steps' "objects" (orbital_worlds.steps; docs/multisatellite.md), each a mocap
body made when the scene is prepared, from the first step (which declares them all), and posed
at every step; an inactive or left-out one is hidden (its geoms and sites drawn nowhere, its
lights off: no image, no shadow, no light), and shown again as it was when it comes back. One
inactive at the first step does not count in the model's extent (the far plane, the Sun's
shadow map); the near plane, in metres, is never farther than the target alone's (one active
far away at the first step does not clip what is near: docs/multisatellite.md, its limits).
All are in one MuJoCo scene: the engine resolves which hides which and their
shadows on one another, and each camera gets one RGBA, one composition with the Earth (the box
read back and sent spans every vehicle drawn). An object's "asset": null (the target's model),
"builtin", or an MJCF or mesh file (a path, from the working folder; one mesh file is loaded
once for all its copies; an object's MJCF may not have tendons, flexes, skins nor elements
outside its bodies: refused). --crossing N stands in for a simulation with N vehicles crossing
in front of a still camera (orbital_worlds.steps.crossing_steps). The light (the Sun, the
Earth's shadow and light) is the target's for all of them: a close formation.

Run with a Python that has MuJoCo (>= 3.2) and NumPy (not PyTorch; the server has it):

    python examples/mujoco_render_target.py --output runs/mujoco-demo \\
        --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python --compose
    python examples/mujoco_render_target.py --output runs/sim --steps - ...   # fed by your loop

Which preset for what, the commands at 1080p (--width 1920 --height 1080) and how to tell which
renderer ran: docs/assets.md, Choosing a preset.
"""

import argparse
import itertools
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_worlds.client import EarthLightLoop, EarthServer  # noqa: E402
from orbital_worlds.frames import intrinsics, latlong_directions  # noqa: E402
from orbital_worlds.stage import RunWriter, look_at_gl, read_hdr  # noqa: E402
from orbital_worlds.steps import (  # noqa: E402
    ObjectRoster,
    Step,
    crossing_steps,
    demo_steps,
    read_steps,
    reply,
)

SUN_SPECULAR = 0.3  # the sun light's specular (MuJoCo's highlights)
ALBEDO = 0.5  # the calibration panel's
HIDDEN = 5  # the geom and site group an inactive object's go to (drawn by no option here)

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--steps", help="the steps (JSON lines) to render: a file, or - (the "
                    "standard input); default: the examples' trajectory")
parser.add_argument("--utc", default="2026-09-22T22:20:00Z", help="(examples' trajectory)")
parser.add_argument("--lat", type=float, default=21.0, help="(examples' trajectory)")
parser.add_argument("--lon", type=float, default=-157.5, help="(examples' trajectory)")
parser.add_argument("--seconds", type=float, default=20.0, help="(examples' trajectory)")
parser.add_argument("--fps", type=float, default=30.0, help="(examples' trajectory)")
parser.add_argument("--crossing", type=int, metavar="N",
                    help="instead of the examples' trajectory, N vehicles crossing in front of a "
                    "still camera (the target and N - 1 objects; orbital_worlds.steps."
                    "crossing_steps at --utc, --lat, --lon over --seconds at --fps)")
parser.add_argument("--asset", type=Path, help="your satellite: an MJCF .xml or a .obj/.stl mesh")
parser.add_argument("--asset-scale", type=float, default=1.0, help="a mesh's scale to metres")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--hfov-deg", type=float, default=60.0)
parser.add_argument("--supersample", type=int, default=2, help="render s x s pixels per pixel")
parser.add_argument("--sun-diffuse", type=float, default=0.8,
                    help="the Sun's light (a white panel square to it renders this; < 1, 8 bits)")
parser.add_argument("--max-gain", type=float, default=1e8,
                    help="the largest gain on a step's lights in the Earth's shadow (1: none)")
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
# the settings as a whole, as the Blender and Isaac examples' (each still overridden by its option)
PRESETS = {"iterate": {"earth_quality": "realtime"}}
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
parser.add_argument("--preset", choices=tuple(PRESETS), default="iterate",
                    help="iterate (the default, where to start: the server's realtime Earth, "
                    "the exact one where it has no warp backend; --earth-quality exact: the "
                    "exact Earth, the same render); production (results and videos to keep: "
                    "iterate's render with the composed Earth's rays reused from frame to frame, "
                    "--server-reuse world --server-reanchor whole, and --compose-supersample 2 "
                    "where they are not, the "
                    "Earth stable from frame to frame, which needs --compose, and with --tiles "
                    "--server-tiled-px 7168 --server-vram 13, the whole Earth in view at the "
                    "tiles' resolution)")
parser.add_argument("--earth-quality", choices=("exact", "realtime"), default="exact",
                    help="the server's estimator of the Earth (its warp backend): exact, or "
                    "realtime (approximations, for video)")
parser.add_argument("--environment-every", type=float, default=1.0,
                    help="seconds of the steps' time between maps of the Earth's light (0: "
                    "every step)")
parser.add_argument("--environment-width", type=int, default=256,
                    help="the maps' width (pixels; the lights are fitted to them)")
parser.add_argument("--environment-raw", action=argparse.BooleanOptionalAction, default=True,
                    help="ask the server for each map's floats in its answer (default; no .hdr "
                    "read back; a server that cannot sends none and the file is read): "
                    "--no-environment-raw reads every map's file")
parser.add_argument("--environment-delay", type=int, default=4, metavar="STEPS",
                    help="the steps from a map's request to the lights fitted to it (default 4: "
                    "the fit, ~35 ms, is done by then and no step waits for it; the same steps "
                    "give the same images); 1: from the next step, which waits for the fit")
parser.add_argument("--environment-no-wait", action="store_true",
                    help="use a map's lights from the first step that finds them fitted, "
                    "whatever --environment-delay (sooner, at a step that depends on the "
                    "machine)")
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
                    "~35 ms at 1080p, then on every step's time); by default the server writes "
                    "it behind the answer (complete when it appears; all of them before the "
                    "run ends)")
parser.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=None,
                    help="overlap the server's compose of step N with MuJoCo's render of "
                    "step N+1 (1-frame pipeline; default: on in batch mode, off with --steps -)")
parser.add_argument("--drop-raw", action="store_true",
                    help="with --compose: no frame nor depth (.npy) written, the composed "
                    "images kept (a video's frames); only the box the target covers is "
                    "reduced, and the step is answered without waiting for files")
parser.add_argument("--ids", action="store_true",
                    help="also <name>-ids.npy: the vehicle seen in each pixel (uint16 labels: 0 "
                    "nothing, 1 the target, the objects' in run.json; one more render, of the "
                    "segmentation)")
parser.add_argument("--render-check", action="store_true",
                    help="also render every frame the first way (three renders) and stop if "
                    "it is not the same to the bit")
parser.add_argument("--timing", action="store_true",
                    help="each step's answer carries the time of its stages (ms), the server's "
                    "too")
parser.add_argument("--check-earthshine", action="store_true",
                    help="measure the earthshine's lights on panels facing the axes and the "
                    "diagonals against the irradiance the first map predicts")


# --- the Earth's light as MuJoCo lights ------------------------------------------------------

_WEIGHTS = {}  # (width, normals) -> irradiance_weights
_WEIGHTS_T = {}  # (width, normals) -> C-contiguous weights.T for fast DGEMM


def irradiance_weights(width, normals, keep=True):
    """The weight of each pixel of an equirectangular map `width` wide (its own layout,
    orbital_worlds.frames.latlong_directions) in the irradiance of each normal (N, 3):
    max(0, n.d) dOmega / pi, (H W, N) float64; kept for the next maps (`keep`, up to 512 MB:
    a 256-wide map's for 400 normals is 105 MB)."""
    normals = np.ascontiguousarray(np.atleast_2d(normals), np.float64)
    key = (int(width), normals.tobytes())
    weights = _WEIGHTS.get(key)
    if weights is not None:
        return weights
    h = width // 2
    dirs = latlong_directions(width).reshape(-1, 3)
    elevation = math.pi / 2 - (np.arange(h) + 0.5) * math.pi / h
    solid = np.repeat((2 * math.pi / width) * (math.pi / h) * np.cos(elevation), width)
    weights = dirs @ normals.T
    np.maximum(weights, 0, out=weights)
    weights *= (solid / math.pi)[:, None]
    if keep and weights.nbytes <= 512 << 20:
        _WEIGHTS[key] = weights
    return weights


def irradiance(radiance, normals, keep=False):
    """(1 / pi) x the integral of L(d) max(0, n.d) dOmega over an equirectangular map in its
    own layout (orbital_worlds.frames.latlong_directions), for each normal (N, 3): what a
    MuJoCo directional light needs to light a face square to it as the map does. One product
    with irradiance_weights (`keep`: kept for the next maps)."""
    h, w = radiance.shape[:2]
    normals_arr = np.ascontiguousarray(np.atleast_2d(normals), np.float64)
    key = (int(w), normals_arr.tobytes())
    wt = _WEIGHTS_T.get(key)
    if wt is None:
        weights = irradiance_weights(w, normals_arr, keep=False)
        wt = np.ascontiguousarray(weights.T)
        if keep and wt.nbytes <= 512 << 20:
            _WEIGHTS_T[key] = wt
    return wt @ np.asarray(radiance, np.float64).reshape(h * w, -1)


def fibonacci(count):
    """`count` directions spread evenly over the sphere."""
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    phi = math.pi * (1 + math.sqrt(5)) * k
    return np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)


NORMALS = fibonacci(400)  # the faces the fit matches the map's light on
CANDIDATES = fibonacci(96)  # where the earthshine's lights may come from (~20 deg apart)
EARTH_LIGHTS = 7  # MuJoCo's renderer draws 8 lights: these and the Sun


def irradiance_target(radiance, to_map):
    """The light the map gives each of NORMALS (in the stage; `to_map` turns them into the
    map's axes), per unit albedo: (400, 3). Linear in the map: blend these to blend maps."""
    return irradiance(radiance, NORMALS @ to_map.T, keep=True)


_GRAMS = {}  # design's bytes -> (I - step * D^T D, step)


def _nnls(design, target, iterations):
    """min |design x - target| with x >= 0, per column of target, by projected gradient:
    x <- max(0, (I - step D^T D) x + step D^T t), the iteration matrix kept per design."""
    key = (design.shape, design.tobytes())
    if key not in _GRAMS:
        if len(_GRAMS) > 16:
            _GRAMS.clear()
        gram = design.T @ design
        step = 1.0 / np.linalg.eigvalsh(gram).max()
        mat = np.ascontiguousarray(np.eye(design.shape[1]) - step * gram)
        _GRAMS[key] = mat, step
    mat, step = _GRAMS[key]
    step_rhs = step * (design.T @ target)
    x = np.zeros((design.shape[1], target.shape[1]))
    g = np.empty_like(x)
    matmul, maximum = np.matmul, np.maximum
    for _ in range(iterations):
        matmul(mat, x, out=g)
        g += step_rhs
        maximum(g, 0.0, out=x)
    return x


def ring_directions(ring_deg=40.0):
    """The nadir (-Z) and six directions around it, `ring_deg` below the horizontal plane: the
    lights for a broad earthshine (the Earth's disc lit, or its night side)."""
    azimuth = np.radians(np.arange(6) * 60.0)
    c, s = math.cos(math.radians(ring_deg)), math.sin(math.radians(ring_deg))
    ring = np.stack([c * np.cos(azimuth), c * np.sin(azimuth), np.full(6, -s)], axis=1)
    return np.vstack([[0.0, 0.0, -1.0], ring])


def fit_lights(target, iterations=3000):
    """EARTH_LIGHTS non-negative directional lights and an ambient term whose sum lights every
    face as the map does (`target`, from irradiance_target), the directions chosen for this
    light: the better (in rms) of the nadir and a ring 40 deg below the horizontal (a broad
    light: the lit disc in daylight, the night side) and of the strongest of a fit over all
    CANDIDATES, fitted again (a narrow light: the lit limb at sunset). Returns the directions
    (towards the light, in the stage), the lights' and the ambient's colours, the rms error
    relative to the target, and the brightest face's light. (Measured, 7 lights: daylight 2.9 %
    rms, night 3.0 %, sunset 1.6 %; the fixed ring alone gives 32 % at sunset.)"""
    ones = np.ones((len(NORMALS), 1))

    def fit(dirs):
        design = np.hstack([np.clip(NORMALS @ dirs.T, 0, None), ones])
        x = _nnls(design, target, iterations)
        rms = np.sqrt(((design @ x - target) ** 2).mean() / max((target**2).mean(), 1e-300))
        return dirs, x[:-1], x[-1], float(rms)

    x = _nnls(np.hstack([np.clip(NORMALS @ CANDIDATES.T, 0, None), ones]), target, iterations)
    strongest = CANDIDATES[np.argsort(x[:-1].sum(axis=1))[::-1][:EARTH_LIGHTS]]
    best = min(fit(ring_directions()), fit(strongest), key=lambda f: f[3])
    return (*best, float(target.max()))


# --- the scene ------------------------------------------------------------------------------

def builtin_materials(spec):
    """The built-in satellite's texture and materials, once per scene (its copies share them)."""
    spec.add_texture(name="cells", type=mujoco.mjtTexture.mjTEXTURE_2D,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                             mark=mujoco.mjtMark.mjMARK_EDGE, width=64, height=64,
                             rgb1=[0.02, 0.03, 0.09], markrgb=[0.45, 0.45, 0.47])
    spec.add_material(name="cells", textures=["", "cells"], texuniform=True,
                      texrepeat=[1 / 0.15, 1 / 0.15], specular=0.6, shininess=0.8)
    spec.add_material(name="gold", rgba=[0.85, 0.6, 0.25, 1], specular=0.5, shininess=0.5)
    spec.add_material(name="white", rgba=[0.75, 0.75, 0.73, 1], specular=0.1)
    spec.add_material(name="aluminium", rgba=[0.6, 0.6, 0.62, 1], specular=0.4, shininess=0.4)


def builtin_satellite(spec, body, sun_stage, prefix="", materials=True):
    """A generic satellite, ~10 m across, as MuJoCo geoms (named after `prefix`, one per copy):
    a gold-foil bus, two wings of solar cells along Y turned about it to face the Sun
    (`sun_stage`, in the body's axes), a high-gain antenna to the Earth (-Z). `materials`:
    builtin_materials first (False for a copy after the first)."""
    if materials:
        builtin_materials(spec)

    def box(name, half, pos, mat, quat=(1, 0, 0, 0)):
        g = body.add_geom(name=prefix + name, type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                          pos=pos, quat=quat, material=mat)
        g.contype = g.conaffinity = 0
        return g

    box("bus", [0.8, 0.8, 1.0], [0, 0, 0], "gold")
    tilt = math.atan2(sun_stage[0], sun_stage[2])  # the wings' normal (+Z) about Y to the Sun
    quat = [math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]
    for side in (-1, 1):
        box(f"boom{side}", [0.04, 0.6, 0.04], [0, side * 1.4, 0.2], "aluminium")
        box(f"wing{side}", [0.9, 2.0, 0.02], [0, side * 4.0, 0.2], "cells", quat)
    dish = body.add_geom(name=prefix + "antenna", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                         size=[0.7, 0.7, 0.18], pos=[0, 0, -1.2], material="white")
    dish.contype = dish.conaffinity = 0


def add_asset(spec, body, path, scale, prefix="asset/", name="asset", meshes=None,
              hideable=False):
    """A satellite in a body: an MJCF's bodies (attached, with their assets, named after
    `prefix`), or a mesh file as one geom `name` (the mesh loaded once per file: `meshes`, the
    scene's {path: mesh name}, shared by its copies). `hideable` (an object's model, hidden
    while inactive by its geoms, sites and lights): an MJCF with what that cannot hide
    (tendons, flexes, skins) or with elements outside its bodies (left out by the attaching) is
    refused."""
    if path.suffix.lower() == ".xml":
        child = mujoco.MjSpec.from_file(str(path))
        if hideable:
            world = child.worldbody
            loose = {kind: [e.name for e in getattr(child, kind)]
                     for kind in ("tendons", "flexes", "skins")}
            loose.update({f"worldbody {kind}": [e.name for e in getattr(world, kind)]
                          for kind in ("geoms", "sites", "lights")})
            loose = {k: v for k, v in loose.items() if v}
            if loose:
                raise ValueError(f"{path}: an object's MJCF may not have "
                                 + "; ".join(f"{k} {v}" for k, v in loose.items())
                                 + " (only its bodies are attached, and an inactive object is "
                                 "hidden by its geoms, sites and lights)")
        frame = body.add_frame()
        top = child.worldbody.first_body()
        while top is not None:
            for joint in list(top.joints):  # the target's free joint moves it
                child.delete(joint)
            frame.attach_body(top, prefix, "")
            top = child.worldbody.next_body(top)
        return
    meshes = {} if meshes is None else meshes
    key = str(path.resolve())
    if key not in meshes:
        meshes[key] = "asset" if not meshes else f"asset{len(meshes)}"
        spec.add_mesh(name=meshes[key], file=key, scale=[scale] * 3)
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=meshes[key],
                      rgba=[0.7, 0.7, 0.7, 1])
    g.contype = g.conaffinity = 0


def nearest_labels(labels, zbuf, s):
    """The label of each s x s block (h s x w s -> h x w) of the nearest of its subpixels (the
    reverse-Z buffer `zbuf`'s largest, the one FastRender's depth is; ties: the first in
    raster order): 0 where none is covered."""
    if s == 1:
        return labels
    h, w = labels.shape[0] // s, labels.shape[1] // s

    def blocks(x):
        return x.reshape(h, s, w, s).transpose(0, 2, 1, 3).reshape(h, w, s * s)

    nearest = blocks(zbuf).argmax(-1)[..., None]
    return np.take_along_axis(blocks(labels), nearest, -1)[..., 0]


# --- the frame: colour, alpha and depth -------------------------------------------------------

def render_reference(renderer, data, cam_id, option, s):
    """Linear colour and alpha (h x w x 4, the colour not premultiplied: the mean of the s x s
    sub-pixels the target covers, the alpha the fraction it covers) and the depth (metres along
    the view, the nearest sub-pixel's, inf where nothing is) of an s x s supersampled render,
    in three renders (colour, depth, segmentation): the reference FastRender is checked
    against (--render-check, tests/test_mujoco_render.py)."""
    renderer.disable_segmentation_rendering()
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_id, scene_option=option)
    colour = renderer.render().astype(np.float32) / 255.0
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_id, scene_option=option)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam_id, scene_option=option)
    covered = (renderer.render()[..., 0] >= 0).astype(np.float32)
    renderer.disable_segmentation_rendering()
    h, w = covered.shape[0] // s, covered.shape[1] // s
    cover = covered.reshape(h, s, w, s).sum((1, 3))
    rgb = (colour * covered[..., None]).reshape(h, s, w, s, 3).sum((1, 3))
    rgba = np.zeros((h, w, 4), np.float32)
    rgba[..., :3] = rgb / np.maximum(cover, 1)[..., None]
    rgba[..., 3] = cover / (s * s)
    depth = np.where(covered > 0, depth, np.inf).reshape(h, s, w, s).min((1, 3))
    return rgba, depth


class FastRender:
    """render_reference's frame to the bit in a single render: its colour and depth read back
    together, the coverage from the depth buffer (reverse Z: nothing at 0, so a covered
    sub-pixel is one whose depth is above 0, the segmentation's coverage), the reductions in
    bands of rows over threads with render_reference's own arithmetic, the depth converted to
    metres as mujoco.Renderer does once per pixel (the nearest sub-pixel's is the conversion of
    the largest buffer value: the conversion decreases, also once rounded). The colour's
    levels from a table, the sub-pixels summed in render_reference's order (the same bits;
    tests/test_mujoco_render.py, --render-check).

    Only the box the drawn geoms can cover is read back and reduced (`crop`): each geom's
    bounding box (MuJoCo's geom_aabb, in its frame) projected through the scene's camera, a
    margin of MARGIN pixels around them; outside it nothing is drawn (zero colour and alpha,
    infinite depth, as render_reference gives). The whole frame is read instead when a corner
    is behind the camera, when the scene draws something that is not a model geom, or when
    what is read reaches the box's edge inside the frame (a safeguard: the frame is the same
    either way). The buffers are allocated once: the frames returned are reused `ring` calls
    later."""

    LEVELS = np.arange(256).astype(np.float32) / 255.0
    MARGIN = 2  # pixels around the geoms' projected boxes
    BAND = 65536  # sub-pixels a band: a smaller box is reduced sooner by fewer threads
    _CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)

    def __init__(self, model, renderer, bands=16, threads=None, crop=True, ring=2):
        self.model, self.renderer, self.bands, self.crop = model, renderer, bands, crop
        self.pool = ThreadPoolExecutor(threads or min(16, os.cpu_count() or 4))
        H, W = renderer.height, renderer.width
        self._rgb8 = np.empty(H * W * 3, np.uint8)  # the read-back, a box's at its start
        self._zbuf = np.empty(H * W, np.float32)
        self._ring, self._turn = [None] * ring, 0  # (rgba, depth, half, box written)
        self.edge_reads = 0  # frames read whole by the safeguard (none expected)

    def _drawn_box(self, s):
        """The box (x0, y0, x1, y1) of the frame's pixels the scene's geoms can cover, or None
        (the whole frame)."""
        r, m = self.renderer, self.model
        scene = r._scene
        h, w = r.height // s, r.width // s
        n = scene.ngeom
        if n == 0:
            return (0, 0, 0, 0)
        objtype = np.array([scene.geoms[i].objtype for i in range(n)])
        if (objtype != int(mujoco.mjtObj.mjOBJ_GEOM)).any():
            return None
        ids = np.array([scene.geoms[i].objid for i in range(n)])
        aabb = m.geom_aabb[ids]  # (centre, half sizes) in each geom's frame
        local = aabb[:, None, :3] + aabb[:, None, 3:] * self._CORNERS  # (n, 8, 3)
        pos = np.array([scene.geoms[i].pos for i in range(n)], float)
        mat = np.array([scene.geoms[i].mat for i in range(n)], float).reshape(n, 3, 3)
        world = np.einsum("nij,nkj->nki", mat, local) + pos[:, None]
        cams = scene.camera
        eye = 0.5 * (np.array(cams[0].pos, float) + np.array(cams[1].pos, float))
        forward = 0.5 * (np.array(cams[0].forward, float) + np.array(cams[1].forward, float))
        up = 0.5 * (np.array(cams[0].up, float) + np.array(cams[1].up, float))
        right = np.cross(forward, up)
        cam = cams[0]
        rel = world.reshape(-1, 3) - eye
        depth = rel @ forward
        if (depth <= float(cam.frustum_near)).any():
            return None
        x, y = (rel @ right) / depth, (rel @ up) / depth  # on the plane at unit distance
        near = float(cam.frustum_near)
        bottom, top = float(cam.frustum_bottom) / near, float(cam.frustum_top) / near
        half = 0.5 * (top - bottom) * r.width / r.height
        centre = float(cam.frustum_center) / near
        u = (x - (centre - half)) / (2 * half) * w  # pixels, from the left
        v = (top - y) / (top - bottom) * h  # from the top
        x0 = max(int(math.floor(u.min())) - self.MARGIN, 0)
        x1 = min(int(math.ceil(u.max())) + self.MARGIN, w)
        y0 = max(int(math.floor(v.min())) - self.MARGIN, 0)
        y1 = min(int(math.ceil(v.max())) + self.MARGIN, h)
        if x1 <= x0 or y1 <= y0:
            return (0, 0, 0, 0)
        return (x0, y0, x1, y1)

    def _read(self, box, s):
        """The colour (8 bits) and the reverse-Z depth of the frame's box (x0, y0, x1, y1, in
        pixels: s x s sub-pixels each), rows top first."""
        r = self.renderer
        x0, y0, x1, y1 = box
        bw, bh = (x1 - x0) * s, (y1 - y0) * s
        rgb8 = self._rgb8[:bw * bh * 3].reshape(bh, bw, 3)
        zbuf = self._zbuf[:bw * bh].reshape(bh, bw)
        if r._gl_context:  # OpenGL's rows bottom first, as mujoco.Renderer flips them
            rect = mujoco.MjrRect(x0 * s, r.height - y1 * s, bw, bh)
            mujoco.mjr_readPixels(rgb8, zbuf, rect, r._mjr_context)
            return rgb8[::-1], zbuf[::-1]
        rect = mujoco.MjrRect(x0 * s, y0 * s, bw, bh)
        mujoco.mjr_readPixels(rgb8, zbuf, rect, r._mjr_context)
        return rgb8, zbuf

    def _frames(self, h, w):
        """The next frame buffers of the ring, nothing drawn in them: (rgba, depth, half)."""
        k = self._turn
        self._turn = (k + 1) % len(self._ring)
        slot = self._ring[k]
        if slot is None or slot[0].shape[:2] != (h, w):
            slot = [np.zeros((h, w, 4), np.float32), np.full((h, w), np.inf, np.float32),
                    np.zeros((h, w, 4), np.float16), (0, 0, 0, 0)]  # fmt: skip
            self._ring[k] = slot
        x0, y0, x1, y1 = slot[3]
        if x1 > x0 and y1 > y0:  # what the last frame drew, cleared
            slot[0][y0:y1, x0:x1] = 0
            slot[1][y0:y1, x0:x1] = np.inf
            slot[2][y0:y1, x0:x1] = 0
            slot[3] = (0, 0, 0, 0)
        return slot

    def depth_coefficients(self):
        """mujoco.Renderer's: depth = d / (z + c), z the reverse-Z buffer's value."""
        extent = self.model.stat.extent
        zfar = np.float32(self.model.vis.map.zfar * extent)
        znear = np.float32(self.model.vis.map.znear * extent)
        c_coef = -(zfar + znear) / (zfar - znear)
        d_coef = -(np.float32(2) * zfar * znear) / (zfar - znear)
        return np.float32(-0.5) * c_coef - np.float32(0.5), np.float32(-0.5) * d_coef

    def __call__(self, data, cam_id, option, s, times=None, frame=True):
        """(rgba float32, depth float32, rgba float16, the box (x0, y0, x1, y1) the target
        covers); `times` (a dict) gets the render's and the reductions' ms. Without `frame`,
        rgba and depth are None and the half floats are the box's alone."""
        r = self.renderer
        t0 = time.perf_counter()
        r.update_scene(data, camera=cam_id, scene_option=option)
        if r._scene.camera[0].orthographic:
            raise ValueError("FastRender: a perspective camera")
        if r._gl_context:
            r._gl_context.make_current()
        H, W = r.height, r.width
        h, w = H // s, W // s
        mujoco.mjr_render(r._rect, r._scene, r._mjr_context)
        whole = (0, 0, w, h)
        read = (self._drawn_box(s) if self.crop else None) or whole
        rgb8, zbuf = self._read(read, s) if read[2] > read[0] else (None, None)
        if read != whole and zbuf is not None:  # what is read reaching the box's edge inside
            x0, y0, x1, y1 = read  # the frame: the whole frame read instead
            edges = ((x0 > 0 and (zbuf[:, :s] > 0).any()) or (y0 > 0 and (zbuf[:s] > 0).any())
                     or (x1 < w and (zbuf[:, -s:] > 0).any())
                     or (y1 < h and (zbuf[-s:] > 0).any()))  # fmt: skip
            if edges:
                self.edge_reads += 1
                read = whole
                rgb8, zbuf = self._read(read, s)
        t1 = time.perf_counter()
        self._last = (read, zbuf)  # (for labels, right after)
        rx0, ry0, rx1, ry1 = read
        rh, rw = ry1 - ry0, rx1 - rx0
        rgba_f, depth_f, half_f, _ = slot = self._frames(h, w)
        slot[3] = read
        rgba = rgba_f[ry0:ry1, rx0:rx1]
        depth = depth_f[ry0:ry1, rx0:rx1]
        half = half_f[ry0:ry1, rx0:rx1]
        covers = np.zeros((rh, rw), bool)
        c_coef, d_coef = self.depth_coefficients()
        # bands of 16 rows at least, and as many as their work pays the threads' waking for
        bands = min(self.bands, rh // 16, 1 + rh * rw * s * s // self.BAND) or min(rh, 1)
        flipped = bool(r._gl_context)
        z_contig = (self._zbuf[:rh * s * rw * s].reshape(rh * s, rw * s)
                    if zbuf is not None else None)
        c_contig = (self._rgb8[:rh * s * rw * s * 3].reshape(rh * s, rw * s, 3)
                    if rgb8 is not None else None)
        inv255 = np.float32(255.0)

        def band(k):
            r0, r1 = k * rh // bands, (k + 1) * rh // bands
            bh = r1 - r0
            b0, b1 = (rh - r1, rh - r0) if flipped else (r0, r1)
            zf = z_contig[b0 * s:b1 * s]
            row_any = zf.reshape(bh, -1).max(axis=1) > 0
            if not row_any.any():
                return
            nz_r = np.flatnonzero(row_any)
            r_lo, r_hi = int(nz_r[0]), int(nz_r[-1]) + 1
            col_any = zf[r_lo * s:r_hi * s].max(axis=0).reshape(rw, s).max(axis=1) > 0
            nz_c = np.flatnonzero(col_any)
            c_lo, c_hi = int(nz_c[0]), int(nz_c[-1]) + 1
            dr, dc = r_hi - r_lo, c_hi - c_lo
            tr0, tr1 = (r0 + (bh - r_hi), r0 + (bh - r_lo)) if flipped else (r0 + r_lo, r0 + r_hi)
            # Single contiguous SIMD cast+divide+mask on the tight covered sub-box
            z = z_contig[(b0 + r_lo) * s:(b0 + r_hi) * s, c_lo * s:c_hi * s]
            c8 = c_contig[(b0 + r_lo) * s:(b0 + r_hi) * s, c_lo * s:c_hi * s]
            hit = z > 0
            cf = c8.astype(np.float32)
            cf /= inv255
            cf *= hit[..., None]
            if s == 1:
                out_rgb = cf
                out_a = hit.astype(np.float32)
                cov_b = hit
                nearest = z if frame else None
            else:
                cf = cf.reshape(dr, s, dc, s, 3)
                hf = hit.reshape(dr, s, dc, s)
                zf4 = z.reshape(dr, s, dc, s) if frame else None
                rgb = cover = nearest = None
                for i in range(s):  # exact sequential sub-pixel order matching render_reference
                    bi = (s - 1 - i) if flipped else i
                    for j in range(s):
                        if rgb is None:
                            rgb = cf[:, bi, :, j].copy()
                            cover = hf[:, bi, :, j].astype(np.float32)
                            if frame:
                                nearest = zf4[:, bi, :, j].copy()
                        else:
                            rgb += cf[:, bi, :, j]
                            cover += hf[:, bi, :, j]
                            if frame:
                                np.maximum(nearest, zf4[:, bi, :, j], out=nearest)
                out_rgb = rgb / np.maximum(cover, 1)[..., None]
                out_a = cover / (s * s)
                cov_b = cover > 0
            if flipped:
                out_rgb = out_rgb[::-1]
                out_a = out_a[::-1]
                cov_b = cov_b[::-1]
                if frame:
                    nearest = nearest[::-1]
            if frame:
                rgba[tr0:tr1, c_lo:c_hi, :3] = out_rgb
                rgba[tr0:tr1, c_lo:c_hi, 3] = out_a
                metres = (d_coef / (nearest.astype(np.float64) + c_coef)).astype(np.float32)
                depth[tr0:tr1, c_lo:c_hi] = np.where(nearest > 0, metres, np.inf)
                half[tr0:tr1, c_lo:c_hi] = rgba[tr0:tr1, c_lo:c_hi]
            else:
                half[tr0:tr1, c_lo:c_hi, :3] = out_rgb
                half[tr0:tr1, c_lo:c_hi, 3] = out_a
            covers[tr0:tr1, c_lo:c_hi] = cov_b

        if bands == 1:
            band(0)
        elif bands:
            list(self.pool.map(band, range(bands)))
        rows, cols = np.flatnonzero(covers.any(axis=1)), np.flatnonzero(covers.any(axis=0))
        box = ((int(cols[0]) + rx0, int(rows[0]) + ry0, int(cols[-1]) + 1 + rx0,
                int(rows[-1]) + 1 + ry0) if len(rows) else (0, 0, 0, 0))  # fmt: skip
        if frame:
            rgba, depth, half = rgba_f, depth_f, half_f
        else:
            rgba = depth = None
            half = half_f[box[1]:box[3], box[0]:box[2]]
        if times is not None:
            times.update(render=1e3 * (t1 - t0), post=1e3 * (time.perf_counter() - t1),
                         read=[int(v) for v in read])  # fmt: skip
        return rgba, depth, half, box

    def labels(self, label_of_geom, label_of_site, s):
        """The label of the vehicle seen in each pixel of the frame just rendered (h x w,
        uint16; called right after it): its scene drawn once more for the segmentation, each
        subpixel's geom or site turned into its vehicle's label (`label_of_geom`,
        `label_of_site`: per model geom and site; anything else, 0), each pixel given its
        nearest subpixel's (nearest_labels: the depth's). Outside the box read back, 0 (nothing
        is drawn there)."""
        r = self.renderer
        h, w = r.height // s, r.width // s
        out = np.zeros((h, w), np.uint16)
        (x0, y0, x1, y1), zbuf = self._last
        if zbuf is None:
            return out
        r.enable_segmentation_rendering()
        try:
            segment = r.render()  # (the scene as updated for the frame; rows top first)
        finally:
            r.disable_segmentation_rendering()
        segment = segment[y0 * s:y1 * s, x0 * s:x1 * s]
        objid, objtype = segment[..., 0], segment[..., 1]
        labels = np.zeros(objid.shape, np.int32)
        geom = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)  # (an int: not per element)
        site = objtype == int(mujoco.mjtObj.mjOBJ_SITE)
        labels[geom] = label_of_geom[objid[geom]]
        labels[site] = label_of_site[objid[site]]
        out[y0:y1, x0:x1] = nearest_labels(labels, zbuf, s)
        return out


def main():
    preset = parser.parse_known_args()[0].preset
    parser.set_defaults(**PRESETS[preset])
    a = parser.parse_args()
    if a.drop_raw and not a.compose:
        parser.error("--drop-raw keeps only the composed images: it needs --compose")
    if a.steps and a.crossing is not None:
        parser.error("--steps or --crossing, not both")
    if a.crossing is not None and a.crossing < 1:
        parser.error(f"--crossing N: N >= 1 vehicles, not {a.crossing}")
    if a.ids and a.drop_raw:
        parser.error("--ids writes <name>-ids.npy, --drop-raw no .npy: not both")
    if preset == "production" and not (a.compose and a.tiles):  # it runs all the same
        print("warning: --preset production is a composed Earth to keep: "
              + ("without --compose there is no composed Earth (its rays reused, its 2 x 2 "
                 "rays and its whole-Earth patch do nothing): the frames are iterate's "
                 "render, though with --globe the Earth server still starts with "
                 f"--server-vram {a.server_vram:g}"
                 if not a.compose else
                 "without --tiles there is no tiled patch (--server-tiled-px "
                 f"{a.server_tiled_px} and --server-handover {a.server_handover} do nothing): "
                 "the composed Earth is the global layer's"), file=sys.stderr,
              flush=True)  # fmt: skip
    made = (crossing_steps(a.crossing, a.utc, a.lat, a.lon, a.seconds, a.fps)
            if a.crossing is not None
            else demo_steps(a.utc, a.lat, a.lon, seconds=a.seconds, fps=a.fps))  # fmt: skip
    steps = (read_steps(a.steps) if a.steps else
             (Step.from_dict(d, i) for i, d in enumerate(made)))  # fmt: skip
    first = next(steps)
    roster = ObjectRoster(first)  # the other vehicles, made now, posed at every step
    steps = itertools.chain([first], steps)
    s = a.supersample
    W, H = a.width * s, a.height * s
    K = intrinsics(a.width, a.height, a.hfov_deg)
    fovy = 2 * math.degrees(math.atan(math.tan(math.radians(a.hfov_deg) / 2) * a.height / a.width))

    spec = mujoco.MjSpec()
    spec.modelname = "orbital-worlds target"
    spec.option.gravity = [0, 0, 0]
    headlight = spec.visual.headlight  # no light but the Sun's and the Earth's
    headlight.active = 0
    headlight.ambient = headlight.diffuse = headlight.specular = [0, 0, 0]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 0  # the supersampling antialiases (and keeps alpha exact)
    spec.visual.map.znear, spec.visual.map.zfar = 0.002, 50.0  # x the model's extent

    # the target and the servicer's camera: mocap bodies, posed by the steps (the simulation
    # moves them; add your own bodies, arms or contacts to the target for MuJoCo to simulate)
    target = spec.worldbody.add_body(name="target", mocap=True)
    first_sun = first.stage.sun(first.when)
    meshes, materials = {}, []

    def satellite(body, asset, pose, prefix, name, mjcf_prefix, hideable):
        """A vehicle's model in its mocap body: "builtin" (its geoms named after `prefix`), or
        an MJCF (its elements after `mjcf_prefix`) or mesh file (one geom `name`)."""
        if asset == "builtin":
            builtin_satellite(spec, body, pose[:3, :3].T @ first_sun, prefix,
                              materials=not materials)  # fmt: skip
            materials.append(True)
        else:
            add_asset(spec, body, Path(asset), a.asset_scale, mjcf_prefix, name, meshes,
                      hideable)  # fmt: skip

    target_asset = str(a.asset) if a.asset else "builtin"
    # the target's names as before: the built-in's geoms unprefixed, a mesh's geom "asset", an
    # MJCF's elements under "asset/"
    satellite(target, target_asset, first.target_pose, "", "asset", "asset/", False)

    def add_object(oid):
        """An object's mocap body, placed where the first step has it, its model in it: the
        body "object:<label>", its elements under "object:<label>/" (the roster's label, an
        integer: no name of the target's nor of another object's can clash, whatever the ids,
        "a" and "a/b" included; the ids themselves stay as given, in run.json and the
        replies)."""
        o = first.object(oid)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(o.pose[:3, :3]).flatten())
        body = spec.worldbody.add_body(name=internal[oid], mocap=True, pos=o.pose[:3, 3],
                                       quat=quat)  # fmt: skip
        name = internal[oid] + "/"
        satellite(body, o.asset or target_asset, o.pose, name, name + "asset", name, True)

    internal = {oid: f"object:{roster.labels[oid]}" for oid in roster.ids}  # the bodies' names
    asleep = [oid for oid in roster.ids if not first.object(oid).active]
    chaser = spec.worldbody.add_body(name="chaser", mocap=True)
    chaser.add_camera(name="chaser", fovy=fovy)  # looks along its -Z, +Y up (OpenGL)
    # the calibration's panel, Lambertian, hidden otherwise (in a mocap body: the world body's
    # own geoms do not move once compiled)
    spec.add_material(name="lambert", rgba=[ALBEDO, ALBEDO, ALBEDO, 1], specular=0.0,
                      shininess=0.0)
    probe = spec.worldbody.add_body(name="probe", mocap=True, pos=[0, 0, -1e3])
    panel = probe.add_geom(name="panel", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1, 1, 0.01],
                           material="lambert", group=3)
    panel.contype = panel.conaffinity = 0
    spec.worldbody.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                   castshadow=True, diffuse=[a.sun_diffuse] * 3,
                                   ambient=[0, 0, 0], specular=[SUN_SPECULAR] * 3)
    for i in range(EARTH_LIGHTS if a.globe else 0):
        spec.worldbody.add_light(name=f"earth{i}", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 castshadow=False, dir=[0, 0, 1], ambient=[0, 0, 0],
                                 specular=[0, 0, 0], diffuse=[0, 0, 0])
    alone_extent = None
    if roster.ids:
        # the scene of the target alone (its camera, the panel, the lights), measured before the
        # objects come in: its near plane, in metres, bounds the formation's (below)
        alone_extent = spec.compile().stat.extent
    # the objects active at the first step now: the model's extent (its far plane, the Sun's
    # shadow map) then spans the formation; those inactive then: below
    for oid in roster.ids:
        if oid not in asleep:
            add_object(oid)
    if asleep:
        # the objects inactive at the first step, added once the scene without them is
        # compiled, its statistics (its extent and centre: the near and far planes, the Sun's
        # shadow map) kept: one declared far away, to come later, does not clip or coarsen
        # what is seen now (MjSpec.copy is not used: it crashes MuJoCo 3.3 and 4.0 on textures)
        stat = spec.compile().stat
        for oid in asleep:
            add_object(oid)
        spec.stat.extent, spec.stat.center = stat.extent, stat.center
        spec.stat.meansize = stat.meansize
    model = spec.compile()
    if alone_extent is not None and model.stat.extent > alone_extent:
        # MuJoCo's near plane is vis.map.znear x the extent: a vehicle active at the first step
        # far away (25 km: 50 m) would push it past the camera and clip the target. In metres it
        # stays the target alone's (0.002 x its scene's extent, ~2 m with the built-in model and
        # the panel 1 km below); the far plane and the shadow map keep the formation's extent.
        # Set on the model, so every render, FastRender's depth and the reference read it.
        model.vis.map.znear = float(spec.visual.map.znear * alone_extent / model.stat.extent)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W, max_geom=max(10000, model.ngeom + 1000))
    sun_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "sun")
    target_mocap = model.body_mocapid[model.body("target").id]
    # each vehicle's geoms, sites and lights by the body at the root of theirs: its label (1 the
    # target, then the roster's), its mocap, and what hides it while inactive and shows it
    # again as it was (its geoms' and sites' own groups, its lights' own switches)
    label_of_body = np.zeros(model.nbody, np.int32)
    label_of_body[model.body("target").id] = 1
    object_mocaps, object_parts = [], []
    for oid in roster.ids:
        body_id = model.body(internal[oid]).id
        label_of_body[body_id] = roster.labels[oid]
        object_mocaps.append(model.body_mocapid[body_id])
        geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == body_id)
        sites = np.flatnonzero(model.body_rootid[model.site_bodyid] == body_id)
        lights = np.flatnonzero(model.body_rootid[model.light_bodyid] == body_id)
        object_parts.append((geoms, model.geom_group[geoms].copy(), sites,
                             model.site_group[sites].copy(), lights,
                             model.light_active[lights].copy()))  # fmt: skip

    def show_object(parts, shown):
        """An object's geoms, sites and lights as they were (`shown`) or hidden."""
        geoms, geom_groups, sites, site_groups, lights, lights_on = parts
        model.geom_group[geoms] = geom_groups if shown else HIDDEN
        model.site_group[sites] = site_groups if shown else HIDDEN
        model.light_active[lights] = lights_on if shown else 0

    label_of_geom = label_of_body[model.body_rootid[model.geom_bodyid]]
    label_of_site = label_of_body[model.body_rootid[model.site_bodyid]]
    chaser_mocap = model.body_mocapid[model.body("chaser").id]
    probe_mocap = model.body_mocapid[model.body("probe").id]
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "chaser")
    show_target, show_panel = mujoco.MjvOption(), mujoco.MjvOption()
    show_target.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    show_panel.geomgroup[:] = [0, 0, 0, 1, 0, 0]
    show_panel.sitegroup[:] = 0  # the panel alone: no vehicle's sites, tendons, skins, flexes
    for flag in ("mjVIS_TENDON", "mjVIS_SKIN", "mjVIS_FLEXVERT", "mjVIS_FLEXEDGE",
                 "mjVIS_FLEXFACE", "mjVIS_FLEXSKIN"):
        if hasattr(mujoco.mjtVisFlag, flag):
            show_panel.flags[getattr(mujoco.mjtVisFlag, flag)] = 0

    def place(mocap, pose):
        data.mocap_pos[mocap] = pose[:3, 3]
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).flatten())
        data.mocap_quat[mocap] = quat

    fast = FastRender(model, renderer)

    def render(option, times=None, frame=True, ids=False):
        """Linear colour and alpha (H x W x 4, the colour not premultiplied), the depth, the
        colour and alpha as half floats and the box the vehicles cover (FastRender; without
        `frame`, the half floats of the box alone); with `ids`, also the labels of the vehicle
        seen in each pixel (FastRender.labels: one more render)."""
        mujoco.mj_forward(model, data)
        out = fast(data, cam_id, option, s, times, frame=frame)
        if ids:
            t = time.perf_counter()
            out = (*out, fast.labels(label_of_geom, label_of_site, s))
            if times is not None:
                times["ids"] = 1e3 * (time.perf_counter() - t)
        if a.render_check:  # the first way, three renders: the same to the bit
            rgba, depth = render_reference(renderer, data, cam_id, option, s)
            if frame:
                same = np.array_equal(rgba, out[0]) and np.array_equal(depth, out[1])
            else:
                x0, y0, x1, y1 = out[3]
                same = np.array_equal(rgba[y0:y1, x0:x1].astype(np.float16), out[2])
            if not same:
                raise RuntimeError("the fast render differs from the reference one")
        return out

    def point(normal, centre):
        """The panel at `centre`, its face (+Z) along `normal`, and the camera 3 m in front."""
        normal = np.asarray(normal, float) / np.linalg.norm(normal)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, look_at_gl(centre + normal, centre)[:3, :3].flatten())
        data.mocap_quat[probe_mocap], data.mocap_pos[probe_mocap] = quat, centre
        up = (0, 1, 0) if abs(normal[2]) > 0.9 else (0, 0, 1)
        place(chaser_mocap, look_at_gl(centre + 3.0 * normal, centre, up))

    def centre_value(rgba):
        h, w = rgba.shape[:2]
        return rgba[h // 2 - 4:h // 2 + 4, w // 2 - 4:w // 2 + 4, :3].reshape(-1, 3).mean(0)

    diffuse = ambient = earth_dirs = None
    earth_peak, rms = 0.0, None

    def exposure_gain(sun, earth):
        """The gain on every light that brings the step's brightest face (the Sun's share
        `sun` plus the Earth's brightest face `earth`, pixel values) back to --sun-diffuse:
        1 in daylight, more in the Earth's shadow, up to --max-gain."""
        budget = sun + earth
        if budget <= 0:
            return 1.0
        return float(np.clip(a.sun_diffuse / budget, 1.0, max(a.max_gain, 1.0)))

    def set_lights(shine, gain):
        """The Sun (`shine`: its sunlight, 0 in the umbra) and the Earth's lights, all times
        `gain`."""
        model.light_diffuse[sun_id] = a.sun_diffuse * shine * gain
        model.light_specular[sun_id] = SUN_SPECULAR * shine * gain
        if diffuse is not None:
            for i, value in enumerate(diffuse):
                model.light_diffuse[sun_id + 1 + i] = value * gain
                model.light_dir[sun_id + 1 + i] = -earth_dirs[i]  # the way the light goes
            model.light_ambient[sun_id + 1] = ambient * gain  # MuJoCo sums the ambients

    # the calibration: the panel square to the Sun, alone (its light per unit albedo)
    sun_stage = first.stage.sun(first.when)
    model.light_dir[sun_id] = -sun_stage
    point(sun_stage, np.zeros(3))
    for parts in object_parts:  # the panel's calibration and check: alone
        show_object(parts, False)
    # and lit by the Sun alone (and the Earth's lights in the check): the models' own lights off
    own_lights = np.flatnonzero(model.light_bodyid != 0)  # (the Sun's and Earth's: the world's)
    own_lights_on = model.light_active[own_lights].copy()
    model.light_active[own_lights] = 0
    k_rgb = (centre_value(render(show_panel)[0]) / ALBEDO).tolist()
    print("k_rgb of the Sun's light (pixel value per unit albedo at normal incidence):",
          np.round(k_rgb, 4), file=sys.stderr, flush=True)  # fmt: skip

    server = None
    if a.globe:
        server = EarthServer.start(a.globe, a.server_python, vram=a.server_vram,
                                   tiles=a.tiles if a.compose else None,
                                   quality=a.earth_quality,
                                   tiled_px=a.server_tiled_px,
                                   handover=a.server_handover,
                                   reuse=a.server_reuse,
                                   reanchor=a.server_reanchor,
                                   sky_earth=a.sky_earth)  # fmt: skip
        print("the Earth server through", server.transport, file=sys.stderr, flush=True)

        def fit_map(path, radiance=None):
            """The lights fitted to a map (in the stage's axes of its step, the server's
            units rescaled to this light): its file read, or its floats from the server."""
            radiance = read_hdr(path) if radiance is None else radiance
            radiance = radiance * (np.array(k_rgb) / np.array(server.k_rgb))
            return (*fit_lights(irradiance_target(radiance, np.eye(3))), radiance)

        # the maps after the first fitted in a worker thread as soon as they arrive (while
        # the server composes the step that asked for them), used --environment-delay later
        earth_light = EarthLightLoop(server.environment, a.output / "earthshine",
                                     a.environment_every, a.environment_width,
                                     start=server.environment_async, prepare=fit_map,
                                     raw=a.environment_raw,
                                     wait=not a.environment_no_wait,
                                     delay=max(1, a.environment_delay))  # fmt: skip
        earth_light.at(first)
        earth_dirs, diffuse, ambient, rms, earth_peak, radiance = earth_light.prepared
        print(f"earthshine: {len(diffuse)} lights and an ambient {ambient.round(6)}, fitted to "
              f"the map within {rms * 100:.1f} % rms; its brightest face {earth_peak:.3g}",
              file=sys.stderr, flush=True)  # fmt: skip
        if a.check_earthshine:
            model.light_active[sun_id] = 0  # the Earth's light alone, with its gain
            check_gain = exposure_gain(0.0, earth_peak)
            set_lights(np.zeros(3), check_gain)
            normals = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0],
                                [0, 0, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1], [0, -1, -1],
                                [1, 1, -1], [-1, 1, -0.3], [1, 1, 0], [1, 0, 1]], float)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            predicted = ALBEDO * irradiance(radiance, normals)
            worst = 0.0
            for n, p in zip(normals, predicted, strict=True):
                point(n, np.zeros(3))
                m = centre_value(render(show_panel)[0]) / check_gain
                ratio = m.mean() / max(float(p.mean()), 1e-30)
                if p.mean() * check_gain > 0.02:  # the faces it lights (8 bits on the others)
                    worst = max(worst, abs(ratio - 1))
                print(f"earthshine on a panel facing {np.round(n, 2)}: measured {m.round(6)}, "
                      f"map {p.round(6)}, ratio {ratio:.3f}", file=sys.stderr, flush=True)
            print(f"earthshine check (gain {check_gain:.3g}): worst deviation "
                  f"{worst * 100:.1f} % (faces lit above 0.02 of the 8 bits)", file=sys.stderr,
                  flush=True)  # fmt: skip
            model.light_active[sun_id] = 1
            set_lights(np.ones(3), 1.0)

    model.light_active[own_lights] = own_lights_on  # (the objects': at each step, below)

    # the steps: render each as it comes. The Earth is asked for as soon as a step's state is
    # known (the server renders it while MuJoCo renders the target); the frame's files are
    # written in threads while the server composes, and are on disk when the step is answered
    # (--drop-raw: run.json's entries alone, the composed images are the frames: no .npy)
    extra = {"mujoco": mujoco.__version__, "asset": str(a.asset) if a.asset else "built-in",
             "raw_dropped": a.drop_raw}
    if len(roster) or a.ids:  # (a run of the target alone without --ids: as before)
        extra["objects"] = [{"id": oid, "asset": roster.assets[oid], "label": roster.labels[oid]}
                            for oid in roster.ids]  # fmt: skip
        extra["labels"] = roster.labels
    writer = RunWriter(a.output, a.width, a.height, K, first.stage, engine="mujoco",
                       k_rgb=k_rgb, extra=extra, background=True,
                       arrays=not a.drop_raw)  # fmt: skip
    files = ThreadPoolExecutor(1)
    pipeline = (a.steps != "-") if a.pipeline is None else a.pipeline
    pipeline = bool(pipeline and a.compose and server)
    in_flight = None
    last_done = None
    last = None

    def finish_in_flight():
        nonlocal in_flight, last_done
        if in_flight is None:
            return
        (pending, ans, tms, sname, dep_w, ids_w, log_line,
         st0, st1, st2, st3, st_send, box_p) = in_flight
        in_flight = None
        tw0 = time.perf_counter()
        composed = pending.result()
        tw1 = time.perf_counter()
        ans["composed"] = composed["out"]
        if a.timing:
            tms["server"] = composed.get("profile")
        writer.wait(sname)  # the frame's files on disk before it is answered
        if dep_w is not None:
            dep_w.result()
        if ids_w is not None:
            ids_w.result()
        tw2 = time.perf_counter()
        if a.timing:
            ref = last_done if last_done is not None else st0
            tms.update(lights=1e3 * (st1 - st0), frame=1e3 * (st2 - st1), files=1e3 * (st3 - st2),
                       compose=1e3 * ((st_send - st3) + (tw1 - tw0)),
                       files_wait=1e3 * (tw2 - tw1), step=1e3 * (tw2 - ref),
                       bbox=list(box_p))  # fmt: skip
            ans["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                             for k, v in tms.items()}  # fmt: skip
        last_done = tw2
        reply(**ans)
        print(log_line, file=sys.stderr, flush=True)

    for step in steps:
        t0 = time.perf_counter()
        times = {}
        stage, when = step.stage, step.when
        earth = None
        if a.compose and server:  # rendered by the server while MuJoCo renders
            earth = server.earth(step.world_from_camera, K, a.width, a.height, stage, step.utc,
                                 scale=a.compose_scale, supersample=a.compose_supersample,
                                 supersample_where=a.compose_supersample_where)  # fmt: skip
        sun_stage = stage.sun(when)
        # the Earth's shadow; the Sun's strength set at 1 AU, scaled to the date's distance
        shine = stage.sunlight(when)
        model.light_dir[sun_id] = -sun_stage
        map_path = None
        if server:  # the Earth's light for this step's state
            map_path, new = earth_light.at(step)
            if new:
                earth_dirs, diffuse, ambient, rms, earth_peak, _ = earth_light.prepared
        gain = exposure_gain(a.sun_diffuse * float(shine.max()), earth_peak)
        set_lights(shine, gain)
        place(target_mocap, step.target_pose)
        place(chaser_mocap, step.world_from_camera)
        poses = roster.poses(step)  # (an object the first step did not declare: an error)
        for mocap, parts, pose in zip(object_mocaps, object_parts, poses, strict=True):
            if pose is not None:
                place(mocap, pose)
            show_object(parts, pose is not None)
        t1 = time.perf_counter()
        rgba, depth, half, box, *labels = render(show_target, times, frame=not a.drop_raw,
                                                 ids=a.ids)  # fmt: skip
        t2 = time.perf_counter()
        depth_path = a.output / f"{step.name}-depth.npy"
        fields = {}
        if roster.ids:
            fields["objects"] = [{"id": oid, "active": pose is not None,
                                  **({"pose": pose.tolist()} if pose is not None else {})}
                                 for oid, pose in zip(roster.ids, poses, strict=True)]
            fields["formation_radius_m"] = float(max(
                [np.linalg.norm(p[:3, 3]) for p in poses if p is not None], default=0.0))
        writer.add(step.name, step.utc, step.world_from_camera, rgba, frame=stage,
                   target_quaternion_wxyz=step.raw["target"].get("quaternion_wxyz"),
                   sunlight_rgb=shine.round(6).tolist(), gain=gain,
                   earthshine=str(map_path) if map_path else None,
                   earthshine_peak=float(earth_peak),
                   earthshine_fit_rms=float(rms) if rms is not None else None, **fields)
        depth_written = None if a.drop_raw else files.submit(np.save, depth_path, depth)
        answer = {"name": step.name, "gain": gain, "k_rgb": k_rgb,
                  "rgba": None if a.drop_raw else str(a.output / f"{step.name}.npy"),
                  "depth": None if a.drop_raw else str(depth_path),
                  "sunlight_rgb": shine.round(6).tolist()}  # fmt: skip
        ids_written = None
        if labels:  # (--ids: not with --drop-raw)
            answer["ids"] = str(a.output / f"{step.name}-ids.npy")
            ids_written = files.submit(np.save, answer["ids"], labels[0])
        if roster.ids:
            answer["objects"] = [oid for oid, p in zip(roster.ids, poses, strict=True)
                                 if p is not None]  # fmt: skip
        t3 = time.perf_counter()
        log_line = (f"{step.name} {step.utc} sunlight {shine.round(3)} "
                    f"earthshine {earth_peak:.3g} gain {gain:.3g}")
        if pipeline:
            finish_in_flight()
            dt = (when - last).total_seconds() if last else 0.0
            pending = server.compose_async(
                step.world_from_camera, K, a.width, a.height, stage, step.utc, half,
                k_rgb, a.output / "composed" / f"{step.name}.png", gain=gain, dt=dt,
                scale=a.compose_scale, supersample=a.compose_supersample, earth=earth,
                supersample_where=a.compose_supersample_where, bbox=box,
                reply="png" if a.compose_png else "none", profile=a.timing)  # fmt: skip
            t_send = time.perf_counter()
            last = when
            in_flight = (pending, answer, times, step.name, depth_written, ids_written,
                         log_line, t0, t1, t2, t3, t_send, box)
            continue
        if a.compose and server:
            dt = (when - last).total_seconds() if last else 0.0
            composed = server.compose(
                step.world_from_camera, K, a.width, a.height, stage, step.utc, half,
                k_rgb, a.output / "composed" / f"{step.name}.png", gain=gain, dt=dt,
                scale=a.compose_scale, supersample=a.compose_supersample, earth=earth,
                supersample_where=a.compose_supersample_where, bbox=box,
                reply="png" if a.compose_png else "none", profile=a.timing)  # fmt: skip
            answer["composed"] = composed["out"]
            if a.timing:
                times["server"] = composed.get("profile")
        t4 = time.perf_counter()
        writer.wait(step.name)  # the frame's files on disk before it is answered
        if depth_written is not None:
            depth_written.result()
        if ids_written is not None:
            ids_written.result()
        last = when
        if a.timing:
            t5 = time.perf_counter()
            times.update(lights=1e3 * (t1 - t0), frame=1e3 * (t2 - t1), files=1e3 * (t3 - t2),
                         compose=1e3 * (t4 - t3), files_wait=1e3 * (t5 - t4),
                         step=1e3 * (t5 - t0), bbox=list(box))  # fmt: skip
            answer["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                                for k, v in times.items()}  # fmt: skip
        reply(**answer)
        print(log_line, file=sys.stderr, flush=True)
    finish_in_flight()
    writer.close()
    files.shutdown()
    if server:
        earth_light.close()
        server.close()  # once the composed images are all written
    print("run written to", a.output, file=sys.stderr)


if __name__ == "__main__":
    main()
