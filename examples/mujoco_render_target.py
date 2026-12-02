"""Render a satellite in MuJoCo, step by step, from the states a simulation sends (its own
dynamics, manoeuvres and control), for orbital-earth to compose the Earth behind it.

Each step (orbital_earth.steps: the instant, the target's position, velocity and attitude, the
servicer's camera) is rendered in the target's LVLH frame of that step (the stage: X along the
velocity, Z the zenith, the target at its origin): a manoeuvre of the target moves the stage
with it, a manoeuvre of the servicer moves the camera. --steps steps.jsonl reads them from a
file, --steps - from the standard input as the simulation writes them, and every rendered step
is answered on the standard output (a line `ORBITAL_EARTH_REPLY {...}`: the paths of its frame,
depth and composed image), so a simulation can run it as a subprocess in its loop
(orbital_earth.client.EngineSession). Without --steps, the examples' trajectory
(orbital_earth.steps.demo_steps: a circular orbit, a tumbling target, a camera closing in along
the V-bar) stands in for a simulation.

Light, from the step's state: a directional light along the Sun (dimmed and reddened in the
Earth's penumbra, off in its umbra: orbital_earth.eclipse.sunlight_approx), and the Earth's
light (earthshine) as seven directional lights and an ambient term fitted to the irradiance a
map of it gives a face in every direction (MuJoCo's renderer draws eight lights;
--check-earthshine measures the fit). The maps are made in the loop for the step's state by
`orbital-earth serve` (--globe; through WSL on Windows: orbital_earth.client.EarthServer), one
every --environment-every seconds of the steps' time (0: every step). With --compose the server
also renders the Earth behind every frame (the camera look, an automatic exposure following
the sequence): the image the loop would see. MuJoCo's rasteriser is linear in the light and 8
bits deep: in the Earth's shadow every light of the step is raised by a gain that brings its
brightest face back to --sun-diffuse (recorded per frame as `gain`; the composition divides by
it). --preset iterate (the default, the reference configuration) asks the server for its
realtime Earth (--earth-quality realtime: approximate, faster); --preset production for the
exact one.

For each step the run folder gets the linear colour and alpha (<name>.npy, 2x2 supersampled by
default, the alpha from the segmentation), the depth (<name>-depth.npy, metres along the view,
inf where nothing is), and in run.json the camera, the stage's place and the light. With
--drop-raw (and --compose) the composed images are the frames: no .npy is written, the answer's
`rgba` and `depth` are null, and only the box the target covers is reduced and sent.

Your satellite: --asset model.xml (an MJCF: its bodies are attached to the target, with their
meshes and materials) or --asset mesh.obj|stl (one mesh, --asset-scale to metres).

Run with a Python that has MuJoCo (>= 3.2) and NumPy (not PyTorch; the server has it):

    python examples/mujoco_render_target.py --output runs/mujoco-demo \\
        --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python --compose
    python examples/mujoco_render_target.py --output runs/sim --steps - ...   # fed by your loop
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

from orbital_earth.client import EarthLightLoop, EarthServer  # noqa: E402
from orbital_earth.eclipse import sunlight_approx  # noqa: E402
from orbital_earth.frames import intrinsics, latlong_directions  # noqa: E402
from orbital_earth.stage import RunWriter, look_at_gl, read_hdr  # noqa: E402
from orbital_earth.steps import Step, demo_steps, read_steps, reply  # noqa: E402

SUN_SPECULAR = 0.3  # the sun light's specular (MuJoCo's highlights)
ALBEDO = 0.5  # the calibration panel's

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
parser.add_argument("--globe", help="orbital-earth's global product, as the server sees it: "
                    "the Earth's light made in the loop (without it, no earthshine)")
parser.add_argument("--tiles", help="a tiled product, as the server sees it (for --compose)")
parser.add_argument("--server-python", default="python3",
                    help="the Python that runs `orbital-earth serve` (in WSL on Windows)")
parser.add_argument("--server-vram", type=float, default=8.0,
                    help="the GPU memory the server may take (GB): the rest stays the engine's "
                    "(without a bound it takes what is free and the engine falls back slowly)")
# the settings as a whole, as the Blender and Isaac examples' (each still overridden by its option)
PRESETS = {"iterate": {"earth_quality": "realtime"}, "production": {"earth_quality": "exact"}}
parser.add_argument("--preset", choices=tuple(PRESETS), default="iterate",
                    help="iterate (the default, the reference configuration: the server's "
                    "realtime Earth, the exact one where it has no warp backend) "
                    "or production (the exact Earth)")
parser.add_argument("--earth-quality", choices=("exact", "realtime"), default="exact",
                    help="the server's estimator of the Earth (its warp backend): exact, or "
                    "realtime (approximations, for video)")
parser.add_argument("--environment-every", type=float, default=1.0,
                    help="seconds of the steps' time between maps of the Earth's light (0: "
                    "every step)")
parser.add_argument("--environment-width", type=int, default=256,
                    help="the maps' width (pixels; the lights are fitted to them)")
parser.add_argument("--environment-raw", action="store_true",
                    help="ask the server for each map's floats in its answer (no .hdr read "
                    "back; a server that cannot sends none and the file is read)")
parser.add_argument("--environment-no-wait", action="store_true",
                    help="do not wait for a map's lights to be fitted at the step after its "
                    "request (~35 ms at 1080p): keep the lights before until the fit is done, "
                    "usually one step later")
parser.add_argument("--compose", action="store_true",
                    help="also the Earth behind every frame, in the loop (<output>/composed)")
parser.add_argument("--compose-scale", type=float, default=1.0,
                    help="the composed Earth's rays at this fraction of the resolution (1: "
                    "all; 0.5: 4 x fewer, faster, the limb in steps that change in a video)")
parser.add_argument("--compose-png", action="store_true",
                    help="the composed PNG written before the step is answered (its encoding, "
                    "~35 ms at 1080p, then on every step's time); by default the server writes "
                    "it behind the answer (complete when it appears; all of them before the "
                    "run ends)")
parser.add_argument("--drop-raw", action="store_true",
                    help="with --compose: no frame nor depth (.npy) written, the composed "
                    "images kept (a video's frames); only the box the target covers is "
                    "reduced, and the step is answered without waiting for files")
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


def irradiance_weights(width, normals, keep=True):
    """The weight of each pixel of an equirectangular map `width` wide (its own layout,
    orbital_earth.frames.latlong_directions) in the irradiance of each normal (N, 3):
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
    own layout (orbital_earth.frames.latlong_directions), for each normal (N, 3): what a
    MuJoCo directional light needs to light a face square to it as the map does. One product
    with irradiance_weights (`keep`: kept for the next maps)."""
    h, w = radiance.shape[:2]
    weights = irradiance_weights(w, normals, keep)
    return (np.asarray(radiance, np.float64).reshape(h * w, -1).T @ weights).T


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


_GRAMS = {}  # design's bytes -> (its Gram matrix, the step)


def _nnls(design, target, iterations):
    """min |design x - target| with x >= 0, per column of target, by projected gradient:
    x <- max(0, x - step (D^T D x - D^T t)), the Gram matrix D^T D (and the step, 1 / its
    largest eigenvalue) kept per design (the same iterates as with D itself, to the rounding)."""
    key = (design.shape, design.tobytes())
    if key not in _GRAMS:
        if len(_GRAMS) > 16:
            _GRAMS.clear()
        gram = design.T @ design
        _GRAMS[key] = gram, 1.0 / np.linalg.eigvalsh(gram).max()
    gram, step = _GRAMS[key]
    rhs = design.T @ target
    x = np.zeros((design.shape[1], target.shape[1]))
    g = np.empty_like(x)
    for _ in range(iterations):
        np.matmul(gram, x, out=g)
        g -= rhs
        g *= step
        x -= g
        np.maximum(x, 0, out=x)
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

def builtin_satellite(spec, body, sun_stage):
    """A generic satellite, ~10 m across, as MuJoCo geoms: a gold-foil bus, two wings of solar
    cells along Y turned about it to face the Sun, a high-gain antenna to the Earth (-Z)."""
    spec.add_texture(name="cells", type=mujoco.mjtTexture.mjTEXTURE_2D,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                             mark=mujoco.mjtMark.mjMARK_EDGE, width=64, height=64,
                             rgb1=[0.02, 0.03, 0.09], markrgb=[0.45, 0.45, 0.47])
    spec.add_material(name="cells", textures=["", "cells"], texuniform=True,
                      texrepeat=[1 / 0.15, 1 / 0.15], specular=0.6, shininess=0.8)
    spec.add_material(name="gold", rgba=[0.85, 0.6, 0.25, 1], specular=0.5, shininess=0.5)
    spec.add_material(name="white", rgba=[0.75, 0.75, 0.73, 1], specular=0.1)
    spec.add_material(name="aluminium", rgba=[0.6, 0.6, 0.62, 1], specular=0.4, shininess=0.4)

    def box(name, half, pos, mat, quat=(1, 0, 0, 0)):
        g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos,
                          quat=quat, material=mat)
        g.contype = g.conaffinity = 0
        return g

    box("bus", [0.8, 0.8, 1.0], [0, 0, 0], "gold")
    tilt = math.atan2(sun_stage[0], sun_stage[2])  # the wings' normal (+Z) about Y to the Sun
    quat = [math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]
    for side in (-1, 1):
        box(f"boom{side}", [0.04, 0.6, 0.04], [0, side * 1.4, 0.2], "aluminium")
        box(f"wing{side}", [0.9, 2.0, 0.02], [0, side * 4.0, 0.2], "cells", quat)
    dish = body.add_geom(name="antenna", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                         size=[0.7, 0.7, 0.18], pos=[0, 0, -1.2], material="white")
    dish.contype = dish.conaffinity = 0


def add_asset(spec, body, path, scale):
    """Your satellite in the target body: an MJCF's bodies (attached, with their assets), or a
    mesh file as one geom."""
    if path.suffix.lower() == ".xml":
        child = mujoco.MjSpec.from_file(str(path))
        frame = body.add_frame()
        top = child.worldbody.first_body()
        while top is not None:
            for joint in list(top.joints):  # the target's free joint moves it
                child.delete(joint)
            frame.attach_body(top, "asset/", "")
            top = child.worldbody.next_body(top)
        return
    spec.add_mesh(name="asset", file=str(path.resolve()), scale=[scale] * 3)
    g = body.add_geom(name="asset", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="asset",
                      rgba=[0.7, 0.7, 0.7, 1])
    g.contype = g.conaffinity = 0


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
    _CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)

    def __init__(self, model, renderer, bands=32, threads=None, crop=True, ring=2):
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
        rx0, ry0, rx1, ry1 = read
        rh, rw = ry1 - ry0, rx1 - rx0
        rgba_f, depth_f, half_f, _ = slot = self._frames(h, w)
        slot[3] = read
        rgba = rgba_f[ry0:ry1, rx0:rx1]
        depth = depth_f[ry0:ry1, rx0:rx1]
        half = half_f[ry0:ry1, rx0:rx1]
        covers = np.zeros((rh, rw), bool)
        c_coef, d_coef = self.depth_coefficients()
        bands = min(self.bands, rh // 16) or min(rh, 1)  # bands of 16 rows at least

        def band(k):
            r0, r1 = k * rh // bands, (k + 1) * rh // bands
            z, c8 = zbuf[r0 * s:r1 * s], rgb8[r0 * s:r1 * s]
            hit = z > 0
            rgb = cover = nearest = None
            for i in range(s):  # the sub-pixels in the order NumPy's sum over them takes
                for j in range(s):
                    covered = hit[i::s, j::s]
                    colour = self.LEVELS[c8[i::s, j::s]]  # astype(float32) / 255
                    colour *= covered[..., None]
                    if rgb is None:
                        rgb, cover = colour, covered.astype(np.float32)
                        nearest = z[i::s, j::s].copy()
                    else:
                        rgb += colour
                        cover += covered
                        np.maximum(nearest, z[i::s, j::s], out=nearest)
            rgba[r0:r1, :, :3] = rgb / np.maximum(cover, 1)[..., None]
            rgba[r0:r1, :, 3] = cover / (s * s)
            metres = (d_coef / (nearest.astype(np.float64) + c_coef)).astype(np.float32)
            depth[r0:r1] = np.where(nearest > 0, metres, np.inf)
            half[r0:r1] = rgba[r0:r1]
            covers[r0:r1] = cover > 0

        if bands:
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


def main():
    parser.set_defaults(**PRESETS[parser.parse_known_args()[0].preset])
    a = parser.parse_args()
    if a.drop_raw and not a.compose:
        parser.error("--drop-raw keeps only the composed images: it needs --compose")
    steps = (read_steps(a.steps) if a.steps else
             (Step.from_dict(d, i) for i, d in enumerate(demo_steps(
                 a.utc, a.lat, a.lon, seconds=a.seconds, fps=a.fps))))  # fmt: skip
    first = next(steps)
    steps = itertools.chain([first], steps)
    s = a.supersample
    W, H = a.width * s, a.height * s
    K = intrinsics(a.width, a.height, a.hfov_deg)
    fovy = 2 * math.degrees(math.atan(math.tan(math.radians(a.hfov_deg) / 2) * a.height / a.width))

    spec = mujoco.MjSpec()
    spec.modelname = "orbital-earth target"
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
    if a.asset:
        add_asset(spec, target, a.asset, a.asset_scale)
    else:
        builtin_satellite(spec, target, first.target_pose[:3, :3].T @ first.stage.sun(first.when))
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
    model = spec.compile()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)
    sun_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "sun")
    target_mocap = model.body_mocapid[model.body("target").id]
    chaser_mocap = model.body_mocapid[model.body("chaser").id]
    probe_mocap = model.body_mocapid[model.body("probe").id]
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "chaser")
    show_target, show_panel = mujoco.MjvOption(), mujoco.MjvOption()
    show_target.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    show_panel.geomgroup[:] = [0, 0, 0, 1, 0, 0]

    def place(mocap, pose):
        data.mocap_pos[mocap] = pose[:3, 3]
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).flatten())
        data.mocap_quat[mocap] = quat

    fast = FastRender(model, renderer)

    def render(option, times=None, frame=True):
        """Linear colour and alpha (H x W x 4, the colour not premultiplied), the depth, the
        colour and alpha as half floats and the box the target covers (FastRender; without
        `frame`, the half floats of the box alone)."""
        mujoco.mj_forward(model, data)
        out = fast(data, cam_id, option, s, times, frame=frame)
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
    k_rgb = (centre_value(render(show_panel)[0]) / ALBEDO).tolist()
    print("k_rgb of the Sun's light (pixel value per unit albedo at normal incidence):",
          np.round(k_rgb, 4), file=sys.stderr, flush=True)  # fmt: skip

    server = None
    if a.globe:
        server = EarthServer.start(a.globe, a.server_python, vram=a.server_vram,
                                   tiles=a.tiles if a.compose else None,
                                   quality=a.earth_quality)  # fmt: skip
        print("the Earth server through", server.transport, file=sys.stderr, flush=True)

        def fit_map(path, radiance=None):
            """The lights fitted to a map (in the stage's axes of its step, the server's
            units rescaled to this light): its file read, or its floats from the server."""
            radiance = read_hdr(path) if radiance is None else radiance
            radiance = radiance * (np.array(k_rgb) / np.array(server.k_rgb))
            return (*fit_lights(irradiance_target(radiance, np.eye(3))), radiance)

        # the maps after the first fitted in a worker thread as soon as they arrive (while
        # the server composes the step that asked for them), used from the next step
        earth_light = EarthLightLoop(server.environment, a.output / "earthshine",
                                     a.environment_every, a.environment_width,
                                     start=server.environment_async, prepare=fit_map,
                                     raw=a.environment_raw,
                                     wait=not a.environment_no_wait)  # fmt: skip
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

    # the steps: render each as it comes
    # the steps: render each as it comes. The Earth is asked for as soon as a step's state is
    # known (the server renders it while MuJoCo renders the target); the frame's files are
    # written in threads while the server composes, and are on disk when the step is answered
    # (--drop-raw: run.json's entries alone, the composed images are the frames: no .npy)
    writer = RunWriter(a.output, a.width, a.height, K, first.stage, engine="mujoco",
                       k_rgb=k_rgb, extra={"mujoco": mujoco.__version__,
                                           "asset": str(a.asset) if a.asset else "built-in",
                                           "raw_dropped": a.drop_raw},
                       background=True, arrays=not a.drop_raw)  # fmt: skip
    files = ThreadPoolExecutor(1)
    last = None
    for step in steps:
        t0 = time.perf_counter()
        times = {}
        stage, when = step.stage, step.when
        earth = None
        if a.compose and server:  # rendered by the server while MuJoCo renders
            earth = server.earth(step.world_from_camera, K, a.width, a.height, stage, step.utc,
                                 scale=a.compose_scale)  # fmt: skip
        sun_stage = stage.sun(when)
        shine = sunlight_approx(stage.origin, stage.axes @ sun_stage)  # the Earth's shadow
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
        t1 = time.perf_counter()
        rgba, depth, half, box = render(show_target, times, frame=not a.drop_raw)
        t2 = time.perf_counter()
        depth_path = a.output / f"{step.name}-depth.npy"
        writer.add(step.name, step.utc, step.world_from_camera, rgba, frame=stage,
                   target_quaternion_wxyz=step.raw["target"].get("quaternion_wxyz"),
                   sunlight_rgb=shine.round(6).tolist(), gain=gain,
                   earthshine=str(map_path) if map_path else None,
                   earthshine_peak=float(earth_peak),
                   earthshine_fit_rms=float(rms) if rms is not None else None)
        depth_written = None if a.drop_raw else files.submit(np.save, depth_path, depth)
        answer = {"name": step.name, "gain": gain, "k_rgb": k_rgb,
                  "rgba": None if a.drop_raw else str(a.output / f"{step.name}.npy"),
                  "depth": None if a.drop_raw else str(depth_path),
                  "sunlight_rgb": shine.round(6).tolist()}  # fmt: skip
        t3 = time.perf_counter()
        if a.compose and server:
            dt = (when - last).total_seconds() if last else 0.0
            composed = server.compose(
                step.world_from_camera, K, a.width, a.height, stage, step.utc, half,
                k_rgb, a.output / "composed" / f"{step.name}.png", gain=gain, dt=dt,
                scale=a.compose_scale, earth=earth, bbox=box,
                reply="png" if a.compose_png else "none", profile=a.timing)  # fmt: skip
            answer["composed"] = composed["out"]
            if a.timing:
                times["server"] = composed.get("profile")
        t4 = time.perf_counter()
        writer.wait(step.name)  # the frame's files on disk before it is answered
        if depth_written is not None:
            depth_written.result()
        last = when
        if a.timing:
            t5 = time.perf_counter()
            times.update(lights=1e3 * (t1 - t0), frame=1e3 * (t2 - t1), files=1e3 * (t3 - t2),
                         compose=1e3 * (t4 - t3), files_wait=1e3 * (t5 - t4),
                         step=1e3 * (t5 - t0), bbox=list(box))  # fmt: skip
            answer["timing"] = {k: round(v, 2) if isinstance(v, float) else v
                                for k, v in times.items()}  # fmt: skip
        reply(**answer)
        print(f"{step.name} {step.utc} sunlight {shine.round(3)} earthshine {earth_peak:.3g} "
              f"gain {gain:.3g}", file=sys.stderr, flush=True)  # fmt: skip
    writer.close()
    files.shutdown()
    if server:
        earth_light.close()
        server.close()  # once the composed images are all written
    print("run written to", a.output, file=sys.stderr)


if __name__ == "__main__":
    main()
