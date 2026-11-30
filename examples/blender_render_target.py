"""Render a satellite in Blender (Cycles), step by step, from the states a simulation sends (its
own dynamics, manoeuvres and control), for orbital-earth to compose the Earth behind it.

Each step (orbital_earth.steps: the instant, the target's position, velocity and attitude, the
servicer's camera) is rendered in the target's LVLH frame of that step (the stage: X along the
velocity, Z the zenith, the target at its origin): a manoeuvre of the target moves the stage
with it, a manoeuvre of the servicer moves the camera. --steps steps.jsonl reads them from a
file, --steps - from the standard input as the simulation writes them, and every rendered step
is answered on the standard output (a line `ORBITAL_EARTH_REPLY {...}`: the paths of its frame
and composed image), so a simulation can run Blender as a subprocess in its loop
(orbital_earth.client.EngineSession). Without --steps, the examples' trajectory
(orbital_earth.steps.demo_steps) stands in for a simulation.

Light, from the step's state: a sun lamp along the ephemeris, dimmed and reddened in the
Earth's penumbra and off in its umbra (orbital_earth.eclipse.sunlight_approx), and the Earth's
own light as Blender's world: a map of the light arriving at the target from the Earth, made
in the loop for the step's state by `orbital-earth serve` (--globe; through WSL on Windows:
orbital_earth.client.EarthServer), one every --environment-every seconds of the steps' time
(0: every step); the earthshine on the faces turned to the Earth, and the Earth in the
reflections of the metal. With --compose the server also renders the Earth behind every frame
(the camera look, an automatic exposure following the sequence). The film is transparent: for
each step the linear radiance and alpha go to the run folder, with the cameras and the light's
radiometric calibration (a white Lambertian panel square to the Sun, rendered alone: the units
orbital-earth renders the Earth in).

The satellite is a procedural one (a bus wrapped in gold foil, two solar wings, a high-gain
antenna) or your own asset: --asset model.glb|gltf|obj|fbx|stl|usd|usdc|usdz|abc|blend, in
metres (--asset-scale otherwise), placed at the target's origin under an empty, "Body", turned
by --asset-rotation (the asset's axes into the target's body axes of the steps). A .blend is
appended: its objects that render (not its cameras and lights) with their materials and packed
textures as they are in the file.

--resume skips the steps already done (their frame and, with --compose, their composed image
written), keeping their entries in run.json, so an interrupted run goes on where it stopped
(the in-loop exposure starts again from the first new frame's metering). --cpu renders and
denoises on the CPU, leaving the GPU alone (a test while it is busy). --drop-raw (with
--compose) keeps only the composed image of each step: its raw RGBA (.npy, 14.7 MB a frame at
1280 x 720) and its EXR are deleted once it is composed, for a video whose frames are the
composed images (~1 MB each instead of ~16 MB).

    blender -b --python examples/blender_render_target.py -- --output runs/blender-demo \
        --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python --compose
    blender -b --python examples/blender_render_target.py -- --output runs/sim --steps - ...

(on Windows, `blender` is "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe")
"""

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_earth.client import EarthLightLoop, EarthServer  # noqa: E402
from orbital_earth.eclipse import sunlight_approx  # noqa: E402
from orbital_earth.frames import as_utc, intrinsics  # noqa: E402
from orbital_earth.stage import RunWriter, look_at_gl  # noqa: E402
from orbital_earth.steps import Step, demo_steps, read_steps, reply  # noqa: E402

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
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--hfov-deg", type=float, default=50.0)
parser.add_argument("--samples", type=int, default=128)
parser.add_argument("--sun-strength", type=float, default=math.pi,
                    help="the sun lamp's irradiance in Blender's units (pi: a white panel ~1)")
parser.add_argument("--globe", help="orbital-earth's global product, as the server sees it: "
                    "the Earth's light made in the loop (without it, no earthshine)")
parser.add_argument("--tiles", help="a tiled product, as the server sees it (for --compose)")
parser.add_argument("--server-python", default="python3",
                    help="the Python that runs `orbital-earth serve` (in WSL on Windows)")
parser.add_argument("--server-vram", type=float, default=8.0,
                    help="the GPU memory the server may take (GB): the rest stays the engine's "
                    "(without a bound it takes what is free and the engine falls back slowly)")
parser.add_argument("--environment-every", type=float, default=1.0,
                    help="seconds of the steps' time between maps of the Earth's light (0: "
                    "every step)")
parser.add_argument("--environment-width", type=int, default=1024,
                    help="the maps' width (pixels; they are also seen in reflections)")
parser.add_argument("--compose", action="store_true",
                    help="also the Earth behind every frame, in the loop (<output>/composed)")
parser.add_argument("--compose-scale", type=float, default=0.5,
                    help="the composed Earth's rays at this fraction of the resolution (0.5, "
                    "the recommended: 4 x fewer rays; 1: all)")
parser.add_argument("--compose-supersample", type=int, default=1,
                    help="the composed Earth's rays a pixel side (2 with --compose-scale 1: "
                    "a video's quality, no blocks nor stair steps on the clouds near the limb)")
parser.add_argument("--check-earthshine", action="store_true",
                    help="render a white panel facing the Earth and the four horizontal "
                    "directions, lit by the first map alone, against the irradiance it "
                    "predicts (a map turned or mirrored the wrong way fails)")
parser.add_argument("--resume", action="store_true",
                    help="skip the steps already done in --output (kept in its run.json)")
parser.add_argument("--drop-raw", action="store_true",
                    help="with --compose: delete each step's raw RGBA (.npy) and EXR once "
                    "composed, keeping the composed image (a video's frames)")
parser.add_argument("--cpu", action="store_true",
                    help="render and denoise on the CPU (the GPU left alone)")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
args = parser.parse_args(argv)
if args.drop_raw and not args.compose:
    parser.error("--drop-raw keeps only the composed images: it needs --compose")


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
scene.cycles.samples = args.samples
scene.cycles.use_denoising = True
scene.cycles.denoising_use_gpu = not args.cpu  # OpenImageDenoise on the GPU: ~0.1 s a frame
# (on the CPU: ~3 s)
scene.render.use_persistent_data = True  # BVH, kernels and the world kept between frames
scene.render.film_transparent = True  # the Earth is orbital-earth's: alpha 0 behind the target
scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "Standard"  # (EXR output stays scene-linear)
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
scene.render.image_settings.color_mode = "RGBA"

steps = (read_steps(args.steps) if args.steps else
         (Step.from_dict(d, i) for i, d in enumerate(demo_steps(
             args.utc, args.lat, args.lon, seconds=args.seconds, fps=args.fps))))  # fmt: skip
done = []  # with --resume: the entries of the steps already done, kept in run.json
if args.resume and (args.output / "run.json").exists():
    previous = json.loads((args.output / "run.json").read_text(encoding="utf-8"))
    done = [f for f in previous.get("frames", [])
            if (args.drop_raw or (args.output / f"{f['name']}.npy").exists()) and (
                not args.compose or (args.output / "composed" / f"{f['name']}.png").exists())]
    names = {f["name"] for f in done}
    steps = (s for s in steps if s.name not in names)
    print(f"resuming: {len(done)} steps already done", flush=True)
first = next(steps, None)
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


def builtin_satellite(root, sun_dir):
    """A generic satellite, ~10 m across: a 1.6 x 1.6 x 2 m bus in gold foil (crumpled by a
    noise bump), two wings of solar cells on booms along X turned to face the Sun, a high-gain
    antenna pointing to the Earth (-Z), thrusters on top."""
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
    tilt = math.atan2(sun_dir[2], sun_dir[1]) if abs(sun_dir[0]) < 0.999 else 0.0
    for side in (-1, 1):
        add_box(f"Boom{side}", (1.2, 0.08, 0.08), (side * 1.4, 0, 0.2), grey, root)
        wing = add_box(f"Wing{side}", (4.0, 0.04, 1.8), (side * 4.0, 0, 0.2), cells, root)
        wing.rotation_euler = (tilt, 0.0, 0.0)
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


root = bpy.data.objects.new("Target", None)
scene.collection.objects.link(root)
body = bpy.data.objects.new("Body", None)
scene.collection.objects.link(body)
body.parent = root
if args.asset:
    body.rotation_euler = tuple(math.radians(a) for a in args.asset_rotation)
    import_asset(args.asset, body, args.asset_scale)
else:
    # its wings along the body's Y (as MuJoCo's): built along X under an empty turned 90 deg
    body.rotation_euler = (0.0, 0.0, math.pi / 2)
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # the body's -> built
    builtin_satellite(body, turn @ first.target_pose[:3, :3].T @ first.stage.sun(first.when))

# the Sun: a sun lamp shines along its -Z; the solar disc's 0.53 deg
sun_data = bpy.data.lights.new("Sun", "SUN")
sun_data.energy = args.sun_strength
sun_data.angle = math.radians(0.53)
sun = bpy.data.objects.new("Sun", sun_data)
scene.collection.objects.link(sun)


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


def render_rgba(path, width, height):
    """Render to a 32-bit EXR and read it back: linear RGBA (H x W x 4, top row first), the
    colour unpremultiplied (Cycles stores it multiplied by the alpha)."""
    scene.render.filepath = str(path)
    scene.render.resolution_x, scene.render.resolution_y = width, height
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    rgba = pixels.reshape(height, width, 4)[::-1].copy()
    alpha = rgba[..., 3:4]
    rgba[..., :3] = np.where(alpha > 1e-6, rgba[..., :3] / np.maximum(alpha, 1e-6), 0.0)
    return rgba


# --- the calibration: a white panel square to the Sun, alone -------------------------------

ALBEDO = 0.5
sun_dir = first.stage.sun(first.when)
point_sun(sun_dir)
root.hide_render = True
for child in root.children_recursive:
    child.hide_render = True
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
root.hide_render = False
for child in root.children_recursive:
    child.hide_render = False

# --- the Earth's light as the world (earthshine), in the units of this sun lamp -------------

server, earth_light = None, None
if args.globe:
    server = EarthServer.start(args.globe, args.server_python, vram=args.server_vram,
                               tiles=args.tiles if args.compose else None)  # fmt: skip
    earth_light = EarthLightLoop(server.environment, args.output / "earthshine",
                                 args.environment_every, args.environment_width,
                                 start=server.environment_async)  # fmt: skip
    earth_light.count = len(list(earth_light.folder.glob("env*.hdr")))  # (resumed: new names)
    first_map, _ = earth_light.at(first)
    env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(first_map))
    mapping = world.node_tree.nodes.new("ShaderNodeMapping")
    coords = world.node_tree.nodes.new("ShaderNodeTexCoord")
    # orbital-earth's latlong layout is Blender's own (its centre along +X, a quarter of the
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
        # L(d) max(0, n.d) dOmega; the map read here in its own layout (orbital_earth.frames.
        # latlong_directions: centre +X, a quarter of the width +Y), in the stage's axes
        from orbital_earth.frames import latlong_directions

        image = bpy.data.images.load(str(first_map))
        w, h = image.size
        values = np.empty(w * h * 4, np.float32)
        image.pixels.foreach_get(values)
        radiance = values.reshape(h, w, 4)[::-1, :, :3] * gains  # top row first
        dirs = latlong_directions(w)
        elevation = math.pi / 2 - (np.arange(h) + 0.5) * math.pi / h
        solid = (2 * math.pi / w) * (math.pi / h) * np.cos(elevation)[:, None]
        sun_data.energy = 0.0  # the environment alone
        root.hide_render = True
        for child in root.children_recursive:
            child.hide_render = True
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
        root.hide_render = False
        for child in root.children_recursive:
            child.hide_render = False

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
    return {"argv": argv, "commit": run("rev-parse", "HEAD"),
            "git_dirty": bool(run("status", "--porcelain")), "asset_sha256": asset_hash,
            "device": "CPU" if scene.cycles.device == "CPU" else "GPU",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "resumed_after": len(done),
            "raw_dropped": args.drop_raw}


writer = RunWriter(args.output, args.width, args.height, K, first.stage, engine="blender-cycles",
                   k_rgb=k_rgb, extra={"blender": bpy.app.version_string,
                                       "asset": str(args.asset) if args.asset else "built-in",
                                       "provenance": provenance()})  # fmt: skip
writer.frames = list(done)
last = None
for step in steps:
    stage, when = step.stage, step.when
    point_sun(stage.sun(when))
    # the Earth's shadow: the sun lamp dimmed and reddened in the penumbra, off in the umbra
    shine = sunlight_approx(stage.origin, stage.axes @ stage.sun(when))
    peak = float(shine.max())
    sun_data.energy = args.sun_strength * peak
    sun_data.color = tuple(float(c) for c in shine / peak) if peak > 0 else (1.0, 1.0, 1.0)
    map_path = None
    if earth_light:  # the Earth's light for this step's state
        map_path, new = earth_light.at(step)
        if new:
            old = env.image
            env.image = bpy.data.images.load(str(map_path))
            bpy.data.images.remove(old)
    root.matrix_world = Matrix(step.target_pose.tolist()) @ Matrix.Scale(root.scale[0], 4)
    camera.matrix_world = Matrix(step.world_from_camera.tolist())
    exr = work / f"{step.name}.exr"
    rgba = render_rgba(exr, args.width, args.height)
    writer.add(step.name, step.utc, step.world_from_camera, rgba, frame=stage,
               target_quaternion_wxyz=step.raw["target"].get("quaternion_wxyz"),
               sunlight_rgb=shine.round(6).tolist(),
               earthshine=str(map_path) if map_path else None)
    answer = {"name": step.name, "rgba": str(args.output / f"{step.name}.npy"), "k_rgb": k_rgb,
              "gain": 1.0, "sunlight_rgb": shine.round(6).tolist()}  # fmt: skip
    if args.compose and server:
        dt = (when - last).total_seconds() if last else 0.0
        answer["composed"] = server.compose(
            step.world_from_camera, K, args.width, args.height, stage, step.utc, rgba,
            k_rgb, args.output / "composed" / f"{step.name}.png", dt=dt,
            scale=args.compose_scale, supersample=args.compose_supersample)["out"]
    last = when
    if args.drop_raw:  # the composed image is the frame
        (args.output / f"{step.name}.npy").unlink()
        exr.unlink(missing_ok=True)
        answer["rgba"] = None
    reply(**answer)
    print(step.name, "done, sunlight", shine.round(4), flush=True)
if server:
    earth_light.close()
    server.close()
writer.frames.sort(key=lambda f: as_utc(f["utc"]))  # (resumed: in the steps' order)
writer.save()
print("run written to", args.output)
