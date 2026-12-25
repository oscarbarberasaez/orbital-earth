"""examples/blender_render_target.py with the steps' "objects" (more vehicles in one scene;
docs/blender-multisatellite.md), rendered on the CPU with Cycles and drawn with EEVEE (Blender
needed: on the PATH, at its Windows default, or ORBITAL_WORLDS_BLENDER).

A step without objects, or with an empty list, is the single vehicle's run (its frame bit for
bit, its run.json without the vehicles' fields); an inactive vehicle is nowhere (neither seen
nor casting its shadow) and an active one shadows the target from outside the view; vehicles
are posed at every step, the nearer hiding the farther, the render box the union of those in
the render, EEVEE's drawing hiding the inactive ones too, a vehicle shown again far from
where it was hidden in the box where it is now; copies of a hierarchical .blend
(parent inverses, a Hook bound elsewhere than where its empty is now, a geometry-nodes input,
a Mirror and a constraint pointing to objects of the model; the geometry-nodes inputs read and
turned both as Blender 5.0 keeps them, ID properties of the modifier, and as 5.3 does,
modifier.properties.inputs) draw the model as the file has it and share its meshes and materials;
what cannot be rendered as asked is refused with a message and exit code 1: a copy whose
model's shared data points to its own objects, a missing model file, a vehicle the first step
did not declare, one beyond the far clip, a resumed run whose vehicles or models changed."""

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.frames import intrinsics
from orbital_worlds.stage import look_at_gl
from orbital_worlds.steps import REPLY, Step, crossing_steps, object_dict

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
BLENDER = (os.environ.get("ORBITAL_WORLDS_BLENDER") or shutil.which("blender")
           or (str(DEFAULT) if DEFAULT.exists() else None))  # fmt: skip
pytestmark = pytest.mark.skipif(BLENDER is None, reason="needs Blender")
UTC = "2026-09-22T21:45:20Z"
# the target in sunlight, the Sun 45 deg above its horizon, ahead (stage ~(0.71, 0, 0.71))
TARGET = {"position": [-4771500.0, 4844846.0, 15920.0], "velocity": [-5414.8, -5332.9, 0.0]}
BASE = {"utc": UTC, "frame": "stage", "target_frame": "eci", "target": TARGET}


# a Python error in a script Blender runs ends it with exit code 0 unless this is given (else a
# traceback could pass for an ordinary end); a refusal (SystemExit) ends it with 1 either way
EXIT_ON_ERROR = ("--python-exit-code", "2")


# Cycles with the exact Earth, the whole frame (a --render-box given after it wins); ITERATE:
# the default preset, EEVEE drawn off screen
CYCLES = ("--engine", "cycles", "--no-render-box", "--earth-quality", "exact")
ITERATE = ("--preset", "iterate")


def _command(output, steps, width, height, *extra, render=CYCLES):
    return [BLENDER, "-b", "--factory-startup", *EXIT_ON_ERROR, "--python",
            str(ROOT / "examples" / "blender_render_target.py"), "--", *render,
            "--cpu", "--output", str(output), "--steps", str(steps), "--width", str(width),
            "--height", str(height), "--samples", "2", *extra]  # fmt: skip


def _run(*command, ok=True):
    out = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=600)  # fmt: skip
    if ok:
        assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-4000:]
    return out


def _refused(out, message):
    """Blender stopped with exit code 1 and the message, before a traceback could pass for
    an ordinary end."""
    assert out.returncode == 1, out.stdout[-3000:] + out.stderr[-3000:]
    assert message in out.stderr + out.stdout, out.stdout[-3000:] + out.stderr[-3000:]


def _replies(stdout):
    return [json.loads(line[len(REPLY):]) for line in stdout.splitlines()
            if line.startswith(REPLY)]  # fmt: skip


def _write_steps(path, steps):
    path.write_text("".join(json.dumps(s) + "\n" for s in steps), encoding="utf-8")
    return path


def _cube(folder, name, size, kd=(0.0, 0.0, 0.0), ke=(0.0, 0.0, 0.0)):
    """An OBJ cube of `size` m centred on its origin, its own MTL material: diffuse `kd`,
    emission `ke` (an emissive one shows its colour whatever the light)."""
    h = size / 2
    corners = [(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
    faces = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)]
    (folder / f"{name}.mtl").write_text(
        f"newmtl {name}\nKd {kd[0]} {kd[1]} {kd[2]}\nKe {ke[0]} {ke[1]} {ke[2]}\n"
        "Ks 0 0 0\nNs 0\nillum 1\n", encoding="utf-8")
    lines = [f"mtllib {name}.mtl", f"o {name}"] + [f"v {x} {y} {z}" for x, y, z in corners]
    lines += [f"usemtl {name}"] + ["f " + " ".join(map(str, f)) for f in faces]
    path = folder / f"{name}.obj"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _pixel(world_from_camera, K, point):
    """The pixel (column, row; top row first) of a point of the stage."""
    p = np.linalg.inv(world_from_camera) @ np.append(point, 1.0)
    depth = -p[2]  # (OpenGL: the camera looks along its -Z, +Y up)
    return np.array([K[0, 2] + K[0, 0] * p[0] / depth, K[1, 2] - K[1, 1] * p[1] / depth])


def _run_json(output):
    return json.loads((output / "run.json").read_text(encoding="utf-8"))


# --- one scene: the target alone, an inactive vehicle, an active one shadowing it ---------------

def _shadow_scene(asset):
    """The target, the camera 12 m from it on its lit side, and a 6 m grey cube 20 m from the
    target towards the Sun: out of the view, its shadow on the target. The steps of one instant
    (the same light): the cube declared inactive, active, left out, active again."""
    step = Step.from_dict({**BASE, "camera": {"position": [-12.0, 0, 0]}})
    sun = step.stage.sun(step.when)
    up = np.array([0.0, 0.0, 1.0]) - sun[2] * sun  # the zenith square to the Sun
    view = sun + up / np.linalg.norm(up)
    eye = 12.0 * view / np.linalg.norm(view)
    camera = {"world_from_camera": look_at_gl(eye, (0, 0, 0)).tolist()}
    cube = {"id": "shade", "frame": "stage", "position": (20.0 * sun).tolist(),
            "quaternion_wxyz": [0.9, 0.1, 0.3, 0.2], "asset": str(asset)}
    return [{**BASE, "name": "f0", "camera": camera, "objects": [{**cube, "active": False}]},
            {**BASE, "name": "f1", "camera": camera, "objects": [cube]},
            {**BASE, "name": "f2", "camera": camera},
            {**BASE, "name": "f3", "camera": camera, "objects": [{**cube, "active": True}]}]


def test_one_vehicle_is_the_single_vehicles_run_inactive_is_nowhere_active_shadows(tmp_path):
    """Without objects or with an empty list: the single vehicle's frame and run.json. The
    cube inactive (declared or left out): bit for bit the target alone, shadows included;
    active out of the view: its shadow darkens the target; the same pose again, the same
    frame."""
    w, h = 96, 54
    steps = _shadow_scene(_cube(tmp_path, "grey", 6.0, kd=(0.8, 0.8, 0.8)))
    alone = [{k: v for k, v in s.items() if k != "objects"} for s in steps[:2]]
    alone[1]["objects"] = []  # (an empty list: as none)
    out_alone, out_more = tmp_path / "alone", tmp_path / "more"
    log_alone = _run(*_command(out_alone, _write_steps(tmp_path / "a.jsonl", alone), w, h,
                               "--hfov-deg", "30"))  # fmt: skip
    log_more = _run(*_command(out_more, _write_steps(tmp_path / "m.jsonl", steps), w, h,
                              "--hfov-deg", "30"))  # fmt: skip
    a0, a1 = (np.load(out_alone / f"{n}.npy") for n in ("f0", "f1"))
    f0, f1, f2, f3 = (np.load(out_more / f"f{i}.npy") for i in range(4))
    assert np.array_equal(a0, a1)
    assert a0[..., 3].max() > 0.99 and (a0[..., 3] > 0.5).mean() > 0.1
    assert np.array_equal(f0, a0) and np.array_equal(f2, a0)  # inactive: nowhere, no shadow
    assert np.array_equal(f1[..., 3], a0[..., 3])  # active: out of the view, the same coverage
    lit = (a0[..., 3] > 0.99) & (a0[..., :3].sum(-1) > 0.05)
    assert lit.sum() > 50
    before, after = a0[..., :3].sum(-1)[lit], f1[..., :3].sum(-1)[lit]
    assert (after < 0.2 * before).mean() > 0.2  # its shadow: a fifth of the lit pixels darkened
    assert after.sum() < 0.85 * before.sum()
    assert np.array_equal(f3, f1)  # shown again where it was
    # the single vehicle's metadata, unchanged; the vehicles' fields with them
    run_alone, run_more = _run_json(out_alone), _run_json(out_more)
    assert "objects" not in run_alone and "scene" not in run_alone
    assert "objects_sha256" not in run_alone["provenance"]
    assert all("objects" not in f and "formation_radius_m" not in f
               for f in run_alone["frames"])  # fmt: skip
    assert all("objects" not in r for r in _replies(log_alone.stdout))
    assert run_more["objects"] == [{"id": "shade", "asset": steps[1]["objects"][0]["asset"]}]
    assert set(run_more["provenance"]["objects_sha256"]) == {"shade"}
    assert run_more["k_rgb"] == run_alone["k_rgb"]  # the calibration: the panel alone
    assert run_more["scene"]["vehicles"] == 2
    frames = {f["name"]: f for f in run_more["frames"]}
    assert [o["active"] for n in ("f0", "f1", "f2", "f3")
            for o in frames[n]["objects"]] == [False, True, False, True]  # fmt: skip
    assert frames["f1"]["formation_radius_m"] == pytest.approx(20.0, abs=1e-6)
    assert frames["f0"]["formation_radius_m"] == 0.0
    assert np.allclose(frames["f1"]["objects"][0]["pose"],
                       Step.from_dict(steps[1], 1).objects[0].pose)  # fmt: skip
    assert [r["objects"] for r in _replies(log_more.stdout)] == [[], ["shade"], [], ["shade"]]


# --- vehicles crossing: posed, the nearer in front, the box their union ------------------------

def _crossing(tmp_path, w, h):
    """A small target (a 0.5 m cube) in the middle of the view, the camera 30 m behind it, and
    two glowing cubes far to its side: a red one (3 m) 30 m from the camera and a green one
    (1 m) half way, on the line from the camera to the red one: the green hides the red's
    middle, the red shows around it. The second step has the red one inactive."""
    target = _cube(tmp_path, "small", 0.5, kd=(0.8, 0.8, 0.8))
    red = _cube(tmp_path, "red", 3.0, ke=(1.0, 0.0, 0.0))
    green = _cube(tmp_path, "green", 1.0, ke=(0.0, 1.0, 0.0))
    camera = look_at_gl((-30.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    cubes = [{"id": "red", "frame": "stage", "position": [0.0, 9.0, 0.0], "asset": str(red)},
             {"id": "green", "frame": "stage", "position": [-15.0, 4.5, 0.0],
              "asset": str(green)}]  # fmt: skip
    steps = [{**BASE, "name": "f0", "camera": {"world_from_camera": camera.tolist()},
              "objects": cubes},
             {**BASE, "name": "f1", "camera": {"world_from_camera": camera.tolist()},
              "objects": [{**cubes[0], "active": False}, cubes[1]]}]  # fmt: skip
    K = intrinsics(w, h, 50.0)
    middle = _pixel(camera, K, (0.0, 9.0, 0.0)).round().astype(int)
    ring = middle + (0, 9)  # 9 px below: the red's face (10.9 px), past the green's (7.1 px)
    return target, _write_steps(tmp_path / "cross.jsonl", steps), middle, ring


@pytest.mark.parametrize("render, box", [(CYCLES, False), (CYCLES, True), (ITERATE, True)],
                         ids=["cycles", "cycles-box", "iterate"])  # fmt: skip
def test_crossing_vehicles_are_posed_the_nearer_in_front_the_box_their_union(tmp_path, render,
                                                                             box):
    """Each vehicle where its pose puts it, the nearer hiding the farther; with --render-box
    (iterate's: EEVEE drawn off screen) the vehicles far from the target are in the box too; an
    inactive one is not drawn (EEVEE's drawing follows the render's visibility)."""
    w, h = 192, 108
    target, steps, middle, ring = _crossing(tmp_path, w, h)
    output = tmp_path / "run"
    extra = ["--asset", str(target)] + (["--render-box"] if box else [])
    log = _run(*_command(output, steps, w, h, *extra, render=render))
    f0, f1 = (np.load(output / f"{n}.npy") for n in ("f0", "f1"))
    (cx, cy), (rx, ry) = middle, ring
    assert f0[cy, cx, 3] > 0.99 and f0[cy, cx, 1] > 3 * f0[cy, cx, 0]  # the green in front
    assert f0[ry, rx, 3] > 0.99 and f0[ry, rx, 0] > 3 * f0[ry, rx, 1]  # the red around it
    assert f1[ry, rx, 3] == 0.0  # the red inactive: nothing there
    assert f1[cy, cx, 3] > 0.99 and f1[cy, cx, 1] > 3 * f1[cy, cx, 0]
    assert f0[h // 2, w // 2, 3] > 0.99  # the target (with --render-box, the box the union's:
    # the target's alone would leave the cubes out)
    assert [r["objects"] for r in _replies(log.stdout)] == [["red", "green"], ["green"]]


# a .blend of an OBJ whose objects are hidden in the viewport (and rendered, as a modeller may
# leave them): argv after "--": the OBJ, the .blend
HIDDEN_IN_VIEWPORT = textwrap.dedent(r"""
    import sys
    import bpy

    obj_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=obj_path)
    for o in bpy.context.scene.objects:
        o.hide_viewport = True
    assert all(o.hide_viewport and not o.hide_render for o in bpy.context.scene.objects)
    bpy.ops.wm.save_as_mainfile(filepath=out)
    """)


@pytest.mark.parametrize("render", [CYCLES, ITERATE], ids=["cycles", "iterate"])
def test_a_vehicle_shown_again_far_from_where_it_was_is_in_the_box(tmp_path, render):
    """--render-box: a glowing cube active on one side of the target, inactive, then active
    again on its other side: each frame has it where its pose puts it, the box taking it there
    (none left where it was). The box reads the evaluated graph, which holds what the viewport
    shows: its model a .blend whose cube is hidden in the viewport (Cycles on the CPU, the
    viewport's state the file's), and iterate's EEVEE drawing hides an inactive vehicle
    in the viewport (EEVEE off screen)."""
    w, h = 192, 108
    target = _cube(tmp_path, "small", 0.5, kd=(0.8, 0.8, 0.8))
    green = _cube(tmp_path, "green", 2.0, ke=(0.0, 1.0, 0.0))
    make, blend = tmp_path / "hide.py", tmp_path / "hidden.blend"
    make.write_text(HIDDEN_IN_VIEWPORT, encoding="utf-8")
    _run(BLENDER, "-b", "--factory-startup", *EXIT_ON_ERROR, "--python", str(make), "--",
         str(green), str(blend))  # fmt: skip
    camera = look_at_gl((-30.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    view = {"world_from_camera": camera.tolist()}
    cube = {"id": "g", "frame": "stage", "asset": str(blend)}
    here, there = [0.0, 9.0, 0.0], [0.0, -9.0, 3.0]  # (the box of one leaves out the other)
    steps = [{**BASE, "name": "f0", "camera": view, "objects": [{**cube, "position": here}]},
             {**BASE, "name": "f1", "camera": view,
              "objects": [{**cube, "position": here, "active": False}]},
             {**BASE, "name": "f2", "camera": view, "objects": [{**cube, "position": there}]}]
    output = tmp_path / "run"
    log = _run(*_command(output, _write_steps(tmp_path / "s.jsonl", steps), w, h, "--asset",
                         str(target), "--render-box", "--keep-objects", render=render))
    K = intrinsics(w, h, 50.0)
    (hx, hy), (tx, ty) = (_pixel(camera, K, p).round().astype(int) for p in (here, there))
    f0, f1, f2 = (np.load(output / f"{n}.npy") for n in ("f0", "f1", "f2"))
    for frame, (x, y) in ((f0, (hx, hy)), (f2, (tx, ty))):  # where it is: green
        assert frame[y, x, 3] > 0.99 and frame[y, x, 1] > 3 * frame[y, x, 0], frame[y, x]
    for frame, (x, y) in ((f0, (tx, ty)), (f1, (hx, hy)), (f1, (tx, ty)), (f2, (hx, hy))):
        assert frame[y, x, 3] == 0.0  # where it is not: nothing
    assert f2[h // 2, w // 2, 3] > 0.99  # the target (the box the union's)
    assert [r["objects"] for r in _replies(log.stdout)] == [["g"], [], ["g"]]


def test_crossing_steps_pose_each_vehicle_from_eci_and_the_targets_axes(tmp_path):
    """crossing_steps(3): the target, a red cube in front of it and a green one behind it,
    crossing the line of sight in opposite ways, their poses sent in ECI and in the target's
    body axes (it tumbles). Each cube where its pose projects (the centroid of its pixels within
    2 pixels); at the middle step all three line up: the red one hides the target and the
    green one."""
    w, h = 128, 72
    red = _cube(tmp_path, "red", 3.0, ke=(1.0, 0.0, 0.0))
    green = _cube(tmp_path, "green", 3.0, ke=(0.0, 1.0, 0.0))
    steps = list(crossing_steps(3, utc=UTC, seconds=0.5, fps=10.0, frames=("eci", "target")))
    assert len(steps) == 5
    for s in steps:
        s["objects"][0]["asset"], s["objects"][1]["asset"] = str(red), str(green)
    output = tmp_path / "run"
    log = _run(*_command(output, _write_steps(tmp_path / "steps.jsonl", steps), w, h)).stdout
    K = intrinsics(w, h, 50.0)

    def masks(rgba):
        r, g, b, a = (rgba[..., i] for i in range(4))
        return ((a > 0.5) & (r > 0.3) & (r > 5 * g) & (r > 5 * b),
                (a > 0.5) & (g > 0.3) & (g > 5 * r) & (g > 5 * b))

    for i, s in enumerate(steps):
        step = Step.from_dict(s, i)
        reds, greens = masks(np.load(output / f"{step.name}.npy"))
        for oid, mask in (("deputy-01", reds), ("deputy-02", greens)):
            centre = _pixel(step.world_from_camera, K, step.object(oid).pose[:3, 3])
            if not (0 <= centre[0] < w and 0 <= centre[1] < h) or (
                    i == 2 and oid == "deputy-02"):  # fmt: skip
                continue
            rows, cols = np.nonzero(mask)
            assert len(rows) > 20, (step.name, oid)
            assert abs(cols.mean() + 0.5 - centre[0]) < 2.0, (step.name, oid, cols.mean())
            assert abs(rows.mean() + 0.5 - centre[1]) < 2.0, (step.name, oid, rows.mean())
        if i == 2:  # lined up: the red one in front of everything
            col, row = _pixel(step.world_from_camera, K, np.zeros(3)).astype(int)
            assert reds[row, col] and not greens.any()
    assert [r["objects"] for r in _replies(log)] == [["deputy-01", "deputy-02"]] * 5
    assert _run_json(output)["scene"]["vehicles"] == 3


# --- copies of a hierarchical .blend --------------------------------------------------------

# a .blend: "Base" (turned, scaled unevenly) carrying "Child" carrying "Tip", each parented with
# its world pose kept (a parent inverse that is not the identity); "Mirrored" with a Mirror about
# the empty "Anchor"; "Pointer" with a Damped Track to it; "Hooked" with a Hook to the empty
# "Handle" bound where the handle was, the handle moved since (its vertices follow it: a Hook's
# inverse that is not the one its current place gives); "Noded" with a geometry-nodes modifier
# whose object input is the Anchor (its vertices moved by a tenth of where the Anchor is from it:
# the relation of the two objects, not their place). Every mesh its own material. Writes the
# .blend and, as JSON, each object's world matrix and the deformed meshes' vertices (world).
MAKE_BLEND = textwrap.dedent(r"""
    import json, math, sys
    import bpy
    import numpy as np

    out = sys.argv[sys.argv.index("--") + 1]
    fixed = "--fixed" in sys.argv  # the Anchor written into the node group itself (shared)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    def cube(name, size, location, rotation=(0, 0, 0), scale=(1, 1, 1)):
        bpy.ops.mesh.primitive_cube_add(size=size, location=location,
                                        rotation=[math.radians(a) for a in rotation])
        obj = bpy.context.object
        obj.name = obj.data.name = name
        obj.scale = scale
        obj.data.materials.append(bpy.data.materials.new(name + " paint"))
        return obj

    def empty(name, location):
        obj = bpy.data.objects.new(name, None)
        scene.collection.objects.link(obj)
        obj.location = location
        return obj

    def parent_keeping_world(child, parent):
        bpy.context.view_layer.update()
        child.parent = parent
        child.matrix_parent_inverse = parent.matrix_world.inverted()

    anchor = empty("Anchor", (3.0, 0.0, 0.0))
    handle = empty("Handle", (0.0, -3.0, 1.0))
    base = cube("Base", 1.0, (1.0, 0.0, 0.0), (0, 0, 30), (0.5, 0.7, 0.4))
    child = cube("Child", 0.6, (0.0, 2.0, 0.5), (10, 0, 20))
    tip = cube("Tip", 0.3, (0.5, 2.6, 1.1), (0, 25, 0))
    parent_keeping_world(child, base)
    parent_keeping_world(tip, child)
    mirrored = cube("Mirrored", 0.4, (2.0, -1.0, 0.0))
    mirror = mirrored.modifiers.new("Mirror", "MIRROR")
    mirror.mirror_object = anchor
    mirror.use_axis = (True, False, False)
    pointer = cube("Pointer", 0.3, (0.0, -2.0, 0.0))
    pointer.constraints.new("DAMPED_TRACK").target = anchor
    hooked = cube("Hooked", 0.5, (0.0, -3.0, 0.0))
    hook = hooked.modifiers.new("Hook", "HOOK")
    bpy.context.view_layer.update()
    hook.object = handle
    hook.vertex_indices_set([1, 3, 5, 7])  # (the cube's top: z = +0.25)
    hook.matrix_inverse = handle.matrix_world.inverted() @ hooked.matrix_world
    handle.location = (0.6, -3.2, 1.9)  # moved since: the top follows it
    group = bpy.data.node_groups.new("Offset", "GeometryNodeTree")
    group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    if not fixed:
        group.interface.new_socket("Anchor", in_out="INPUT", socket_type="NodeSocketObject")
    group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    given, back = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    info = nodes.new("GeometryNodeObjectInfo")
    info.transform_space = "RELATIVE"
    tenth = nodes.new("ShaderNodeVectorMath")
    tenth.operation = "SCALE"
    tenth.inputs["Scale"].default_value = 0.1
    move = nodes.new("GeometryNodeSetPosition")
    links.new(given.outputs["Geometry"], move.inputs["Geometry"])
    if fixed:
        info.inputs["Object"].default_value = anchor
    else:
        links.new(given.outputs["Anchor"], info.inputs["Object"])
    links.new(info.outputs["Location"], tenth.inputs[0])
    links.new(tenth.outputs["Vector"], move.inputs["Offset"])
    links.new(move.outputs["Geometry"], back.inputs["Geometry"])
    noded = cube("Noded", 0.4, (-2.0, 1.0, 0.0), (0, 0, 40))
    nodal = noded.modifiers.new("Nodes", "NODES")
    nodal.node_group = group
    if not fixed:  # (Blender 5.3: modifier.properties.inputs; 5.0: ID properties)
        ident = group.interface.items_tree["Anchor"].identifier
        inputs = getattr(getattr(nodal, "properties", None), "inputs", None)
        if inputs is not None:
            getattr(inputs, ident).value = anchor
        else:
            nodal[ident] = anchor
        assert (getattr(inputs, ident).value if inputs is not None else nodal[ident]) == anchor
    bpy.context.view_layer.update()
    for o in (child, tip):  # (the parent inverse is not the identity)
        assert not np.allclose(np.array(o.matrix_parent_inverse), np.eye(4))
    graph = bpy.context.evaluated_depsgraph_get()
    world = {o.name: [list(r) for r in o.evaluated_get(graph).matrix_world]
             for o in scene.objects}
    points = {}
    for o in (mirrored, hooked, noded):
        ev = o.evaluated_get(graph)
        points[o.name] = [list(ev.matrix_world @ v.co) for v in ev.to_mesh().vertices]
        ev.to_mesh_clear()
    rest = [list(hooked.matrix_world @ v.co) for v in hooked.data.vertices]
    noded_rest = [list(noded.matrix_world @ v.co) for v in noded.data.vertices]
    bpy.ops.wm.save_as_mainfile(filepath=out + ".blend")
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump({"world": world, "points": points, "hooked_rest": rest,
                   "noded_rest": noded_rest}, f)
    """)

# run after the example in the same Blender: for every vehicle (its root empty: "Target",
# "Object <id>"), each object of its model in its Body's axes (the file's world, for a .blend
# appended at its origin), the Body in its root's, the deformed meshes' vertices in the Body's
# axes, which vehicle each reference points into, and the mesh each draws
DUMP = textwrap.dedent(r"""
    import json
    import bpy
    import numpy as np

    graph = bpy.context.evaluated_depsgraph_get()

    def world(o):
        return np.array(o.evaluated_get(graph).matrix_world)

    def vehicle_of(o):
        while o.parent is not None:
            o = o.parent
        return o.name

    out = {}
    for root in [o for o in bpy.data.objects
                 if o.parent is None and (o.name == "Target" or o.name.startswith("Object "))]:
        body = next(o for o in root.children if o.name.startswith("Body"))
        to_body = np.linalg.inv(world(body))
        items = {"Body": (np.linalg.inv(world(root)) @ world(body)).tolist(), "points": {}}
        for o in body.children_recursive:
            key = o.name.split(".")[0]
            items[key] = (to_body @ world(o)).tolist()
            if key in ("Mirrored", "Hooked", "Noded"):
                ev = o.evaluated_get(graph)
                pts = np.array([list(ev.matrix_world @ v.co) for v in ev.to_mesh().vertices])
                ev.to_mesh_clear()
                items["points"][key] = ((to_body[:3, :3] @ pts.T).T + to_body[:3, 3]).tolist()
                items[key + " mesh"] = o.data.name
            if key == "Mirrored":
                items["mirror in"] = vehicle_of(o.modifiers["Mirror"].mirror_object)
            if key == "Pointer":
                items["track in"] = vehicle_of(o.constraints[0].target)
            if key == "Hooked":
                items["hook in"] = vehicle_of(o.modifiers["Hook"].object)
            if key == "Noded":
                nodal = o.modifiers["Nodes"]
                ident = nodal.node_group.interface.items_tree["Anchor"].identifier
                inputs = getattr(getattr(nodal, "properties", None), "inputs", None)
                items["nodes in"] = vehicle_of(getattr(inputs, ident).value
                                               if inputs is not None else nodal[ident])
        out[root.name] = items
    print("DUMP " + json.dumps(out))
    """)


def _make_blend(tmp_path, name, *flags):
    make = tmp_path / "make_blend.py"
    make.write_text(MAKE_BLEND, encoding="utf-8")
    model = tmp_path / name
    _run(BLENDER, "-b", "--factory-startup", *EXIT_ON_ERROR, "--python", str(make), "--",
         str(model), *flags)  # fmt: skip
    return model.with_suffix(".blend"), json.loads(
        model.with_suffix(".json").read_text(encoding="utf-8"))  # fmt: skip


def _rotation(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _two_copies(blend):
    """The target, the camera 40 m away, and two more vehicles of the target's .blend (null and
    its path), posed apart and turned."""
    camera = look_at_gl((-40.0, 0.0, 6.0), (0.0, 0.0, 0.0))
    base = {**BASE, "camera": {"world_from_camera": camera.tolist()}}
    step = Step.from_dict({**base, "name": "f0"})
    poses = []
    for position, q in (((0.0, -10.0, 0.0), (0.9, 0.1, 0.3, 0.2)),
                        ((5.0, 8.0, 3.0), (0.5, -0.5, 0.5, 0.5))):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = _rotation(q), position
        poses.append(pose)
    objects = [object_dict("v0", poses[0], "eci", step, None),
               object_dict("v1", poses[1], "target", step, str(blend))]
    return {**base, "name": "f0", "objects": objects}


def test_copies_of_a_hierarchical_blend_draw_it_as_the_file_has_it(tmp_path):
    """The target a .blend (scaled by 2 and turned by --asset-scale and --asset-rotation), two
    more vehicles of the same file. In every vehicle each object of the model where the file
    has it, in the model's axes (the parent inverses kept through two levels, the constraint
    evaluated against the vehicle's own Anchor); the Mirror's, the Hook's and the geometry
    nodes' vertices as the file has them (each copy's Hook keeping its inverse, its geometry
    nodes reading its own Anchor); the meshes and materials the file's, once."""
    blend, expected = _make_blend(tmp_path, "model")
    # the Hook deforms (its top where the moved handle took it) and the nodes move the mesh
    hooked, rest = np.array(expected["points"]["Hooked"]), np.array(expected["hooked_rest"])
    assert np.abs(hooked - rest).max() > 0.3
    noded = np.array(expected["points"]["Noded"]) - np.array(expected["noded_rest"])
    assert np.linalg.norm(noded, axis=1).min() > 0.3  # (a tenth of the ~5 m to the Anchor)
    dump = tmp_path / "dump.py"
    dump.write_text(DUMP, encoding="utf-8")
    output = tmp_path / "run"
    command = _command(output, _write_steps(tmp_path / "steps.jsonl", [_two_copies(blend)]),
                       32, 18, "--asset", str(blend), "--asset-scale", "2",
                       "--asset-rotation", "0", "0", "90", "--keep-objects")  # fmt: skip
    at = command.index("--python") + 2  # the dump after the example, in the same Blender
    log = _run(*command[:at], "--python", str(dump), *command[at:]).stdout
    found = json.loads(next(line[5:] for line in log.splitlines() if line.startswith("DUMP ")))
    assert sorted(found) == ["Object v0", "Object v1", "Target"]
    body = np.diag([2.0, 2.0, 2.0, 1.0])
    body[:2, :2] = [[0.0, -2.0], [2.0, 0.0]]  # (scale 2, turned 90 deg about Z)
    for name, items in found.items():
        assert np.allclose(items["Body"], body, atol=1e-5), name
        for key, world in expected["world"].items():
            assert np.allclose(items[key], world, atol=1e-5), (name, key)
        for key, points in expected["points"].items():
            assert np.allclose(items["points"][key], points, atol=1e-4), (name, key)
            assert items[key + " mesh"] == key  # (the file's mesh, shared)
        assert {items[k] for k in ("mirror in", "track in", "hook in", "nodes in")} == {name}
    scene = _run_json(output)["scene"]
    # 7 meshes and 7 materials (the file's, once); 3 x (Body, 2 empties, 7 meshes)
    assert scene == {"vehicles": 3, "objects": 30, "meshes": 7, "materials": 7}


def test_a_copy_whose_model_shares_a_reference_to_its_own_objects_is_refused(tmp_path):
    """The Anchor written into the node group itself (shared by every copy: each would read
    the model's): the target alone renders, a copy of it is refused before anything is
    written."""
    blend, _ = _make_blend(tmp_path, "fixed", "--fixed")
    step = _two_copies(blend)
    alone = tmp_path / "alone"
    _run(*_command(alone, _write_steps(tmp_path / "a.jsonl", [{**step, "objects": []}]), 32, 18,
                   "--asset", str(blend), "--keep-objects"))  # fmt: skip
    assert (alone / "f0.npy").exists()
    output = tmp_path / "run"
    out = _run(*_command(output, _write_steps(tmp_path / "s.jsonl", [step]), 32, 18,
                         "--asset", str(blend), "--keep-objects"), ok=False)  # fmt: skip
    _refused(out, "cannot be copied")
    assert "Anchor" in out.stderr
    assert not output.exists()


# --- what is refused ----------------------------------------------------------------------

def _plain(name, objects=None, camera=(-12.0, 0.0, 0.0)):
    step = {**BASE, "name": name, "camera": {
        "world_from_camera": look_at_gl(camera, (0.0, 0.0, 0.0)).tolist()}}
    return step if objects is None else {**step, "objects": objects}


def test_a_missing_model_file_is_refused_before_anything(tmp_path):
    output = tmp_path / "run"
    steps = [_plain("f0", [{"id": "a", "frame": "stage", "position": [5.0, 0, 0],
                            "asset": str(tmp_path / "nowhere.obj")}])]  # fmt: skip
    out = _run(*_command(output, _write_steps(tmp_path / "s.jsonl", steps), 32, 18), ok=False)
    _refused(out, "object 'a': its asset")
    assert not output.exists()


def test_a_vehicle_the_first_step_did_not_declare_stops_the_run_before_its_step(tmp_path):
    cube = str(_cube(tmp_path, "c", 1.0, kd=(0.5, 0.5, 0.5)))
    a = {"id": "a", "frame": "stage", "position": [0.0, 4.0, 0.0], "asset": cube}
    b = {"id": "b", "frame": "stage", "position": [0.0, -4.0, 0.0], "asset": cube}
    output = tmp_path / "run"
    steps = [_plain("f0", [a]), _plain("f1", [a, b])]
    out = _run(*_command(output, _write_steps(tmp_path / "s.jsonl", steps), 32, 18), ok=False)
    _refused(out, "object 'b' was not in the first step")
    assert [f["name"] for f in _run_json(output)["frames"]] == ["f0"]
    assert (output / "f0.npy").exists() and not (output / "f1.npy").exists()


def test_a_vehicle_beyond_the_far_clip_stops_the_run_before_its_step(tmp_path):
    cube = str(_cube(tmp_path, "c", 1.0, kd=(0.5, 0.5, 0.5)))
    far = {"id": "far", "frame": "stage", "position": [0.0, 4.0, 0.0], "asset": cube}
    output = tmp_path / "run"
    steps = [_plain("f0", [far]), _plain("f1", [{**far, "position": [2.0e4, 0.0, 0.0]}])]
    out = _run(*_command(output, _write_steps(tmp_path / "s.jsonl", steps), 32, 18), ok=False)
    _refused(out, "beyond its far clip")
    assert [f["name"] for f in _run_json(output)["frames"]] == ["f0"]


def test_resume_refuses_other_vehicles_or_models_and_goes_on_with_the_same(tmp_path):
    """A run of one step with a vehicle, resumed with two steps: another asset, one more
    vehicle, or the model file's content changed is refused (run.json byte for byte as it
    was); the same vehicles and models skip the step done and render the new one."""
    one = _cube(tmp_path, "one", 1.0, kd=(0.5, 0.5, 0.5))
    two = _cube(tmp_path, "two", 1.0, kd=(0.5, 0.5, 0.5))
    a = {"id": "a", "frame": "stage", "position": [0.0, 4.0, 0.0], "asset": str(one)}
    output = tmp_path / "run"
    _run(*_command(output, _write_steps(tmp_path / "s0.jsonl", [_plain("f0", [a])]), 32, 18))
    recorded = (output / "run.json").read_bytes()
    for objects, message in (([{**a, "asset": str(two)}], "the vehicles differ"),
                             ([a, {**a, "id": "b"}], "the vehicles differ")):
        steps = [_plain("f0", objects), _plain("f1", objects)]
        out = _run(*_command(output, _write_steps(tmp_path / "s.jsonl", steps), 32, 18,
                             "--resume"), ok=False)  # fmt: skip
        _refused(out, f"--resume refused: {message}")
        assert (output / "run.json").read_bytes() == recorded
    steps = _write_steps(tmp_path / "s.jsonl", [_plain("f0", [a]), _plain("f1", [a])])
    text = one.read_text(encoding="utf-8")
    one.write_text(text.replace("o one", "o one\nv 0 0 0"), encoding="utf-8")  # (its content)
    out = _run(*_command(output, steps, 32, 18, "--resume"), ok=False)
    _refused(out, "--resume refused: the model of 'a' changed")
    assert (output / "run.json").read_bytes() == recorded
    one.write_text(text, encoding="utf-8")
    log = _run(*_command(output, steps, 32, 18, "--resume")).stdout
    assert "resuming: 1 steps already done" in log
    assert [r["name"] for r in _replies(log)] == ["f1"]
    assert [f["name"] for f in _run_json(output)["frames"]] == ["f0", "f1"]
