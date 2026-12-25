"""examples/blender_render_target.py with a .blend asset, rendered on the CPU (Blender needed:
on the PATH, at its Windows default, or ORBITAL_WORLDS_BLENDER)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.stage import look_at_gl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
BLENDER = (os.environ.get("ORBITAL_WORLDS_BLENDER") or shutil.which("blender")
           or (str(DEFAULT) if DEFAULT.exists() else None))  # fmt: skip
pytestmark = pytest.mark.skipif(BLENDER is None, reason="needs Blender")

# an asset with a direction: a small cube 2 m along its +Y (two halves, two objects, joined on
# import), glowing green from a packed image texture; and what must stay out: a camera, a light,
# a big cube hidden from renders
MAKE_ASSET = """
import sys
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
image = bpy.data.images.new("green", 4, 4)
image.pixels = [0.0, 1.0, 0.0, 1.0] * 16
image.pack()
glow = bpy.data.materials.new("Glow")
glow.use_nodes = True
nodes, links = glow.node_tree.nodes, glow.node_tree.links
nodes.remove(nodes["Principled BSDF"])
emission, texture = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeTexImage")
texture.image = image
links.new(texture.outputs["Color"], emission.inputs["Color"])
links.new(emission.outputs["Emission"], nodes["Material Output"].inputs["Surface"])
for z in (-0.125, 0.125):
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 2.0, z), scale=(1.0, 1.0, 0.5))
    bpy.context.object.data.materials.append(glow)
bpy.ops.mesh.primitive_cube_add(size=3.0)
bpy.context.object.hide_render = True
for name, data in (("Cam", bpy.data.cameras.new("Cam")),
                   ("Lamp", bpy.data.lights.new("Lamp", "POINT"))):
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, data))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""

W, H, HFOV = 96, 54, 50.0


def blender(*args, script=None):
    command = [BLENDER, "-b", "--factory-startup"]
    command += (["--python-expr", script] if script else
                ["--python", str(ROOT / "examples" / "blender_render_target.py")])  # fmt: skip
    out = subprocess.run(command + ["--", *map(str, args)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=300)  # fmt: skip
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("blender")
    asset = folder / "asset.blend"
    blender(asset, script=MAKE_ASSET)
    # two steps: the target in low orbit (body = stage axes), the camera 10 m behind it on the
    # V-bar looking at it, +Z (the zenith) up
    camera = look_at_gl((-10.0, 0.0, 0.0), (0.0, 0.0, 0.0)).tolist()
    steps = folder / "steps.jsonl"
    steps.write_text("".join(json.dumps(
        {"name": f"frame{i:05d}", "utc": f"2026-09-22T21:45:2{i}Z", "frame": "stage",
         "target_frame": "eci", "target": {"position": [6.8e6, 0.0, 0.0],
                                           "velocity": [0.0, 7.6e3, 0.0]},
         "camera": {"world_from_camera": camera}}) + "\n" for i in range(2)),
        encoding="utf-8")  # fmt: skip
    output = folder / "run"
    args = ["--engine", "cycles", "--no-render-box", "--earth-quality", "exact", "--cpu",
            "--output", output, "--steps", steps,
            "--asset", asset,
            "--asset-rotation", -90, 0, -90, "--width", W, "--height", H,
            "--hfov-deg", HFOV, "--samples", 4]  # fmt: skip
    log = blender(*args)
    return output, args, log


def test_a_blend_asset_comes_in_turned_under_the_body_with_its_material(run):
    output, _, log = run
    assert "asset asset.blend: 3 cameras, lights or unrendered objects left out" in log
    assert "asset: 2 meshes joined into one" in log
    meta = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in meta["frames"]] == ["frame00000", "frame00001"]
    assert meta["provenance"]["device"] == "CPU" and len(meta["provenance"]["asset_sha256"]) == 64
    rgba = np.load(output / "frame00000.npy")
    alpha = rgba[..., 3]
    # the hidden 3 m cube left out: nothing at the target's origin
    assert alpha[H // 2 - 3 : H // 2 + 3, W // 2 - 3 : W // 2 + 3].max() == 0
    # the asset's +Y turned to the body's -Z (nadir): the small cube 2 m below the target,
    # seen from 10 m at (W / 2, H / 2 + f 2 / 10); without the turn it would be to the left
    f = W / 2 / np.tan(np.radians(HFOV / 2))
    v, u = np.nonzero(alpha > 0.5)
    assert abs(u.mean() + 0.5 - W / 2) < 1.0
    assert abs(v.mean() + 0.5 - (H / 2 + f * 2 / 10)) < 1.0
    # its material and packed texture intact: green emission (the Sun does not change it)
    colour = rgba[alpha > 0.99][:, :3].mean(0)
    assert colour[1] > 0.9 and colour[0] < 0.05 and colour[2] < 0.05


def test_resume_skips_the_steps_done_and_keeps_them_in_order(run):
    output, args, _ = run
    stamp = (output / "frame00000.npy").stat().st_mtime_ns
    assert "all the steps are done" in blender(*args, "--resume")
    (output / "frame00001.npy").unlink()  # an interrupted run: its last frame lost
    assert "resuming: 1 steps already done" in blender(*args, "--resume")
    assert (output / "frame00000.npy").stat().st_mtime_ns == stamp  # not rendered again
    assert (output / "frame00001.npy").exists()
    meta = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in meta["frames"]] == ["frame00000", "frame00001"]
    assert meta["provenance"]["resumed_after"] == 1
