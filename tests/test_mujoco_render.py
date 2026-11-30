"""examples/mujoco_render_target.py: the single-render frame (FastRender) is the three-render
one (render_reference) to the bit, over the examples' trajectory. Needs MuJoCo (and an OpenGL
context: run with MUJOCO_GL=egl or osmesa where there is no display). Runs as a script too,
with a Python that has MuJoCo but not pytest:

    python tests/test_mujoco_render.py [width height]
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_earth.steps import Step, demo_steps  # noqa: E402


def example():
    spec = importlib.util.spec_from_file_location("mujoco_render_target",
                                                  ROOT / "examples" / "mujoco_render_target.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(width=320, height=180, supersample=(1, 2, 3), steps=12):
    """The largest difference between the two renders over the steps (0: none), per s."""
    import mujoco

    ex = example()
    trajectory = [Step.from_dict(d, i) for i, d in
                  enumerate(demo_steps(seconds=20.0, fps=steps / 20.0))]  # fmt: skip
    first = trajectory[0]
    worst = {}
    for s in supersample:
        spec = mujoco.MjSpec()
        spec.visual.headlight.active = 0
        spec.visual.global_.offwidth, spec.visual.global_.offheight = width * s, height * s
        spec.visual.quality.shadowsize = 2048
        spec.visual.quality.offsamples = 0
        spec.visual.map.znear, spec.visual.map.zfar = 0.002, 50.0
        target = spec.worldbody.add_body(name="target", mocap=True)
        ex.builtin_satellite(spec, target, first.target_pose[:3, :3].T @ first.stage.sun(
            first.when))
        chaser = spec.worldbody.add_body(name="chaser", mocap=True)
        fovy = 2 * math.degrees(math.atan(math.tan(math.radians(60) / 2) * height / width))
        chaser.add_camera(name="chaser", fovy=fovy)
        spec.worldbody.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                 castshadow=True, diffuse=[0.8] * 3, specular=[0.3] * 3)
        for i in range(ex.EARTH_LIGHTS):
            spec.worldbody.add_light(name=f"earth{i}",
                                     type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                                     dir=[0.1 * i, -0.3, -1], diffuse=[0.05] * 3,
                                     ambient=[0.01] * 3)  # fmt: skip
        model = spec.compile()
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height * s, width * s)
        fast = ex.FastRender(model, renderer)
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "chaser")
        sun = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "sun")
        option = mujoco.MjvOption()
        option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        mocap = {n: model.body_mocapid[model.body(n).id] for n in ("target", "chaser")}
        diff, covered = 0.0, 0
        for step in trajectory:
            for name, pose in (("target", step.target_pose), ("chaser", step.world_from_camera)):
                data.mocap_pos[mocap[name]] = pose[:3, 3]
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).flatten())
                data.mocap_quat[mocap[name]] = quat
            model.light_dir[sun] = -step.stage.sun(step.when)
            mujoco.mj_forward(model, data)
            rgba, depth = ex.render_reference(renderer, data, cam, option, s)
            rgba2, depth2, half, box = fast(data, cam, option, s)
            assert rgba2.dtype == np.float32 and depth2.dtype == np.float32
            assert np.array_equal(half, rgba.astype(np.float16))
            rows, cols = np.nonzero(rgba[..., 3] > 0)
            assert box == ((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
                           if len(rows) else (0, 0, 0, 0))  # fmt: skip
            covered += len(rows)
            same = np.array_equal(rgba, rgba2) and np.array_equal(depth, depth2)
            if not same:
                finite = np.isfinite(depth) & np.isfinite(depth2)
                diff = max(diff, float(np.abs(rgba - rgba2).max()),
                           float(np.abs(depth - depth2)[finite].max(initial=0.0)),
                           float((np.isfinite(depth) != np.isfinite(depth2)).any()))
        renderer.close()
        assert covered > 0  # the target was in view
        worst[s] = diff
    return worst


def test_the_single_render_is_the_three_renders_frame_to_the_bit():
    import pytest

    pytest.importorskip("mujoco")
    assert check() == {1: 0.0, 2: 0.0, 3: 0.0}


if __name__ == "__main__":
    w, h = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (320, 180)
    worst = check(w, h)
    print(f"{w} x {h}: largest difference per supersampling {worst}")
    sys.exit(0 if all(v == 0.0 for v in worst.values()) else 1)
