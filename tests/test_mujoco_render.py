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

from orbital_worlds.steps import Step, demo_steps  # noqa: E402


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
        diff, covered, cropped = 0.0, 0, 0
        for step in trajectory:
            for name, pose in (("target", step.target_pose), ("chaser", step.world_from_camera)):
                data.mocap_pos[mocap[name]] = pose[:3, 3]
                quat = np.empty(4)
                mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).flatten())
                data.mocap_quat[mocap[name]] = quat
            model.light_dir[sun] = -step.stage.sun(step.when)
            mujoco.mj_forward(model, data)
            rgba, depth = ex.render_reference(renderer, data, cam, option, s)
            times = {}
            rgba2, depth2, half, box = fast(data, cam, option, s, times)
            assert rgba2.dtype == np.float32 and depth2.dtype == np.float32
            assert np.array_equal(half, rgba.astype(np.float16))
            rows, cols = np.nonzero(rgba[..., 3] > 0)
            assert box == ((cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
                           if len(rows) else (0, 0, 0, 0))  # fmt: skip
            covered += len(rows)
            # only the geoms' box read back: it holds what they cover, and is not the frame
            x0, y0, x1, y1 = times["read"]
            if len(rows):
                assert x0 <= box[0] and y0 <= box[1] and box[2] <= x1 and box[3] <= y1
            cropped += (x1 - x0) * (y1 - y0) < width * height
            # the box alone (no frame): its half floats
            _, _, half_box, box_alone = fast(data, cam, option, s, frame=False)
            assert box_alone == box
            assert np.array_equal(half_box, half[box[1]:box[3], box[0]:box[2]])
            same = np.array_equal(rgba, rgba2) and np.array_equal(depth, depth2)
            if not same:
                finite = np.isfinite(depth) & np.isfinite(depth2)
                diff = max(diff, float(np.abs(rgba - rgba2).max()),
                           float(np.abs(depth - depth2)[finite].max(initial=0.0)),
                           float((np.isfinite(depth) != np.isfinite(depth2)).any()))
        renderer.close()
        assert covered > 0  # the target was in view
        assert cropped >= len(trajectory) // 2  # (the target fills the frame on a few)
        assert fast.edge_reads == 0  # the geoms' boxes held all they drew
        worst[s] = diff
    return worst


def test_the_single_render_is_the_three_renders_frame_to_the_bit():
    import pytest

    pytest.importorskip("mujoco")
    assert check() == {1: 0.0, 2: 0.0, 3: 0.0}


def reference_irradiance(radiance, normals):
    """The irradiance as the example first computed it, a normal at a time."""
    from orbital_worlds.frames import latlong_directions

    h, w = radiance.shape[:2]
    dirs = latlong_directions(w)
    elevation = math.pi / 2 - (np.arange(h) + 0.5) * math.pi / h
    solid = (2 * math.pi / w) * (math.pi / h) * np.cos(elevation)[:, None]
    return np.array([(radiance * (np.clip(dirs @ n, 0, None) * solid)[..., None]).sum((0, 1))
                     / math.pi for n in np.atleast_2d(normals)])  # fmt: skip


def reference_nnls(design, target, iterations):
    """The fit's projected gradient as the example first computed it."""
    step = 1.0 / np.linalg.eigvalsh(design.T @ design).max()
    x = np.zeros((design.shape[1], target.shape[1]))
    for _ in range(iterations):
        x = np.clip(x - step * design.T @ (design @ x - target), 0, None)
    return x


def test_the_earthshine_lights_are_the_first_ways_to_the_rounding():
    """The cached weights and the Gram matrix change the sums' order alone: the same light
    directions, the colours to ~1e-13, on a broad light (a lit disc) and a narrow one (a lit
    limb: a bright band at the horizon)."""
    import pytest

    pytest.importorskip("mujoco")
    ex = example()
    from orbital_worlds.frames import latlong_directions

    dirs = latlong_directions(64)
    broad = np.clip(-dirs[..., 2:3], 0, None) * np.array([0.3, 0.32, 0.35], np.float32)
    limb = np.exp(-((dirs[..., 2:3] + 0.3) / 0.03) ** 2) * np.clip(dirs[..., :1], 0, None)
    for radiance in (broad.astype(np.float32), (2.0 * limb).astype(np.float32)):
        target = ex.irradiance_target(radiance, np.eye(3))
        reference = reference_irradiance(radiance, ex.NORMALS)
        assert np.abs(target - reference).max() <= 1e-12 * np.abs(reference).max()
        new = ex.fit_lights(reference)
        old_nnls, ex._nnls = ex._nnls, reference_nnls
        try:
            old = ex.fit_lights(reference)
        finally:
            ex._nnls = old_nnls
        assert np.array_equal(new[0], old[0])  # the same directions
        scale = np.abs(old[1]).max()
        assert np.abs(new[1] - old[1]).max() <= 1e-11 * scale  # the lights
        assert np.abs(new[2] - old[2]).max() <= 1e-11 * scale  # the ambient
        assert abs(new[3] - old[3]) <= 1e-11 and new[4] == old[4]  # rms, brightest face


if __name__ == "__main__":
    w, h = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (320, 180)
    worst = check(w, h)
    print(f"{w} x {h}: largest difference per supersampling {worst}")
    sys.exit(0 if all(v == 0.0 for v in worst.values()) else 1)
