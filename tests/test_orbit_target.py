"""examples/orbit_target_video.py: render_orbit's shot with a target in front of the camera."""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.frames import USD_FROM_OPTICAL, as_utc, intrinsics
from orbital_worlds.steps import Step

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


video = load("orbit_target_video")


def test_the_steps_are_the_reference_shot_with_the_target_on_the_optical_axis(monkeypatch):
    pytest.importorskip("torch")
    try:
        import cv2  # noqa: F401
    except ImportError:  # render_orbit writes its JPEGs with it, not needed here
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    orbit = load("render_orbit")  # the reference: its orbit and its camera
    shot = dict(video.SHOT, frames=1800)
    steps = list(video.shot_steps(shot))
    assert len(steps) == 1800
    radius = video.EQUATORIAL_RADIUS + 1000.0 * shot["altitude_km"]
    start = as_utc(shot["start"])
    for i in (0, 1, 899, 1799):
        yaw, d = video.camera_path(shot, i)
        step = Step.from_dict(json.loads(json.dumps(steps[i])), i)  # through JSON, as sent
        t = shot["offset_s"] + i * shot["step_s"]
        assert abs((step.when - start).total_seconds() - t) < 1e-5
        # render_orbit's camera at this frame (raan from its node, as it computes it)
        lon = math.radians(shot["node_lon_deg"])
        node = video.eci_to_ecef(start).T @ np.array([math.cos(lon), math.sin(lon), 0.0])
        raan = math.atan2(node[1], node[0])
        pos, vel = orbit.orbit_state(t, radius, math.radians(shot["inclination_deg"]), raan, 0.0)
        assert np.allclose(video.orbit_state(t, radius, math.radians(shot["inclination_deg"]),
                                             raan), (pos, vel))  # fmt: skip
        ref = orbit.camera_at(pos, vel, math.radians(shot["pitch_deg"]), shot["width"],
                              shot["height"], shot["hfov_deg"])  # fmt: skip
        ref_pos, ref_rot = ref.in_ecef(step.when)
        # the target on the orbit, at the stage's origin
        assert np.allclose(step.stage.origin, ref_pos, atol=1e-6)
        # the servicer's camera: render_orbit's attitude turned by the yaw about the zenith,
        # d metres from the target
        cam = step.world_from_camera
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        ref_in_stage = step.stage.axes.T @ ref_rot @ np.linalg.inv(USD_FROM_OPTICAL)
        assert np.allclose(cam[:3, :3], turn @ ref_in_stage, atol=1e-9)
        assert abs(np.linalg.norm(step.stage.to_ecef(cam[:3, 3]) - ref_pos) - d) < 1e-6
        # the target seen at (width / 2, frame_v x height), in front
        K = intrinsics(shot["width"], shot["height"], shot["hfov_deg"])
        assert np.allclose(K, ref.K)
        in_cam = (cam[:3, :3].T @ -cam[:3, 3]) * np.array([1.0, -1.0, -1.0])  # OpenCV
        assert in_cam[2] > 0
        u, v, _ = K @ (in_cam / in_cam[2])
        assert abs(u - shot["width"] / 2) < 1e-6
        assert abs(v - shot["frame_v"] * shot["height"]) < 1e-6
        # nadir-pointing: the body's axes are the stage's
        assert np.allclose(step.target_pose[:3, :3], np.eye(3), atol=1e-12)


def test_the_camera_is_behind_and_above_the_target():
    c, s = math.cos(math.radians(32.0)), math.sin(math.radians(32.0))
    pose = video.camera_in_stage(32.0, 5.0)  # the target on the optical axis
    assert np.allclose(pose[:3, 3], [-5.0 * c, 0.0, 5.0 * s])
    assert np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3)) and np.linalg.det(pose[:3, :3]) > 0
    assert np.allclose(-pose[:3, 2], [c, 0.0, -s])  # it looks ahead, 32 deg down
    assert pose[2, 1] > 0  # its up has the zenith's side
    lower = video.camera_in_stage(32.0, 5.0, frame_v=0.6)  # the target lower in the image:
    assert np.allclose(lower[:3, :3], pose[:3, :3])  # the same attitude,
    assert lower[2, 3] > pose[2, 3] and np.isclose(np.linalg.norm(lower[:3, 3]), 5.0)  # higher


def test_the_camera_flies_around_the_target_and_closes_in():
    shot = dict(video.SHOT)
    n = shot["frames"]
    path = np.array([video.camera_path(shot, i) for i in range(n)])
    # from the start to the end, eased: still at both ends, monotonic in between
    assert np.allclose(path[0], (shot["yaw_start_deg"], shot["distance_start_m"]))
    assert np.allclose(path[-1], (shot["yaw_end_deg"], shot["distance_end_m"]))
    assert (np.diff(path[:, 0]) > 0).all() and (np.diff(path[:, 1]) < 0).all()
    pos = np.array([s["camera"]["position"] for s in video.shot_steps(shot)])
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) * shot["fps"]
    assert speed[0] < 1e-3 and speed[-1] < 1e-3 and 0.5 < speed.max() < 0.7
    # a clear relative motion: the view of the target turns 70 deg and it grows 2.4 times
    first, last = pos[0] / np.linalg.norm(pos[0]), pos[-1] / np.linalg.norm(pos[-1])
    turned = math.degrees(math.atan2(first[1], -first[0]) - math.atan2(last[1], -last[0]))
    assert abs(turned - 70.0) < 1e-6
    assert np.isclose(np.linalg.norm(pos[0]) / np.linalg.norm(pos[-1]), 12.0 / 5.0)
    # yaw > 0: the camera on the target's -Y side
    assert pos[-1, 1] < 0 < pos[0, 1]
