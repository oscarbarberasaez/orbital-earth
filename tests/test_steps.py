import json

import numpy as np

from orbital_worlds.frames import eci_to_ecef
from orbital_worlds.stage import StageFrame, circular_orbit
from orbital_worlds.steps import (
    Step,
    demo_steps,
    matrix_to_quaternion,
    quaternion_to_matrix,
    read_steps,
)


def test_quaternions_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        m = quaternion_to_matrix(q)
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-12) and np.linalg.det(m) > 0
        assert np.allclose(quaternion_to_matrix(matrix_to_quaternion(m)), m, atol=1e-12)


def test_a_demo_step_in_eci_gives_the_stage_and_poses_it_was_made_from():
    steps = list(demo_steps(seconds=1.0, fps=4.0))
    orbit = circular_orbit("2026-09-22T22:20:00Z", 21.0, -157.5, 420e3, 51.6)
    for i, d in enumerate(steps):
        s = Step.from_dict(d, i)
        p, v = orbit(i / 4.0)
        assert np.allclose(s.stage.origin, p, atol=1e-6)
        assert np.allclose(s.stage.axes, StageFrame.lvlh(p, v).axes, atol=1e-9)
        # the camera back in the stage: on the V-bar approach, looking at the target
        cam = s.world_from_camera
        to_target = -cam[:3, 3] / np.linalg.norm(cam[:3, 3])
        assert np.allclose(-cam[:3, 2], to_target, atol=1e-9)  # it looks along its -Z
        assert cam[0, 3] < 0  # behind the target
        assert np.allclose(s.target_pose[:3, 3], 0)
    assert np.allclose(Step.from_dict(steps[0]).target_pose[:3, :3], np.eye(3), atol=1e-9)


def test_the_same_step_in_ecef_or_in_the_stage_renders_the_same():
    d = list(demo_steps(seconds=0.5, fps=4.0))[1]
    s = Step.from_dict(d)
    m = eci_to_ecef(s.when)

    def rot(q):
        return matrix_to_quaternion(m @ quaternion_to_matrix(q))

    ecef = {"utc": d["utc"], "frame": "ecef",
            "target": {"position": (m @ d["target"]["position"]).tolist(),
                       "velocity": (m @ d["target"]["velocity"]).tolist(),
                       "quaternion_wxyz": rot(d["target"]["quaternion_wxyz"])},
            "camera": {"position": (m @ d["camera"]["position"]).tolist(),
                       "quaternion_wxyz": rot(d["camera"]["quaternion_wxyz"])}}
    e = Step.from_dict(ecef)
    stage = {"utc": d["utc"], "frame": "stage", "target_frame": "eci",
             "target": {"position": d["target"]["position"], "velocity": d["target"]["velocity"],
                        "quaternion_wxyz": matrix_to_quaternion(s.target_pose[:3, :3])},
             "camera": {"world_from_camera": s.world_from_camera.tolist()}}
    g = Step.from_dict(stage)
    for other in (e, g):
        assert np.allclose(other.stage.world_to_ecef, s.stage.world_to_ecef, atol=1e-6)
        assert np.allclose(other.target_pose, s.target_pose, atol=1e-9)
        assert np.allclose(other.world_from_camera, s.world_from_camera, atol=1e-6)


def test_steps_are_read_one_after_the_other_until_quit(tmp_path):
    steps = list(demo_steps(seconds=1.0, fps=3.0))
    path = tmp_path / "steps.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in steps[:2]) + '{"op": "quit"}\n'
                    + json.dumps(steps[2]) + "\n", encoding="utf-8")
    read = list(read_steps(path))
    assert [s.name for s in read] == ["frame0000", "frame0001"]
    assert np.allclose(read[1].world_from_camera, Step.from_dict(steps[1]).world_from_camera)
