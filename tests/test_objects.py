"""Several vehicles in one step (orbital_worlds.steps: "objects"), with NumPy alone."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds import steps as steps_module
from orbital_worlds.frames import eci_to_ecef
from orbital_worlds.steps import (
    MAX_OBJECTS,
    OBJECT_FRAMES,
    ObjectRoster,
    Step,
    crossing_lanes,
    crossing_steps,
    demo_steps,
    matrix_to_quaternion,
    object_dict,
    quaternion_to_matrix,
    read_steps,
)


def a_pose(rng):
    q = rng.normal(size=4)
    pose = np.eye(4)
    pose[:3, :3] = quaternion_to_matrix(q / np.linalg.norm(q))
    pose[:3, 3] = rng.uniform(-80, 80, 3)
    return pose


def test_a_step_without_objects_is_what_it_was():
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    s = Step.from_dict(d)
    assert s.objects == ()
    t = Step.from_dict({**d, "objects": []})
    assert t.objects == ()
    assert np.array_equal(s.target_pose, t.target_pose)
    assert np.array_equal(s.world_from_camera, t.world_from_camera)


@pytest.mark.parametrize("step_frame", ["eci", "ecef", "stage"])
def test_an_object_in_any_frame_comes_back_at_the_same_pose_in_the_stage(step_frame):
    """object_dict then Step.from_dict: the pose given in the stage, from every frame, whatever
    frame the step itself uses for the target and the camera."""
    d = list(demo_steps(seconds=1.0, fps=4.0))[2]
    s = Step.from_dict(d)
    if step_frame != "eci":  # the same step written in another frame (as test_steps does)
        m = eci_to_ecef(s.when)
        if step_frame == "ecef":
            def rot(q):
                return matrix_to_quaternion(m @ quaternion_to_matrix(q))

            d = {"utc": d["utc"], "frame": "ecef",
                 "target": {"position": (m @ d["target"]["position"]).tolist(),
                            "velocity": (m @ d["target"]["velocity"]).tolist(),
                            "quaternion_wxyz": rot(d["target"]["quaternion_wxyz"])},
                 "camera": {"position": (m @ d["camera"]["position"]).tolist(),
                            "quaternion_wxyz": rot(d["camera"]["quaternion_wxyz"])}}
        else:
            d = {"utc": d["utc"], "frame": "stage", "target_frame": "eci",
                 "target": {"position": d["target"]["position"],
                            "velocity": d["target"]["velocity"],
                            "quaternion_wxyz": matrix_to_quaternion(s.target_pose[:3, :3])},
                 "camera": {"world_from_camera": s.world_from_camera.tolist()}}
    rng = np.random.default_rng(7)
    poses = {f"v{k}": a_pose(rng) for k in range(8)}
    entries = [object_dict(oid, pose, OBJECT_FRAMES[k % 4], s)
               for k, (oid, pose) in enumerate(poses.items())]
    step = Step.from_dict(json.loads(json.dumps({**d, "objects": entries})))  # as sent
    assert np.allclose(step.stage.world_to_ecef, s.stage.world_to_ecef, atol=1e-6)
    assert [o.id for o in step.objects] == list(poses)
    for o in step.objects:
        assert np.allclose(o.pose[:3, :3], poses[o.id][:3, :3], atol=1e-9)
        # absolute ECI/ECEF positions are ~7e6 m: a few micrometres of float64
        assert np.allclose(o.pose[:3, 3], poses[o.id][:3, 3], atol=1e-5), o.frame
        assert o.active and o.asset is None


def test_the_target_frame_follows_the_targets_attitude():
    d = list(demo_steps(seconds=2.0, fps=2.0))[3]  # tumbling: not the stage's axes
    s = Step.from_dict(d)
    assert not np.allclose(s.target_pose[:3, :3], np.eye(3), atol=1e-3)
    docked = {"id": "docked", "frame": "target", "position": [0, 0, 3.0]}  # 3 m along body +Z
    o = Step.from_dict({**d, "objects": [docked]}).objects[0]
    assert np.allclose(o.pose[:3, 3], 3.0 * s.target_pose[:3, 2], atol=1e-12)
    assert np.allclose(o.pose[:3, :3], s.target_pose[:3, :3], atol=1e-12)


def test_an_eci_object_at_the_targets_position_is_at_the_stage_origin():
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    o = Step.from_dict({**d, "objects": [{"id": "twin", "frame": "eci",
                                          "position": d["target"]["position"],
                                          "quaternion_wxyz": d["target"]["quaternion_wxyz"]}]})
    s = Step.from_dict(d)
    assert np.allclose(o.objects[0].pose[:3, 3], 0, atol=1e-6)
    assert np.allclose(o.objects[0].pose[:3, :3], s.target_pose[:3, :3], atol=1e-9)


@pytest.mark.parametrize("objects, message", [
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1]}] * 2, "given twice"),
    ([{"id": "target", "frame": "stage", "position": [0, 0, 1]}], "target's own id"),
    ([{"id": "", "frame": "stage", "position": [0, 0, 1]}], "non-blank string"),
    ([{"id": "   ", "frame": "stage", "position": [0, 0, 1]}], "non-blank string"),
    ([{"id": "\t\n", "frame": "stage", "position": [0, 0, 1]}], "non-blank string"),
    ([{"id": 3, "frame": "stage", "position": [0, 0, 1]}], "non-blank string"),
    ([{"id": None, "frame": "stage", "position": [0, 0, 1]}], "non-blank string"),
    ([{"id": "a", "position": [0, 0, 1]}], '"frame" must be'),
    ([{"id": "a", "frame": "lvlh", "position": [0, 0, 1]}], '"frame" must be'),
    ([{"id": "a", "frame": "stage"}], "position"),
    ([{"id": "a", "frame": "stage", "position": [0, 1]}], "position"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, float("nan")]}], "position"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, float("inf")]}], "position"),
    ([{"id": "a", "frame": "stage", "position": [True, 0, 1]}], "position"),  # a bool
    ([{"id": "a", "frame": "stage", "position": [0, False, 1]}], "position"),
    ([{"id": "a", "frame": "stage", "position": ["1.5", 0, 1]}], "position"),  # a string
    ([{"id": "a", "frame": "stage", "position": [0, 0, "nan"]}], "position"),
    ([{"id": "a", "frame": "stage", "position": "123"}], "position"),  # 3 characters
    ([{"id": "a", "frame": "stage", "position": [[0, 0, 1]]}], "position"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, None]}], "position"),
    ([{"id": "a", "frame": "stage", "position": {"x": 0, "y": 0, "z": 1}}], "position"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 10**400]}], "position"),  # > float64
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "quaternion_wxyz": [True, 0, 0, 0]}],
     "quaternion"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "quaternion_wxyz": ["1", 0, 0, 0]}],
     "quaternion"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "quaternion_wxyz": [1, 0, 0]}],
     "quaternion"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1],
       "quaternion_wxyz": [1e200, 1e200, 0, 0]}], "norm is not finite"),  # finite, |q| = inf
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1],
       "quaternion_wxyz": [1.5e308, -1.5e308, 1.5e308, 0]}], "norm is not finite"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "quaternion_wxyz": [0, 0, 0, 0]}],
     "zero quaternion"),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "active": "yes"}], '"active"'),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "asset": 5}], '"asset"'),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "asset": ""}], '"asset"'),
    ([{"id": "a", "frame": "stage", "position": [0, 0, 1], "asset": False}], '"asset"'),
    ([{"id": "a", "frame": "stage", "active": False}], "position"),  # inactive: still required
    ({"id": "a"}, "is a list"),
    ({}, "is a list"),  # falsy, but not a list: not "no objects"
    (0, "is a list"),
    (False, "is a list"),
    ("", "is a list"),
])  # fmt: skip
def test_malformed_objects_are_refused(objects, message):
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    with pytest.raises(ValueError, match=message):
        Step.from_dict({**d, "objects": objects})


def test_real_numbers_in_any_numeric_form_are_taken():
    """Integers, floats and NumPy numbers (or a numeric NumPy vector) are real numbers; a large
    but finite quaternion is normalised (its norm is finite)."""
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    forms = [
        {"position": [1, 2, 3], "quaternion_wxyz": [2, 0, 0, 0]},
        {"position": [1.0, 2.0, 3.0], "quaternion_wxyz": [1e150, 0, 0, 0]},
        {"position": (np.int64(1), np.float32(2), 3), "quaternion_wxyz": (1, 0, 0, 0)},
        {"position": np.array([1, 2, 3], np.int32), "quaternion_wxyz": np.array([0.5, 0, 0, 0])},
        {"position": [1, 2, 3], "quaternion_wxyz": [1e-6, 0, 0, 0]},
    ]
    for k, form in enumerate(forms):
        o = Step.from_dict({**d, "objects": [{"id": "a", "frame": "stage", **form}]}).objects[0]
        assert np.array_equal(o.pose[:3, 3], [1.0, 2.0, 3.0]), k
        assert np.allclose(o.pose[:3, :3], np.eye(3), atol=1e-15), k
    for bad in (np.array([True, False, True]), np.array(["1", "2", "3"]), np.zeros((1, 3))):
        with pytest.raises(ValueError, match="position"):
            Step.from_dict({**d, "objects": [{"id": "a", "frame": "stage", "position": bad}]})


def test_an_id_with_spaces_around_letters_is_its_own_id():
    """Only blank ids are refused: " a" is a valid id, not the same as "a"."""
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    s = Step.from_dict({**d, "objects": [{"id": i, "frame": "stage", "position": [0, 0, 1]}
                                         for i in ("a", " a", "a b")]})  # fmt: skip
    assert [o.id for o in s.objects] == ["a", " a", "a b"]


def test_steps_without_objects_keep_their_lenient_reading():
    """The new checks are for "objects" alone: a step's target and camera are read as before
    (here with integers and a quaternion that is not unit, which the base accepted)."""
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    loose = {**d, "target": {**d["target"],
                             "quaternion_wxyz": [2 * x for x in d["target"]["quaternion_wxyz"]]},
             "camera": {**d["camera"], "position": [round(x) for x in d["camera"]["position"]]}}
    s = Step.from_dict(loose)
    assert s.objects == ()
    assert np.allclose(s.target_pose, Step.from_dict(d).target_pose, atol=1e-6)


def test_null_objects_are_none():
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    assert Step.from_dict({**d, "objects": None}).objects == ()


def test_the_roster_numbers_at_most_the_uint16_labels(monkeypatch):
    assert np.iinfo(np.uint16).max == MAX_OBJECTS + 1  # the target 1, the objects up to 65535
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))
    three = Step.from_dict({**d, "objects": [
        {"id": f"v{k}", "frame": "stage", "position": [k, 0, 0]} for k in range(3)]})
    monkeypatch.setattr(steps_module, "MAX_OBJECTS", 3)
    assert len(ObjectRoster(three)) == 3
    monkeypatch.setattr(steps_module, "MAX_OBJECTS", 2)
    with pytest.raises(ValueError, match="uint16"):
        ObjectRoster(three)


def test_the_roster_keeps_the_first_steps_objects_and_order():
    d = next(iter(demo_steps(seconds=0.5, fps=4.0)))

    def step(*objects):
        return Step.from_dict({**d, "objects": list(objects)})

    a = {"id": "a", "frame": "stage", "position": [1, 0, 0]}
    b = {"id": "b", "frame": "stage", "position": [2, 0, 0], "active": False, "asset": "m.xml"}
    roster = ObjectRoster(step(a, b))
    assert roster.ids == ["a", "b"] and len(roster) == 2
    assert roster.labels == {"target": 1, "a": 2, "b": 3}
    first = roster.poses(step(a, b))
    assert first[0][0, 3] == 1 and first[1] is None  # b inactive
    later = roster.poses(step({**b, "active": True}))  # a left out: inactive there
    assert later[0] is None and later[1][0, 3] == 2
    reversed_ = roster.poses(step({**b, "active": True}, a))  # the order a step lists them in
    assert reversed_[0][0, 3] == 1 and reversed_[1][0, 3] == 2
    with pytest.raises(ValueError, match="not in the first step"):
        roster.poses(step({"id": "c", "frame": "stage", "position": [0, 0, 0]}))
    with pytest.raises(ValueError, match="changes its asset"):
        roster.poses(step({**a, "asset": "other.obj"}))
    assert len(ObjectRoster(Step.from_dict(d))) == 0


def test_crossing_steps_line_every_vehicle_up_on_the_target_at_the_middle():
    for count in (1, 2, 8, 32):
        raw = list(crossing_steps(count, seconds=1.0, fps=4.0))  # 4 steps: u = 0, 1/3, 2/3, 1
        steps = [Step.from_dict(json.loads(json.dumps(d)), i) for i, d in enumerate(raw)]
        assert all(len(s.objects) == count - 1 for s in steps)
        if count == 1:
            assert all("objects" not in d for d in raw)
            continue
        assert [o.frame for o in steps[0].objects[:4]] == list(OBJECT_FRAMES[: count - 1])
        cam = steps[0].world_from_camera
        eye = cam[:3, 3]
        for s in steps:
            assert np.allclose(s.world_from_camera, cam)  # the camera stays still
        ys = np.array([[o.pose[1, 3] for o in s.objects] for s in steps])
        assert np.allclose(ys[0], -ys[-1], atol=1e-5)  # they cross from one side to the other
        assert np.all(np.sign(ys[0][::2]) == 1) and np.all(np.sign(ys[0][1::2]) == -1)
        # on the line of sight to the target once the sideways offset is removed
        for o in steps[0].objects:
            p = o.pose[:3, 3] * [1, 0, 1]
            ray = -eye / np.linalg.norm(eye)
            off = (p - eye) - ((p - eye) @ ray) * ray
            assert np.linalg.norm(off) < 1e-5
            assert np.allclose(o.pose[:3, :3], np.eye(3), atol=1e-9)
        lanes = crossing_lanes(count, 45.0)
        assert np.all(np.diff(lanes) > 1.85)  # apart: the built-in model is 1.84 m deep
        assert np.all(np.abs(lanes) >= 4.4) and np.all(lanes > -45.0)


@pytest.mark.parametrize("count", range(1, 12))
def test_crossing_lanes_are_where_the_docstring_says(count):
    n = count - 1
    lanes = crossing_lanes(count, 45.0)
    front, back = lanes[lanes < 0], lanes[lanes > 0]
    assert len(lanes) == n and len(front) == (n + 1) // 2 and len(back) == n // 2
    if count % 2 == 0 and count > 1:
        assert len(front) == len(back) + 1  # an even count: one more in front
    if count == 2:
        assert lanes.tolist() == [-0.4 * 45.0]  # only in front, none beyond
    elif n:
        assert front.min() == pytest.approx(-0.8 * 45.0 if len(front) > 1 else -0.45 * 45.0)
        assert front.max() == pytest.approx(-0.1 * 45.0 if len(front) > 1 else -0.45 * 45.0)
        assert back.min() == pytest.approx(0.1 * 45.0 if len(back) > 1 else 0.45 * 45.0)


@pytest.mark.parametrize("seconds, steps", [(1.25, 5), (1.0, 4)])
def test_crossing_steps_line_up_on_a_step_only_with_an_odd_number_of_steps(seconds, steps):
    raw = list(crossing_steps(4, seconds=seconds, fps=4.0, half_span_m=25.0))
    assert len(raw) == steps
    ys = np.array([[o.pose[1, 3] for o in Step.from_dict(d, i).objects]
                   for i, d in enumerate(raw)])  # fmt: skip
    if steps % 2:
        assert np.allclose(ys[steps // 2], 0.0, atol=1e-6)
    else:  # the two middle steps, either side of the line of sight
        for row, sign in ((ys[steps // 2 - 1], 1), (ys[steps // 2], -1)):
            assert np.allclose(np.abs(row), 25.0 / (steps - 1), atol=1e-6)
            assert np.all(np.sign(row[::2]) == sign)


def test_crossing_steps_through_the_stream(tmp_path):
    path = tmp_path / "crossing.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in crossing_steps(3, seconds=0.5, fps=4.0)),
                    encoding="utf-8")
    read = list(read_steps(path))
    assert [o.id for o in read[0].objects] == ["deputy-01", "deputy-02"]
    roster = ObjectRoster(read[0])
    assert all(p is not None for s in read for p in roster.poses(s))


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "2"])
def test_crossing_steps_wants_at_least_one_vehicle(count):
    with pytest.raises(ValueError, match="count"):
        next(iter(crossing_steps(count, seconds=0.5, fps=4.0)))


def test_crossing_steps_takes_the_orbits_altitude():
    def radius(**kw):
        d = next(iter(crossing_steps(2, seconds=0.5, fps=4.0, **kw)))
        return np.linalg.norm(d["target"]["position"])

    assert radius(altitude_km=800.0) - radius() == pytest.approx(380e3, abs=1.0)
    assert radius(altitude_km=420.0, inclination_deg=97.0) == pytest.approx(radius(), abs=1.0)


def test_the_command_line_crossing_uses_every_option():
    """python -m orbital_worlds.steps --crossing: --altitude-km is not ignored; N >= 1."""
    root = Path(__file__).resolve().parents[1]

    def cli(*args):
        return subprocess.run([sys.executable, "-m", "orbital_worlds.steps", "--seconds", "0.2",
                               "--fps", "5", *args], capture_output=True, text=True, cwd=root,
                              timeout=120)  # fmt: skip

    low, high = cli("--crossing", "2"), cli("--crossing", "2", "--altitude-km", "800")
    assert low.returncode == 0 and high.returncode == 0, low.stderr + high.stderr
    r = [np.linalg.norm(json.loads(x.stdout.splitlines()[0])["target"]["position"])
         for x in (low, high)]  # fmt: skip
    assert r[1] - r[0] == pytest.approx(380e3, abs=1.0)
    assert "objects" in json.loads(high.stdout.splitlines()[0])
    for bad in ("0", "-2"):
        failed = cli("--crossing", bad)
        assert failed.returncode == 2 and "N >= 1" in failed.stderr
