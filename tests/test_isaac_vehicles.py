"""Several vehicles in examples/isaac_render_target.py, without Isaac Sim nor USD (NumPy alone,
run by the CI): examples/isaac_vehicles.py's models, records, the formation's projected box and
the frame-lag test on it, the error answered to a simulation, and the example itself run by this
Python on wrong inputs (it fails before Isaac Sim is needed). The scene in USD is checked by
tests/test_isaac_usd.py (pxr, no renderer)."""

import ast
import importlib.util
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.client import EngineSession
from orbital_worlds.stage import look_at_gl
from orbital_worlds.steps import REPLY, ObjectRoster, Step, crossing_steps, demo_steps

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "isaac_render_target.py"
MODULE = ROOT / "examples" / "isaac_vehicles.py"
# the built-in satellite: (size, centre) of its boxes, metres
BOXES = [((1.2, 1.2, 1.6), (0, 0, 0)), ((3.0, 0.04, 1.0), (-2.2, 0, 0)),
         ((3.0, 0.04, 1.0), (2.2, 0, 0)), ((0.5, 0.5, 0.1), (0, 0, 0.9))]  # fmt: skip
W, H, HFOV = 640, 360, 50.0


@pytest.fixture(scope="module")
def iv():
    spec = importlib.util.spec_from_file_location("isaac_vehicles", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def steps_of(dicts):
    return [Step.from_dict(d, i) for i, d in enumerate(dicts)]


def corners_of(boxes=BOXES):
    """The corners (N x 4) of boxes given as (size, centre), as shape_corners gives them."""
    out = []
    for size, centre in boxes:
        lo, hi = np.subtract(centre, np.divide(size, 2)), np.add(centre, np.divide(size, 2))
        out += [[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])]  # fmt: skip
    return np.array(out)


def pinhole(width=W, height=H, hfov=HFOV):
    fx = width / (2 * math.tan(math.radians(hfov) / 2))
    return np.array([[fx, 0.0, width / 2], [0.0, fx, height / 2], [0.0, 0.0, 1.0]])


def old_projected_box(K, width, height, world_from_camera, target_pose, corners):
    """The example's projected box before the formation (the target's alone), as it was."""
    p = (np.linalg.inv(world_from_camera) @ np.asarray(target_pose, float) @ corners.T)[:3]
    if (p[2] > -1e-3).any():
        return None
    u = K[0, 2] + K[0, 0] * p[0] / -p[2]
    v = K[1, 2] - K[1, 1] * p[1] / -p[2]
    return np.clip([u.min(), v.min(), u.max(), v.max()], 0, [width, height, width, height])


def old_lagging(box, own, prev, last_box):
    """The example's lag test before the formation, as it was (own, prev: projected boxes)."""
    if last_box is None or box == (0, 0, 0, 0) or last_box == (0, 0, 0, 0):
        return False
    if own is None or prev is None or np.abs(own - prev).max() <= 4:
        return False
    stayed = np.abs(np.subtract(box, last_box)).max()
    moved = np.abs(np.subtract(box, np.add(last_box, own - prev))).max()
    return bool(stayed < moved)


def test_the_module_needs_no_usd_nor_isaac():
    code = (f"import sys; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'examples')!r}]; "
            "import isaac_vehicles; "
            "print(sorted(m for m in ('pxr', 'isaacsim', 'omni', 'carb') if m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=120, encoding="utf-8")  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_prim_names_are_valid_and_unique(iv):
    ids = ["deputy-01", "deputy.01", "3rd", "ñandú", "a b", "deputy_01"]
    names = [iv.prim_name(oid, k) for k, oid in enumerate(ids)]
    assert len(set(names)) == len(names)
    for n in names:
        assert n[0].isalpha() and all(c.isascii() and (c.isalnum() or c == "_") for c in n), n


def test_models_and_shared_prototypes(iv, tmp_path):
    usd = tmp_path / "sat.usda"
    usd.write_text("#usda 1.0\n", encoding="utf-8")
    other = tmp_path / "other.usdc"
    other.write_bytes(b"PXR-USDC")  # (what is inside: check_usd, tests/test_isaac_usd.py)
    d = dict(next(iter(crossing_steps(2, seconds=0.2, fps=10))))
    base = d["objects"][0]
    d["objects"] = [{**base, "id": "a"},  # null: the target's model
                    {**base, "id": "b", "asset": "builtin"},
                    {**base, "id": "c", "asset": "sat.usda"},  # relative: from cwd
                    {**base, "id": "d", "asset": str(usd)},
                    {**base, "id": "e", "asset": str(other)}]  # fmt: skip
    roster = ObjectRoster(Step.from_dict(d))
    plan = iv.object_plan(roster, cwd=tmp_path)
    assert [e["id"] for e in plan] == ["a", "b", "c", "d", "e"]
    assert [e["model"] for e in plan[:2]] == ["builtin", "builtin"]
    assert plan[2]["model"] == plan[3]["model"] == usd.resolve().as_posix()
    # one prototype per model, shared by its copies
    assert [e["prototype"] for e in plan] == [iv.BUILTIN_PROTOTYPE, iv.BUILTIN_PROTOTYPE,
                                              "/Prototypes/File0001", "/Prototypes/File0001",
                                              "/Prototypes/File0002"]  # fmt: skip
    assert iv.prototypes(plan) == {"builtin": ["a", "b"], usd.resolve().as_posix(): ["c", "d"],
                                   other.resolve().as_posix(): ["e"]}  # fmt: skip
    assert len({e["path"] for e in plan}) == 5
    assert all(e["path"].startswith(iv.OBJECTS_PATH + "/") for e in plan)
    # with --target-usd, null is the target's file (the prototype of that file's copies)
    with_target = iv.object_plan(roster, target_usd=str(usd), cwd=tmp_path)
    assert with_target[0]["model"] == usd.resolve().as_posix()
    assert with_target[0]["prototype"] == with_target[2]["prototype"]
    assert with_target[1]["model"] == "builtin"


@pytest.mark.parametrize("asset, error", [("deputy.obj", "convert it to USD"),
                                          ("model.xml", "a USD file"),
                                          ("missing.usd", "no such file"),
                                          ("empty.usda", "an empty file"),
                                          ("folder.usd", "no such file")])  # fmt: skip
def test_assets_isaac_cannot_draw_are_refused(iv, tmp_path, asset, error):
    (tmp_path / "model.xml").write_text("<mujoco/>", encoding="utf-8")
    (tmp_path / "deputy.obj").write_text("v 0 0 0\n", encoding="utf-8")
    (tmp_path / "empty.usda").write_bytes(b"")
    (tmp_path / "folder.usd").mkdir()
    with pytest.raises(ValueError, match=error):
        iv.model_key(asset, cwd=tmp_path)


URIS = ["omniverse://localhost/Projects/sat.usd", "omniverse://nucleus.example.invalid/a/b",
        "https://example.invalid/models/sat.usdz?version=2", "http://example.invalid/x.usda",
        "file:///nowhere/sat.usd"]  # fmt: skip


@pytest.mark.parametrize("uri", URIS)
def test_a_uri_is_kept_as_written_and_not_read_before_kit(iv, tmp_path, monkeypatch, uri):
    """As --target-usd took them before: a URI is not made a local path nor opened before Kit
    starts (no network, no file: both forbidden here); USD's resolver opens it then
    (check_usd). The same URI is one model, another one another."""
    def forbidden(*args, **kwargs):
        raise AssertionError(f"read before Kit: {args!r}")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(iv.Path, "is_file", forbidden)
    monkeypatch.setattr(iv.Path, "resolve", forbidden)
    assert iv.model_key(uri, cwd=tmp_path / "nowhere") == uri
    assert iv.model_key(None, target_usd=uri, cwd=tmp_path / "nowhere") == uri
    d = dict(next(iter(crossing_steps(2, seconds=0.2, fps=10))))
    base = d["objects"][0]
    other = "omniverse://localhost/Projects/other.usd"
    d["objects"] = [{**base, "id": "a"}, {**base, "id": "b", "asset": uri},
                    {**base, "id": "c", "asset": other}]  # fmt: skip
    plan = iv.object_plan(ObjectRoster(Step.from_dict(d)), target_usd=uri, cwd=tmp_path)
    assert [e["model"] for e in plan] == [uri, uri, other]
    assert plan[0]["prototype"] == plan[1]["prototype"] != plan[2]["prototype"]


@pytest.mark.parametrize("path", ["C:/nowhere/sat.usd", "C:\\nowhere\\sat.usd", "c:sat.usd",
                                  "nowhere/sat.usd", "./sat.usd"])  # fmt: skip
def test_a_windows_drive_or_a_relative_path_is_still_checked_here(iv, tmp_path, path):
    """Not URIs: still local paths, refused before Kit when missing."""
    assert not iv.URI.match(path)
    with pytest.raises(ValueError, match="no such file"):
        iv.model_key(path, cwd=tmp_path)


def crossing_with_a_late_vehicle():
    """crossing_steps(2) (5 steps; the deputy on the line of sight at step 2) and a third
    vehicle beside the target, declared inactive at step 0, active at steps 1 and 3, left out
    at step 4."""
    out = []
    for i, d in enumerate(crossing_steps(2, seconds=1.0, fps=5)):
        d = dict(d)
        side = {"id": "side", "frame": "stage", "position": [0.0, -12.0, 0.0],
                "asset": "builtin"}  # fmt: skip
        if i in (0, 2):
            side["active"] = False
        if i != 4:
            d["objects"] = [*d["objects"], side]
        out.append(d)
    return out


def test_a_single_vehicle_run_records_what_it_did(iv):
    roster = ObjectRoster(steps_of(demo_steps(seconds=0.2, fps=10))[0])
    assert len(roster) == 0 and iv.object_plan(roster) == []
    assert iv.run_objects(roster, []) == {}  # run.json as before
    assert iv.frame_objects([], []) == {}  # its frames' entries as before


def test_activation_and_metadata(iv):
    steps = steps_of(crossing_with_a_late_vehicle())
    roster = ObjectRoster(steps[0])
    plan = iv.object_plan(roster)
    extra = iv.run_objects(roster, plan)
    assert extra["objects"] == [{"id": "deputy-01", "asset": None, "model": "builtin"},
                                {"id": "side", "asset": "builtin", "model": "builtin"}]
    assert extra["prototypes"] == {"builtin": ["deputy-01", "side"]}  # one model, one prototype
    json.dumps(extra)
    expected = [["deputy-01"], ["deputy-01", "side"], ["deputy-01"], ["deputy-01", "side"],
                ["deputy-01"]]  # fmt: skip
    for step, active in zip(steps, expected, strict=True):
        poses = roster.poses(step)
        assert iv.active_ids(roster.ids, poses) == active
        fields = iv.frame_objects(roster.ids, poses)
        json.dumps(fields)
        assert [o["active"] for o in fields["objects"]] == [oid in active for oid in roster.ids]
        assert all(("pose" in o) == o["active"] for o in fields["objects"])
        for o, pose in zip(fields["objects"], poses, strict=True):
            if pose is not None:  # each vehicle at its own pose
                assert np.array_equal(np.array(o["pose"]), pose)
    assert iv.frame_objects(roster.ids, roster.poses(steps[2]))["formation_radius_m"] == \
        pytest.approx(np.hypot(18, 3.2))
    assert iv.frame_objects(roster.ids, roster.poses(steps[1]))["formation_radius_m"] == \
        pytest.approx(max(12.0, float(np.linalg.norm(roster.poses(steps[1])[0][:3, 3]))))


def test_one_vehicle_s_box_is_the_box_of_before(iv):
    """Without companions the formation's projected box and the lag test are those of
    before, on random cameras and poses (in front, partly out of the frame, behind)."""
    rng = np.random.default_rng(7)
    K, corners = pinhole(), corners_of()
    told = 0
    for _ in range(400):
        eye = rng.normal(size=3) * rng.uniform(4, 40)
        cam = look_at_gl(eye, rng.normal(size=3) * 3)
        pose = np.eye(4)
        pose[:3, 3] = rng.normal(size=3) * 4
        old = old_projected_box(K, W, H, cam, pose, corners)
        new = iv.formation_box(K, W, H, cam, [(pose, corners)])
        if old is None or new is None:
            assert new is None or old is None
            continue
        if old[2] > old[0] and old[3] > old[1]:  # in the frame: the same box
            told += 1
            assert np.array_equal(old, new)
    assert told > 100
    for _ in range(400):
        last, box = tuple(rng.integers(0, 400, 4)), tuple(rng.integers(0, 400, 4))
        own, prev = rng.uniform(0, 400, 4), rng.uniform(0, 400, 4)
        if rng.random() < 0.2:
            prev = own + rng.uniform(-4, 4, 4)
        assert iv.frame_lags(box, last, own, prev) == old_lagging(box, own, prev, last)
    assert iv.frame_lags((1, 2, 3, 4), None, np.zeros(4), np.ones(4)) is False


def test_the_formation_s_box(iv):
    K, corners = pinhole(), corners_of()
    cam = look_at_gl((-45.0, 0.0, 8.0), (0.0, 0.0, 0.0))
    target = np.eye(4)
    alone = iv.formation_box(K, W, H, cam, [(target, corners)])
    side = np.eye(4)
    side[:3, 3] = (0.0, 10.0, 0.0)  # beside the target, in view
    both = iv.formation_box(K, W, H, cam, [(target, corners), (side, corners)])
    one = iv.formation_box(K, W, H, cam, [(side, corners)])
    assert np.allclose(both, [min(alone[0], one[0]), min(alone[1], one[1]),
                              max(alone[2], one[2]), max(alone[3], one[3])])  # fmt: skip
    assert both[0] < alone[0]  # (stage +Y is the image's left here)
    # wholly out of the frame (far to the side) or wholly behind the camera: adds nothing
    out = np.eye(4)
    out[:3, 3] = (0.0, 200.0, 0.0)
    behind = np.eye(4)
    behind[:3, 3] = (-80.0, 0.0, 8.0)
    assert np.array_equal(iv.formation_box(K, W, H, cam, [(target, corners), (out, corners),
                                                          (behind, corners)]), alone)
    # across the camera's plane: it cannot be told
    across = np.eye(4)
    across[:3, 3] = (-45.0, 0.0, 8.0)
    assert iv.formation_box(K, W, H, cam, [(target, corners), (across, corners)]) is None
    # nothing in view
    assert iv.formation_box(K, W, H, cam, [(out, corners)]) is None


def test_the_formation_s_box_finds_lags_the_target_s_misses_or_invents(iv):
    """The alpha box covers every vehicle drawn. On a crossing (the camera still, the target
    tumbling, a deputy and a late vehicle moving), with each frame's alpha box the formation's
    projected box (a current frame) or the last step's (a stale one): the formation's test
    finds every stale frame and no current frame lagging; the target's alone misses stale
    frames (its own box barely moves) and finds current frames lagging (false lags)."""
    K, corners = pinhole(), corners_of()
    steps = steps_of(crossing_with_a_late_vehicle())
    roster = ObjectRoster(steps[0])

    def formation(step, poses):
        shapes = [(step.target_pose, corners)] + [(p, corners) for p in poses if p is not None]
        return iv.formation_box(K, W, H, step.world_from_camera, shapes)

    def target_only(step):
        return iv.formation_box(K, W, H, step.world_from_camera, [(step.target_pose, corners)])

    boxes = [formation(s, roster.poses(s)) for s in steps]
    assert all(b is not None for b in boxes)
    alpha = [tuple(int(round(v)) for v in b) for b in boxes]
    for i in range(1, len(steps)):
        own, prev = boxes[i], boxes[i - 1]
        assert np.abs(own - prev).max() > 4  # the formation moves: a lag can be told
        assert not iv.frame_lags(alpha[i], alpha[i - 1], own, prev)  # current
        assert iv.frame_lags(alpha[i - 1], alpha[i - 1], own, prev)  # stale
    # the target's own projected box: it barely moves (the camera is still), so a stale frame
    # goes unseen; and a synthetic case where it invents one
    t = [target_only(s) for s in steps]
    assert any(not iv.frame_lags(alpha[i - 1], alpha[i - 1], t[i], t[i - 1])
               for i in range(1, len(steps)))  # fmt: skip
    last, now = (100, 100, 200, 160), (70, 100, 220, 160)  # deputy left -30, target right +20
    own_t, prev_t = np.array([150, 100, 220, 160.0]), np.array([130, 100, 200, 160.0])
    assert iv.frame_lags(now, last, own_t, prev_t)  # the target's alone: a false lag
    assert not iv.frame_lags(now, last, np.array(now, float), np.array(last, float))


# --- the error answered: isaac_vehicles.ErrorAnswer, in a process of its own ----------------

ERROR_DRIVER = textwrap.dedent('''
    import io, os, sys
    sys.path[:0] = [ROOT, EXAMPLES]
    import isaac_vehicles

    class App:
        def __init__(self, takes_code):
            self.takes_code = takes_code
        def close(self, exit_code=None, **kw):
            print("app.close", exit_code, flush=True)
            if not self.takes_code:
                raise TypeError("close() got an unexpected keyword argument 'exit_code'")
            os._exit(exit_code)

    replies = io.TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8",
                               line_buffering=True)
    errors = isaac_vehicles.ErrorAnswer(replies).install()
    errors.app = None if MODE == "none" else App(MODE == "code")
    errors.closers += [lambda: print("closed server", flush=True),
                       lambda: 1 / 0,
                       lambda: print("closed writer", flush=True)]
    errors.name = "frame0003"
    raise ValueError("step frame0003: object 'intruder' was not in the first step")
''')


@pytest.mark.parametrize("mode", ["code", "old", "none"])
def test_an_uncaught_error_is_answered_and_ends_with_1(tmp_path, mode):
    script = tmp_path / "driver.py"
    script.write_text(f"ROOT, EXAMPLES, MODE = {str(ROOT)!r}, {str(ROOT / 'examples')!r}, "
                      f"{mode!r}\n" + ERROR_DRIVER, encoding="utf-8")  # fmt: skip
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          timeout=120, encoding="utf-8")  # fmt: skip
    assert done.returncode == 1, done.stderr
    lines = done.stdout.splitlines()
    replies = [json.loads(x[len(REPLY):]) for x in lines if x.startswith(REPLY)]
    assert replies == [{"error": "ValueError: step frame0003: object 'intruder' was not in the "
                                 "first step", "name": "frame0003"}]  # fmt: skip
    # every closer, in reverse order, even after one fails; then Kit
    assert [x for x in lines if x.startswith("closed")] == ["closed writer", "closed server"]
    assert "ZeroDivisionError" in done.stderr and "Traceback" in done.stderr
    assert (("app.close 1" in lines) == (mode != "none"))


# --- the example run by this Python: it fails on a wrong input before Isaac Sim is needed -----

def run_example(tmp_path, *argv):
    done = subprocess.run([sys.executable, str(EXAMPLE), "--output", str(tmp_path / "run"),
                           *argv], capture_output=True, text=True, timeout=120, cwd=ROOT,
                          encoding="utf-8")  # fmt: skip
    replies = [json.loads(x[len(REPLY):]) for x in done.stdout.splitlines()
               if x.startswith(REPLY)]  # fmt: skip
    return done, replies


def test_a_wrong_first_step_is_answered_before_kit(tmp_path):
    d = dict(next(iter(crossing_steps(2, seconds=0.2, fps=10))))
    steps = tmp_path / "steps.jsonl"
    for asset, error in (("deputy.obj", "convert it to USD"),
                         (str(tmp_path / "missing.usd"), "no such file")):  # fmt: skip
        d["objects"] = [{**d["objects"][0], "asset": asset}]
        steps.write_text(json.dumps(d) + "\n", encoding="utf-8")
        done, replies = run_example(tmp_path, "--steps", str(steps))
        assert done.returncode == 1, done.stderr
        assert len(replies) == 1 and error in replies[0]["error"], replies
        assert "Traceback" in done.stderr and "isaacsim" not in done.stderr
    for text, error in (("", "no steps"), ("{not json\n", "JSONDecodeError")):
        steps.write_text(text, encoding="utf-8")
        done, replies = run_example(tmp_path, "--steps", str(steps))
        assert done.returncode == 1 and error in replies[0]["error"], (text, replies)
    done, replies = run_example(tmp_path, "--target-usd", str(tmp_path / "missing.usd"))
    assert done.returncode == 1 and "no such file" in replies[0]["error"]


@pytest.mark.parametrize("uri", ["omniverse://localhost/Projects/sat.usd",
                                 "https://example.invalid/models/sat.usd"])  # fmt: skip
def test_a_target_usd_uri_passes_the_checks_before_kit(tmp_path, uri):
    """--target-usd omniverse://... or https://... (and an object naming it) is accepted
    before Kit as before the objects: run by this Python, without Isaac Sim, the example gets
    as far as importing isaacsim (the error answered is that import's, not the URI's), having
    opened nothing (no network: the URI is only opened by USD's resolver under Kit)."""
    d = dict(next(iter(crossing_steps(2, seconds=0.2, fps=10))))
    d["objects"] = [{**d["objects"][0], "asset": uri}]
    steps = tmp_path / "steps.jsonl"
    steps.write_text(json.dumps(d) + "\n", encoding="utf-8")
    for argv in (["--target-usd", uri], ["--target-usd", uri, "--steps", str(steps)]):
        done, replies = run_example(tmp_path, *argv)
        assert done.returncode == 1, done.stderr
        assert len(replies) == 1 and "isaacsim" in replies[0]["error"], replies
        assert "no such file" not in done.stderr and "convert it to USD" not in done.stderr
    assert not (tmp_path / "run").exists()  # nothing written: Kit never started


def test_engine_session_raises_the_answered_error(tmp_path):
    """A simulation driving the example through EngineSession gets the error as an exception
    (not a hang, not a closed pipe) and the process's exit code 1."""
    d = dict(next(iter(crossing_steps(2, seconds=0.2, fps=10))))
    d["objects"] = [{**d["objects"][0], "asset": "deputy.obj"}]
    session = EngineSession([sys.executable, str(EXAMPLE), "--output", str(tmp_path / "run"),
                             "--steps", "-"])  # fmt: skip
    with pytest.raises(RuntimeError, match=r"the engine: ValueError: asset 'deputy.obj'"):
        session.render(d)
    assert session.close(timeout=60) == 1


def test_the_companions_are_hidden_until_the_steps(iv):
    """In the example the vehicles are made hidden (build_vehicles) before the calibrations
    and the frame-latency tests, and posed (pose_vehicles) only in the steps' loop: the
    calibrations and the latency tests see the target alone."""
    tree = ast.parse(EXAMPLE.read_text(encoding="utf-8"))
    loop = next(n for n in tree.body if isinstance(n, ast.For)
                and isinstance(n.iter, ast.Name) and n.iter.id == "steps")  # fmt: skip
    in_loop = {id(n) for n in ast.walk(loop)}

    def calls(name):
        return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == name]  # fmt: skip

    built = calls("build_vehicles")
    assert len(built) == 1 and id(built[0]) not in in_loop
    posed = calls("pose_vehicles")
    assert posed and all(id(n) in in_loop for n in posed)
    for name in ("frame_latency", "stale_frame_test", "panel_radiance"):
        for n in calls(name):
            assert id(n) not in in_loop and n.lineno > built[0].lineno, name
