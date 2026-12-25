"""Several vehicles in MuJoCo (examples/mujoco_render_target.py), end to end: the example run as
a subprocess by a Python that has MuJoCo (this one, or ORBITAL_WORLDS_MUJOCO_PYTHON; and an
OpenGL context: MUJOCO_GL=egl or osmesa where there is no display), small images, no Earth (no
server). Skipped without MuJoCo. Which vehicle hides which, the labels, hidden and late
vehicles, the models an object may have, the vehicles' internal names (which no ids can make
clash), the single render checked against the three-render reference with several vehicles
(--render-check), --drop-raw's box, and the options' errors."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.steps import crossing_steps, demo_steps

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "mujoco_render_target.py"


def mujoco_python():
    given = os.environ.get("ORBITAL_WORLDS_MUJOCO_PYTHON")
    if given:
        return given
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return None
    return sys.executable


PYTHON = mujoco_python()
pytestmark = pytest.mark.skipif(PYTHON is None, reason="no Python with MuJoCo (set "
                                "ORBITAL_WORLDS_MUJOCO_PYTHON)")  # fmt: skip
SIZE = ["--width", "192", "--height", "108"]


def run(output, *args, check=True):
    """The example's replies and run.json (or the failed process)."""
    done = subprocess.run([PYTHON, str(EXAMPLE), "--output", str(output), *SIZE, *args],
                          capture_output=True, text=True, timeout=600, cwd=ROOT)  # fmt: skip
    if not check:
        return done
    assert done.returncode == 0, done.stderr[-3000:]
    replies = [json.loads(line.split(" ", 1)[1]) for line in done.stdout.splitlines()
               if line.startswith("ORBITAL_WORLDS_REPLY ")]  # fmt: skip
    return replies, json.loads((Path(output) / "run.json").read_text(encoding="utf-8"))


def write_steps(path, steps):
    path.write_text("".join(json.dumps(d) + "\n" for d in steps), encoding="utf-8")
    return path


def centre(K):
    """The pixel the stage's origin (the target) projects to, for crossing_steps' camera."""
    return int(round(K[1][2] - 0.5)), int(round(K[0][2] - 0.5))


def test_the_nearer_vehicle_hides_the_target_when_they_cross(tmp_path):
    # 5 steps: u = 0, 1/4, 1/2 (the deputy on the line of sight), 3/4, 1
    replies, run_json = run(tmp_path, "--crossing", "2", "--seconds", "1", "--fps", "5", "--ids",
                            "--render-check", "--timing")  # fmt: skip
    assert run_json["labels"] == {"target": 1, "deputy-01": 2}
    assert [r["objects"] for r in replies] == [["deputy-01"]] * 5
    row, col = centre(run_json["K"])
    eye = np.array([-45.0, 0.0, 8.0])
    for i, r in enumerate(replies):
        ids = np.load(r["ids"])
        depth = np.load(r["depth"])
        rgba = np.load(r["rgba"])
        assert ids.dtype == np.uint16 and ids.shape == rgba.shape[:2]
        assert np.array_equal(rgba[..., 3] > 0, ids > 0)  # a label wherever something is
        assert np.all(np.isinf(depth[ids == 0])) and np.all(np.isfinite(depth[ids > 0]))
        # the target ~45.7 m away, the deputy ~27.4 m (each ~10 m across)
        assert np.all(depth[ids == 1] > 38) and np.all(depth[ids == 2] < 34)
        assert set(np.unique(ids)) <= {0, 1, 2}
        expected = 2 if i == 2 else 1  # crossing: the deputy in front of the target
        assert ids[row, col] == expected, (i, ids[row, col])
        assert abs(depth[row, col] - (np.linalg.norm(eye) if expected == 1 else 27.42)) < 2.0
    assert run_json["frames"][2]["formation_radius_m"] == pytest.approx(np.hypot(18, 3.2))
    assert all("ids" in r["timing"] for r in replies)  # (--timing: the labels' render too)


def test_the_order_of_the_objects_changes_nothing(tmp_path):
    """The same three vehicles, listed in the opposite order (their bodies made in the
    opposite order): the same image, each vehicle seen in the same pixels."""
    steps = list(crossing_steps(3, seconds=1.0, fps=5.0))
    backwards = [{**d, "objects": d["objects"][::-1]} for d in steps]
    a, ra = run(tmp_path / "a", "--steps", str(write_steps(tmp_path / "a.jsonl", steps)), "--ids")
    b, rb = run(tmp_path / "b", "--steps", str(write_steps(tmp_path / "b.jsonl", backwards)),
                "--ids")  # fmt: skip
    assert ra["labels"] != rb["labels"]  # numbered in each run's own first-step order
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(np.load(x["rgba"]), np.load(y["rgba"]))
        assert np.array_equal(np.load(x["depth"]), np.load(y["depth"]))
        name_a = {v: k for k, v in ra["labels"].items()}
        name_b = {v: k for k, v in rb["labels"].items()}
        ids_a, ids_b = np.load(x["ids"]), np.load(y["ids"])
        for label, name in name_a.items():
            other = {v: k for k, v in name_b.items()}[name]
            assert np.array_equal(ids_a == label, ids_b == other), name
        assert name_b  # (and nothing else: 0 in the same pixels)
        assert np.array_equal(ids_a == 0, ids_b == 0)
    # the middle step: the nearest (deputy-01, in front) hides both others at the centre
    row, col = centre(ra["K"])
    assert np.load(a[2]["ids"])[row, col] == ra["labels"]["deputy-01"]


def test_an_inactive_object_is_drawn_nowhere_and_casts_no_shadow(tmp_path):
    """A vehicle declared exactly where the target is (the same model, so the same scene's
    extent: the same near and far planes and shadow map), inactive at every step: the frames
    bit for bit those of the target alone, shadows included."""
    steps = list(demo_steps(seconds=1.0, fps=4.0))
    ghost = {"id": "ghost", "frame": "stage", "position": [0, 0, 0], "active": False}
    with_ghost = [{**d, "objects": [ghost]} for d in steps]
    alone, _ = run(tmp_path / "alone", "--steps", str(write_steps(tmp_path / "a.jsonl", steps)))
    ghosted, rj = run(tmp_path / "ghost", "--steps",
                      str(write_steps(tmp_path / "g.jsonl", with_ghost)))  # fmt: skip
    for x, y in zip(alone, ghosted, strict=True):
        assert np.array_equal(np.load(x["rgba"]), np.load(y["rgba"]))
        assert np.array_equal(np.load(x["depth"]), np.load(y["depth"]))
        assert y["objects"] == []
    assert rj["frames"][0]["objects"] == [{"id": "ghost", "active": False}]
    # the same ghost active, turned a quarter about Z inside the target: now it shows
    shown = [{**d, "objects": [{**ghost, "active": True, "quaternion_wxyz":
                                [0.7071067811865476, 0, 0, 0.7071067811865476]}]}
             for d in steps]  # fmt: skip
    seen, _ = run(tmp_path / "seen", "--steps", str(write_steps(tmp_path / "s.jsonl", shown)))
    assert not np.array_equal(np.load(seen[0]["rgba"]), np.load(alone[0]["rgba"]))


def test_ids_change_nothing_in_the_frame(tmp_path):
    """--ids adds a render of the segmentation after the frame's: the colour, alpha and depth
    are the same to the bit without it, and so is run.json's every frame but for the run's
    `objects` and `labels`."""
    a, ra = run(tmp_path / "a", "--crossing", "3", "--seconds", "0.5", "--fps", "4")
    b, rb = run(tmp_path / "b", "--crossing", "3", "--seconds", "0.5", "--fps", "4", "--ids")
    for x, y in zip(a, b, strict=True):
        assert "ids" not in x and Path(y["ids"]).is_file()
        assert np.array_equal(np.load(x["rgba"]), np.load(y["rgba"]))
        assert np.array_equal(np.load(x["depth"]), np.load(y["depth"]))
        assert x["objects"] == y["objects"] == ["deputy-01", "deputy-02"]
    assert not list((tmp_path / "a").glob("*-ids.npy"))
    assert ra["frames"] == rb["frames"] and ra["labels"] == rb["labels"]


def test_drop_raw_sends_the_box_of_every_vehicle(tmp_path):
    """--compose --drop-raw (no server here: nothing composed): no .npy, and the half floats
    of the box every vehicle covers checked against the three-render reference at every step
    (--render-check), while the vehicles cross."""
    replies, rj = run(tmp_path, "--crossing", "3", "--seconds", "1", "--fps", "5", "--compose",
                      "--drop-raw", "--render-check", "--timing")  # fmt: skip
    assert rj["raw_dropped"] is True and len(rj["frames"]) == 5
    assert not list(tmp_path.glob("*.npy"))
    for r in replies:
        assert r["rgba"] is None and r["depth"] is None and "ids" not in r
        x0, y0, x1, y1 = r["timing"]["bbox"]
        assert x1 > x0 and y1 > y0  # the vehicles are in view
        assert r["objects"] == ["deputy-01", "deputy-02"]


def test_an_object_after_a_first_step_without_any_stops_the_run(tmp_path):
    steps = list(demo_steps(seconds=0.5, fps=4.0))
    steps[1] = {**steps[1], "objects": [{"id": "late", "frame": "stage", "position": [0, 0, 20]}]}
    done = run(tmp_path, "--steps", str(write_steps(tmp_path / "s.jsonl", steps)), check=False)
    assert done.returncode != 0 and "was not in the first step" in done.stderr


@pytest.mark.parametrize("args, message", [
    (["--steps", "x.jsonl", "--crossing", "2"], "--steps or --crossing, not both"),
    (["--crossing", "0"], "N >= 1"),
    (["--ids", "--compose", "--drop-raw"], "--ids writes"),
])  # fmt: skip
def test_options_that_cannot_go_together_stop_the_run(tmp_path, args, message):
    done = run(tmp_path, *args, check=False)
    assert done.returncode == 2 and message in done.stderr, done.stderr[-1000:]


def test_mixed_models_and_a_late_vehicle(tmp_path):
    """A mesh file shared by two vehicles, the built-in model, the target's (null); one of them
    inactive at first and appearing later; an id the first step did not declare: an error."""
    cube = tmp_path / "cube.obj"
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    faces = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    cube.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in v)
                    + "".join("f " + " ".join(map(str, f)) + "\n" for f in faces),
                    encoding="utf-8")  # fmt: skip
    steps = list(crossing_steps(5, seconds=1.0, fps=5.0))  # deputies 01..04
    assets = {"deputy-01": str(cube), "deputy-02": "builtin", "deputy-03": str(cube)}
    for i, d in enumerate(steps):
        for o in d["objects"]:
            if o["id"] in assets:
                o["asset"] = assets[o["id"]]
            if o["id"] == "deputy-04" and i < 2:
                o["active"] = False
    replies, rj = run(tmp_path / "mix", "--steps", str(write_steps(tmp_path / "m.jsonl", steps)),
                      "--ids")  # fmt: skip
    assert [o["asset"] for o in rj["objects"]] == [str(cube), "builtin", str(cube), None]
    assert "deputy-04" not in replies[0]["objects"] and "deputy-04" in replies[2]["objects"]
    seen = set()
    for r in replies:
        seen |= set(np.unique(np.load(r["ids"])).tolist())
    assert seen == {0, 1, 2, 3, 4, 5}
    assert not np.any(np.load(replies[0]["ids"]) == rj["labels"]["deputy-04"])
    late = [*steps[:2], {**steps[2], "objects": [*steps[2]["objects"],
                                                 {"id": "stranger", "frame": "stage",
                                                  "position": [0, 0, 20]}]}]  # fmt: skip
    failed = run(tmp_path / "late", "--steps", str(write_steps(tmp_path / "l.jsonl", late)),
                 check=False)  # fmt: skip
    assert failed.returncode != 0 and "was not in the first step" in failed.stderr


# --- MJCF models, hidden objects, labels without objects, no supersampling ------------------

CUBE = "".join(f"v {x} {y} {z}\n" for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)) + "".join(
    "f " + " ".join(map(str, f)) + "\n"
    for f in [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)])


def mjcf(path, body="chaser", extra="", world=""):
    """An MJCF satellite: a body named like the scene's own camera body ("chaser"), a mesh named
    like the scene's first mesh file ("asset"), a site (group 0: drawn by default) and a light
    of its own, shining down on what is below it."""
    (path.parent / "cube.obj").write_text(CUBE, encoding="utf-8")
    path.write_text(f"""<mujoco>
  <asset><mesh name="asset" file="cube.obj" scale="0.3 0.3 0.3"/></asset>
  <worldbody>{world}
    <body name="{body}">
      <geom type="mesh" mesh="asset" rgba="0.9 0.2 0.2 1"/>
      <site name="beacon" type="sphere" size="0.25" pos="0 0 0.45" rgba="0.2 0.9 0.2 1"/>
      <light name="lamp" type="directional" dir="0 0 -1" diffuse="0.6 0.6 0.6"
             castshadow="false"/>{extra}
    </body>
  </worldbody>
</mujoco>
""", encoding="utf-8")
    return path


def test_an_mjcf_target_keeps_its_prefix_beside_an_object_mesh_file(tmp_path):
    """The target's MJCF attached under "asset/" as before: its body "chaser" and its mesh
    "asset" do not clash with the scene's camera body nor with an object's mesh file (named
    "asset" too); its site and light do not change the calibration (the panel alone, in the
    Sun's light alone)."""
    model = mjcf(tmp_path / "target.xml")
    cube = tmp_path / "box.obj"
    cube.write_text(CUBE, encoding="utf-8")
    steps = [{**d, "objects": [{"id": "deputy", "frame": "stage", "position": [-6, 0, 0],
                                "asset": str(cube)}]}
             for d in demo_steps(seconds=0.5, fps=4.0)]  # fmt: skip
    path = write_steps(tmp_path / "s.jsonl", steps)
    replies, rj = run(tmp_path / "mjcf", "--steps", str(path), "--asset", str(model), "--ids")
    _, alone = run(tmp_path / "builtin", "--steps", str(write_steps(
        tmp_path / "b.jsonl", demo_steps(seconds=0.5, fps=4.0))))  # fmt: skip
    assert rj["k_rgb"] == alone["k_rgb"]
    labels = set(np.unique(np.load(replies[0]["ids"])).tolist())
    assert labels == {0, 1, 2}, labels  # the target (its site and mesh) and the deputy


def test_an_inactive_object_far_away_changes_nothing(tmp_path):
    """Objects declared inactive 50 km away (the built-in model and an MJCF with a site and a
    light) at every step: the frames bit for bit those of the target alone (they count
    neither in the near and far planes nor in the shadow map: before, the target vanished)."""
    model = mjcf(tmp_path / "far.xml", body="far")
    steps = list(demo_steps(seconds=1.0, fps=4.0))
    far = [{"id": "far-builtin", "frame": "stage", "position": [5e4, 0, 0], "active": False,
            "asset": "builtin"},
           {"id": "far-mjcf", "frame": "eci", "position": [0, 0, 7e6], "active": False,
            "asset": str(model)},
           {"id": "far-null", "frame": "stage", "position": [0, -5e4, 0], "active": False}]
    alone, ra = run(tmp_path / "alone", "--steps", str(write_steps(tmp_path / "a.jsonl", steps)),
                    "--ids")  # fmt: skip
    hidden, rh = run(tmp_path / "far", "--steps", str(write_steps(
        tmp_path / "f.jsonl", [{**d, "objects": far} for d in steps])), "--ids")  # fmt: skip
    assert rh["k_rgb"] == ra["k_rgb"]
    for x, y in zip(alone, hidden, strict=True):
        assert np.array_equal(np.load(x["rgba"]), np.load(y["rgba"]))
        assert np.array_equal(np.load(x["depth"]), np.load(y["depth"]))
        assert np.array_equal(np.load(x["ids"]), np.load(y["ids"]))
        assert np.load(y["rgba"])[..., 3].sum() > 50  # (the target is there)
        assert y["objects"] == []


def test_an_mjcf_object_hidden_then_shown_as_it_was(tmp_path):
    """An MJCF object (a mesh, a site, its own light shining on the target) just above the
    target: inactive at the first step and left out at the second, it is drawn nowhere (nor its
    site), lights nothing and leaves the calibration alone (every pixel the target's alone);
    active at the third and fourth, every frame bit for bit that of a run where it came back at
    the second step (the same scene: its geoms, site and light back as they were, whatever
    hid it). Against a run where it was active from the start (which counts it in the model's
    extent: the far plane, the shadow map's frame) the same alpha and labels, the
    colour to one 8-bit level (the shadow map sampled at other points) and the depth to 1e-5."""
    model = mjcf(tmp_path / "lamp.xml")
    steps = list(demo_steps(seconds=1.0, fps=4.0))
    lamp = {"id": "lamp", "frame": "target", "position": [0, 0, 1.4], "asset": str(model)}
    asleep = {**lamp, "active": False}

    def runs(name, objects):
        made = [{**d, "objects": o} for d, o in zip(steps, objects, strict=True)]
        return run(tmp_path / name, "--steps", str(write_steps(tmp_path / f"{name}.jsonl", made)),
                   "--ids")  # fmt: skip

    alone, ra = run(tmp_path / "alone", "--steps", str(write_steps(tmp_path / "a.jsonl", steps)),
                    "--ids")  # fmt: skip
    on, ro = runs("on", [[lamp]] * 4)
    sooner, rs = runs("sooner", [[asleep], [lamp], [lamp], [lamp]])
    back, rb = runs("back", [[asleep], [], [lamp], [lamp]])
    assert ra["k_rgb"] == ro["k_rgb"] == rs["k_rgb"] == rb["k_rgb"]
    assert [r["objects"] for r in back] == [[], [], ["lamp"], ["lamp"]]
    for i in range(4):
        reference = alone[i] if i < 2 else sooner[i]
        for key in ("rgba", "depth", "ids"):
            assert np.array_equal(np.load(back[i][key]), np.load(reference[key])), (i, key)
    for i in (2, 3):
        x, y = np.load(back[i]["rgba"]), np.load(on[i]["rgba"])
        assert np.array_equal(x[..., 3], y[..., 3])
        assert np.abs(x - y).max() <= 1 / 255 + 1e-7
        assert np.array_equal(np.load(back[i]["ids"]), np.load(on[i]["ids"]))
        z, z_on = np.load(back[i]["depth"]), np.load(on[i]["depth"])
        assert np.array_equal(np.isinf(z), np.isinf(z_on))
        assert np.allclose(z[np.isfinite(z)], z_on[np.isfinite(z_on)], rtol=1e-5, atol=0)
    # and it does show (its mesh or site seen, labelled 2), and its light does light the target
    ids_on = np.load(on[0]["ids"])
    assert np.any(ids_on == 2)
    target = (np.load(alone[0]["ids"]) == 1) & (ids_on == 1)
    assert np.load(on[0]["rgba"])[target, :3].sum() > 1.05 * np.load(alone[0]["rgba"])[
        target, :3].sum()  # fmt: skip


@pytest.mark.parametrize("extra, world, what", [
    ('\n      <site name="a2" pos="1 0 0"/>', "", None),  # sites alone: accepted
    ("", '\n    <geom name="floor" type="plane" size="5 5 0.1"/>', "worldbody geoms"),
    ("", '\n    <light name="sky" type="directional" dir="0 0 -1"/>', "worldbody lights"),
])  # fmt: skip
def test_an_objects_mjcf_with_what_cannot_be_hidden_is_refused(tmp_path, extra, world, what):
    model = mjcf(tmp_path / "m.xml", extra=extra, world=world)
    steps = [{**d, "objects": [{"id": "x", "frame": "stage", "position": [-6, 0, 0],
                                "asset": str(model)}]}
             for d in demo_steps(seconds=0.25, fps=4.0)]  # fmt: skip
    done = run(tmp_path / "out", "--steps", str(write_steps(tmp_path / "s.jsonl", steps)),
               check=False)  # fmt: skip
    if what is None:
        assert done.returncode == 0, done.stderr[-2000:]
    else:
        assert done.returncode != 0 and "may not have" in done.stderr and what in done.stderr


def test_an_objects_mjcf_with_a_tendon_is_refused(tmp_path):
    model = mjcf(tmp_path / "m.xml", extra='\n      <site name="b2" pos="0.5 0 0"/>')
    text = model.read_text(encoding="utf-8").replace(
        "</worldbody>", '</worldbody>\n  <tendon><spatial name="cable"><site site="beacon"/>'
        '<site site="b2"/></spatial></tendon>')  # fmt: skip
    model.write_text(text, encoding="utf-8")
    steps = [{**d, "objects": [{"id": "x", "frame": "stage", "position": [-6, 0, 0],
                                "asset": str(model)}]}
             for d in demo_steps(seconds=0.25, fps=4.0)]  # fmt: skip
    done = run(tmp_path / "out", "--steps", str(write_steps(tmp_path / "s.jsonl", steps)),
               check=False)  # fmt: skip
    assert done.returncode != 0 and "tendons ['cable']" in done.stderr


def test_ids_without_objects(tmp_path):
    replies, rj = run(tmp_path, "--seconds", "0.5", "--fps", "4", "--ids")
    assert rj["labels"] == {"target": 1} and rj["objects"] == []
    for r in replies:
        ids, rgba = np.load(r["ids"]), np.load(r["rgba"])
        assert ids.dtype == np.uint16 and ids.shape == rgba.shape[:2]
        assert set(np.unique(ids).tolist()) == {0, 1}
        assert np.array_equal(ids > 0, rgba[..., 3] > 0)
        assert "objects" not in r


def test_no_supersampling(tmp_path):
    """--supersample 1: one sample per pixel, the alpha 0 or 1, a label and a finite depth
    exactly where it is 1; the crossing's deputy in front of the target at the middle step."""
    replies, rj = run(tmp_path, "--crossing", "2", "--seconds", "1", "--fps", "5", "--ids",
                      "--supersample", "1")  # fmt: skip
    row, col = centre(rj["K"])
    for i, r in enumerate(replies):
        ids, rgba, depth = np.load(r["ids"]), np.load(r["rgba"]), np.load(r["depth"])
        assert rgba.shape == (108, 192, 4) and ids.shape == depth.shape == (108, 192)
        assert set(np.unique(rgba[..., 3]).tolist()) <= {0.0, 1.0}
        assert np.array_equal(ids > 0, rgba[..., 3] == 1)
        assert np.all(np.isfinite(depth[ids > 0])) and np.all(np.isinf(depth[ids == 0]))
        assert ids[row, col] == (2 if i == 2 else 1)


def test_object_ids_a_and_a_slash_b_do_not_clash(tmp_path):
    """Object "a", an MJCF whose body is "b", beside object "a/b": named after their ids
    ("object:a/" + "b" is "object:a/b") their bodies clashed and the scene was refused; named
    after their labels they do not, and the ids stay as given, in run.json and the replies."""
    model = mjcf(tmp_path / "b.xml", body="b")
    steps = list(crossing_steps(3, seconds=1.0, fps=5.0))
    rename = {"deputy-01": ("a", str(model)), "deputy-02": ("a/b", "builtin")}
    for d in steps:
        for o in d["objects"]:
            o["id"], o["asset"] = rename[o["id"]]
    replies, rj = run(tmp_path / "out", "--steps", str(write_steps(tmp_path / "s.jsonl", steps)),
                      "--ids")  # fmt: skip
    assert rj["labels"] == {"target": 1, "a": 2, "a/b": 3}
    assert [o["id"] for o in rj["objects"]] == ["a", "a/b"]
    assert [o["id"] for o in rj["frames"][0]["objects"]] == ["a", "a/b"]
    assert all(r["objects"] == ["a", "a/b"] for r in replies)
    seen = set()
    for r in replies:
        seen |= set(np.unique(np.load(r["ids"])).tolist())
    assert seen == {0, 1, 2, 3}


def test_a_null_object_copies_the_targets_mjcf_under_the_objects_rules(tmp_path):
    """The target's MJCF with a geom in its worldbody: as the target alone it runs (only its
    bodies are attached; the worldbody's geom is left out); copied for an object with
    `asset: null` it is refused, as an object's own MJCF would be."""
    model = mjcf(tmp_path / "t.xml", world='\n    <geom name="floor" type="plane" size="5 5 0.1"/>')
    steps = list(demo_steps(seconds=0.25, fps=4.0))
    run(tmp_path / "alone", "--steps", str(write_steps(tmp_path / "a.jsonl", steps)),
        "--asset", str(model))  # fmt: skip
    copied = [{**d, "objects": [{"id": "twin", "frame": "stage", "position": [-6, 0, 0]}]}
              for d in steps]  # fmt: skip
    done = run(tmp_path / "twin", "--steps", str(write_steps(tmp_path / "t.jsonl", copied)),
               "--asset", str(model), check=False)  # fmt: skip
    assert done.returncode != 0
    assert "may not have" in done.stderr and "worldbody geoms ['floor']" in done.stderr


def cube_obj(path, half):
    """An OBJ cube of side 2 `half` (m), centred on its origin, its faces counter-clockwise
    seen from outside (MuJoCo culls the back faces)."""
    v = [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
    faces = [(2, 4, 3, 1), (7, 8, 6, 5), (5, 6, 2, 1), (4, 8, 7, 3), (3, 7, 5, 1), (6, 8, 4, 2)]
    path.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in v)
                    + "".join("f " + " ".join(map(str, f)) + "\n" for f in faces),
                    encoding="utf-8")  # fmt: skip
    return path


def cube_depth(world_from_camera, K, s, h, w, centre_, half):
    """The depth (m along the view) of each pixel's nearest subpixel centre that sees the
    axis-aligned cube (centre `centre_`, half side `half`; stage axes), inf elsewhere; whether
    all its s x s subpixels see it; and how far from it a GPU may draw the pixel's depth (m,
    raster_bound's; inf where not bounded)."""
    m = np.asarray(world_from_camera, np.float64)
    j, i = np.meshgrid((np.arange(w * s) + 0.5) / s, (np.arange(h * s) + 0.5) / s)
    # OpenGL camera: looks along -Z, +Y up; K in pixels with the rows from the top
    d_cam = np.stack([(j - K[0][2]) / K[0][0], -(i - K[1][2]) / K[1][1], -np.ones_like(j)], -1)
    d = d_cam @ m[:3, :3].T
    lo, hi = (np.asarray(centre_) - half - m[:3, 3]), (np.asarray(centre_) + half - m[:3, 3])
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = lo / d, hi / d
        planes = np.minimum(t0, t1)  # along d to each axis' nearer plane
    near = planes.max(-1)
    far = np.maximum(t0, t1).min(-1)
    hit = (near <= far) & (near > 0)
    z = np.where(hit, near, np.inf)  # t along d, whose view component is 1: the depth
    face = np.where(hit, planes.argmax(-1), -1)  # the axis of the face hit
    facing = (lo > 0) | (hi < 0)  # the axes whose face is turned to the camera
    bound = raster_bound(m[:3, :3], K, s, d, planes, face, facing, z)

    def blocks(a):
        return a.reshape(h, s, w, s).transpose(0, 2, 1, 3).reshape(h, w, s * s)

    return blocks(z).min(-1), np.isfinite(blocks(z)).all(-1), blocks(bound).max(-1)


SNAP_PX = 1 / 512  # half the 1/256 render pixel grid a GPU snaps the vertices to
FLOAT_REL = 1e-6  # float32's share: measured 3.5e-7 (software) and 2e-7 (GPU, snap modelled)


def raster_bound(R, K, s, d, planes, face, facing, z):
    """Per render subsample: how far from the ray-traced depth `z` a rasteriser may draw the
    cube (m), inf where not bounded. The model is measured, not read from a specification: on
    an RTX 5080 (192 x 108, 2 x 2 subsamples, GL_SUBPIXEL_BITS 8) drawing each triangle's depth
    plane through its vertices snapped to the nearest 1/256 render pixel reproduces the buffer
    to 2e-7 of the depth, against 3e-5 without snapping; llvmpipe's depth plane is not snapped. The
    value drawn at p is then the exact surface's at p - sum_i l_i delta_i (l_i >= 0 p's barycentric
    weights, |delta_i| <= 1/512 px on each axis): to first order |error| <= (|dz/du| + |dz/dv|)
    / 512, the slopes (m per render pixel) of the faces that short segment crosses. Its own
    face (a convex quad) holds it when all 3 x 3 subsamples around (+-1 render pixel) see that
    face, as one of them is across any edge within 1/sqrt(2) px. Elsewhere on the cube the
    steepest face turned to the camera bounds it. Where not all 3 x 3 see the cube, p may be
    on the (convex) outline, which snapping moves too: not bounded. Plus FLOAT_REL x z."""
    # t = c / d_k to the plane x_k = c, d's view component 1: dt/du = -t (dd_k/du) / d_k
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (np.abs(planes) / np.abs(d)
                 * (np.abs(R[:, 0]) / (s * K[0][0]) + np.abs(R[:, 1]) / (s * K[1][1])))  # fmt: skip
    H, W = face.shape
    pad = np.pad(face, 1, constant_values=-1)
    around = [pad[1 + a:1 + a + H, 1 + b:1 + b + W] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    on_cube = np.all([f >= 0 for f in around], 0)
    one_face = np.all([f == face for f in around], 0)
    own = np.take_along_axis(slope, np.maximum(face, 0)[..., None], -1)[..., 0]
    steepest = np.where(facing, slope, 0).max(-1)
    with np.errstate(invalid="ignore"):
        bound = np.where(one_face, own, steepest) * SNAP_PX + FLOAT_REL * z
    return np.where(on_cube, bound, np.inf)


def test_an_active_vehicle_25_km_away_does_not_clip_the_target(tmp_path):
    """A vehicle active from the first step 25 km away (a 2 km cube, in view beside the target)
    with crossing_steps' camera 45.7 m from the target: MuJoCo's near plane is 0.002 x the
    scene's extent, which the far vehicle stretches to ~25 km (50 m: past the target, which
    vanished, and so did the calibration's panel: k_rgb 0). The near plane stays the target
    alone's in metres: the target is seen exactly where it is alone (labels, alpha, depth to
    1e-5), the calibration is the same, and the far cube's depth is the ray-traced one (the
    near and far planes the depth is decoded with are those it was drawn with). Measured: 3e-7
    with a software rasteriser (llvmpipe); 3e-5 on a GPU, whose subpixel snapping moves the
    depth on the faces seen at ~8 deg. Checked against raster_bound's bound (2e-6 to 4e-6 of
    the depth on most of the face seen at 74 deg, ~4e-5 on the others) where every subsample
    of a pixel is at least one render pixel inside the cube's outline."""
    steps = list(crossing_steps(2, seconds=0.5, fps=4.0))  # 2 steps
    eye = np.array([-45.0, 0.0, 8.0])
    assert np.linalg.norm(eye) == pytest.approx(45.7, abs=0.01)
    centre_, half = np.array([25000.0, 5000.0, -4444.0]), 1000.0
    far = {"id": "far", "frame": "stage", "position": centre_.tolist(),
           "asset": str(cube_obj(tmp_path / "cube.obj", half))}
    alone = [{k: v for k, v in d.items() if k != "objects"} for d in steps]
    a, ra = run(tmp_path / "alone", "--steps", str(write_steps(tmp_path / "a.jsonl", alone)),
                "--ids")  # fmt: skip
    f, rf = run(tmp_path / "far", "--steps", str(write_steps(
        tmp_path / "f.jsonl", [{**d, "objects": [far]} for d in steps])), "--ids",
        "--render-check")  # (the single render against mujoco.Renderer's)  # fmt: skip
    assert rf["labels"] == {"target": 1, "far": 2}
    assert rf["k_rgb"] == pytest.approx(ra["k_rgb"], rel=1e-6) and min(ra["k_rgb"]) > 0.5
    K, s = rf["K"], 2
    for x, y, d in zip(a, f, steps, strict=True):
        ids_a, ids_f = np.load(x["ids"]), np.load(y["ids"])
        assert (ids_a == 1).sum() > 100  # the target, ~45.7 m away
        assert np.array_equal(ids_a == 1, ids_f == 1)  # still there, in the same pixels
        za, zf = np.load(x["depth"]), np.load(y["depth"])
        assert np.allclose(zf[ids_a == 1], za[ids_a == 1], rtol=1e-5, atol=0)
        assert np.array_equal(np.load(x["rgba"])[..., 3] > 0, ids_a > 0)
        # the far cube: where it is drawn, the ray-traced depth (~25 km)
        expected, inside, bound = cube_depth(d["camera"]["world_from_camera"], K, s,
                                             *ids_f.shape, centre_, half)  # fmt: skip
        cube = (ids_f == 2) & inside
        assert cube.sum() > 50, cube.sum()
        # llvmpipe: within 3e-7 of it; a GPU: up to 3e-5 on the faces seen at ~8 deg
        # (raster_bound). A pixel's error is at most its subsamples' (|min a - min b| <= max
        # |a_i - b_i|), so within its subsamples' largest bound.
        checked = cube & np.isfinite(bound)
        assert np.all(np.abs(zf[checked] - expected[checked]) <= bound[checked])
        # the bound stays tight where the cube faces the camera: a depth error of 1e-5 (from its
        # decoding or the near plane) does not fit under it
        assert (bound[checked] < 4e-6 * expected[checked]).sum() > 100
        assert np.all((zf[cube] > 2.0e4) & (zf[cube] < 2.7e4))
        assert np.all((ids_f == 2) <= np.isfinite(expected))  # drawn nowhere it is not


def test_a_close_servicing_camera_beside_a_far_formation(tmp_path):
    """The servicer's camera closing from 6 to 4 m on the target (servicing range) while a
    vehicle stays active 25 km away: the target as seen alone, its labels, alpha and depth
    (1e-5); the near plane, in metres, the target alone's (~2 m: nearer is clipped, as alone)."""
    steps = list(demo_steps(seconds=0.5, fps=4.0, start_m=6.0, end_m=4.0))
    far = {"id": "far", "frame": "stage", "position": [25000.0, 3000.0, 0.0]}
    a, _ = run(tmp_path / "alone", "--steps", str(write_steps(tmp_path / "a.jsonl", steps)),
               "--ids")  # fmt: skip
    f, rf = run(tmp_path / "far", "--steps", str(write_steps(
        tmp_path / "f.jsonl", [{**d, "objects": [far]} for d in steps])), "--ids")  # fmt: skip
    for x, y in zip(a, f, strict=True):
        ids_a, ids_f = np.load(x["ids"]), np.load(y["ids"])
        assert (ids_a == 1).sum() > 0.2 * ids_a.size  # close: the target fills the view
        assert np.array_equal(ids_a, ids_f)
        assert np.array_equal(np.load(x["rgba"])[..., 3], np.load(y["rgba"])[..., 3])
        za, zf = np.load(x["depth"]), np.load(y["depth"])
        assert np.array_equal(np.isinf(za), np.isinf(zf))
        assert np.allclose(zf[np.isfinite(zf)], za[np.isfinite(za)], rtol=1e-5, atol=0)
        assert np.nanmin(np.where(np.isfinite(zf), zf, np.nan)) < 6.0
