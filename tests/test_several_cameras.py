"""examples/several_cameras.py's loop, through a server on a small synthetic Earth: every camera's
Earth asked for at the start of the step gives the images of asking for them one after another, a
camera each from the first step, and every Earth asked for is the one used."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("warp")

from orbital_worlds.client import EarthServer  # noqa: E402

TESTS = Path(__file__).resolve().parent
SERVER = """
import json, sys
sys.path[:0] = [{repo!r}, {tests!r}]
out = sys.stdout.buffer
sys.stdout = sys.stderr
from test_reuse import _renderer
from orbital_worlds.server import Session
session = Session(_renderer({reuse!r}, "whole", device="cpu"))
session.run(sys.stdin.buffer, out)
with open({names!r}, "w", encoding="utf-8") as f:
    json.dump([list(session.views), len({{id(v) for v, _ in session.views.values()}})], f)
"""


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location(
        "several_cameras", TESTS.parent / "examples" / "several_cameras.py")  # fmt: skip
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # (its dataclass looks its module up)
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.mark.parametrize("reuse", ["none", "world"])
def test_the_loop_gives_the_images_of_one_camera_after_another(tmp_path, example, reuse):
    views = example.servicer(6, 48, 32, 32, 24)  # (more than the server keeps for one camera)
    frames, drawn = example.panels(views), []

    def engine(view):
        drawn.append(view.name)
        return frames[view.name]

    images, cameras = {}, {}
    for way in ("together", "in-turn"):
        names = tmp_path / f"{way}.json"
        script = tmp_path / f"{way}.py"
        script.write_text(SERVER.format(repo=str(TESTS.parent), tests=str(TESTS), reuse=reuse,
                                        names=str(names)), encoding="utf-8")  # fmt: skip
        server = EarthServer([sys.executable, str(script)])
        try:
            steps = example.scene_steps(4, 0.1, "2026-09-22T12:00:00Z", 5.0, 10.0, 400.0)
            times, used, answers = example.run(server, way, views, steps, 0.1, engine)
        finally:
            server.close()
        assert len(times) == 4 and used == (24 if way == "together" else 0)
        images[way] = {name: a["rgb"] for name, a in answers.items()}
        cameras[way] = example.json.loads(names.read_text(encoding="utf-8"))
    assert drawn == [v.name for v in views] * 8
    assert cameras["together"] == [[v.name for v in views], 6]  # a camera each
    for v in views:
        a, b = images["together"][v.name], images["in-turn"][v.name]
        assert a.shape == (v.height, v.width, 3) and a.std() > 0
        if reuse == "none":  # (from another's image; what its vehicle hid, by whose rays)
            assert np.abs(a.astype(int) - b).max() <= 2
        else:  # (one after another they are a camera each a step later: another history)
            assert np.abs(a.astype(int) - b).max() <= 8
