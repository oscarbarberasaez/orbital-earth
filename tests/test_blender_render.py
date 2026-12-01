"""examples/blender_render_target.py's frame: the read-back of the box the alpha covers and
--render-box, rendered on the CPU (Blender needed: on the PATH, at its Windows default, or
ORBITAL_EARTH_BLENDER). The pipeline against the previous one (the whole frame divided by its
alpha) and the Earth's light updated in place were checked to the bit with the Earth server
(the same frames, composed images and run.json over 15 steps and 5 maps, on the CPU); since the
box goes to the server premultiplied, the frames and run.json still are, the composed images
differ by 0.04-0.06 levels of 255 on average."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from orbital_earth.stage import look_at_gl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
BLENDER = (os.environ.get("ORBITAL_EARTH_BLENDER") or shutil.which("blender")
           or (str(DEFAULT) if DEFAULT.exists() else None))  # fmt: skip
pytestmark = pytest.mark.skipif(BLENDER is None, reason="needs Blender")

W, H, HFOV = 192, 108, 50.0


def blender(*args):
    command = [BLENDER, "-b", "--factory-startup", "--python",
               str(ROOT / "examples" / "blender_render_target.py"), "--", *map(str, args)]
    out = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=300)  # fmt: skip
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def answers(log):
    prefix = "ORBITAL_EARTH_REPLY "
    return [json.loads(line[len(prefix):]) for line in log.splitlines()
            if line.startswith(prefix)]  # fmt: skip


def write_steps(folder, count):
    """`count` steps: the built-in satellite in sunlight (the Sun overhead), seen from 30 m off
    the centre, turning."""
    steps = folder / "steps.jsonl"
    lines = []
    for i in range(count):
        eye = (-30.0, 4.0 * i - 4.0, 6.0)
        camera = look_at_gl(eye, (0.0, 2.0, 0.0)).tolist()
        a = math.radians(20 * i)
        q = [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]
        lines.append(json.dumps(
            {"name": f"frame{i:05d}", "utc": f"2026-09-22T21:45:2{i}Z", "frame": "stage",
             "target_frame": "eci", "target": {"position": [-6.8e6, 0.0, 0.0],
                                               "velocity": [0.0, -7.6e3, 0.0],
                                               "quaternion_wxyz": q},
             "camera": {"world_from_camera": camera}}))  # fmt: skip
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return steps


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("blender-render")
    steps = write_steps(folder, 3)
    out = {}
    for label, extra in (("whole", []), ("box", ["--render-box"])):
        output = folder / label
        log = blender("--cpu", "--output", output, "--steps", steps, "--width", W, "--height",
                      H, "--hfov-deg", HFOV, "--samples", 4, "--timing", *extra)  # fmt: skip
        out[label] = output, answers(log)
    return out


def test_the_frame_is_straight_and_empty_outside_its_alpha(runs):
    output, replies = runs["whole"]
    assert [r["name"] for r in replies] == ["frame00000", "frame00001", "frame00002"]
    for r in replies:
        rgba = np.load(output / f"{r['name']}.npy")
        assert rgba.shape == (H, W, 4) and rgba.dtype == np.float32
        alpha = rgba[..., 3]
        x0, y0, x1, y1 = r["timing"]["bbox"]  # the box sent to the composition
        rows, cols = np.flatnonzero((alpha > 0).any(1)), np.flatnonzero((alpha > 0).any(0))
        assert (x0, y0, x1, y1) == (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)
        outside = np.ones((H, W), bool)
        outside[y0:y1, x0:x1] = False
        assert not rgba[outside].any()
        # straight colour: none where the alpha is (nearly) zero
        assert not rgba[..., :3][alpha <= 1e-6].any()
        assert np.isfinite(rgba).all()


def test_render_box_covers_the_target_and_keeps_its_alpha(runs):
    (whole, replies_whole), (box, replies_box) = runs["whole"], runs["box"]
    for a, b in zip(replies_whole, replies_box, strict=True):
        assert a["timing"]["render_box"] is None
        x0, y0, x1, y1 = b["timing"]["render_box"]
        bx0, by0, bx1, by1 = a["timing"]["bbox"]
        assert x0 <= bx0 and y0 <= by0 and bx1 <= x1 and by1 <= y1  # the target inside it
        assert (x1 - x0) * (y1 - y0) < 0.8 * W * H
        assert b["timing"]["bbox"] == a["timing"]["bbox"]
        ra, rb = np.load(whole / f"{a['name']}.npy"), np.load(box / f"{b['name']}.npy")
        assert np.array_equal(ra[..., 3], rb[..., 3])  # the same coverage, to the bit
        # the colour: the same samples (measured without denoising: 3e-8), the denoiser
        # seeing the box alone (~4 % mean at 480 x 270 and 8 samples on the GPU; 15 % here, 4
        # samples on the CPU)
        covered = ra[..., 3] > 0.5
        rel = np.abs(ra[..., :3] - rb[..., :3])[covered].mean() / ra[..., :3][covered].mean()
        assert rel < 0.3


def test_optix_denoiser_on_the_cpu_falls_back(tmp_path):
    log = blender("--cpu", "--output", tmp_path / "run", "--steps", write_steps(tmp_path, 1),
                  "--width", W, "--height", H, "--samples", 4, "--denoiser", "optix")
    assert "OpenImageDenoise instead" in log
    assert [r["name"] for r in answers(log)] == ["frame00000"]
    assert np.isfinite(np.load(tmp_path / "run" / "frame00000.npy")).all()
