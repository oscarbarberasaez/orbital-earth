"""examples/blender_render_target.py's frame: the read-back of the box the alpha covers and
--render-box, rendered on the CPU (Blender needed: on the PATH, at its Windows default, or
ORBITAL_WORLDS_BLENDER). The pipeline against the previous one (the whole frame divided by its
alpha) and the Earth's light updated in place were checked to the bit with the Earth server
(the same frames, composed images and run.json over 15 steps and 5 maps, on the CPU); since the
box goes to the server premultiplied, the frames and run.json still are, the composed images
differ by 0.04-0.06 levels of 255 on average."""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.stage import look_at_gl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
BLENDER = (os.environ.get("ORBITAL_WORLDS_BLENDER") or shutil.which("blender")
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
    prefix = "ORBITAL_WORLDS_REPLY "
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
    for label, extra in (("whole", []), ("box", ["--render-box"]),
                         ("half", ["--render-box", "--render-scale", 0.5])):  # fmt: skip
        output = folder / label
        log = blender("--engine", "cycles", "--no-render-box", "--earth-quality", "exact",
                      "--cpu", "--output", output, "--steps", steps,
                      "--width", W, "--height", H, "--hfov-deg", HFOV, "--samples", 4,
                      "--timing", *extra)  # fmt: skip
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


def test_render_scale_half_upscales_the_target_into_place(runs):
    (whole, replies_whole), (half, replies_half) = runs["whole"], runs["half"]
    for a, b in zip(replies_whole, replies_half, strict=True):
        x0, y0, x1, y1 = b["timing"]["render_box"]
        assert x0 % 2 == y0 % 2 == x1 % 2 == y1 % 2 == 0  # the box on the small frame's pixels
        ra, rb = np.load(whole / f"{a['name']}.npy"), np.load(half / f"{b['name']}.npy")
        assert rb.shape == (H, W, 4) and np.isfinite(rb).all()
        # the frame empty outside the box it reports, its alpha within [0, 1]
        bx0, by0, bx1, by1 = b["timing"]["bbox"]
        outside = np.ones((H, W), bool)
        outside[by0:by1, bx0:bx1] = False
        assert not rb[outside].any() and rb[..., 3].min() >= 0 and rb[..., 3].max() <= 1
        # in place: the box within 3 small-frame pixels of the whole frame's (the pixel filter
        # twice as wide, the cubic's reach: faint alpha further out), the alpha's mass the same
        # and its centroid within a pixel (the target, ~350 pixels with thin parts, sampled
        # differently: -0.5 to +0.8 here, of either sign; the exact placement: test_upscale_*),
        # and the light it sends (the premultiplied colour summed) of the same order: at this
        # size (the target ~50 pixels across rendered) and 4 samples on the CPU its glints come
        # and go (0.83-1.47 of the whole frame's here, --render-box alone 1.00-1.13); a
        # premultiplied colour multiplied again, or upscaled 4 x too bright, fails. Its fidelity
        # at 1080p: the comparison page's PSNR against Cycles 32
        assert np.abs(np.subtract(b["timing"]["bbox"], a["timing"]["bbox"])).max() <= 6
        aa, ab = ra[..., 3].astype(np.float64), rb[..., 3].astype(np.float64)
        assert abs(ab.sum() / aa.sum() - 1) < 0.08
        yy, xx = np.mgrid[:H, :W]
        for grid in (yy, xx):
            assert abs((grid * aa).sum() / aa.sum() - (grid * ab).sum() / ab.sum()) < 1.0
        light_a = (ra[..., :3] * ra[..., 3:]).sum((0, 1))
        light_b = (rb[..., :3] * rb[..., 3:]).sum((0, 1))
        assert (light_b / light_a > 0.6).all() and (light_b / light_a < 1.7).all()


RAMP_CHECK = '''
import ast, math, sys
import numpy as np
source = open(sys.argv[1], encoding="utf-8").read()
defs = [n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name in ("catmull_rom", "upscale")]
space = {"np": np, "math": math, "oiio": None}
if sys.argv[2] == "oiio":
    import OpenImageIO
    space["oiio"] = OpenImageIO
exec(compile(ast.Module(defs, type_ignores=[]), "example", "exec"), space)
for k in (2, 4):
    h, w = 9, 13
    y, x = (np.arange(h) + 0.5) * k, (np.arange(w) + 0.5) * k  # small centres, large pixels
    ramp = np.zeros((h, w, 4), np.float32)
    ramp[..., 0] = 0.3 * y[:, None] + 0.1 * x[None, :]  # (positive: nothing clipped)
    ramp[..., 1] = 0.2 * x[None, :]
    ramp[..., 3] = 0.5
    big = space["upscale"](ramp.copy(), k)
    assert big.shape == (h * k, w * k, 4), big.shape
    yy, xx = np.mgrid[: h * k, : w * k] + 0.5
    inner = (slice(2 * k, (h - 2) * k), slice(2 * k, (w - 2) * k))
    assert np.allclose(big[..., 0][inner], (0.3 * yy + 0.1 * xx)[inner], atol=1e-4)
    assert np.allclose(big[..., 1][inner], (0.2 * xx)[inner], atol=1e-4)
    assert np.allclose(big[..., 3], 0.5, atol=1e-6)
print("ramp ok")
'''


@pytest.mark.parametrize("backend", ["numpy", "oiio"])
def test_upscale_puts_every_pixel_centre_in_place(backend, tmp_path):
    """Catmull-Rom reproduces a linear function exactly: a ramp sampled at the small pixels'
    centres comes back as the ramp at the large pixels' centres (away from the edges), so a
    grid misplaced by any fraction of a pixel fails; a constant stays constant everywhere.
    Both of the example's ways (NumPy; OpenImageIO, in Blender's own Python), k = 2 and 4."""
    python = sys.executable
    if backend == "oiio":
        found = sorted(Path(BLENDER).parent.glob("*/python/bin/python*.exe")) + sorted(
            Path(BLENDER).parent.glob("*/python/bin/python3*"))
        if not found:
            pytest.skip("Blender's own Python not found")
        python = str(found[0])
    script = tmp_path / "ramp.py"
    script.write_text(RAMP_CHECK, encoding="utf-8")
    out = subprocess.run([python, str(script), str(ROOT / "examples" / "blender_render_target.py"),
                          backend], capture_output=True, text=True, timeout=120)  # fmt: skip
    assert out.returncode == 0 and "ramp ok" in out.stdout, out.stdout + out.stderr


def test_eevee_drawn_off_screen_is_its_render(tmp_path):
    """EEVEE drawn as the viewport draws it (gpu.offscreen, the default) against its render
    (--eevee-render), the whole frame and --render-box (at 640 x 360 the box is drawn through a
    projection narrowed to a part of the frame, a multiple of 64 pixels a side): the same
    coverage (to the alpha's half-float step, 5e-4, but for a few edge pixels: up to 0.18
    measured) and light (measured within 0.2 %)."""
    steps, w, h = write_steps(tmp_path, 3), 640, 360
    out = {}
    for label, extra in (("drawn", []), ("rendered", ["--eevee-render"]),
                         ("drawn-box", ["--render-box"]),
                         ("rendered-box", ["--render-box", "--eevee-render"])):  # fmt: skip
        log = blender("--engine", "eevee", "--samples", 4, "--no-render-box",
                      "--earth-quality", "exact", "--output", tmp_path / label,
                      "--steps", steps, "--width", w, "--height", h, "--hfov-deg", HFOV,
                      "--timing", *extra)  # fmt: skip
        assert "not drawn off screen" not in log
        out[label] = tmp_path / label, answers(log)
    for drawn, rendered in (("drawn", "rendered"), ("drawn-box", "rendered-box"),
                            ("drawn-box", "rendered")):  # fmt: skip
        (da, ra), (db, rb) = out[drawn], out[rendered]
        for a, b in zip(ra, rb, strict=True):
            x = np.load(da / f"{a['name']}.npy")
            y = np.load(db / f"{b['name']}.npy")
            if drawn == "drawn-box":  # the part drawn smaller than the frame
                x0, y0, x1, y1 = a["timing"]["render_box"]
                assert -(-(x1 - x0) // 64) * 64 < w and -(-(y1 - y0) // 64) * 64 < h
            alpha = np.abs(x[..., 3] - y[..., 3])
            light = (x[..., :3] * x[..., 3:]).sum((0, 1)) / (y[..., :3] * y[..., 3:]).sum((0, 1))
            print(drawn, rendered, a["name"], float(alpha.max()), float(alpha.mean()),
                  light.round(5))
            assert alpha.mean() < 2e-5 and (alpha > 2e-3).sum() <= 10
            assert (np.abs(light - 1) < 0.01).all()


def test_presets_set_the_render_and_options_still_override(tmp_path):
    steps = write_steps(tmp_path, 1)
    for label, extra, engine, boxed in (
            ("iterate", ["--preset", "iterate"], "blender-eevee", True),
            ("iterate-cycles", ["--preset", "iterate", "--engine", "cycles", "--cpu"],
             "blender-cycles", True),
            ("cycles", ["--engine", "cycles", "--no-render-box", "--earth-quality", "exact",
                        "--cpu", "--samples", 2], "blender-cycles", False)):  # fmt: skip
        log = blender("--output", tmp_path / label, "--steps", steps, "--width", W, "--height",
                      H, "--hfov-deg", HFOV, "--timing", *extra)  # fmt: skip
        run = json.loads((tmp_path / label / "run.json").read_text(encoding="utf-8"))
        assert json.dumps(run).count(f'"{engine}"') >= 1, label
        (answer,) = answers(log)
        assert (answer["timing"]["render_box"] is not None) == boxed, label


def test_optix_denoiser_on_the_cpu_falls_back(tmp_path):
    # OptiX's denoiser is the default: on the CPU (no OptiX device) OpenImageDenoise instead
    log = blender("--engine", "cycles", "--no-render-box", "--earth-quality", "exact", "--cpu",
                  "--output", tmp_path / "run", "--steps", write_steps(tmp_path, 1),
                  "--width", W, "--height", H, "--samples", 4)
    assert "OpenImageDenoise instead" in log
    assert [r["name"] for r in answers(log)] == ["frame00000"]
    assert np.isfinite(np.load(tmp_path / "run" / "frame00000.npy")).all()
