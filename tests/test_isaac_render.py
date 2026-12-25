"""examples/isaac_render_target.py's capture gives the step's own frame (no stale frame):
direct (app updates, the latency measured at the start; --preset iterate and 1 subframe) and
Replicator's (one orchestrator step a capture). The built-in target jumps sideways and turns
every step; each frame's alpha must cover the box of the target's corners projected for its own
step's pose, not the step before's. Needs Isaac Sim (C:\\isaacsim\\python.bat, or
ORBITAL_WORLDS_ISAAC: its python.bat or python.sh); its first start takes a few minutes. Run it
on a free GPU:

    python -m pytest tests/test_isaac_render.py
"""

import json
import math
import os
import subprocess
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.frames import as_utc, eci_to_ecef
from orbital_worlds.stage import StageFrame, circular_orbit, look_at_gl
from orbital_worlds.steps import Step, matrix_to_quaternion

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(r"C:\isaacsim\python.bat")
ISAAC = os.environ.get("ORBITAL_WORLDS_ISAAC") or (str(DEFAULT) if DEFAULT.exists() else None)
pytestmark = pytest.mark.skipif(ISAAC is None, reason="needs Isaac Sim")

W, H, HFOV = 480, 270, 50.0
# the example's built-in target: (size, centre) of its boxes, metres
BOXES = [((1.2, 1.2, 1.6), (0, 0, 0)), ((3.0, 0.04, 1.0), (-2.2, 0, 0)),
         ((3.0, 0.04, 1.0), (2.2, 0, 0)), ((0.5, 0.5, 0.1), (0, 0, 0.9))]  # fmt: skip


def turn(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def moving_steps(n=10, distance=18.0):
    """Steps 0.1 s apart in sunlight where the target jumps 0.6 m sideways and turns 25 deg."""
    start = as_utc("2026-09-22T22:20:00Z")
    orbit = circular_orbit(start, 21.0, -157.5, 420e3, 51.6)
    eye = np.array([-distance, 0.25 * distance, distance * math.tan(math.radians(15))])
    camera = look_at_gl(eye, (0.0, 0.0, 0.0))
    out = []
    for i in range(n):
        t = 0.1 * i
        when = start + timedelta(seconds=t)
        p, v = orbit(t)
        stage = StageFrame.lvlh(p, v)
        to_eci = eci_to_ecef(when).T
        axes = to_eci @ stage.axes
        body = turn((0, 0, 1), math.radians(25 * i)) @ turn((0.3, 1.0, 0.5), 0.7)
        offset = np.array([0.0, 0.6 * (-1) ** i * (i % 3), 0.0])
        out.append({"name": f"move{i:02d}", "utc": when.isoformat().replace("+00:00", "Z"),
                    "frame": "eci",
                    "target": {"position": (to_eci @ (p + stage.axes @ offset)).tolist(),
                               "velocity": (to_eci @ v).tolist(),
                               "quaternion_wxyz": matrix_to_quaternion(axes @ body)},
                    "camera": {"position": (to_eci @ (p + stage.axes @ eye)).tolist(),
                               "quaternion_wxyz": matrix_to_quaternion(axes @ camera[:3, :3])}})
    return out


def projected_box(step):
    """The box (x0, y0, x1, y1) of the built-in target's corners in the step's image."""
    fx = W / (2 * math.tan(math.radians(HFOV) / 2))
    camera_from_world = np.linalg.inv(step.world_from_camera)
    corners = []
    for size, centre in BOXES:
        for c in np.array(np.meshgrid(*[[-0.5, 0.5]] * 3)).reshape(3, -1).T:
            q = camera_from_world @ step.target_pose @ np.append(centre + c * np.array(size), 1)
            corners.append((W / 2 + fx * q[0] / -q[2], H / 2 - fx * q[1] / -q[2]))
    corners = np.array(corners)
    return np.concatenate([corners.min(axis=0), corners.max(axis=0)])


def alpha_box(rgba):
    covered = rgba[..., 3] > 0
    rows, cols = np.flatnonzero(covered.any(axis=1)), np.flatnonzero(covered.any(axis=0))
    return np.array([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1], float)


@pytest.mark.parametrize("options", [
    ["--spp", "1", "--earth-quality", "exact", "--capture", "replicator", "--subframes", "4",
     "--capture-steps", "1"],
    ["--spp", "1", "--earth-quality", "exact", "--capture", "replicator", "--subframes", "1",
     "--capture-steps", "auto"],
    [],
    ["--spp", "1", "--earth-quality", "exact", "--subframes", "1"]],
    ids=["replicator-4", "replicator-1", "iterate", "direct-1"])
def test_each_capture_gives_the_steps_own_frame(tmp_path, options):
    """Replicator at 4 subframes, one update a capture, forced; at 1 (where DLSS's frame lagged
    on some steps) its default, with each frame checked against the projected bounds and taken
    again when it lags. Direct (the default) with --preset iterate and at 1 subframe: the
    subframes and the measured latency, each frame checked the same way."""
    raw = moving_steps()
    steps_file = tmp_path / "steps.jsonl"
    steps_file.write_text("".join(json.dumps(s) + "\n" for s in raw), encoding="utf-8")
    out = tmp_path / "run"
    command = [ISAAC, str(ROOT / "examples" / "isaac_render_target.py"), "--output", str(out),
               "--steps", str(steps_file), "--width", str(W), "--height", str(H),
               "--hfov-deg", str(HFOV), *options]  # fmt: skip
    log = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=900, shell=os.name == "nt")  # fmt: skip
    assert log.returncode == 0, log.stdout[-3000:] + log.stderr[-3000:]
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    capture = run["capture"]
    if "--capture-steps" in options and options[options.index("--capture-steps") + 1] == "1":
        assert capture["updates"] == 1
        assert capture["stale_frame_test"]["current"] is True, capture
    if "replicator" not in options:
        assert capture["path"] == "direct"
        assert capture["latency"] == 2, capture  # Isaac's zero-delay settings
    if not options:  # the default preset: iterate
        assert capture["preset"] == "iterate" and capture["subframes"] == 2
    steps = [Step.from_dict(d, i) for i, d in enumerate(raw)]
    own, previous = [], []
    for before, step in zip([None, *steps[:-1]], steps, strict=True):
        box = alpha_box(np.load(out / f"{step.name}.npy"))
        own.append(np.abs(box - projected_box(step)).max())
        if before is not None:
            previous.append(np.abs(box - projected_box(before)).max())
    # within the upscaler's blur of the edges (DLSS renders at half the resolution), and far
    # from where the step before's pose would put it
    assert max(own) <= 6, own
    assert min(previous) > 20, previous
