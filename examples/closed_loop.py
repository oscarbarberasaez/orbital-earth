"""A closed loop around an engine: your simulation sends a step, the engine renders it and
answers, the simulation reads the image and decides the next step. Here the "simulation" is the
examples' trajectory with a camera that starts pointed off the target and corrects its pointing
from each image (the target's centroid in the frame), a stand-in for your perception and
control.

    python examples/closed_loop.py --output runs/loop -- \\
        python examples/mujoco_render_target.py --output runs/loop --steps - \\
            --globe ~/earth/globe --server-python ~/venv/bin/python --compose

Everything after `--` is the engine's command line (any of the three examples, with
`--steps -`; with `--drop-raw` also `--timing`, whose target box stands in for the frame);
the engine is run as a subprocess (orbital_worlds.client.EngineSession) and fed one step at a
time, each built from the answer to the previous one.
"""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_worlds.client import EngineSession  # noqa: E402
from orbital_worlds.frames import intrinsics  # noqa: E402
from orbital_worlds.steps import (  # noqa: E402
    demo_steps,
    matrix_to_quaternion,
    quaternion_to_matrix,
)


def turn(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def target_centre(answer):
    """The target's centre in the frame, (u, v) in pixels, or None when it is not in view: the
    centroid of the frame's alpha, or, with no frame file (the engine run with --drop-raw), the
    centre of the box it covers, which the engine sends in its timing (run it with --timing)."""
    if answer.get("rgba"):
        ys, xs = np.nonzero(np.load(answer["rgba"])[..., 3] > 0.5)
        return (float(xs.mean()), float(ys.mean())) if len(xs) else None
    box = (answer.get("timing") or {}).get("bbox")
    if box is None:
        raise SystemExit("the engine's answer has no frame file (--drop-raw) and no target box: "
                         "run the engine with --timing too")
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2


def main():
    argv = sys.argv[1:]
    engine = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--utc", default="2026-09-22T22:20:00Z")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1280, help="the engine's image width")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--hfov-deg", type=float, default=60.0)
    parser.add_argument("--error-deg", type=float, nargs=2, default=(6.0, -4.0),
                        help="the camera's initial pointing error (right, up)")
    parser.add_argument("--gain", type=float, default=0.6, help="the pointing correction's gain")
    a = parser.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if not engine:
        parser.error("give the engine's command after --")
    K = intrinsics(a.width, a.height, a.hfov_deg)
    session = EngineSession(engine, log=lambda line: print("  [engine]", line, file=sys.stderr))
    # the pointing correction: a rotation of the camera in its own axes, updated from each image
    correction = turn([0, 1, 0], -math.radians(a.error_deg[0])) @ turn(
        [1, 0, 0], math.radians(a.error_deg[1]))
    log = []
    for d in demo_steps(utc=a.utc, seconds=a.seconds, fps=a.fps):
        # the simulation's state for this step (here scripted), the camera turned by the
        # current pointing (its quaternion in ECI)
        m = quaternion_to_matrix(d["camera"]["quaternion_wxyz"]) @ correction
        d["camera"]["quaternion_wxyz"] = matrix_to_quaternion(m)
        t0 = time.perf_counter()
        answer = session.render(d)
        t1 = time.perf_counter()
        # perception: the target's centroid in the frame; control: turn the camera towards it
        centre = target_centre(answer)
        t2 = time.perf_counter()
        if centre is not None:
            u, v = centre
            right = math.atan((u - K[0, 2]) / K[0, 0])  # the target's direction off the axis
            up = -math.atan((v - K[1, 2]) / K[1, 1])
            correction = correction @ turn([0, 1, 0], -a.gain * right) @ turn([1, 0, 0],
                                                                              a.gain * up)
            off = math.degrees(math.hypot(right, up))
        else:
            off = None
        log.append({"name": answer["name"], "off_axis_deg": off,
                    "composed": answer.get("composed"), "step_ms": 1e3 * (t1 - t0),
                    "read_ms": 1e3 * (t2 - t1), "engine": answer.get("timing")})  # fmt: skip
        print(f"{answer['name']}: target {off if off is None else round(off, 3)} deg off the "
              f"camera's axis ({1e3 * (t1 - t0):.0f} ms)", flush=True)
    session.close()
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "loop.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    steady = log[3:] or log  # the first steps start the server's kernels
    print(f"step: median {statistics.median(x['step_ms'] for x in steady):.1f} ms over "
          f"{len(steady)} steps (the engine's answer; reading its frame "
          f"{statistics.median(x['read_ms'] for x in steady):.1f} ms more)", flush=True)


if __name__ == "__main__":
    main()
