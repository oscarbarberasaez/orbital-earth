"""Several cameras of one scene in every step (an exterior view and the two on the wrists of a
servicer), their Earths drawn together: the loop to copy into your own code, and what each other
way of asking for the same images costs.

    python examples/several_cameras.py --globe ~/earth/globe --tiles ~/earth/tiles \\
        --server-python ~/venv/bin/python --output runs/several

`draw_step` is the loop's step: every camera's Earth asked for at once, before the engine draws,
then each camera's frame sent as soon as the engine has it, then the images collected. `--ways`
times it against the others, the same steps in a server of its own for each:

- `together`: `draw_step`;
- `in-turn`: the same names and settings, but each camera waits for the one before (the engine
  draws a frame, the server draws its Earth, the next camera): nothing overlaps;
- `one-name` (not run unless asked for: it takes seconds a step with the tiles): every camera under
  the same name and without the reuse, so each is a cut for the next.

The engine is a stand-in, so that it runs without one: `engine` waits `--engine-ms` and gives a
panel fixed in the frame. Put your own render there (Blender, MuJoCo, Isaac Sim, yours). The
cameras are placed as in a servicer's grasp: `--cameras` of them, the first looking ahead past the
target, the others 1 m apart and straight down.

It prints, for each way, the time of a step, the engine's part of it and how many Earths asked
ahead were used, and writes them in `<output>/several.json`. Why each rule is there, and what to
look at when a scene of yours is slower: docs/several-cameras.md.
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbital_worlds.client import EarthServer  # noqa: E402
from orbital_worlds.frames import as_utc, intrinsics  # noqa: E402
from orbital_worlds.stage import StageFrame, circular_orbit, look_at_gl  # noqa: E402

WAYS = ("together", "in-turn", "one-name")


@dataclass
class View:
    """A camera of the scene: its name (its history in the server: the same in every step), its
    image, its pose in the stage (4 x 4, OpenGL) and, if it stands for a real camera, its `sensor`
    (docs/sensor.md): its answer then has what that reads ("dn"), not a picture ("rgb")."""

    name: str
    width: int
    height: int
    K: np.ndarray
    pose: np.ndarray
    supersample: int = 2
    sensor: object = None


def servicer(count, width, height, wrist_width, wrist_height, supersample=2, sensor=None):
    """`count` cameras of a servicer beside its target (the stage's origin), the one that sees the
    most ground first: an exterior one, a picture to look at, then the wrists', 1 m apart, with the
    `sensor` given."""
    eye = np.array([-6.0, -4.0, 5.0])
    views = [View("exterior", width, height, intrinsics(width, height, 50.0),
                  look_at_gl(eye, eye + (1.0, 0.6, -1.0)), supersample)]  # fmt: skip
    for i in range(count - 1):
        eye = np.array([-0.5 + i, 0.0, 1.5])
        views.append(View(f"wrist{i}", wrist_width, wrist_height,
                          intrinsics(wrist_width, wrist_height, 60.0),
                          look_at_gl(eye, eye - (0.0, 0.0, 1.0)), supersample, sensor))  # fmt: skip
    return views


def scene_steps(count, step_s, utc, lat, lon, altitude_km):
    """(stage, utc) of each step: the target's LVLH frame along a circular orbit."""
    start = as_utc(utc)
    orbit = circular_orbit(start, lat, lon, 1e3 * altitude_km, 51.6)
    for i in range(count):
        when = start + timedelta(seconds=i * step_s)
        yield StageFrame.lvlh(*orbit(i * step_s)), when.isoformat().replace("+00:00", "Z")


def panels(views):
    """The stand-in's frames: a grey panel over a third of each view (linear RGBA)."""
    frames = {}
    for v in views:
        rgba = np.zeros((v.height, v.width, 4), np.float32)
        rgba[v.height // 3 : 2 * v.height // 3, v.width // 3 : 2 * v.width // 3] = (
            0.4, 0.4, 0.45, 1.0)  # fmt: skip
        frames[v.name] = rgba
    return frames


# --- the loop to copy ----------------------------------------------------------------------------


def draw_step(server, views, stage, utc, dt, engine, k_rgb, reply="raw", out=None):
    """One step of every camera: {name: the composed answer}.

    `views` in the same order in every step, the one that sees the most ground first; `engine(v)`:
    the engine's frame of a view, linear RGBA in the units `k_rgb`; `dt`: s since the step before
    (0 at the first); `out(v)`: the file of a view's image, or None."""
    # 1. every Earth of the step, before anything is drawn: the server's work overlaps the
    #    engine's, and all the cameras' samples are of the same instant
    asked = {v.name: server.earth(v.pose, v.K, v.width, v.height, stage, utc, scale=1.0,
                                  supersample=v.supersample, sequence=v.name)
             for v in views}  # fmt: skip
    # 2. each frame on its way as soon as the engine has it, without waiting for its image: the
    #    server composes it while the engine draws the next camera
    sent = {}
    for v in views:
        rgba = engine(v)
        sent[v.name] = server.compose_async(
            v.pose, v.K, v.width, v.height, stage, utc, rgba, k_rgb, scale=1.0,
            supersample=v.supersample, sequence=v.name, dt=dt, earth=asked[v.name], reply=reply,
            out=out(v) if out else None, sensor=v.sensor)  # fmt: skip
    # 3. the images: a closed loop needs them here; without one, collect them a step later
    return {name: pending.result() for name, pending in sent.items()}


# --- the other ways, to compare ------------------------------------------------------------------


def draw_step_in_turn(server, views, stage, utc, dt, engine, k_rgb, reply="raw", out=None,
                      one_name=False):  # fmt: skip
    """The same images asked for one after another, nothing ahead."""
    answers = {}
    for v in views:
        rgba = engine(v)
        answers[v.name] = server.compose(
            v.pose, v.K, v.width, v.height, stage, utc, rgba, k_rgb, scale=1.0,
            supersample=v.supersample, sequence="" if one_name else v.name, dt=dt, reply=reply,
            out=out(v) if out else None, sensor=v.sensor)  # fmt: skip
    return answers


def run(server, way, views, steps, step_s, engine, reply="raw", out=None):
    """The steps drawn in a way: their times (ms), how many Earths asked ahead were used, and the
    last step's answers."""
    times, used, answers = [], 0, {}
    for i, (stage, utc) in enumerate(steps):
        named = (lambda v, i=i: out / v.name / f"{i:05d}.png") if out else None
        t0 = time.perf_counter()
        args = (server, views, stage, utc, step_s if i else 0.0, engine, server.k_rgb, reply, named)
        if way == "together":
            answers = draw_step(*args)
        else:
            answers = draw_step_in_turn(*args, one_name=way == "one-name")
        times.append(1e3 * (time.perf_counter() - t0))
        used += sum(bool(a.get("earth_reused")) for a in answers.values())
    return times, used, answers


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--globe", required=True, help="the global product, as the server sees it")
    parser.add_argument("--tiles", help="a tiled product, as the server sees it")
    parser.add_argument("--server-python", default="python3",
                        help="the Python that runs `orbital-worlds serve` (a POSIX path: through "
                        "WSL on Windows)")
    parser.add_argument("--server-vram", type=float, default=13.0, help="(GB)")
    parser.add_argument("--server-tiled-px", type=int, default=7168)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ways", nargs="+", choices=WAYS, default=["together", "in-turn"])
    parser.add_argument("--cameras", type=int, default=3, help="the exterior one and the wrists'")
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080), help="the exterior's")
    parser.add_argument("--wrist-size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--wrist-sensor", help="the wrists' cameras as real ones: a profile of "
                        "orbital_worlds.sensor (navcam, navcam-rgb); the exterior stays a picture")
    parser.add_argument("--supersample", type=int, default=2,
                        help="rays a pixel and side where the reuse has no samples")
    parser.add_argument("--engine-ms", type=float, default=10.0,
                        help="the stand-in engine's time for a frame")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--warm-up", type=int, default=40,
                        help="steps left out of the figures: the kernels, the patches and the "
                        "histories are made in them")
    parser.add_argument("--step-s", type=float, default=0.1)
    parser.add_argument("--utc", default="2026-09-22T22:20:00Z")
    parser.add_argument("--lat", type=float, default=21.0)
    parser.add_argument("--lon", type=float, default=-157.5)
    parser.add_argument("--altitude-km", type=float, default=420.0)
    parser.add_argument("--images", action="store_true",
                        help="write every image under <output>/<way>/<camera> (the server does, "
                        "behind its answers)")
    a = parser.parse_args()
    if a.steps <= a.warm_up:
        parser.error("--steps: more than --warm-up")
    views = servicer(a.cameras, *a.size, *a.wrist_size, a.supersample,
                     a.wrist_sensor)  # fmt: skip
    frames = panels(views)

    def engine(view):  # your engine's render of this view goes here
        time.sleep(1e-3 * a.engine_ms)
        return frames[view.name]

    a.output.mkdir(parents=True, exist_ok=True)
    report = {}
    for way in a.ways:
        reuse = "none" if way == "one-name" else "world"
        server = EarthServer.start(a.globe, a.server_python, tiles=a.tiles, vram=a.server_vram,
                                   tiled_px=a.server_tiled_px if a.tiles else None,
                                   quality="realtime", reuse=reuse,
                                   reanchor="whole" if reuse == "world" else None)  # fmt: skip
        try:
            steps = scene_steps(a.steps, a.step_s, a.utc, a.lat, a.lon, a.altitude_km)
            times, used, _ = run(server, way, views, steps, a.step_s, engine,
                                 reply="none" if a.images else "raw",
                                 out=a.output / way if a.images else None)  # fmt: skip
            if a.images:
                server.flush()
        finally:
            server.close()
        steady = times[a.warm_up :]
        report[way] = {"cameras": len(views), "step_ms": statistics.median(steady),
                       "p90_ms": float(np.percentile(steady, 90)), "max_ms": max(steady),
                       "engine_ms": a.engine_ms * len(views),
                       "earths_asked_ahead_used": used, "images": a.steps * len(views),
                       "all_ms": times}  # fmt: skip
        r = report[way]
        print(f"{way}: {r['step_ms']:.1f} ms a step of {len(views)} cameras (p90 "
              f"{r['p90_ms']:.1f}, the slowest {r['max_ms']:.1f}), {r['engine_ms']:.0f} of them "
              f"the engine's; {used} of {r['images']} Earths asked ahead and used", flush=True)
    (a.output / "several.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
