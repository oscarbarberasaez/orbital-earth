"""The steps an engine renders: the state of the scene at each frame, sent by the simulation
that runs outside (its dynamics, manoeuvres and control are its own), with NumPy alone.

A step is one JSON object (one line of a JSON-lines stream):

    {"name": "frame0007",                      # optional (default: frame<index>)
     "utc": "2026-09-22T22:20:00.7Z",
     "frame": "eci",                           # the frame of what follows: "eci" or "ecef"
     "target": {"position": [x, y, z],         # m
                "velocity": [vx, vy, vz],      # m/s, inertial (expressed in that frame)
                "quaternion_wxyz": [w, x, y, z]},  # the body's axes in that frame
     "camera": {"position": [x, y, z],         # the servicer's camera, m
                "quaternion_wxyz": [w, x, y, z]}}  # its axes: it looks along -Z, +Y up

The engine renders in the target's LVLH frame at that step (`Step.stage`: X along the
velocity, Z the zenith, the target at its origin), so a manoeuvre of the target moves the stage
with it, and the camera wherever the servicer has put it. With "frame": "stage" the target's
attitude and the camera are given in that LVLH stage instead (the camera in metres from the
target), and the target's position and velocity in "target_frame" ("eci" or "ecef"). The
camera may also come as "world_from_camera" (4 x 4, in the stage).

`read_steps` reads such a stream (a file, or "-": the standard input, one step after the other
as the simulation sends them); `reply` answers each rendered step on the standard output with
a line `ORBITAL_EARTH_REPLY {json}` (the paths of what was written), which a simulation that
started the engine reads (orbital_earth.client.EngineSession): a closed loop. `demo_steps`
makes the examples' trajectory (a circular orbit, a tumbling target, a camera closing in along
the V-bar) in the same format: `python -m orbital_earth.steps > steps.jsonl` shows it.
"""

import json
import math
import sys
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from .frames import as_utc, eci_to_ecef
from .stage import StageFrame, circular_orbit, look_at_gl

REPLY = "ORBITAL_EARTH_REPLY "

__all__ = ["Step", "demo_steps", "read_steps", "reply", "quaternion_to_matrix",
           "matrix_to_quaternion", "REPLY"]  # fmt: skip


def quaternion_to_matrix(q):
    """The rotation (3 x 3, columns the body's axes) of a unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_to_quaternion(m):
    """The unit quaternion (w, x, y, z) of a rotation matrix (columns the body's axes)."""
    m = np.asarray(m, np.float64)
    t = np.trace(m)
    if t > 0:
        s = 2 * math.sqrt(1 + t)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return (q if q[0] >= 0 else -q).tolist()


@dataclass
class Step:
    """A step in the engine's terms: its `name`, `utc`, the `stage` (the target's LVLH frame
    placed in ECEF), the target's pose and the camera's (`world_from_camera`, OpenGL) in it,
    4 x 4, and the step's own fields (`raw`)."""

    name: str
    utc: str
    stage: StageFrame
    target_pose: np.ndarray
    world_from_camera: np.ndarray
    raw: dict

    @property
    def when(self):
        return as_utc(self.utc)

    @classmethod
    def from_dict(cls, d, index=0):
        utc = d["utc"]
        when = as_utc(utc)
        frame = d.get("frame", "ecef")
        t = d["target"]
        target_frame = d.get("target_frame", frame if frame != "stage" else "ecef")
        to_ecef = {"ecef": np.eye(3), "eci": eci_to_ecef(when)}
        if target_frame not in to_ecef:
            raise ValueError(f"step {index}: unknown target_frame {target_frame!r}")
        m = to_ecef[target_frame]
        position = m @ np.asarray(t["position"], np.float64)
        velocity = m @ np.asarray(t["velocity"], np.float64)  # inertial, in ECEF axes
        stage = StageFrame.lvlh(position, velocity)
        # the rotation and translation that take vectors of the step's frame into the stage
        if frame == "stage":
            rot, origin = np.eye(3), np.zeros(3)
        elif frame in to_ecef:
            rot, origin = stage.axes.T @ to_ecef[frame], stage.axes.T @ (
                to_ecef[frame] @ np.asarray(t["position"], np.float64))
        else:
            raise ValueError(f"step {index}: unknown frame {frame!r}")

        def pose(entry, at_origin=False):
            p = np.eye(4)
            p[:3, :3] = rot @ quaternion_to_matrix(entry.get("quaternion_wxyz", [1, 0, 0, 0]))
            if not at_origin:
                p[:3, 3] = rot @ np.asarray(entry["position"], np.float64) - origin
            return p

        target_pose = pose(t, at_origin=True)  # the target at the stage's origin
        c = d["camera"]
        world_from_camera = (np.asarray(c["world_from_camera"], np.float64)
                             if "world_from_camera" in c else pose(c))  # fmt: skip
        return cls(d.get("name", f"frame{index:04d}"), str(utc), stage, target_pose,
                   world_from_camera, d)  # fmt: skip


def read_steps(source):
    """The steps of a JSON-lines stream: a path, "-" (the standard input, read as the
    simulation writes it: a closed loop) or an open text stream."""
    if hasattr(source, "readline"):
        stream = source
    else:
        stream = sys.stdin if str(source) == "-" else open(source, encoding="utf-8")  # noqa: SIM115
    try:
        for index, line in enumerate(stream):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("op") == "quit":
                return
            yield Step.from_dict(d, index)
    finally:
        if stream is not sys.stdin and stream is not source:
            stream.close()


def reply(stream=None, **fields):
    """Answer a rendered step on the standard output (or `stream`): a line the engine's own log
    cannot be mistaken for."""
    stream = stream or sys.stdout
    stream.write(REPLY + json.dumps(fields) + "\n")
    stream.flush()


def demo_steps(utc="2026-09-22T22:20:00Z", lat=21.0, lon=-157.5, altitude_km=420.0,
               inclination_deg=51.6, seconds=20.0, fps=30.0, spin_deg_s=(0.8, 2.0, 1.2),
               start_m=40.0, end_m=14.0, look_down_deg=15.0):
    """The examples' trajectory as steps (dicts, "frame": "eci"): the target on a circular orbit
    through (lat, lon) at `utc`, tumbling at `spin_deg_s` (body axes); the camera closing in
    along the V-bar, from `start_m` behind to `end_m`, looking down by `look_down_deg` at it.
    A scripted stand-in for a simulation, not a dynamics."""
    start = as_utc(utc)
    orbit = circular_orbit(start, lat, lon, 1000.0 * altitude_km, inclination_deg)
    omega = np.radians(spin_deg_s)
    frames = int(round(seconds * fps))
    down = math.tan(math.radians(look_down_deg))
    for i in range(frames):
        t = i / fps
        when = start + timedelta(seconds=t)
        p, v = orbit(t)  # ECEF, inertial velocity in ECEF axes
        stage = StageFrame.lvlh(p, v)
        to_eci = eci_to_ecef(when).T
        # the target's attitude: a constant body rate from the stage's axes at the start
        angle = float(np.linalg.norm(omega)) * t
        k = omega / max(np.linalg.norm(omega), 1e-12)
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        body = np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx
        u = i / max(1, frames - 1)
        ease = u * u * (3 - 2 * u)
        rng = start_m + (end_m - start_m) * ease
        eye = np.array([-rng, 0.25 * rng * math.sin(math.pi * u), rng * down])
        cam = look_at_gl(eye, (0.0, 0.0, 0.0))
        axes_eci = to_eci @ stage.axes
        yield {"name": f"frame{i:04d}", "utc": when.isoformat().replace("+00:00", "Z"),
               "frame": "eci",
               "target": {"position": (to_eci @ p).tolist(), "velocity": (to_eci @ v).tolist(),
                          "quaternion_wxyz": matrix_to_quaternion(axes_eci @ body)},
               "camera": {"position": (to_eci @ (p + stage.axes @ eye)).tolist(),
                          "quaternion_wxyz": matrix_to_quaternion(axes_eci @ cam[:3, :3])}}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write the examples' trajectory as steps "
                                     "(JSON lines) on the standard output.")
    parser.add_argument("--utc", default="2026-09-22T22:20:00Z")
    parser.add_argument("--lat", type=float, default=21.0)
    parser.add_argument("--lon", type=float, default=-157.5)
    parser.add_argument("--altitude-km", type=float, default=420.0)
    parser.add_argument("--inclination-deg", type=float, default=51.6)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=float, default=30.0)
    a = parser.parse_args()
    for s in demo_steps(a.utc, a.lat, a.lon, a.altitude_km, a.inclination_deg, a.seconds, a.fps):
        print(json.dumps(s))
