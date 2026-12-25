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

"body": "moon" or "mars" (optional; "earth" by default): the step orbits it, "eci" being then the
J2000 axes from its centre and "ecef" its fixed frame (orbital_worlds.moon.frames, .mars.frames).

More vehicles in the same scene (a formation, a crossing), optional, each with its own pose:

     "objects": [{"id": "deputy-1",            # unique in the step, stable from step to step
                  "frame": "stage",             # its pose's frame: "stage", "target", "eci"
                                                # or "ecef" (required: no default)
                  "position": [x, y, z],        # m (eci/ecef: absolute, as the target's)
                  "quaternion_wxyz": [w, x, y, z],  # its axes in that frame (default: 1 0 0 0)
                  "asset": "deputy.obj",        # optional: the engine's reference to
                                                # the model it draws, a non-empty string
                                                # (default: null, the target's own model)
                  "active": true}]              # optional (false: drawn nowhere, no shadow)

"objects" absent or null: none; anything else but a list is an error (0, false, "" or {}
included). "position" is required in every entry, inactive ones too (checked, not drawn).

"target" is the target's body frame (an object docked to it moves with its attitude). Every
object becomes a `SceneObject` posed in the stage (`Step.objects`), the target staying the
stage's reference at its origin; without "objects" a step is what it was. An engine prepares
its scene once, from the first step (`ObjectRoster`): that step declares every object the run
will have (those that come later as "active": false), a later step may leave one out (inactive
there) but not bring a new id, nor change an id's asset: an entry of a later step gives the
first step's "asset" again (leaving "asset" out there is null, the target's model: a change
unless the first step's was null too). The labels an engine can tell them apart by (the
target 1, the objects 2, 3, ...) are uint16: at most MAX_OBJECTS objects. `crossing_steps`
makes a reproducible crossing of vehicles in front of a camera
(`python -m orbital_worlds.steps --crossing 2`).

`read_steps` reads such a stream (a file, or "-": the standard input, one step after the other
as the simulation sends them); `reply` answers each rendered step on the standard output with
a line `ORBITAL_WORLDS_REPLY {json}` (the paths of what was written), which a simulation that
started the engine reads (orbital_worlds.client.EngineSession): a closed loop. `demo_steps`
makes the examples' trajectory (a circular orbit, a tumbling target, a camera closing in along
the V-bar) in the same format: `python -m orbital_worlds.steps > steps.jsonl` shows it.
"""

import json
import math
import sys
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from .frames import as_utc
from .stage import StageFrame, circular_orbit, look_at_gl

BODIES = ("earth", "moon", "mars")  # a step's "body": what it orbits

REPLY = "ORBITAL_WORLDS_REPLY "

OBJECT_FRAMES = ("stage", "target", "eci", "ecef")
MAX_OBJECTS = 65534  # the target is label 1, the objects 2..65535: uint16 labels

__all__ = ["Step", "SceneObject", "ObjectRoster", "demo_steps", "crossing_steps",
           "crossing_lanes", "read_steps",
           "reply", "object_dict", "quaternion_to_matrix", "matrix_to_quaternion", "REPLY",
           "OBJECT_FRAMES", "MAX_OBJECTS"]  # fmt: skip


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


@dataclass(eq=False)
class SceneObject:
    """A vehicle of the scene besides the target: its stable `id`, its `pose` in the stage
    (4 x 4: its axes and position, m), whether it is `active` (drawn) at this step, the
    engine's `asset` reference (None: the target's model), the `frame` it came in and its own
    fields (`raw`)."""

    id: str
    pose: np.ndarray
    active: bool = True
    asset: str | None = None
    frame: str = "stage"
    raw: dict = field(default_factory=dict)


def _real(x):
    """A JSON number (or a NumPy one): not a bool, nor a number written as a string."""
    return isinstance(x, int | float | np.integer | np.floating) and not isinstance(x, bool)


def _vector(value, size, what):
    """`size` finite real numbers (a list, a tuple or a numeric NumPy vector) as float64."""
    if isinstance(value, np.ndarray):
        items = value.tolist() if value.ndim == 1 and value.dtype.kind in "iuf" else None
    else:
        items = list(value) if isinstance(value, list | tuple) else None
    v = None
    if items is not None and len(items) == size and all(_real(x) for x in items):
        try:
            v = np.array([float(x) for x in items], np.float64)
        except OverflowError:  # an integer beyond float64
            v = None
    if v is None or not np.all(np.isfinite(v)):
        raise ValueError(f"{what}: {size} finite real numbers, not {value!r}")
    return v


def _body(name):
    """(the stages, the circular orbits) of the body a step orbits. Around the Moon or Mars "eci"
    are the J2000 axes from its own centre, and "ecef" its fixed frame."""
    if name == "earth":
        return StageFrame, circular_orbit
    if name == "moon":
        from .moon import frames

        return frames.MoonStage, frames.circular_orbit
    if name == "mars":
        from .mars import frames

        return frames.MarsStage, frames.circular_orbit
    raise ValueError(f"unknown body {name!r}: one of {BODIES}")


@dataclass
class Step:
    """A step in the engine's terms: its `name`, `utc`, the `stage` (the target's LVLH frame
    placed in ECEF), the target's pose and the camera's (`world_from_camera`, OpenGL) in it,
    4 x 4, the step's own fields (`raw`) and the other vehicles (`objects`, SceneObject, posed
    in the same stage; empty without "objects")."""

    name: str
    utc: str
    stage: StageFrame
    target_pose: np.ndarray
    world_from_camera: np.ndarray
    raw: dict
    objects: tuple = ()

    @property
    def when(self):
        return as_utc(self.utc)

    def object(self, id):
        """The object `id` of this step, or None."""
        return next((o for o in self.objects if o.id == id), None)

    @classmethod
    def from_dict(cls, d, index=0):
        utc = d["utc"]
        when = as_utc(utc)
        frame = d.get("frame", "ecef")
        t = d["target"]
        target_frame = d.get("target_frame", frame if frame != "stage" else "ecef")
        stage_of, _ = _body(d.get("body", "earth"))
        to_ecef = {"ecef": np.eye(3), "eci": stage_of.from_eci(when)}
        if target_frame not in to_ecef:
            raise ValueError(f"step {index}: unknown target_frame {target_frame!r}")
        m = to_ecef[target_frame]
        position = m @ np.asarray(t["position"], np.float64)
        velocity = m @ np.asarray(t["velocity"], np.float64)  # inertial, in ECEF axes
        stage = stage_of.lvlh(position, velocity)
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
        entries = d.get("objects")  # absent or null: none (0, false, "", {}: refused)
        objects = _objects([] if entries is None else entries, stage, target_pose, to_ecef,
                           index)  # fmt: skip
        return cls(d.get("name", f"frame{index:04d}"), str(utc), stage, target_pose,
                   world_from_camera, d, objects)  # fmt: skip


def _objects(entries, stage, target_pose, to_ecef, index):
    """The step's "objects" posed in its stage (see the module docstring)."""
    if not isinstance(entries, list):
        raise ValueError(f"step {index}: \"objects\" is a list, not {type(entries).__name__}")
    out, seen = [], set()
    for k, e in enumerate(entries):
        where = f"step {index}, object {k}"
        if not isinstance(e, dict):
            raise ValueError(f"{where}: an object, not {e!r}")
        oid = e.get("id")
        if not isinstance(oid, str) or not oid.strip():
            raise ValueError(f"{where}: \"id\" must be a non-blank string, not {oid!r}")
        if oid == "target":
            raise ValueError(f"{where}: \"target\" is the target's own id")
        if oid in seen:
            raise ValueError(f"step {index}: object id {oid!r} given twice")
        seen.add(oid)
        frame = e.get("frame")
        if frame not in OBJECT_FRAMES:
            raise ValueError(f"{where} ({oid}): \"frame\" must be one of {OBJECT_FRAMES}, "
                             f"not {frame!r}")  # fmt: skip
        active = e.get("active", True)
        if not isinstance(active, bool):
            raise ValueError(f"{where} ({oid}): \"active\" is true or false, not {active!r}")
        asset = e.get("asset")
        if asset is not None and (not isinstance(asset, str) or not asset):
            raise ValueError(f"{where} ({oid}): \"asset\" is a non-empty string or null, "
                             f"not {asset!r}")  # fmt: skip
        p = _vector(e.get("position"), 3, f"{where} ({oid}) position")
        q = _vector(e.get("quaternion_wxyz", [1, 0, 0, 0]), 4, f"{where} ({oid}) quaternion")
        with np.errstate(over="ignore"):
            norm = np.linalg.norm(q)
        if not np.isfinite(norm):  # finite components whose norm overflows float64
            raise ValueError(f"{where} ({oid}): the quaternion's norm is not finite: {q.tolist()}")
        if norm < 1e-12:
            raise ValueError(f"{where} ({oid}): a zero quaternion")
        local = np.eye(4)
        local[:3, :3], local[:3, 3] = quaternion_to_matrix(q), p
        if frame == "stage":
            pose = local
        elif frame == "target":
            pose = target_pose @ local
        else:  # absolute, in ECI or ECEF
            m = to_ecef[frame]
            pose = np.eye(4)
            pose[:3, :3] = stage.axes.T @ m @ local[:3, :3]
            pose[:3, 3] = stage.axes.T @ (m @ p - stage.origin)
        out.append(SceneObject(oid, pose, active, asset, frame, e))
    return tuple(out)


def object_dict(id, pose, frame, step, asset=None, active=True):
    """An entry of "objects" for a vehicle at `pose` (4 x 4, in the stage of `step`, a Step)
    expressed in `frame` ("stage", "target", "eci" or "ecef"): what a simulation sends, the
    inverse of what Step.from_dict reads."""
    pose = np.asarray(pose, np.float64)
    if frame == "stage":
        local = pose
    elif frame == "target":
        local = np.linalg.inv(step.target_pose) @ pose
    elif frame in ("eci", "ecef"):
        m = step.stage.from_eci(step.when) if frame == "eci" else np.eye(3)
        local = np.eye(4)
        local[:3, :3] = m.T @ step.stage.axes @ pose[:3, :3]
        local[:3, 3] = m.T @ (step.stage.origin + step.stage.axes @ pose[:3, 3])
    else:
        raise ValueError(f"unknown frame {frame!r}: one of {OBJECT_FRAMES}")
    d = {"id": id, "frame": frame, "position": local[:3, 3].tolist(),
         "quaternion_wxyz": matrix_to_quaternion(local[:3, :3])}
    if asset is not None:
        d["asset"] = asset
    if not active:
        d["active"] = False
    return d


class ObjectRoster:
    """The objects an engine prepares its scene with: the first step's, in its order (the
    target first, label 1; object k of the first step, label k + 2; 0 is nothing: uint16
    labels an engine can tell them apart by). `poses(step)` gives, in that order, each
    object's pose at a later step (None where it is inactive or left out); a new id or a
    changed asset is an error (the scene was built without it), and so are more than
    MAX_OBJECTS objects (the labels are uint16)."""

    def __init__(self, first):
        if len(first.objects) > MAX_OBJECTS:
            raise ValueError(f"step {first.name}: {len(first.objects)} objects, more than the "
                             f"{MAX_OBJECTS} uint16 labels can number")  # fmt: skip
        self.ids = [o.id for o in first.objects]
        self.assets = {o.id: o.asset for o in first.objects}
        self.first = {o.id: o for o in first.objects}
        self.labels = {"target": 1, **{oid: k + 2 for k, oid in enumerate(self.ids)}}

    def __len__(self):
        return len(self.ids)

    def poses(self, step):
        given = {o.id: o for o in step.objects}
        for oid, o in given.items():
            if oid not in self.assets:
                raise ValueError(f"step {step.name}: object {oid!r} was not in the first step "
                                 "(declare it there, \"active\": false until it appears)")
            if o.asset != self.assets[oid]:
                raise ValueError(f"step {step.name}: object {oid!r} changes its asset from "
                                 f"{self.assets[oid]!r} to {o.asset!r}")  # fmt: skip
        return [given[oid].pose if oid in given and given[oid].active else None
                for oid in self.ids]  # fmt: skip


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
               start_m=40.0, end_m=14.0, look_down_deg=15.0, body="earth"):
    """The examples' trajectory as steps (dicts, "frame": "eci"): the target on a circular orbit
    through (lat, lon) at `utc`, tumbling at `spin_deg_s` (body axes); the camera closing in
    along the V-bar, from `start_m` behind to `end_m`, looking down by `look_down_deg` at it.
    A scripted stand-in for a simulation, not a dynamics."""
    start = as_utc(utc)
    stage_of, orbit_of = _body(body)
    orbit = orbit_of(start, lat, lon, 1000.0 * altitude_km, inclination_deg)
    omega = np.radians(spin_deg_s)
    frames = int(round(seconds * fps))
    down = math.tan(math.radians(look_down_deg))
    for i in range(frames):
        t = i / fps
        when = start + timedelta(seconds=t)
        p, v = orbit(t)  # ECEF, inertial velocity in ECEF axes
        stage = stage_of.lvlh(p, v)
        to_eci = stage_of.from_eci(when).T
        # the target's attitude: a constant body rate from the stage's axes at the start
        angle = float(np.linalg.norm(omega)) * t
        k = omega / max(np.linalg.norm(omega), 1e-12)
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        turned = np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx
        u = i / max(1, frames - 1)
        ease = u * u * (3 - 2 * u)
        rng = start_m + (end_m - start_m) * ease
        eye = np.array([-rng, 0.25 * rng * math.sin(math.pi * u), rng * down])
        cam = look_at_gl(eye, (0.0, 0.0, 0.0))
        axes_eci = to_eci @ stage.axes
        yield {"name": f"frame{i:04d}", "utc": when.isoformat().replace("+00:00", "Z"),
               "frame": "eci", **({} if body == "earth" else {"body": body}),
               "target": {"position": (to_eci @ p).tolist(), "velocity": (to_eci @ v).tolist(),
                          "quaternion_wxyz": matrix_to_quaternion(axes_eci @ turned)},
               "camera": {"position": (to_eci @ (p + stage.axes @ eye)).tolist(),
                          "quaternion_wxyz": matrix_to_quaternion(axes_eci @ cam[:3, :3])}}


def crossing_lanes(count, distance_m):
    """The depths (stage X, m) of the n = `count` - 1 vehicles of crossing_steps, ordered by
    depth (the camera at -distance_m, the target at 0): ceil(n / 2) between the camera and the
    target, from -0.8 to -0.1 `distance_m`, and floor(n / 2) beyond it, from 0.1 to 0.8 (a
    group of one at -0.45 or 0.45), except with `count` = 2: the only other vehicle at -0.4,
    in front, none beyond. With an even `count` there is one more in front than beyond."""
    n = count - 1
    if n <= 0:
        return np.zeros(0)
    front, back = (n + 1) // 2, n // 2

    def spread(a, b, k):
        return np.array([0.5 * (a + b)]) if k == 1 else np.linspace(a, b, k)

    lanes = [spread(-0.8 * distance_m, -0.1 * distance_m, front) if n > 1
             else np.array([-0.4 * distance_m])]  # fmt: skip
    if back:
        lanes.append(spread(0.1 * distance_m, 0.8 * distance_m, back))
    return np.concatenate(lanes)


def crossing_steps(count=2, utc="2026-09-22T22:20:00Z", lat=21.0, lon=-157.5, seconds=4.0,
                   fps=10.0, distance_m=45.0, height_m=8.0, half_span_m=25.0, frames=None,
                   asset=None, spin_deg_s=(0.8, 2.0, 1.2), altitude_km=420.0,
                   inclination_deg=51.6):
    """`count` vehicles crossing in front of a camera (dicts, as a simulation sends them): the
    target on the examples' orbit (demo_steps, tumbling; at `altitude_km` and
    `inclination_deg`), the camera still in its stage at
    `distance_m` behind it and `height_m` up, looking at it; the `count` - 1 others
    ("deputy-01", ...) at the depths of crossing_lanes (in front of the target and beyond it;
    with an even `count`, one more in front, and with `count` = 2 only in front), each on the
    camera's line of sight to the target (the line carried past it for those beyond), crossing
    it sideways (stage Y) from +-`half_span_m` at the first step to -+ at the last, uniformly
    in the step index, neighbours in opposite ways: all of them line up on the target halfway
    through, the nearer hiding the farther. That instant is a step only when the number of
    steps is odd; with an even number (the default, 40) the two middle steps have them at
    +-`half_span_m` / (steps - 1) on either side of it. Their poses are given
    in `frames` (cycled; default: "stage", "eci", "ecef", "target", to exercise each), the
    same scene in any of them. A scripted stand-in for a simulation. `count` >= 1."""
    if isinstance(count, bool) or not isinstance(count, int | np.integer) or count < 1:
        raise ValueError(f"crossing_steps: count is the number of vehicles (>= 1), not {count!r}")
    frames = tuple(frames or OBJECT_FRAMES)
    lanes = crossing_lanes(count, distance_m)
    eye = np.array([-distance_m, 0.0, height_m])
    camera = look_at_gl(eye, (0.0, 0.0, 0.0))
    base = list(demo_steps(utc, lat, lon, altitude_km, inclination_deg, seconds=seconds,
                           fps=fps, spin_deg_s=spin_deg_s))  # fmt: skip
    for i, d in enumerate(base):
        u = i / max(1, len(base) - 1)
        step = Step.from_dict(d, i)
        d = {**d, "camera": {"world_from_camera": camera.tolist()}}
        objects = []
        for k, x in enumerate(lanes):
            pose = np.eye(4)
            way = 1.0 if k % 2 == 0 else -1.0
            # on the line of sight from the camera to the target, offset sideways
            pose[:3, 3] = [x, way * half_span_m * (1 - 2 * u), height_m * (-x / distance_m)]
            objects.append(object_dict(f"deputy-{k + 1:02d}", pose, frames[k % len(frames)],
                                       step, asset))  # fmt: skip
        if objects:
            d["objects"] = objects
        yield d


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write the examples' trajectory as steps "
                                     "(JSON lines) on the standard output.")
    parser.add_argument("--utc", default="2026-09-22T22:20:00Z")
    parser.add_argument("--body", choices=BODIES, default="earth",
                        help="what it orbits (the Moon: --altitude-km 114 sees it as 420 km over "
                        "the Earth do)")
    parser.add_argument("--lat", type=float, default=21.0)
    parser.add_argument("--lon", type=float, default=-157.5)
    parser.add_argument("--altitude-km", type=float, default=420.0)
    parser.add_argument("--inclination-deg", type=float, default=51.6)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--crossing", type=int, metavar="N",
                        help="instead, N vehicles crossing in front of a still camera "
                        "(crossing_steps: the target and N - 1 others)")
    a = parser.parse_args()
    if a.crossing is not None:
        if a.body != "earth":
            parser.error("--crossing: around the Earth alone")
        if a.crossing < 1:
            parser.error(f"--crossing N: N >= 1 vehicles, not {a.crossing}")
        made = crossing_steps(a.crossing, a.utc, a.lat, a.lon, a.seconds, a.fps,
                              altitude_km=a.altitude_km, inclination_deg=a.inclination_deg)
    else:
        made = demo_steps(a.utc, a.lat, a.lon, a.altitude_km, a.inclination_deg, a.seconds,
                          a.fps, body=a.body)  # fmt: skip
    for s in made:
        print(json.dumps(s))
