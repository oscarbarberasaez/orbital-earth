"""A render engine's stage placed on the Earth: the common ground of the Blender, MuJoCo and
Isaac Sim examples, and of anything else that renders objects (a satellite, a robot arm) for
orbital-worlds to compose the Earth behind them.

Needs NumPy alone (no PyTorch): import it from the Python of Blender, MuJoCo or Isaac Sim.

The contract between an engine and orbital-worlds is a *run* folder:

- ``run.json``: the image size and intrinsics ``K`` (pixels), the stage-to-ECEF transform
  ``world_to_ecef`` (4 x 4, metres), the light's radiometric calibration ``k_rgb`` (the
  engine's pixel value of a white Lambertian panel square to the Sun, per unit albedo), and
  one entry per frame: its ``name``, its ``utc`` instant and its camera pose
  ``world_from_camera`` (4 x 4, the OpenGL/USD/Blender/MuJoCo convention: the camera looks
  along its -Z with +Y up), and its own ``world_to_ecef`` when the stage moves (a stage that
  rides along an orbit), and its ``gain`` when the engine raised all its lights by it for
  that frame (an 8-bit engine in the Earth's shadow; the composition divides by it);
- ``<name>.npy`` per frame: the object's linear radiance and alpha (H x W x 4, float32, the
  colour not premultiplied by the alpha; 0 alpha where the Earth shows).

``examples/compose.py`` renders the Earth for each frame's camera, in the units of the light
(``k_rgb``), and composes the object over it.

The stage (the engine's world) is a local frame centred on the object: East-North-Up at the
point below it (``StageFrame.enu``: X east, Y north, Z up, metres), or the orbital LVLH frame
(``StageFrame.lvlh``: X along the velocity, Z towards the zenith). The Sun and the Earth's
nadir are directions in it; at metres from its origin the Earth's curvature does not show.

The Earth's shadow: `orbital_worlds.eclipse.sunlight_approx` (NumPy alone) scales the engine's
sun in an eclipse. The engine's sun is set for 1 AU, as the renderer's units are; times
`orbital_worlds.frames.sun_irradiance(when)` it follows the Earth-Sun distance (±3.4 % over the
year), as the Earth's light does.

The Earth's light (earthshine) changes along the orbit and with time: what is below, day or
night. A single map (`orbital-worlds environment`) holds near the place and instant it was made
for (`environment_offset`); for a run that moves or lasts, a *series* of maps follows it:

1. the engine writes the plan, the object's place, instant and stage axes every few seconds
   along its run (`write_environment_plan`, into a folder);
2. `orbital-worlds environments --plan <folder>/plan.json --globe <globe>` renders one map per
   entry, in the stage's axes, beside it (with PyTorch; one renderer for all);
3. the engine lights each frame with the maps on either side of its instant, blended linearly
   in time (`EnvironmentSeries.at`).
"""

import contextlib
import json
import os
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np

from .constants import GM
from .frames import as_utc, eci_to_ecef, enu_axes, geodetic_to_ecef, intrinsics, sun_direction

__all__ = ["StageFrame", "RunWriter", "EnvironmentSeries", "circular_orbit",
           "environment_offset", "look_at_gl", "intrinsics", "read_hdr", "write_environment_plan"]


@dataclass
class StageFrame:
    """A stage placed in ECEF: its origin (m) and its axes (columns, unit vectors)."""

    origin: np.ndarray
    axes: np.ndarray

    @classmethod
    def enu(cls, lat_deg, lon_deg, altitude_m):
        """East-North-Up at a geodetic point and altitude (the object there)."""
        return cls(np.asarray(geodetic_to_ecef(lat_deg, lon_deg, altitude_m), np.float64),
                   np.asarray(enu_axes(lat_deg, lon_deg), np.float64))  # fmt: skip

    @classmethod
    def lvlh(cls, position_ecef, velocity_ecef):
        """The orbital frame at a position (m) and velocity (m/s, Earth-fixed or inertial):
        X along the velocity's horizontal part, Z the zenith, Y completing the right hand."""
        p = np.asarray(position_ecef, np.float64)
        z = p / np.linalg.norm(p)
        v = np.asarray(velocity_ecef, np.float64)
        x = v - (v @ z) * z
        x /= np.linalg.norm(x)
        return cls(p, np.stack([x, np.cross(z, x), z], axis=1))

    @property
    def world_to_ecef(self):
        """The 4 x 4 transform of stage points to ECEF."""
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.axes, self.origin
        return m

    def sun(self, when):
        """Unit vector to the Sun in the stage at `when` (UTC)."""
        return self.axes.T @ sun_direction(as_utc(when), "ecef")

    def sunlight(self, when):
        """The Sun's light (3,) at the stage's origin, relative to its value at 1 AU: on the date,
        dimmed and reddened by the Earth's shadow (`eclipse.sunlight_approx`)."""
        from .eclipse import sunlight_approx
        from .frames import sun_irradiance

        return sunlight_approx(self.origin, self.axes @ self.sun(when)) * sun_irradiance(when)

    @staticmethod
    def from_eci(when):
        """The rotation (3 x 3) from ECI to the body's fixed frame at `when`."""
        return eci_to_ecef(when)

    def nadir(self):
        """Unit vector to the Earth's centre in the stage (the Earth's direction)."""
        return self.axes.T @ (-self.origin / np.linalg.norm(self.origin))

    def to_ecef(self, point):
        return self.axes @ np.asarray(point, np.float64) + self.origin


def circular_orbit(start, lat, lon, altitude_m, inclination_deg):
    """A circular orbit through (lat, lon, altitude) at `start` (UTC), heading north-east: a
    function of the time from the start (s) giving the ECEF position (m) and inertial velocity
    (m/s, in ECEF axes); `StageFrame.lvlh(*orbit(t))` is the stage riding it."""
    import math

    start = as_utc(start)
    p0 = np.asarray(geodetic_to_ecef(lat, lon, altitude_m), np.float64)
    r = np.linalg.norm(p0)
    east, north, _ = enu_axes(lat, lon).T
    sin_az = np.clip(math.cos(math.radians(inclination_deg)) / math.cos(math.radians(lat)), -1, 1)
    heading = sin_az * east + math.sqrt(1 - sin_az**2) * north  # azimuth from north
    to_eci = eci_to_ecef(start).T
    r0, v0 = to_eci @ p0, to_eci @ heading
    h = np.cross(r0, v0)
    along = np.cross(h / np.linalg.norm(h), r0)  # r0 turned by 90 deg in the orbit's plane
    n = math.sqrt(GM / r**3)

    def state(t):
        c, s = math.cos(n * t), math.sin(n * t)
        to_ecef = eci_to_ecef(start + timedelta(seconds=t))
        return to_ecef @ (r0 * c + along * s), to_ecef @ ((-r0 * s + along * c) * n)

    return state


def _map_position(meta):
    if "position_ecef" in meta:
        return np.asarray(meta["position_ecef"], np.float64)
    return np.asarray(geodetic_to_ecef(meta["lat"], meta["lon"], 1e3 * meta["altitude_km"]))


def environment_offset(environment, position_ecef, when):
    """How far a frame (its object at `position_ecef`, m, at `when`) is from the place and
    instant an `orbital-worlds environment` map was made for (its .json beside the .hdr): (km,
    s), or None without the .json. The map's earthshine is the Earth seen from there and then:
    for a frame far from it (an object that travelled along its orbit, a long time span, an
    eclipse entered since), use a series of maps (EnvironmentSeries)."""
    sidecar = Path(environment).with_suffix(".json")
    if not sidecar.exists():
        return None
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    km = float(np.linalg.norm(np.asarray(position_ecef, np.float64) - _map_position(meta))) / 1e3
    return km, abs((as_utc(when) - as_utc(meta["utc"])).total_seconds())


def write_environment_plan(folder, start, end, frame_at, step_s=1.0, width=512):
    """The plan of a series of earthshine maps (folder/plan.json): one every `step_s` seconds
    from `start` to `end` (UTC, both included), each at the place and in the axes of the stage
    `frame_at(when)` (a StageFrame) then. Returns the plan's path."""
    start, end = as_utc(start), as_utc(end)
    span = max((end - start).total_seconds(), 0.0)
    count = int(np.ceil(span / step_s - 1e-9)) + 1 if span > 0 else 1
    maps = []
    for i in range(count):
        when = start + timedelta(seconds=min(i * step_s, span))
        frame = frame_at(when)
        maps.append({"name": f"env{i:05d}", "utc": when.isoformat().replace("+00:00", "Z"),
                     "position_ecef": np.asarray(frame.origin).tolist(),
                     "axes": np.asarray(frame.axes).tolist()})  # fmt: skip
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "plan.json"
    plan = {"width": int(width), "step_s": float(step_s), "maps": maps}
    path.write_text(json.dumps(plan, indent=1) + "\n", encoding="utf-8")
    return path


class EnvironmentSeries:
    """A series of earthshine maps made from a plan (write_environment_plan, then `orbital-worlds
    environments`): the maps on either side of an instant and their weights."""

    def __init__(self, folder):
        self.folder = Path(folder)
        plan = json.loads((self.folder / "plan.json").read_text(encoding="utf-8"))
        self.maps = plan["maps"]
        missing = [m["name"] for m in self.maps if not self.path(m["name"]).exists()]
        if missing:
            raise FileNotFoundError(f"{self.folder}: {len(missing)} maps not made yet (first "
                                    f"{missing[0]}): run `orbital-worlds environments --plan "
                                    f"{self.folder / 'plan.json'} --globe <globe>`")
        t0 = as_utc(self.maps[0]["utc"])
        self.seconds = np.array([(as_utc(m["utc"]) - t0).total_seconds() for m in self.maps])
        sidecar = self.path(self.maps[0]["name"]).with_suffix(".json")
        self.k_env = json.loads(sidecar.read_text(encoding="utf-8"))["k_rgb"]

    def path(self, name):
        return self.folder / f"{name}.hdr"

    def at(self, when):
        """[(path, weight), ...]: the one or two maps whose blend (linear in time) is the
        Earth's light at `when`; the first or last map outside the series."""
        s = (as_utc(when) - as_utc(self.maps[0]["utc"])).total_seconds()
        if len(self.maps) == 1 or s <= self.seconds[0]:
            return [(self.path(self.maps[0]["name"]), 1.0)]
        if s >= self.seconds[-1]:
            return [(self.path(self.maps[-1]["name"]), 1.0)]
        i = int(np.searchsorted(self.seconds, s, side="right")) - 1
        w = float((s - self.seconds[i]) / (self.seconds[i + 1] - self.seconds[i]))
        return [(self.path(self.maps[i]["name"]), 1.0 - w),
                (self.path(self.maps[i + 1]["name"]), w)]  # fmt: skip


def read_hdr(path):
    """A Radiance .hdr (RGBE, flat or run-length encoded) as float32 (H, W, 3), top row first:
    an earthshine map read without OpenCV."""
    data = Path(path).read_bytes()
    pos = 0
    while True:  # the header, to its blank line, then the resolution line
        end = data.index(b"\n", pos)
        line, pos = data[pos:end], end + 1
        if not line.strip():
            break
    end = data.index(b"\n", pos)
    parts, pos = data[pos:end].split(), end + 1
    if parts[0] != b"-Y" or parts[2] != b"+X":
        raise ValueError(f"{path}: unsupported orientation {parts}")
    h, w = int(parts[1]), int(parts[3])
    rgbe = np.empty((h, w, 4), np.uint8)
    buf = np.frombuffer(data, np.uint8)
    for y in range(h):
        if w < 8 or w > 0x7FFF or buf[pos] != 2 or buf[pos + 1] != 2 or buf[pos + 2] & 0x80:
            rgbe[y] = buf[pos : pos + 4 * w].reshape(w, 4)  # flat
            pos += 4 * w
            continue
        pos += 4
        for c in range(4):  # run-length encoded, one channel after another
            x = 0
            while x < w:
                count = int(buf[pos])
                if count > 128:
                    rgbe[y, x : x + count - 128, c] = buf[pos + 1]
                    x, pos = x + count - 128, pos + 2
                else:
                    rgbe[y, x : x + count, c] = buf[pos + 1 : pos + 1 + count]
                    x, pos = x + count, pos + 1 + count
    exponent = rgbe[..., 3].astype(np.int32)
    scale = np.where(exponent > 0, np.ldexp(1.0, exponent - 136), 0.0)
    return (rgbe[..., :3] * scale[..., None]).astype(np.float32)


def look_at_gl(eye, target, up=(0.0, 0.0, 1.0)):
    """The 4 x 4 world-from-camera pose of a camera at `eye` looking at `target`, in the
    OpenGL convention of Blender, MuJoCo and USD (it looks along its -Z, +Y up)."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    if np.linalg.norm(right) < 1e-9:  # looking along `up`: any right angle
        right = np.cross((1.0, 0.0, 0.0) if abs(back[0]) < 0.9 else (0.0, 1.0, 0.0), back)
    right /= np.linalg.norm(right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(back, right), back, eye
    return m


_FRAMES_MARK = "orbital-worlds: the frames' entries"


@dataclass
class RunWriter:
    """Writes a run folder (see the module docstring) frame by frame. run.json is complete
    after every frame: each frame's entry is written in place before the file's end (the same
    bytes as writing it all again, in a time that does not grow with the run), the whole file
    again only when something before the entries changed (`extra`, `frames` replaced, the file
    changed by someone else). `background`: each frame's .npy written in a worker thread
    (the same file; `wait` for it before reading it, `close` at the end); the array given to
    `add` is then kept until written: do not write into it. `arrays` False: run.json's entries
    alone, no .npy (a run whose composed images are kept instead; `add`'s rgba unused)."""

    folder: Path
    width: int
    height: int
    K: np.ndarray
    frame: StageFrame
    engine: str = ""
    k_rgb: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    extra: dict = field(default_factory=dict)
    frames: list = field(default_factory=list)
    background: bool = False
    arrays: bool = True

    def __post_init__(self):
        self.folder = Path(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._pool, self._writes = None, {}  # frame name -> its .npy's future
        self._disk = None  # what run.json holds: (frames list, count, head, tail, bytes)
        self._file = None  # run.json, kept open between frames

    def add(self, name, utc, world_from_camera, rgba=None, frame=None, **extra):
        """A frame: its linear radiance and alpha (H x W x 4; not premultiplied; unused without
        `arrays`); `frame`: the stage's StageFrame at this frame when it moves (else the run's);
        `extra`: more of the frame's entry (JSON values)."""
        if self.arrays:
            rgba = np.asarray(rgba, np.float32)
            if rgba.shape != (self.height, self.width, 4):
                raise ValueError(
                    f"frame {name}: {rgba.shape}, not ({self.height}, {self.width}, 4)")
            path = self.folder / f"{name}.npy"
            if not self.background:
                np.save(path, rgba)
        entry = {"name": name, "utc": str(utc),
                 "world_from_camera": np.asarray(world_from_camera).tolist(), **extra}
        if frame is not None:
            entry["world_to_ecef"] = frame.world_to_ecef.tolist()
        self.frames.append(entry)
        self._append(entry)
        # after run.json: its few bytes not queued behind the frame's
        if self.arrays and self.background:
            self._check_writes()
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self._pool = ThreadPoolExecutor(2, thread_name_prefix="run-writer")
            self.wait(name)  # (the same name again: in order)
            self._writes[name] = self._pool.submit(np.save, path, rgba)

    def wait(self, name=None):
        """Wait for the .npy of frame `name` (default: of every frame) being written in the
        background; its error, if it failed."""
        names = list(self._writes) if name is None else [name]
        for n in names:
            future = self._writes.pop(n, None)
            if future is not None:
                future.result()

    def _check_writes(self):
        for n in [n for n, f in self._writes.items() if f.done()]:
            self._writes.pop(n).result()

    def close(self):
        """Wait for the frames written in the background and leave run.json complete."""
        self.wait()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        if not self._current():
            self.save()
        self._release()

    def _release(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __del__(self):
        with contextlib.suppress(Exception):
            self._release()

    def _run(self, frames):
        return {"engine": self.engine, "width": self.width, "height": self.height,
                "K": np.asarray(self.K).tolist(),
                "world_to_ecef": self.frame.world_to_ecef.tolist(),
                "k_rgb": [float(x) for x in self.k_rgb], "frames": frames, **self.extra}

    def _ends(self):
        """run.json's text before and after its frames' entries (with at least one entry)."""
        text = json.dumps(self._run([_FRAMES_MARK]), indent=1)
        head, tail = text.split(json.dumps(_FRAMES_MARK))
        return head, tail

    @staticmethod
    def _bytes(text):
        # as Path.write_text writes it: the platform's line ends
        return text.replace("\n", os.linesep).encode("utf-8")

    def _on_disk(self):
        """run.json's size if it is still the file this writer wrote, else None."""
        d = self._disk
        if d is None or self._file is None:
            return None
        try:
            held = os.fstat(self._file.fileno())
            if held.st_ino == os.stat(self.folder / "run.json").st_ino and held.st_size == d[4]:
                return held.st_size
        except (OSError, ValueError):
            pass
        return None

    def _current(self):
        d = self._disk
        return d is not None and d[0] is self.frames and d[1] == len(self.frames) and (
            self._on_disk() is not None)

    def _append(self, entry):
        d = self._disk
        if (d is None or d[0] is not self.frames or d[1] != len(self.frames) - 1 or d[1] == 0
                or self._on_disk() is None):  # fmt: skip
            self.save()
            return
        head, tail = self._ends()
        if (head, tail) != (d[2], d[3]):
            self.save()
            return
        added = self._bytes(",\n  " + json.dumps(entry, indent=1).replace("\n", "\n  "))
        tail_bytes = self._bytes(tail)
        # through the file kept open: opening it again can take ms (a virus scanner busy with
        # the frame just written)
        self._file.seek(d[4] - len(tail_bytes))
        self._file.write(added + tail_bytes)
        self._file.truncate()
        self._file.flush()
        self._disk = (self.frames, len(self.frames), head, tail, d[4] + len(added))

    def save(self):
        """run.json written whole."""
        data = self._bytes(json.dumps(self._run(self.frames), indent=1))
        self._release()
        path = self.folder / "run.json"
        path.write_bytes(data)
        self._file = open(path, "r+b")  # noqa: SIM115 (kept open for the next frames)
        head, tail = self._ends()
        self._disk = (self.frames, len(self.frames), head, tail, len(data))

