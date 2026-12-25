"""The Moon or Mars from low orbit through the server, as an engine asks for it, from one or several
cameras: the frames of a satellite's cameras (a stand-in panel for the satellite) as PNG files.

    orbital-worlds moon-download --raw ~/moon/raw          # ~21 GB, once
    orbital-worlds moon-build --raw ~/moon/raw --output ~/moon/product
    python examples/moon_mars_orbit.py --globe ~/moon/product --server-python ~/venv/bin/python \\
        --output runs/moon --cameras 3

Mars's product (`mars-download`, `mars-build`) goes in the same way, with `--body mars`.
114 km over the Moon and 224 km over Mars are what 420 km is over the Earth: the same share of the
radius, so the same horizon and curvature. It is `orbital_worlds.client.EarthServer` with a
MoonStage or a MarsStage in place of a StageFrame, and nothing else: an engine's own
loop changes in that alone (docs/moon.md, docs/mars.md)."""

import argparse
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_worlds.client import EarthServer  # noqa: E402
from orbital_worlds.frames import as_utc, intrinsics  # noqa: E402
from orbital_worlds.mars import frames as mars  # noqa: E402
from orbital_worlds.moon import frames as moon  # noqa: E402
from orbital_worlds.stage import look_at_gl  # noqa: E402

BODIES = {  # its frames, the altitude (km), where the orbit starts: Copernicus, Valles Marineris
    "moon": (moon, moon.MoonStage, 114.0, (2.0, -20.0)),
    "mars": (mars, mars.MarsStage, 224.0, (-14.0, -70.0)),
}
LOOKS = [(1.0, 0.0, -0.45), (0.0, 0.0, -1.0), (-1.0, 0.4, -0.7), (0.3, 1.0, -0.6)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--globe", required=True, help="the product, as the server sees it")
    parser.add_argument("--body", choices=BODIES, default="moon")
    parser.add_argument("--sky-earth",
                        help="the Earth's global product, for its disc in the Moon's sky")
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--utc", default="2026-09-22T12:00:00Z")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--altitude-km", type=float)
    parser.add_argument("--inclination-deg", type=float, default=80.0)
    parser.add_argument("--cameras", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--step-s", type=float, default=1.0)
    parser.add_argument("--panel", action="store_true", help="a grey panel as the satellite")
    parser.add_argument("--no-images", action="store_true", help="time it alone")
    a = parser.parse_args()
    width, height = a.size
    K = intrinsics(width, height, 60.0)
    frame = np.zeros((height, width, 4), np.float32)
    if a.panel:
        frame[height // 3 : 2 * height // 3, width // 3 : width // 2] = (0.4, 0.4, 0.45, 1.0)
    start = as_utc(a.utc)
    frames, Stage, altitude, (lat, lon) = BODIES[a.body]
    lat, lon = lat if a.lat is None else a.lat, lon if a.lon is None else a.lon
    altitude = altitude if a.altitude_km is None else a.altitude_km
    orbit = frames.circular_orbit(start, lat, lon, 1e3 * altitude, a.inclination_deg)
    poses = [look_at_gl((0.0, 0.0, 0.0), look) for look in LOOKS[: a.cameras]]
    server = EarthServer.start(a.globe, a.server_python, sky_earth=a.sky_earth)
    times = []
    try:
        for i in range(a.steps):
            t0 = time.perf_counter()
            when = start + timedelta(seconds=i * a.step_s)
            utc = when.isoformat().replace("+00:00", "Z")
            stage = Stage.lvlh(*orbit(i * a.step_s))
            options = {"scale": 1.0, "supersample": a.supersample}
            # every camera's ground first, then their frames: docs/several-cameras.md's loop
            asked = [server.earth(pose, K, width, height, stage, utc, sequence=f"camera{n}",
                                  **options) for n, pose in enumerate(poses)]  # fmt: skip
            sent = [server.compose_async(
                pose, K, width, height, stage, utc, frame, server.k_rgb, sequence=f"camera{n}",
                dt=a.step_s if i else 0.0, earth=asked[n], reply="none",
                out=None if a.no_images else a.output / f"camera{n}" / f"{i:05d}.png", **options)
                for n, pose in enumerate(poses)]  # fmt: skip
            for pending in sent:
                pending.result()
            times.append(time.perf_counter() - t0)
        server.flush()
    finally:
        server.close()
    ms = 1e3 * float(np.median(times[min(10, len(times) - 1) :]))
    print(f"{ms:.1f} ms a step of {a.cameras} camera(s) of {width} x {height}: "
          f"{1e3 / ms:.0f} steps a second")


if __name__ == "__main__":
    main()
