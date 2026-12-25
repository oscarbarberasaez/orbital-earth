"""The reference images of tests/test_reference_images.py: five small views of a synthetic
Earth built here (day with clouds, the terminator, night with city lights, the limb, a tiled
patch), rendered on the CPU by the torch backend (linear radiance, float32), with the code's
version and commit and the versions of the dependencies that made them.

    python tests/data/make_references.py           # writes tests/data/references.npz
    python tests/data/make_references.py --check   # prints the differences, writes nothing
    python tests/data/make_references.py --check --backend warp --device cuda

The test imports `render` from here: the scenes are defined once."""

import argparse
import json
import math
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # run as a script from a checkout
    sys.path.insert(0, str(ROOT))

from orbital_worlds import Camera, CameraModel, EarthRenderer  # noqa: E402
from orbital_worlds._core import EARTH_RADIUS  # noqa: E402
from orbital_worlds.atmosphere import Atmosphere  # noqa: E402
from orbital_worlds.globe import Globe, Texture  # noqa: E402

PATH = Path(__file__).with_name("references.npz")
WHEN = "2026-09-22T12:00:00Z"
WIDTH, HEIGHT = 64, 48
CHUNK = 2_000_000  # rays per call of the march: every view in one call (the jitter's draw)
DAY = (0.8, 0.6, 0.0)  # the Sun over 0 N 37 E (ECEF)
NIGHT = (-0.8, -0.6, 0.0)  # the Sun over 0 N 143 W: midnight at 37 E
DUSK = (math.cos(math.radians(105)), math.sin(math.radians(105)), 0.0)  # terminator at 15 E
# name: (camera, Sun, tiled). The cameras are over the synthetic globe of `_globe`
SCENES = {
    "day_clouds": (Camera.over(28.0, 30.0, 420e3, 33.0, 32.0, WIDTH, HEIGHT, 60.0), DAY, False),
    "terminator": (Camera.over(22.0, 12.0, 420e3, 22.0, 16.0, WIDTH, HEIGHT, 70.0), DUSK,
                   False),
    "night_lights": (Camera.over(25.0, 0.0, 420e3, 25.0001, 0.0, WIDTH, HEIGHT, 60.0), NIGHT,
                     False),
    "limb": (Camera.over(10.0, -10.0, 420e3, 20.0, 40.0, WIDTH, HEIGHT, 70.0), DAY, False),
    "tiled_patch": (Camera.over(11.0, -2.0, 420e3, 11.0, 12.0, WIDTH, HEIGHT, 50.0), DAY, True),
}  # fmt: skip


def _globe(atm, height=90, width=180):
    """Ocean west of 0 E, land east; a band of thick cloud between 30 N and 40 N and a broken
    one between 0 and 20 N; city lights over the land, in stripes (tests/test_fast.py's globe
    with lights)."""
    image = np.empty((height, width, 3), np.uint8)
    image[:, : width // 2] = (2, 18, 60)
    image[:, width // 2 :] = (150, 120, 80)
    ground = Texture.from_srgb(image, atm.device, torch.float16)
    lat = 90 - (np.arange(height) + 0.5) * 180 / height
    lon = -180 + (np.arange(width) + 0.5) * 360 / width
    own = np.zeros((height, width, 3), np.float32)
    own[(lat > 30) & (lat < 40)] = 0.7
    broken = ((lat[:, None] > 0) & (lat[:, None] < 20)) & (np.sin(np.radians(lon) * 9) > 0)
    own[broken] = 0.5
    own = torch.as_tensor(own, device=atm.device)
    alpha = (torch.clamp((own[..., 1] - 0.03) / 0.05, 0, 1) * 255).to(torch.uint8)
    globe = Globe(ground, own, alpha, 2000.0, atm, {"volume_steps": 16}, dtype=torch.float16)
    lights = np.zeros((height, width, 1), np.uint8)  # 8-bit sRGB codes, as lights.png
    lights[:, width // 2 :, 0] = np.round(127.5 + 127.5 * np.sin(np.radians(lon[width // 2 :])
                                                                 * 45))[None]  # fmt: skip
    globe.lights = Texture.from_srgb(lights, atm.device, torch.float16)
    return globe


def _tiled_product(folder):
    """A tiled product of blocks of 4.5 deg, 64 px each, written around 0-20 N, 0-20 E (the
    rest the global layer's): tests/test_fast.py's. The clouds' luminance and tops change from
    block to block (tops 2-11 km, highest in the east), with clear holes; no wind, no cirrus."""
    import cv2

    px, deg = 64, 4.5
    rows, cols = round(180 / deg), round(360 / deg)
    globe = folder / "globe"
    globe.mkdir()
    cv2.imwrite(str(globe / "own.png"), np.full((90, 180, 3), 8, np.uint8))
    cv2.imwrite(str(globe / "surface.png"), np.full((90, 180, 3), 60, np.uint8))
    y, x = np.mgrid[0:px, 0:px]
    for r in range(15, 22):
        for c in range(38, 47):
            own = np.full((px, px, 3), 70 + 15 * ((r * 3 + c) % 7), np.uint8)
            own[np.sin(x / 3.0 + r) * np.sin(y / 4.0 + c) < -0.2] = 8
            np.savez_compressed(folder / f"b{r:03d}_{c:03d}.npz", own=own,
                                surface=np.full((px, px, 3), 60, np.uint8),
                                tops=np.full((px, px), 2000.0 + 1000.0 * (c - 38), np.float16),
                                thick=np.full((px, px), 1000.0, np.float16))  # fmt: skip
    (folder / "index.json").write_text(json.dumps({
        "deg_per_px": deg / px, "block_deg": deg, "block_px": px, "rows": rows, "cols": cols,
        "globe": str(globe)}), encoding="utf-8")  # fmt: skip
    return folder


def _with_tiles(r, folder):
    """`r` drawing the tiled product in `folder` through one patch of 2 x 2 blocks, fixed."""
    from orbital_worlds.tiled import TiledLayer

    r.tiled = TiledLayer(folder, r.atmosphere, r.globe.g)
    r.tiled_deg = 2 * r.tiled.block_deg
    r.tiled_box, r.tiled_pending, r.tiled_worker = None, None, None
    h = int(r.globe.ground.levels[0][1])
    r.globe_texel_m = math.pi * EARTH_RADIUS / h
    r.tiled.fade_m = r.globe_texel_m
    r.auto_prefetch = False
    box = (9.0, 18.0, 9.0, 18.0)
    r._tiled_need = lambda view, camera: (10.0, 12.0, 10.0, 12.0)
    r.patch, r.tiled_box = r._assemble(box), box
    return r


def _renderer(device, backend):
    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8}, device)
    kwargs = {"jitter": "exact"} if backend == "warp" else {}  # the reference's jitter
    return EarthRenderer.from_parts(_globe(atm), None, atm, CameraModel(), backend=backend,
                                    **kwargs)  # fmt: skip


def render(backend="torch", device="cpu"):
    """{scene: (HEIGHT, WIDTH, 3) float32 linear radiance} of every scene."""
    out = {}
    plain = _renderer(device, backend)
    with tempfile.TemporaryDirectory() as tmp:
        tiled = _with_tiles(_renderer(device, backend), _tiled_product(Path(tmp)))
        for name, (camera, sun, is_tiled) in SCENES.items():
            r = tiled if is_tiled else plain
            image = r.render(camera, WHEN, chunk=CHUNK, sun=sun, as_tensor=True)
            out[name] = image.float().cpu().numpy()
        del tiled  # (its patch's files closed before the folder goes)
    return out


def differences(images, reference):
    """{scene: (max, mean)} of |image - reference| over the reference's largest value."""
    out = {}
    for name, ref in reference.items():
        scale = float(np.abs(ref).max())
        d = np.abs(images[name].astype(np.float64) - ref.astype(np.float64))
        out[name] = (float(d.max()) / scale, float(d.mean()) / scale)
    return out


def load():
    """({scene: image}, metadata) of the references."""
    with np.load(PATH) as data:
        meta = json.loads(str(data["meta"]))
        return {name: data[name] for name in SCENES}, meta


def _metadata():
    import cv2

    import orbital_worlds

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()  # fmt: skip
        status = subprocess.run(["git", "status", "--porcelain", "orbital_worlds"], cwd=ROOT,
                                capture_output=True, text=True).stdout  # fmt: skip
        dirty = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {"orbital_worlds": orbital_worlds.__version__, "commit": commit,
            "renderer_modified": dirty, "backend": "torch", "device": "cpu",
            "torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "when": WHEN, "size": [WIDTH, HEIGHT],
            "chunk": CHUNK}  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="print the differences from the references")  # fmt: skip
    parser.add_argument("--backend", default="torch", choices=["torch", "warp"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    images = render(args.backend, args.device)
    if args.check:
        reference, meta = load()
        print(json.dumps({"references": meta, "backend": args.backend, "device": args.device,
                          "torch": torch.__version__,
                          "platform": platform.platform()}))  # fmt: skip
        for name, (worst, mean) in differences(images, reference).items():
            same = np.array_equal(images[name], reference[name])
            print(f"{name:14s} max {worst:.3e}  mean {mean:.3e}  bitwise {same}")
        return
    if args.backend != "torch" or args.device != "cpu":
        parser.error("the references are the torch backend's on the CPU")
    meta = _metadata()
    np.savez_compressed(PATH, meta=np.array(json.dumps(meta)), **images)
    print(f"wrote {PATH} ({PATH.stat().st_size / 1024:.0f} KB): {json.dumps(meta)}")


if __name__ == "__main__":
    main()
