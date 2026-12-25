"""Files of a reference set: cameras as JSON, radiance as float16, sRGB as PNG, the manifest; and
the look that turns any radiance into the reference's sRGB.

A set is a folder with `manifest.json` (the items: stills and clips, each frame's camera, UTC
instant, white, white balance and the paths of its files, relative to the manifest), the
frames' radiance (`.npz`) and their sRGB after the look (`.png`).

Radiance files (`.npz`, uncompressed): `x` the radiance divided by `scale` (the frame's white)
as float16, so a night image (radiances ~1e-7 of the renderer's units) keeps float16's
relative precision (~5e-4); values beyond float16's range (the solar disc can be ~1e6 times the
white) are kept exactly in `over_index` (flat indices) and `over_value` (float32).
"""

import json
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import torch

from orbital_worlds import Camera, look
from orbital_worlds.frames import as_utc

F16_MAX = 60000.0  # below float16's largest finite value (65504)


def camera_to_json(camera):
    return {"position": [float(x) for x in camera.position],
            "rotation": [[float(x) for x in row] for row in camera.rotation],
            "K": [[float(x) for x in row] for row in camera.K],
            "width": int(camera.width), "height": int(camera.height),
            "frame": camera.frame}  # fmt: skip


def camera_from_json(d):
    return Camera(np.array(d["position"]), np.array(d["rotation"]), np.array(d["K"]),
                  int(d["width"]), int(d["height"]), d.get("frame", "ecef"))  # fmt: skip


def utc_to_json(when):
    """ISO 8601 with microseconds (a 1 / 30 s step keeps its exact instant)."""
    return as_utc(when).isoformat(timespec="microseconds").replace("+00:00", "Z")


def utc_from_json(s):
    return as_utc(datetime.fromisoformat(s.replace("Z", "+00:00")))


def save_radiance(path, radiance, scale):
    """Write a linear radiance (H, W, 3) divided by `scale` as float16 (see the module)."""
    rad = np.asarray(radiance, np.float32)
    scale = float(scale) if scale and scale > 0 else 1.0
    x = rad / scale
    over = np.flatnonzero(~(np.abs(x) < F16_MAX))
    out = x.astype(np.float16)
    out.reshape(-1)[over] = 0
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, x=out, scale=np.float64(scale), over_index=over.astype(np.int64),
             over_value=rad.reshape(-1)[over].astype(np.float32))  # fmt: skip
    tmp.replace(path)


def load_radiance(path):
    """The linear radiance (H, W, 3, float32) of `save_radiance`."""
    with np.load(path) as z:
        rad = z["x"].astype(np.float32) * np.float32(z["scale"])
        if z["over_index"].size:
            rad.reshape(-1)[z["over_index"]] = z["over_value"]
    return rad


def write_png(path, srgb):
    import cv2

    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), np.ascontiguousarray(np.asarray(srgb)[..., ::-1]),
                       [cv2.IMWRITE_PNG_COMPRESSION, 1]):  # fmt: skip
        raise OSError(f"could not write {path}")
    tmp.replace(path)


def read_png(path):
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"could not read {path}")
    return np.ascontiguousarray(image[..., ::-1])


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def to_srgb(radiance, white, balance):
    """8-bit sRGB (H, W, 3, uint8 tensor) of a radiance with `look.camera_look` (its PyTorch
    path, on the radiance's device), exposure 1, the default toe, no blur: the reference's look,
    with its white and white balance, so exposure neither hides nor makes a difference."""
    rad = radiance if torch.is_tensor(radiance) else torch.as_tensor(radiance)
    return look.camera_look(rad.to(torch.float32), float(white), 1.0, look.TOE,
                            tuple(float(x) for x in balance), 0.0)  # fmt: skip


def item_frames(item):
    """[(camera, utc datetime, frame dict)] of a manifest item."""
    return [(camera_from_json(f["camera"]), utc_from_json(f["utc"]), f)
            for f in item["frames"]]  # fmt: skip


class Manifest:
    """A reference set's `manifest.json` and the files it names, relative to it."""

    def __init__(self, path):
        self.path = Path(path)
        self.root = self.path.parent
        self.data = read_json(self.path)

    def radiance(self, frame):
        return load_radiance(self.root / frame["radiance"])

    def srgb(self, frame):
        return read_png(self.root / frame["srgb"])

    def select(self, patterns=None):
        """The items whose id matches one of the comma-separated glob `patterns` (all if None),
        in the manifest's order."""
        if not patterns:
            return list(self.data["items"])
        pats = [p.strip() for p in patterns.split(",") if p.strip()]
        return [it for it in self.data["items"] if any(fnmatch(it["id"], p) for p in pats)]
