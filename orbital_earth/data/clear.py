"""Clear-sky composite of VIIRS true colour over a span of days.

For every tile of the GIBS grid and every pixel, of the days that saw it (GIBS leaves gaps
between swaths and the night black), the colour of the day whose brightness is the `quantile`
of them: clouds only brighten a pixel and their shadows darken it, so a low quantile (not the
minimum) is the cloud- and shadow-free surface; the colour is taken whole from one day (no
mixing of channels across days). Tiles are written in the source encoding (JPEG, GIBS
true-colour stretch), so the patch builder reads them as it reads the daily tiles, plus a PNG
per tile with the number of days that saw each pixel. A pixel cloudy every day stays cloudy
here: the builder falls back to the Blue Marble where few days saw it or the composite is still
bright and grey. Resumable.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def composite(paths, quantile):
    """(colour uint8 (H, W, 3) BGR, days uint8 (H, W)) of the tiles in `paths`."""
    stack = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    stack = np.stack([s for s in stack if s is not None])  # (D, H, W, 3) BGR
    bright = stack.astype(np.int16).sum(axis=-1)  # (D, H, W)
    valid = (stack.max(axis=-1) > 8) & (bright > 30)
    days = valid.sum(axis=0)
    key = np.where(valid, bright, 32767)  # invalid days sort last
    order = np.argsort(key, axis=0, kind="stable")
    pick = np.clip(np.round(quantile * (days - 1)).astype(np.int64), 0, None)
    index = np.take_along_axis(order, pick[None], axis=0)[0]
    colour = np.take_along_axis(stack, index[None, ..., None], axis=0)[0]
    colour[days == 0] = 0
    return colour, days.astype(np.uint8)


def _one(job):
    tile, days_dirs, out_dir, quantile = job
    out = out_dir / f"{tile}.jpg"
    if out.exists():
        return "kept"
    paths = [d / f"{tile}.jpg" for d in days_dirs if (d / f"{tile}.jpg").exists()]
    if not paths:
        return "missing"
    colour, days = composite(paths, quantile)
    if days.max() == 0:
        return "empty"
    tmp = out.with_suffix(".part.jpg")
    cv2.imwrite(str(tmp), colour, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out_dir / f"{tile}.days.png"), days)
    tmp.replace(out)
    return "new"


def build(days_dirs, output, quantile=0.25, workers=8, only=None):
    """Composite of the tile folders `days_dirs` (one per day, the same level) into `output`."""
    days_dirs = [Path(d) for d in days_dirs]
    output = Path(output)
    names = sorted({p.stem for d in days_dirs for p in d.glob("*.jpg")})
    if only:
        names = [n for n in names if n in set(only)]
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    counts = {}
    jobs = [(n, days_dirs, output, quantile) for n in names]
    with ProcessPoolExecutor(workers) as pool:
        for status in pool.map(_one, jobs, chunksize=8):
            counts[status] = counts.get(status, 0) + 1
    record = {"days": [str(d) for d in days_dirs], "quantile": quantile, "tiles": counts,
              "seconds": time.time() - started}  # fmt: skip
    (output / "composite.json").write_text(json.dumps(record, indent=1) + "\n")
    return record
