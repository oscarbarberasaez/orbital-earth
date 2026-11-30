"""Cloud top height and optical thickness of a NASA GIBS VIIRS retrieval over a box.

GIBS serves the NOAA-20 Cloud Top Height and Cloud Optical Thickness retrievals as colour-coded
PNG tiles ("1km" tile matrix set, level 6 ~ 1 km); each colour of the layer's colormap XML
stands for a value interval. `decode` turns a tile folder into a value grid (the interval's
midpoint; NaN where there is no cloud or no data) over the tile-aligned box.
"""

import math
import re
from pathlib import Path

import numpy as np

from .gibs import tiles


def colormap(path):
    """{(r, g, b): value} of a GIBS colormap XML (interval midpoints; an open end keeps its
    bound)."""
    table = {}
    text = Path(path).read_text(encoding="utf-8")
    for entry in re.findall(r"<ColorMapEntry[^>]*>", text):
        rgb = re.search(r'rgb="(\d+),(\d+),(\d+)"', entry)
        value = re.search(r'value="([^"]+)"', entry)
        if not rgb or not value or 'nodata="true"' in entry:
            continue
        bounds = [float(x) for x in re.findall(r"-?[\d.]+(?:[eE][-+]?\d+)?", value.group(1))]
        if not bounds:
            continue
        key = tuple(int(x) for x in rgb.groups())
        table[key] = sum(bounds) / len(bounds) if len(bounds) == 2 else bounds[0]
    return table


def mask(folder, box, level, size=512):
    """Boolean grid (as `decode`) of the opaque pixels of a single-colour GIBS layer (such as
    the MODIS sea-ice extent) and its {lat_max, lon_min, deg_per_px}; missing tiles False."""
    from PIL import Image

    todo, span = tiles(box, level)
    rows = sorted({r for r, _ in todo})
    cols_total = round(360 / span)
    first = math.floor((box[2] + 180) / span)
    cols = [c % cols_total for c in range(first, math.floor((box[3] + 180) / span) + 1)]
    out = np.zeros((len(rows) * size, len(cols) * size), bool)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            path = Path(folder) / f"{r}_{c}.png"
            if path.exists():
                alpha = np.asarray(Image.open(path).convert("RGBA"))[..., 3]
                out[i * size : (i + 1) * size, j * size : (j + 1) * size] = alpha > 0
    lat_max = 90.0 - rows[0] * span
    lon_min = -180.0 + first * span
    return out, {"lat_max": lat_max, "lon_min": lon_min, "deg_per_px": span / size}


def decode(folder, xml, box, level=6, size=512):
    """Value grid (rows from the box's north edge, columns from its west edge) of a GIBS
    retrieval layer and its {lat_max, lon_min, deg_per_px}; NaN where the colour is
    transparent or not in the colormap."""
    from PIL import Image

    table = colormap(xml)
    keys = np.array(list(table), dtype=np.int64)
    codes = keys[:, 0] * 65536 + keys[:, 1] * 256 + keys[:, 2]
    order = np.argsort(codes)
    codes, values = codes[order], np.array(list(table.values()), np.float32)[order]
    todo, span = tiles(box, level)
    rows = sorted({r for r, _ in todo})
    cols_total = round(360 / span)
    first = math.floor((box[2] + 180) / span)
    cols = [c % cols_total for c in range(first, math.floor((box[3] + 180) / span) + 1)]
    out = np.full((len(rows) * size, len(cols) * size), np.nan, np.float32)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            path = Path(folder) / f"{r}_{c}.png"
            if not path.exists():
                continue
            rgba = np.asarray(Image.open(path).convert("RGBA"))
            code = (rgba[..., 0].astype(np.int64) * 65536 + rgba[..., 1].astype(np.int64) * 256
                    + rgba[..., 2])  # fmt: skip
            k = np.clip(np.searchsorted(codes, code), 0, len(codes) - 1)
            hit = (codes[k] == code) & (rgba[..., 3] > 0)
            out[i * size : (i + 1) * size, j * size : (j + 1) * size] = np.where(
                hit, values[k], np.nan
            )
    lat_max = 90.0 - rows[0] * span
    lon_min = -180.0 + first * span
    return out, {"lat_max": lat_max, "lon_min": lon_min, "deg_per_px": span / size}
