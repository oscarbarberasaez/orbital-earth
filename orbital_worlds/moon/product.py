"""The product of the Moon: its relief and its reflectance in blocks, at every scale.

Level L has 96 / 2^L rows of blocks (level 0: 1.875 deg, a texel of 111 m); a row has as many
blocks around as keep a texel no wider than tall at its edge nearest to the equator (at least 3),
so the poles cost no more than their area. A block is TILE x TILE texels with BORDER more on each
side, from its neighbours: whatever is interpolated in it needs no other block. Per level, two
files of the blocks one after another (read through a memory map):

    L<level>_height.i16   the elevation over the 1737.4 km sphere (int16, HEIGHT_STEP m)
    L<level>_albedo.u8    log of the 643 nm radiance factor at (30, 0, 30) deg (`albedo_code`)

and colour.npy (720 x 1440 x 3 float16): the camera's channels over the 643 nm factor. Built by
`orbital-worlds moon-build` (sources and their reading: `sources`)."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .frames import MOON_RADIUS

TILE, BORDER = 512, 2
SIDE = TILE + 2 * BORDER
ROWS = 96
HEIGHT_STEP = 0.5  # m
ALBEDO_LOW, ALBEDO_HIGH = 0.02, 0.6  # the radiance factors of codes 0 and 255


def albedo_code(x):
    x = np.clip(x, ALBEDO_LOW, ALBEDO_HIGH)
    code = 255 * np.log(x / ALBEDO_LOW) / math.log(ALBEDO_HIGH / ALBEDO_LOW)
    return np.rint(code).astype(np.uint8)


def albedo_value(code):
    return ALBEDO_LOW * (ALBEDO_HIGH / ALBEDO_LOW) ** (np.asarray(code, np.float32) / 255)


class Grid:
    """Where the blocks are: levels of `rows`, rows / 2, ... rows (`rows`: 3 x 2^n)."""

    def __init__(self, rows=ROWS, radius=MOON_RADIUS):
        self.radius = float(radius)
        self.rows = [rows]
        while self.rows[-1] > 3:
            if self.rows[-1] % 2:
                raise ValueError(f"rows {rows}: not 3 x 2^n")
            self.rows.append(self.rows[-1] // 2)
        self.levels = len(self.rows)
        self.around, self.first, self.base = [], [], []  # per level: blocks of a row, the row's
        n = 0  # first block (of the whole product), the level's
        for count in self.rows:
            edges = np.radians(90 - np.arange(count + 1) * 180 / count)
            nearest = np.where(edges[1:] < 0, np.minimum(np.abs(edges[:-1]), np.abs(edges[1:])),
                               edges[1:])  # fmt: skip
            nearest[(edges[:-1] > 0) & (edges[1:] < 0)] = 0
            around = np.maximum(np.ceil(2 * count * np.cos(nearest) - 1e-9), 3).astype(np.int64)
            self.base.append(n)
            self.around.append(around)
            self.first.append(n + np.concatenate([[0], np.cumsum(around)[:-1]]))
            n += int(around.sum())
        self.count = n
        self.texel = self.radius * math.pi / rows / TILE  # m, of level 0

    def blocks(self, level):
        """(row, column) of each block of a level, in the files' order."""
        around = self.around[level]
        rows = np.repeat(np.arange(self.rows[level]), around)
        return rows, np.concatenate([np.arange(n) for n in around])

    def texels(self, level, row, col):
        """(lat, lon) in deg of a block's texel centres, (SIDE, SIDE) each, border included."""
        at = (np.arange(SIDE) - BORDER + 0.5) / TILE
        lat = 90 - (row + at) * 180 / self.rows[level]
        lon = (col + at) * 360 / self.around[level][row]
        lat, lon = np.meshgrid(lat, lon, indexing="ij")
        lon = np.where(np.abs(lat) > 90, lon + 180, lon) % 360  # (over the pole)
        return np.where(lat > 90, 180 - lat, np.where(lat < -90, -180 - lat, lat)), lon

    def bounds(self):
        """Every block's (centre's unit vector, bounding radius in m on the sphere, level)."""
        centres, radii, levels = [], [], []
        for level in range(self.levels):
            row, col = self.blocks(level)
            n = self.around[level][row]
            u = np.array([(0, 0), (0, 1), (1, 0), (1, 1), (0, 0.5), (1, 0.5), (0.5, 0.5)])
            lat = np.radians(90 - (row[:, None] + u[:, 0]) * 180 / self.rows[level])
            lon = np.radians((col[:, None] + u[:, 1]) * 360 / n[:, None])
            p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
            c = p[:, -1]
            centres.append(c)
            radii.append(self.radius * np.linalg.norm(p - c[:, None], axis=-1).max(1))
            levels.append(np.full(len(row), level))
        return np.concatenate(centres), np.concatenate(radii), np.concatenate(levels)


def build(out, height, albedo, colour, rows=ROWS, meta=None, workers=8, log=print,
          body="moon", radius=MOON_RADIUS, step=HEIGHT_STEP, colour_rows=720):  # fmt: skip
    """Write the product at `out`: `height(lat, lon, level)` (m) and `albedo(lat, lon, level)`
    (the 643 nm factor), of arrays in deg, already averaged over the level's texel; `colour(lat,
    lon)`: (..., 3), a texel every 180 / `colour_rows` deg."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grid = Grid(rows, radius)
    low, high = 1e9, -1e9
    for level in reversed(range(grid.levels)):
        row, col = grid.blocks(level)
        shape = (len(row), SIDE, SIDE)
        h_map = np.memmap(out / f"L{level}_height.i16", np.int16, "w+", shape=shape)
        a_map = np.memmap(out / f"L{level}_albedo.u8", np.uint8, "w+", shape=shape)

        def one(i, level=level, row=row, col=col, h_map=h_map, a_map=a_map):
            lat, lon = grid.texels(level, row[i], col[i])
            h = np.rint(np.asarray(height(lat, lon, level)) / step)
            h_map[i] = np.clip(h, -32767, 32767)
            a_map[i] = albedo_code(albedo(lat, lon, level))
            return float(h.min()) * step, float(h.max()) * step

        with ThreadPoolExecutor(workers) as pool:
            for lo, hi in pool.map(one, range(len(row))):
                low, high = min(low, lo), max(high, hi)
        h_map.flush()
        a_map.flush()
        del h_map, a_map
        log(f"level {level}: {len(row)} blocks")
    at = np.arange(2 * colour_rows) + 0.5
    lat, lon = np.meshgrid(90 - at[:colour_rows] * 180 / colour_rows, at * 180 / colour_rows,
                           indexing="ij")  # fmt: skip
    np.save(out / "colour.npy", np.asarray(colour(lat, lon), np.float16))
    # (last: a product without it is not one)
    (out / "meta.json").write_text(json.dumps({
        "body": body, "version": 1, "rows": rows, "radius_m": radius, "step_m": step,
        "low_m": low, "high_m": high, **(meta or {}),
    }, indent=1), encoding="utf-8")  # fmt: skip


class Product:
    """A built product, its blocks read by their number."""

    def __init__(self, folder, body="moon"):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("body") != body or self.meta.get("version") != 1:
            raise ValueError(f"{folder}: not a product of this body that this version reads")
        self.grid = Grid(int(self.meta["rows"]), self.meta.get("radius_m", MOON_RADIUS))
        self.step = float(self.meta.get("step_m", HEIGHT_STEP))
        self.low, self.high = float(self.meta["low_m"]), float(self.meta["high_m"])
        self.colour = np.load(self.folder / "colour.npy").astype(np.float32)
        for name in self.meta.get("maps", ()):  # (the body's own: its air's)
            setattr(self, name, self._map(name))
        self._maps = []
        for level in range(self.grid.levels):
            shape = (int(self.grid.around[level].sum()), SIDE, SIDE)
            self._maps.append((
                np.memmap(self.folder / f"L{level}_height.i16", np.int16, "r", shape=shape),
                np.memmap(self.folder / f"L{level}_albedo.u8", np.uint8, "r", shape=shape),
            ))  # fmt: skip

    def _map(self, name):
        with np.load(self.folder / f"{name}.npz") as f:
            parts = [f[n] for n in f.files]
        return parts[0] if len(parts) == 1 else tuple(parts)

    def read(self, block, height, albedo):
        """Block number `block` into the arrays `height` (int16) and `albedo` (uint8)."""
        level = int(np.searchsorted(self.grid.base, block, "right")) - 1
        h, a = self._maps[level]
        height[...] = h[block - self.grid.base[level]]
        albedo[...] = a[block - self.grid.base[level]]
