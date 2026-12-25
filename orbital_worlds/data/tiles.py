"""The tiled product: the whole globe at the imagery's full resolution (level 7 of GIBS: 512 px
per 2.25 deg, ~490 m), cut into blocks on disk, for the renderer to load around each view.

The global layer (`data.globe`, ~2.6 km) is the renderer's background everywhere; the tiled
product adds the detail where a camera looks, assembled into a patch (`orbital_worlds.tiled`).
It is built by `data.patch.build_patch` over boxes of `build_tiles` x `build_tiles` GIBS
tiles with `margin_tiles` around them (the patch builder's neighbourhood operations, the
largest ~60 km, see the same pixels on both sides of a box's edge), with the global layer's
fits (`fits.npz`: the mappings of the Blue Marble onto the day, the deep ocean's and the sea
ice's colours) so that neighbouring boxes agree, and with the global layer's strip of the
next or the previous day (the day's jump moved to the night side of `at`). The clouds are
stored as observed: the renderer moves them by the wind field of the global layer
(advection.npz, copied here). Each box's centre is cut into blocks of `block_tiles` x
`block_tiles` tiles, one compressed .npz each (own and surface as 8-bit sRGB codes, the cloud
maps and the terrain as float16, the cirrus mask as bool), named by the block's row and
column; index.json describes them.

Building is parallel over boxes (`workers` processes, ~8 GB of memory each for boxes of 8 x 8
tiles); a box whose blocks all exist is skipped, so an interrupted build resumes.
"""

import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from . import gibs

SPAN = 2.25  # deg per GIBS tile at level 7
TILE_PX = 512
ROWS, COLS = 80, 160  # GIBS tiles over the globe at level 7
MAPS = ("tops", "thick", "terrain", "cirrus", "veil_tau", "veil_halo_tau", "cot")


def block_name(row, col):
    return f"b{row:03d}_{col:03d}.npz"


def _box(r0, r1, c0, c1, eps=1e-6):
    """The (lat_min, lat_max, lon_min, lon_max) of GIBS tile rows r0..r1 and columns c0..c1
    (inclusive; columns may run past the antimeridian), just inside their edges."""
    return (90.0 - (r1 + 1) * SPAN + eps, 90.0 - r0 * SPAN - eps,
            -180.0 + c0 * SPAN + eps, -180.0 + (c1 + 1) * SPAN - eps)  # fmt: skip


def _save_block(path, arrays):
    """An .npz of `arrays` (np.load reads it), deflated at level 1: ~3 x faster to write than
    np.savez_compressed's default level, ~10 % larger, as fast to read."""
    import io
    import zipfile

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, value in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(value), allow_pickle=False)
            z.writestr(name + ".npy", buffer.getvalue())


def _build_box(args):
    """Build one box and write its blocks; returns (box index, blocks written, seconds)."""
    (bi, bj, kw, out, build_tiles, margin, block_tiles, threads) = args
    from .patch import build_patch

    cv2.setNumThreads(threads)  # the workers share the cores (by default each takes them all)

    t0 = time.time()
    r0 = bi * build_tiles
    c0 = bj * build_tiles
    rows = (max(0, r0 - margin), min(ROWS - 1, r0 + build_tiles - 1 + margin))
    cols = (c0 - margin, c0 + build_tiles - 1 + margin)
    work = Path(tempfile.mkdtemp(prefix="orbital-worlds-box-"))
    try:
        rest = {k: v for k, v in kw.items() if k not in ("tiles", "blue_marble")}
        build_patch(kw["tiles"], _box(*rows, *cols), work, kw["blue_marble"], **rest)
        own = cv2.imread(str(work / "own.png"), cv2.IMREAD_COLOR)[..., ::-1]
        surface = cv2.imread(str(work / "surface.png"), cv2.IMREAD_COLOR)[..., ::-1]
        fractions = cv2.imread(str(work / "fractions.png"), cv2.IMREAD_COLOR)[..., ::-1][..., :2]
        maps = {k: np.load(work / f"{k}.npy") for k in MAPS if (work / f"{k}.npy").exists()}
        top_px = (r0 - rows[0]) * TILE_PX
        left_px = margin * TILE_PX
        n = 0
        for i in range(build_tiles // block_tiles):
            for j in range(build_tiles // block_tiles):
                br = (r0 // block_tiles) + i
                bc = ((c0 // block_tiles) + j) % (COLS // block_tiles)
                y = top_px + i * block_tiles * TILE_PX
                x = left_px + j * block_tiles * TILE_PX
                size = block_tiles * TILE_PX
                if y + size > own.shape[0]:
                    continue
                sl = (slice(y, y + size), slice(x, x + size))
                arrays = {"own": np.ascontiguousarray(own[sl]),
                          "surface": np.ascontiguousarray(surface[sl]),
                          "fractions": np.ascontiguousarray(fractions[sl])}  # fmt: skip
                for k, v in maps.items():
                    arrays[k] = np.ascontiguousarray(v[sl])
                tmp = out / (block_name(br, bc) + ".part")
                _save_block(tmp, arrays)
                tmp.replace(out / block_name(br, bc))
                n += 1
        return (bi, bj), n, time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_tiles(inputs, output, globe, at=None, workers=4, build_tiles=8, margin_tiles=1,
                block_tiles=2, boxes=None):  # fmt: skip
    """Build the tiled product of `inputs` (layout.Inputs) into `output`, consistent with the
    global layer in folder `globe` (its fits.npz, and its advection.npz when it was built for
    an instant). `at`: the UTC instant the global layer was built for (its strip of another
    day); `boxes`: (box rows, box columns) to build, all by default. Returns the index."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    globe = Path(globe)
    if not (globe / "fits.npz").exists():
        raise SystemExit(f"no fits.npz in {globe}: build the global layer with this version")
    tle, merge_tiles, merge_tles = inputs.merge()
    strip = inputs.strip(at) if at is not None else None
    kw = {"tiles": inputs.tiles(), "blue_marble": inputs.blue_marble,
          "clear_composite": inputs.clear, "terrain": inputs.terrain,
          "cloud_props": inputs.cloud_props, "cloud_props_date": inputs.day, "tle": tle,
          "merge_tiles": merge_tiles, "merge_tles": merge_tles, "day": inputs.day,
          "tile_px": TILE_PX, "sea_ice_tiles": inputs.sea_ice,
          "sea_ice_conc": inputs.sea_ice_conc, "strip": strip, "fits": globe / "fits.npz",
          "nbar": inputs.nbar, "water_tiles": inputs.water_mask, "extras": True}  # fmt: skip
    n_rows, n_cols = ROWS // build_tiles, COLS // build_tiles
    threads = max(1, (os.cpu_count() or 1) // max(1, workers))
    todo = []
    for bi in range(n_rows):
        for bj in range(n_cols):
            if boxes is not None and (bi, bj) not in boxes:
                continue
            per = build_tiles // block_tiles
            names = [block_name(bi * per + i, (bj * per + j) % (COLS // block_tiles))
                     for i in range(per) for j in range(per)]  # fmt: skip
            if not all((output / n).exists() for n in names):
                todo.append((bi, bj, kw, output, build_tiles, margin_tiles, block_tiles,
                             threads))  # fmt: skip
    index = {"product": "tiled layer of orbital_worlds", "day": inputs.day,
             "meant_for_utc": None if at is None else str(at),
             "deg_per_px": SPAN / TILE_PX, "block_deg": SPAN * block_tiles,
             "block_px": TILE_PX * block_tiles, "rows": ROWS // block_tiles,
             "cols": COLS // block_tiles, "maps": ["own", "surface", "fractions", *MAPS],
             "encoding": "own and surface: 8-bit sRGB codes (RGB); fractions: the shares of "
                         "open water and of ice x 255 (two channels); maps: as the patch's",
             "globe": str(globe), "level": gibs.LEVEL,
             "strip": None if not strip else {"lon": float(strip[1]), "side": strip[2],
                                              "day": strip[3]}}  # fmt: skip
    for name in ("fits.npz", "advection.npz"):
        if (globe / name).exists():
            shutil.copy(globe / name, output / name)
            index[name.split(".")[0]] = name
    (output / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_build_box, job) for job in todo]
        for job in as_completed(jobs):
            box, n, seconds = job.result()
            done += 1
            elapsed = time.time() - t0
            print(f"box {box}: {n} blocks in {seconds:.0f} s; {done}/{len(todo)}, "
                  f"~{elapsed / done * (len(todo) - done) / 60:.0f} min left", flush=True)
    index["seconds"] = time.time() - t0
    (output / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return index


def box_of_block(index, row, col):
    """The (lat_min, lat_max, lon_min, lon_max) of a block."""
    d = index["block_deg"]
    return (90.0 - (row + 1) * d, 90.0 - row * d, -180.0 + col * d, -180.0 + (col + 1) * d)


__all__ = ["MAPS", "block_name", "box_of_block", "build_tiles"]
