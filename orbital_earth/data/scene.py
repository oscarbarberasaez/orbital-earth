"""The patch of a scene, without a hand-given box.

1. The box of the ground the cameras see (`visible_region`: the ground points under a coarse
   grid of pixels of every camera of the trajectory, with a margin).
2. The texel: full resolution (~490 m, GIBS level 7) if the tile-snapped box fits in
   `max_mpx` megapixels, otherwise each 512-pixel tile at fewer pixels (`tile_px`). A 16 GB
   GPU holds ~90 Mpx of patch beside the global layer; a view of the whole disc from
   geostationary orbit comes out at ~2 km.
3. The patch from the inputs found under the data root (`patch.build_patch`), with the seams
   between passes filled from the other VIIRS when the box does not cross the antimeridian
   (the merge does not handle the daily mosaic's change of day there).
"""

import json
import math
from pathlib import Path

import numpy as np

from .._core import EARTH_RADIUS, POLAR_RADIUS
from .gibs import LEVEL
from .patch import build_patch


def clamp_box(box, span=288.0 / 2**LEVEL):
    """Box (lat_min, lat_max, lon_min, lon_max) within the globe: latitudes in [-90, 90], at
    most 360 deg of longitude (within a tile of it, the whole circle once)."""
    lat_min, lat_max = max(-90.0, box[0]), min(90.0, box[1])
    lon_min, lon_max = box[2], box[3]
    if lon_max - lon_min > 360.0 - span:
        lon_min, lon_max = -180.0, 179.999
    return [lat_min, lat_max, lon_min, lon_max]


def tile_grid(box, span):
    """Tile rows and columns (counts) of `box` on the GIBS grid of `span` degrees per tile."""
    rows_total = round(180.0 / span)
    top = max(0, math.floor((90.0 - box[1]) / span))
    bottom = min(rows_total - 1, math.floor((90.0 - box[0]) / span))
    first = math.floor((box[2] + 180.0) / span)
    cols = math.floor((box[3] + 180.0) / span) - first + 1
    return max(1, bottom - top + 1), max(1, cols)


def tile_px(rows, cols, max_mpx, size=512):
    """Pixels per tile that keep rows x cols tiles within `max_mpx` megapixels (`size` when
    the full resolution fits; never below 16)."""
    full = rows * cols * size * size
    if full <= max_mpx * 1e6:
        return size
    return max(16, int(size / math.sqrt(full / (max_mpx * 1e6))))


def visible_region(views, step_px=16, margin_deg=1.0, ellipsoid=True):
    """Box (deg; longitudes in [0, 360) across the antimeridian) of the ground under a grid of
    pixels (every `step_px`) of `views`, a list of (frames.Camera, UTC instant), with a margin;
    the pixels' ground footprint; None if no view sees the ground."""
    lats, lons, footprints, seen = [], [], [], 0
    # the WGS84 ellipsoid as the sphere of radius a in a space stretched by a / b along z
    k = EARTH_RADIUS / POLAR_RADIUS if ellipsoid else 1.0
    stretch = np.array([1.0, 1.0, k])
    for camera, when in views:
        position, rotation = camera.in_ecef(when)
        position, rotation = position * stretch, rotation * stretch[:, None]
        vv, uu = np.mgrid[0 : camera.height : step_px, 0 : camera.width : step_px]
        pix = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(uu.size)], axis=1)
        rays = pix @ np.linalg.inv(camera.K).T @ rotation.T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        b = rays @ position
        disc = b * b - (position @ position - EARTH_RADIUS**2)
        d = -b - np.sqrt(np.clip(disc, 0, None))
        hit = (disc > 0) & (d > 0)
        if not hit.any():
            continue
        seen += 1
        p = position + d[hit, None] * rays[hit]
        r = np.linalg.norm(p, axis=1)
        lats.append(np.degrees(np.arctan(k * np.tan(np.arcsin(p[:, 2] / r)))))  # geodetic
        lons.append(np.degrees(np.arctan2(p[:, 1], p[:, 0])))
        footprints.append(d[hit] / camera.K[0, 0])
    if not lats:
        return None
    lat, lon, fp = (np.concatenate(x) for x in (lats, lons, footprints))
    if lon.max() - lon.min() > 180:  # across the antimeridian: work in [0, 360)
        lon = np.mod(lon, 360.0)
    box = {"lat_min": float(lat.min() - margin_deg), "lat_max": float(lat.max() + margin_deg),
           "lon_min": float(lon.min() - margin_deg),
           "lon_max": float(lon.max() + margin_deg)}  # fmt: skip
    return {
        "box_deg": box, "views_with_earth": seen,
        "footprint_m": {f"p{q}": float(np.percentile(fp, q)) for q in (1, 10, 50, 90)},
        "size_km": [(box["lat_max"] - box["lat_min"]) * math.pi / 180 * EARTH_RADIUS / 1e3,
                    (box["lon_max"] - box["lon_min"]) * math.pi / 180 * EARTH_RADIUS / 1e3
                    * math.cos(math.radians(0.5 * (box["lat_min"] + box["lat_max"])))],
    }  # fmt: skip


def build_scene_patch(views, inputs, output, max_mpx=90.0, step_px=16, margin_deg=1.0,
                      merge=True, **options):  # fmt: skip
    """The patch of the ground that `views` (list of (Camera, UTC)) see, built from `inputs`
    (layout.Inputs) into `output`; writes scene.json too. None if no view sees the ground."""
    region = visible_region(views, step_px, margin_deg)
    if region is None:
        return None
    b = region["box_deg"]
    box = clamp_box([b["lat_min"], b["lat_max"], b["lon_min"], b["lon_max"]])
    span = 288.0 / 2**LEVEL
    rows, cols = tile_grid(box, span)
    px = tile_px(rows, cols, max_mpx)
    crosses = box[2] < -180.0 or box[3] > 180.0 or box[3] - box[2] > 359.0
    tle, merge_tiles, merge_tles = inputs.merge() if merge and not crosses else (None, [], [])
    if inputs.blue_marble is None:
        raise SystemExit(f"no Blue Marble tiles under {inputs.root} (download them first)")
    meta = build_patch(inputs.tiles(), box, output, inputs.blue_marble,
                       clear_composite=inputs.clear, terrain=inputs.terrain,
                       cloud_props=inputs.cloud_props, cloud_props_date=inputs.day, tle=tle,
                       merge_tiles=merge_tiles, merge_tles=merge_tles, day=inputs.day,
                       tile_px=px, sea_ice_tiles=inputs.sea_ice, nbar=inputs.nbar,
                       water_tiles=inputs.water_mask,
                       **options)  # fmt: skip
    scene = {"region": region, "box_deg": box, "tiles": [rows, cols], "tile_px": px,
             "texel_km": span / px * 111.2}  # fmt: skip
    (Path(output) / "scene.json").write_text(json.dumps(scene, indent=1) + "\n")
    return meta
