"""Global elevation for the relief shading of the land: the ETOPO 2022 surface elevation
(NOAA NCEI, CC0-1.0; 30 arc-seconds, 43200 x 21600, pixel-is-area from 90 N, 180 W) as a
GeoTIFF, decoded once into an int16 .npy (metres, sea level and below kept) that the patch
builder reads by memory map; and the mask of the ocean (`ocean_connected`): the cells at or
below sea level joined to the world ocean (and the Caspian), which tells the seas from the
lakes below sea level (the Dead Sea, the Sea of Galilee), whose surface ETOPO gives as negative
too.

Source: NOAA National Centers for Environmental Information (2022), ETOPO 2022 15 Arc-Second
Global Relief Model, doi:10.25921/fd45-gt74 (its 30 arc-second surface tile, ~1.6 GB).
"""

import json
import os
from pathlib import Path

import numpy as np

URL = ("https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/30s/30s_surface_elev_gtif/"
       "ETOPO_2022_v1_30s_N90W180_surface.tif")  # fmt: skip
ATTRIBUTION = "NOAA NCEI ETOPO 2022 Global Relief Model, doi:10.25921/fd45-gt74"
FILE = "etopo2022-30s-surface.npy"
OCEAN_FILE = "etopo2022-30s-ocean.npy"  # the cells at or below sea level open to the ocean


def prepare(tif, output):
    """Decode the GeoTIFF `tif` into `output` (.npy, int16) and its .json description."""
    os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**31))
    import cv2  # its libtiff reads the floating-point predictor of this file

    height = cv2.imread(str(tif), cv2.IMREAD_UNCHANGED)
    if height is None or height.ndim != 2:
        raise SystemExit(f"could not read {tif} as one elevation band")
    output = Path(output).with_suffix(".npy")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = height.shape
    out = np.lib.format.open_memmap(output, mode="w+", dtype=np.int16, shape=(rows, cols))
    for r0 in range(0, rows, 1024):
        out[r0 : r0 + 1024] = np.clip(np.rint(height[r0 : r0 + 1024]), -32768, 32767)
    out.flush()
    meta = {"source": str(tif), "shape": [rows, cols], "deg_per_px": 360.0 / cols,
            "origin_deg": {"lat": 90.0, "lon": -180.0}, "units": "m", "dtype": "int16",
            "min_max_m": [int(height.min()), int(height.max())],
            "attribution": ATTRIBUTION}  # fmt: skip
    output.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def ocean_connected(height, sea_km2=1e5):
    """The cells (bool, the grid's shape) of the seas: the largest 8-connected region of
    `height` <= 0 (the world ocean, its seas joined by their straits), and the other regions at
    or below sea level of more than `sea_km2` km² (None: none), on a global grid from 90 N
    (pixel-is-area). With 1e5 km² that is the Caspian's basin alone (-28 m; a sea in look, deep
    and with its glint, where the clear days' composite is grey and speckled); the smaller
    basins below sea level stay out: the Dead Sea (-430 m), the Sea of Galilee (-210 m), the
    Qattara Depression (~2e4 km²)."""
    from scipy import ndimage

    low = np.asarray(height) <= 0
    labels, n = ndimage.label(low, structure=np.ones((3, 3), bool))
    del low
    if n == 0:
        return np.zeros(labels.shape, bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.zeros(n + 1, bool)
    keep[int(np.argmax(sizes))] = True
    if sea_km2 is not None:
        rows, cols = labels.shape
        deg = 180.0 / rows
        lat = 90.0 - (np.arange(rows) + 0.5) * deg
        cell = (deg * 111.195) ** 2 * np.cos(np.radians(lat)) * (360.0 / cols / deg)
        area = np.zeros(n + 1)
        for r0 in range(0, rows, 512):
            block = labels[r0 : r0 + 512]
            area += np.bincount(block.ravel(), minlength=n + 1,
                                weights=np.repeat(cell[r0 : r0 + 512], cols))  # fmt: skip
        area[0] = 0
        keep |= area > sea_km2
    return keep[labels]


def prepare_ocean(npy):
    """Write OCEAN_FILE (uint8 0/1, the grid of `npy`) next to the relief `npy` (`prepare`'s)
    and its .json: `ocean_connected` grown by one cell (~0.9 km), so that the coasts' water
    pixels of other maps, a little off ETOPO's coastline, stay sea. Returns the share of the
    cells that are ocean."""
    import cv2

    npy = Path(npy)
    height = np.load(npy, mmap_mode="r")
    ocean = cv2.dilate(ocean_connected(height).view(np.uint8), np.ones((3, 3), np.uint8)) > 0
    output = npy.with_name(OCEAN_FILE)
    np.save(output, ocean.view(np.uint8))
    share = float(ocean.mean())
    output.with_suffix(".json").write_text(json.dumps(
        {"source": str(npy), "shape": list(ocean.shape), "deg_per_px": 360.0 / ocean.shape[1],
         "origin_deg": {"lat": 90.0, "lon": -180.0}, "dtype": "uint8",
         "meaning": "1: at or below sea level and joined to the world ocean (8-connected), "
                    "or in another such region of more than 1e5 km2 (the Caspian), grown "
                    "by one cell",
         "ocean_share": share, "attribution": ATTRIBUTION}, indent=1) + "\n")
    return share
