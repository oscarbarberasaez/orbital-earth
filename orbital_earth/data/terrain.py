"""Global elevation for the relief shading of the land: the ETOPO 2022 surface elevation
(NOAA NCEI, public domain; 30 arc-seconds, 43200 x 21600, pixel-is-area from 90 N, 180 W) as a
GeoTIFF, decoded once into an int16 .npy (metres, sea level and below kept) that the patch
builder reads by memory map.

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
