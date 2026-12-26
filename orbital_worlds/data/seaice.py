"""Sea-ice concentration of the day from passive microwaves, which see through clouds: the OSI SAF
(EUMETSAT) Level-3 daily analysis OSI-401-d, one NetCDF per hemisphere on a 10 km polar
stereographic grid (SSMIS; https://thredds.met.no, licence CC BY 4.0, "EUMETSAT OSI SAF").

`concentration_grid` resamples both hemispheres onto a patch grid (bilinear in the projected
plane). The projection is the ellipsoidal polar stereographic of Snyder (1987, pp. 161-162:
eqs. 21-30, 21-31, 21-34, 15-9 and 14-15) with the file's parameters; `projection_error`
checks it against the file's own latitudes and longitudes.
"""

import math
from pathlib import Path

import numpy as np

URL = ("https://thredds.met.no/thredds/fileServer/osisaf/met.no/ice/conc/{y}/{m}/"
       "ice_conc_{h}_polstere-100_multi_{y}{m}{d}1200.nc")  # fmt: skip
ATTRIBUTION = "EUMETSAT OSI SAF (OSI-401-d sea ice concentration)"


def files(root, day):
    """The day's two files under <root>/osisaf/<day>/ (those that exist)."""
    y, m, d = day.split("-")
    folder = Path(root) / "osisaf" / day
    names = [f"ice_conc_{h}_polstere-100_multi_{y}{m}{d}1200.nc" for h in ("nh", "sh")]
    return [folder / n for n in names if (folder / n).exists()]


def download(root, day):
    """Fetch the day's two files (~17 MB) into <root>/osisaf/<day>/."""
    from .gibs import fetch

    y, m, d = day.split("-")
    folder = Path(root) / "osisaf" / day
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in ("nh", "sh"):
        url = URL.format(y=y, m=m, d=d, h=h)
        out[h] = fetch(url, folder / Path(url).name)[0]
    return out


def read(path):
    """(concentration (H, W) in [0, 1], NaN where not water or no data; the grid: a dict of the
    projection's parameters and the cell centres' first x, y and steps, in m)."""
    import h5py

    with h5py.File(path, "r") as f:
        raw = f["ice_conc"][0].astype(np.float32)
        conc = np.where(raw == -999, np.nan, raw * 0.01 / 100.0).astype(np.float32)
        g = f["Polar_Stereographic_Grid"].attrs
        xc, yc = f["xc"][:] * 1000.0, f["yc"][:] * 1000.0
        grid = {"a": float(g["semi_major_axis"][0]), "b": float(g["semi_minor_axis"][0]),
                "lat_0": float(g["latitude_of_projection_origin"][0]),
                "lat_ts": float(g["standard_parallel"][0]),
                "lon_0": float(g["straight_vertical_longitude_from_pole"][0]),
                "x0": float(xc[0]), "dx": float(xc[1] - xc[0]),
                "y0": float(yc[0]), "dy": float(yc[1] - yc[0])}  # fmt: skip
    return np.clip(conc, 0.0, 1.0), grid


def covered(paths, lat):
    """Whether each latitude (deg) is in the hemisphere of one of the files."""
    lat = np.asarray(lat)
    norths = [read(p)[1]["lat_0"] > 0 for p in paths]
    return ((lat >= 0) & (True in norths)) | ((lat < 0) & (False in norths))


def polar_stereographic(lat, lon, grid):
    """Projected (x, y) in m of latitudes and longitudes (deg) on the grid's polar stereographic
    (Snyder 1987, eqs. 21-30, 21-31, 21-34, 15-9 and 14-15; the south pole by symmetry)."""
    a, b = grid["a"], grid["b"]
    e = math.sqrt(1.0 - (b / a) ** 2)
    sign = 1.0 if grid["lat_0"] > 0 else -1.0
    phi = np.radians(sign * np.asarray(lat, np.float64))
    lam = np.radians(sign * (np.asarray(lon, np.float64) - grid["lon_0"]))
    phi_c = math.radians(sign * grid["lat_ts"])

    def t(p):
        s = np.sin(p)
        return np.tan(math.pi / 4 - p / 2) / ((1 - e * s) / (1 + e * s)) ** (e / 2)

    m_c = math.cos(phi_c) / math.sqrt(1 - (e * math.sin(phi_c)) ** 2)
    rho = a * m_c * t(phi) / t(phi_c)
    x, y = rho * np.sin(lam), -rho * np.cos(lam)
    return sign * x, sign * y


def projection_error(path):
    """Largest distance (m) between the file's cell centres and its own latitudes and longitudes
    projected (a check of `polar_stereographic`)."""
    import h5py

    _, grid = read(path)
    with h5py.File(path, "r") as f:
        lat, lon = f["lat"][::7, ::7], f["lon"][::7, ::7]
        ny, nx = f["lat"].shape
    x, y = polar_stereographic(lat, lon, grid)
    xs = grid["x0"] + grid["dx"] * np.arange(nx)[::7]
    ys = grid["y0"] + grid["dy"] * np.arange(ny)[::7]
    return float(np.hypot(x - xs[None, :], y - ys[:, None]).max())


def concentration_grid(paths, lat_max, lon_min, height, width, deg, rows_per_block=256,
                       grow_km=0.0):  # fmt: skip
    """Sea-ice concentration (height, width, float32 in [0, 1]; 0 where no file covers it, on
    land and where the analysis has no value) on a patch grid (rows from `lat_max` down,
    columns from `lon_min` east, `deg` per pixel), bilinear in each hemisphere's plane.
    `grow_km`: the highest within that distance instead."""
    import cv2

    out = np.zeros((height, width), np.float32)
    lat_all = lat_max - (np.arange(height) + 0.5) * deg
    lon = lon_min + (np.arange(width) + 0.5) * deg
    for path in paths:
        conc, grid = read(path)
        plane = np.nan_to_num(conc, nan=0.0).astype(np.float32)
        r = int(round(grow_km * 1000.0 / abs(grid["dx"])))
        if r > 0:
            plane = cv2.dilate(plane, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                                (2 * r + 1, 2 * r + 1)))
        north = grid["lat_0"] > 0
        rows = np.nonzero(lat_all > 30.0 if north else lat_all < -30.0)[0]
        for r0 in range(0, len(rows), rows_per_block):
            rr = rows[r0 : r0 + rows_per_block]
            lat_g, lon_g = np.meshgrid(lat_all[rr], lon, indexing="ij")
            x, y = polar_stereographic(lat_g, lon_g, grid)
            col = ((x - grid["x0"]) / grid["dx"]).astype(np.float32)
            row = ((y - grid["y0"]) / grid["dy"]).astype(np.float32)
            value = cv2.remap(plane, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0.0)  # fmt: skip
            out[rr] = np.maximum(out[rr], value)
    return out


__all__ = ["ATTRIBUTION", "concentration_grid", "covered", "download", "files",
           "polar_stereographic", "projection_error", "read"]
