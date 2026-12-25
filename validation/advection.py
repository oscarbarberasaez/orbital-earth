"""The clouds' advection (orbital_worlds.data.advect) against what a second satellite saw:
NOAA-21's clouds moved to the times NOAA-20 saw the same clouds (44-56 min later or earlier).

Six regions (tropics, northern mid-latitudes, the southern jet) of 2026-09-22 on a grid of
64 px per 2.25-deg GIBS tile (0.0352 deg, ~3.9 km). Tiles of 64 px (~250 km) of NOAA-21's
luminance are matched to NOAA-20's by normalised cross-correlation (cloudy but not overcast,
no pass seam inside, a clear single peak): the observed shift. Each method's predicted shift
is its displacement averaged over the tile's cloudy pixels, plus the parallax between the two
views of a cloud at its top height; the error is the length of observed minus predicted. The
methods: not moving; the GFS wind with each texel's own steering height ("raw"); the default
smoothing (heights over 100 km, winds over 2 deg, as `advect_product`); a zonal-mean wind (no
parallax). Folding: the whole region moved 9 h past its passes, the fraction of texels where
the source map's Jacobian is negative (the texture folded or torn), outside the tropics.

Claim (docs/model.md, "Motion"): 339 tiles; observed shift median 26.5 km; median vector
error 8.6 km with the default smoothing, 5.4 km raw, 23 km zonal; a 3.9 km test resolution;
moved 9 h, the raw field folds 17-28 % outside the tropics, the smoothed one 0.4-1.3 %.
(An earlier product, its tops mostly the 2 km default, gave 7.1, 5.0 and 21 km, 15-27 % and
0.2-1.3 %.)

Data: GIBS VIIRS true colour of NOAA-20 and NOAA-21 (level 7, 2 x 1251 tiles, ~120 MB) and
the day's GFS winds (`data.winds`: downloading them is ~6 MB, decoding needs `eccodes`), into
validation/cache/advection unless `--data` names an orbital-worlds data folder that has them.
The two-line elements are CelesTrak's of 2026-11-17, those of the docs' run, written below:
CelesTrak serves only the current ones, and propagated back months they move the passes'
times and seams enough to change which tiles qualify. The cloud tops and thicknesses come
from a global product of the day (`--globe`); one built `--at` an instant has its clouds
moved, and they are moved back to their passes with the product's own advection.npz. CPU,
~10 min (and the download).

    python validation/advection.py --globe <global product of 2026-09-22> [--data <folder>]
"""

import argparse
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from _common import CACHE, report

from orbital_worlds.data import advect, celestrak, gibs, patch, seams
from orbital_worlds.data import winds as W

DAY = "2026-09-22"
SIZE = 64  # px per 2.25-deg tile: 0.0352 deg, ~3.9 km
RE = 6371.0
KM_DEG = math.radians(1) * RE
SATELLITES = ("NOAA21", "NOAA20")
BOXES = {  # (lat_min, lat_max, lon_min, lon_max)
    "tropics_west_Pacific": (-10, 15, 135, 170),
    "tropics_Atlantic": (-5, 15, -45, -15),
    "mid_N_Atlantic": (35, 58, -50, -12),
    "mid_N_Pacific": (30, 55, -170, -132),
    "jet_S_Indian": (-47, -28, 20, 80),
    "jet_S_Pacific": (-52, -30, -130, -80),
}
TROPICS = ("tropics_west_Pacific", "tropics_Atlantic")
ELEMENTS = {  # CelesTrak, epoch 2026-11-17 (day 321)
    "NOAA20": ("1 43013U 17073A   26321.23737222  .00000083  00000+0  60295-4 0  9997",
               "2 43013  98.7931 259.4261 0001282 126.9093 233.2201 14.19537774466188"),
    "NOAA21": ("1 54234U 22150A   26321.26777003  .00000068  00000+0  52906-4 0  9993",
               "2 54234  98.7210 257.5605 0002730 105.0819 255.0659 14.19559540208266"),
}  # fmt: skip


def inputs(data):
    """The imagery, elements and winds under `data`, downloaded where missing."""
    for box in BOXES.values():
        for sat in SATELLITES:
            folder = data / "gibs" / gibs.true_colour(sat) / DAY / "7"
            todo, _ = gibs.tiles(box, 7)
            if not all((folder / f"{r}_{c}.jpg").exists() for r, c in todo):
                entry = gibs.download(data / "gibs", gibs.true_colour(sat), DAY, box, level=7)
                if entry["failed"]:
                    raise SystemExit(f"GIBS tiles failed: {entry['failed'][:3]}")
    for sat in SATELLITES:
        path = data / "tle" / f"{sat}.txt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(ELEMENTS[sat]) + "\n", encoding="utf-8")
    winds = W.folder(data) / f"winds-{DAY}.npz"
    if not winds.exists():
        W.download(data, DAY)
        try:
            W.prepare(data, DAY)
        except ImportError as error:
            raise SystemExit(f"decoding the GFS files needs eccodes ({error})") from error
    return winds


def grid(box):
    tl, span = gibs.tiles(box, 7)
    rows = sorted({r for r, _ in tl})
    cols = sorted({c for _, c in tl})
    assert cols == list(range(cols[0], cols[-1] + 1)), "box must not cross the antimeridian"
    deg = span / SIZE
    lat_max = 90 - rows[0] * span
    lon_min = -180 + cols[0] * span
    h, w = len(rows) * SIZE, len(cols) * SIZE
    lat = lat_max - (np.arange(h) + 0.5) * deg
    lon = lon_min + (np.arange(w) + 0.5) * deg
    lon_g, lat_g = np.meshgrid(lon, lat)
    return rows, cols, deg, lat_max, lon_min, lat_g, lon_g


def luminance(data, sat, rows, cols):
    img = patch.assemble(data / "gibs" / gibs.true_colour(sat) / DAY / "7", rows, cols, SIZE)
    valid = img.max(axis=2) > 3
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    r = patch.reflectance(img)
    lum = (0.2126 * r[..., 0] + 0.7152 * r[..., 1] + 0.0722 * r[..., 2]).astype(np.float32)
    return lum, valid


def pass_geometry(data, sat, lat_g, lon_g):
    """The drawn pass at each point (`seams.drawn_pass`): its time (s from DAY 00 UTC), its
    label, and the parallax per km of cloud height (east, north km/km)."""
    elements = celestrak.read(data / "tle" / f"{sat}.txt")
    start = datetime.fromisoformat(DAY).replace(tzinfo=timezone.utc)
    tracks = seams.passes(elements, start, step_s=4.0)
    label, t, sub = seams.drawn_pass(lat_g, lon_g, tracks, sub_point=True)
    la, lo = np.radians(lat_g), np.radians(lon_g)
    pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    n = float(elements[1][52:63]) * 2 * math.pi / 86400.0  # mean motion, rad/s
    alt = (398600.4418 / n**2) ** (1 / 3) - RE
    los = (RE + alt) * sub - RE * pts  # ground -> satellite
    lp = (los * pts).sum(-1)
    lh = los - lp[..., None] * pts
    lh_n = np.linalg.norm(lh, axis=-1)
    tan_t = lh_n / lp
    away = -lh / np.maximum(lh_n, 1e-9)[..., None]  # a high cloud appears away from the satellite
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    return t, label, tan_t * (away * east).sum(-1), tan_t * (away * north).sum(-1)


def observed_maps(globe, lat_g, lon_g):
    """The product's cloud tops and thicknesses (m) on the box as observed: a product built
    `--at` an instant has them moved there; its advection.npz gives each texel's source x + d(x)
    at the pass, inverted by fixed point (x = p - d(x)) on its smooth field. Returns the maps
    and the inversion's worst residual (km)."""
    x_lat, x_lon, residual = lat_g, lon_g, 0.0
    path = globe / "advection.npz"
    if path.exists():
        a = np.load(path)
        lat, lon = a["lat"], a["lon"]
        d_lat = (a["src_lat"] - lat[:, None]).astype(np.float32)
        d_lon = ((a["src_lon"] - lon[None, :] + 180.0) % 360.0 - 180.0).astype(np.float32)

        def sample(field, la, lo):
            rows = ((lat[0] - la) / (lat[0] - lat[1])).astype(np.float32)
            cols = (((lo - lon[0]) % 360.0) / (lon[1] - lon[0])).astype(np.float32)
            return cv2.remap(field, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        for _ in range(8):
            x_lat = lat_g - sample(d_lat, x_lat, x_lon)
            x_lon = lon_g - sample(d_lon, x_lat, x_lon)
        back_lat = x_lat + sample(d_lat, x_lat, x_lon)
        back_lon = x_lon + sample(d_lon, x_lat, x_lon)
        de, dn = km_vector(lat_g, lon_g, back_lat, back_lon)
        residual = float(np.hypot(de, dn).max())
    out = []
    for name in ("tops.npy", "thick.npy"):
        m = np.load(globe / name).astype(np.float32)
        gh, gw = m.shape
        d = 180.0 / gh
        rows = ((90 - x_lat) / d - 0.5).astype(np.float32)
        cols = ((x_lon + 180) / d - 0.5).astype(np.float32)
        out.append(cv2.remap(m, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP))
    return out[0], out[1], residual


def zonal_winds(winds):
    z = object.__new__(W.Winds)
    z.lat, z.lon, z.times, z.day = winds.lat, winds.lon, winds.times, winds.day
    z.u = np.broadcast_to(winds.u.mean(axis=-1, keepdims=True), winds.u.shape).copy()
    z.v = np.zeros_like(winds.v)
    z.z = np.broadcast_to(winds.z.mean(axis=-1, keepdims=True), winds.z.shape).copy()
    return z


def km_vector(lat_g, lon_g, src_lat, src_lon):
    """Displacement source -> destination (east, north) in km."""
    dlon = (lon_g - src_lon + 180) % 360 - 180
    return (dlon * KM_DEG * np.cos(np.radians(0.5 * (lat_g + src_lat))),
            (lat_g - src_lat) * KM_DEG)  # fmt: skip


def folded(lat_g, lon_g, s_lat, s_lon):
    """Fraction of texels where det d(source)/d(destination), in local km, is negative."""
    y = s_lat * KM_DEG
    x = ((s_lon - lon_g[0, 0] + 180) % 360 - 180) * KM_DEG * np.cos(np.radians(lat_g))
    yd = lat_g * KM_DEG
    xd = (lon_g - lon_g[0, 0]) * KM_DEG * np.cos(np.radians(lat_g))
    dxr, dxc = np.gradient(x)
    dyr, dyc = np.gradient(y)
    dxdr, dxdc = np.gradient(xd)
    dydr, dydc = np.gradient(yd)
    det = (dxc * dyr - dxr * dyc) / (dxdc * dydr - dxdr * dydc)
    return float(np.mean(det[5:-5, 5:-5] < 0))


def _vertex(c, m, p):  # sub-pixel peak of a parabola through three samples
    den = m - 2 * c + p
    return 0.0 if abs(den) < 1e-9 else 0.5 * (m - p) / den


def tile_shifts(l21, l20, ok21, ok20, cloud, dt, lab21, lab20, preds, lat_g, deg,
                t=64, r=44, step=48):  # fmt: skip
    """Observed shift of NOAA-21 tiles onto NOAA-20 (normalised cross-correlation, km east and
    north) and each method's mean predicted shift over the tile's cloudy pixels."""
    h, w = l21.shape
    out = []
    for i in range(r, h - t - r, step):
        for j in range(r, w - t - r, step):
            sl = (slice(i, i + t), slice(j, j + t))
            win = (slice(i - r, i + t + r), slice(j - r, j + t + r))
            if not (ok21[sl].all() and ok20[win].all()):
                continue
            if len(np.unique(lab21[sl])) != 1 or len(np.unique(lab20[win])) != 1:
                continue  # no pass seam inside
            d = dt[sl]
            if not np.isfinite(d).all() or d.max() - d.min() > 360 or np.abs(d).min() < 1200:
                continue
            cf = cloud[sl].mean()
            tpl = l21[sl]
            if cf < 0.15 or cf > 0.95 or tpl.std() < 0.04:
                continue
            res = cv2.matchTemplate(l20[win], tpl, cv2.TM_CCOEFF_NORMED)
            py, px = np.unravel_index(np.argmax(res), res.shape)
            peak = res[py, px]
            if peak < 0.5 or py in (0, res.shape[0] - 1) or px in (0, res.shape[1] - 1):
                continue
            far = res.copy()
            far[max(0, py - 6) : py + 7, max(0, px - 6) : px + 7] = -1
            if peak - far.max() < 0.05:
                continue  # ambiguous
            fy = py + _vertex(peak, res[py - 1, px], res[py + 1, px]) - r
            fx = px + _vertex(peak, res[py, px - 1], res[py, px + 1]) - r
            lat_c = lat_g[i + t // 2, j + t // 2]
            obs = [fx * deg * KM_DEG * math.cos(math.radians(lat_c)), -fy * deg * KM_DEG]
            wgt = cloud[sl].astype(np.float64)
            rec = {"dt_min": float(np.median(d) / 60), "obs": obs}
            for name, (pe, pn) in preds.items():
                rec[name] = [float((pe[sl] * wgt).sum() / wgt.sum()),
                             float((pn[sl] * wgt).sum() / wgt.sum())]  # fmt: skip
            out.append(rec)
    return out


def region(data, globe, box, winds):
    """The tiles of one region and its 9-hour folding fractions."""
    rows, cols, deg, _, _, lat_g, lon_g = grid(box)
    l21, ok21 = luminance(data, "NOAA21", rows, cols)
    l20, ok20 = luminance(data, "NOAA20", rows, cols)
    t21, lab21, pe21, pn21 = pass_geometry(data, "NOAA21", lat_g, lon_g)
    t20, lab20, pe20, pn20 = pass_geometry(data, "NOAA20", lat_g, lon_g)
    top, thick, residual = observed_maps(globe, lat_g, lon_g)
    dt = t20 - t21
    have = np.isfinite(t21) & np.isfinite(t20)
    t_to = np.where(have, t20, t21)
    t_obs = np.where(have, t21, np.nan)
    hk = top / 1000.0
    dpe, dpn = hk * (pe20 - pe21), hk * (pn20 - pn21)  # NOAA-20's view minus NOAA-21's
    smooth_px = 100.0 / (deg * 111.2)  # as advect_product: 100 km
    zero = np.zeros_like(lat_g)
    preds = {"not_moved": (zero, zero)}
    fold = {}
    t9 = float(np.nanmedian(np.where(have, t21 + 9 * 3600.0, np.nan)))
    for key, (w, sp) in {"raw": (winds["raw"], 0.0), "default": (winds["2deg"], smooth_px),
                         "zonal": (winds["zonal"], 0.0)}.items():  # fmt: skip
        s_lat, s_lon = advect.displacement(w, lat_g, lon_g, top, thick, t_obs, t_to,
                                           smooth_px=sp)  # fmt: skip
        ge, gn = km_vector(lat_g, lon_g, s_lat, s_lon)
        preds[key] = (ge, gn) if key == "zonal" else (ge + dpe, gn + dpn)
        if key != "zonal":
            j_lat, j_lon = advect.displacement(w, lat_g, lon_g, top, thick, t_obs, t9,
                                               smooth_px=sp)  # fmt: skip
            fold[key] = folded(lat_g, lon_g, j_lat, j_lon)
    cloud = ok21 & ok20 & have & ((l21 > 0.22) | (l20 > 0.22))
    tiles = tile_shifts(l21, l20, ok21, ok20, cloud, dt, lab21, lab20, preds, lat_g, deg)
    return tiles, fold, deg, residual


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--globe", type=Path, required=True, help="a global product of 2026-09-22")
    p.add_argument(
        "--data",
        type=Path,
        default=CACHE / "advection",
        help="an orbital-worlds data folder (gibs/, tle/, gfs/); default the cache",
    )
    a = p.parse_args()
    t0 = time.time()
    wind_path = inputs(a.data)
    raw = W.Winds(wind_path)
    winds = {"raw": raw, "2deg": W.Winds(wind_path, smooth_deg=2.0), "zonal": zonal_winds(raw)}
    tiles, folds, per_region, residual, deg = [], {}, {}, 0.0, None
    for name, box in BOXES.items():
        t_r, folds[name], deg, res_r = region(a.data, a.globe, box, winds)
        tiles += t_r
        residual = max(residual, res_r)
        per_region[name] = len(t_r)
        print(name, len(t_r), "tiles", folds[name], flush=True)
    obs = np.array([t["obs"] for t in tiles])
    err = {k: float(np.median(np.hypot(*(obs - np.array([t[k] for t in tiles])).T)))
           for k in ("not_moved", "raw", "default", "zonal")}  # fmt: skip
    dt = np.abs([t["dt_min"] for t in tiles])
    extra = [n for n in BOXES if n not in TROPICS]
    fold_raw = [folds[n]["raw"] for n in extra]
    fold_def = [folds[n]["default"] for n in extra]
    resolution = deg * KM_DEG
    elements = {s: celestrak.read(a.data / "tle" / f"{s}.txt")[0][18:32] for s in SATELLITES}
    numbers = {"tiles": len(tiles), "tiles_per_region": per_region,
               "observed_shift_km_p50": err["not_moved"],
               "error_km_p50": {k: err[k] for k in ("raw", "default", "zonal")},
               "dt_min_range": [float(dt.min()), float(dt.max())],
               "resolution_km": resolution, "folded_9h": folds,
               "untrace_residual_km": residual, "tle_epochs": elements,
               "globe": a.globe.name, "data": a.data.name}  # fmt: skip
    checks = {
        "tiles >= 339": (len(tiles), ">=", 339), "tiles <= 339": (len(tiles), "<=", 339),
        "observed shift median >= 26.45 km": (err["not_moved"], ">=", 26.45),
        "observed shift median <= 26.55 km": (err["not_moved"], "<=", 26.55),
        "error, default smoothing (8.6 km)": (err["default"], "<=", 8.65),
        "error, raw (5.4 km)": (err["raw"], "<=", 5.45),
        "error, zonal-mean wind >= 22.5 km": (err["zonal"], ">=", 22.5),
        "error, zonal-mean wind <= 23.5 km": (err["zonal"], "<=", 23.5),
        "time apart >= 43.5 min": (dt.min(), ">=", 43.5),
        "time apart <= 56.5 min": (dt.max(), "<=", 56.5),
        "resolution >= 3.85 km": (resolution, ">=", 3.85),
        "resolution <= 3.95 km": (resolution, "<=", 3.95),
        "9 h, raw: least folded >= 17.0 %": (min(fold_raw), ">=", 0.170),
        "9 h, raw: least folded <= 18.0 %": (min(fold_raw), "<=", 0.180),
        "9 h, raw: most folded >= 27.5 %": (max(fold_raw), ">=", 0.275),
        "9 h, raw: most folded <= 28.5 %": (max(fold_raw), "<=", 0.285),
        "9 h, smoothed: least folded >= 0.35 %": (min(fold_def), ">=", 0.0035),
        "9 h, smoothed: least folded <= 0.45 %": (min(fold_def), "<=", 0.0045),
        "9 h, smoothed: most folded >= 1.25 %": (max(fold_def), ">=", 0.0125),
        "9 h, smoothed: most folded <= 1.35 %": (max(fold_def), "<=", 0.0135),
    }  # fmt: skip
    return report(
        "advection",
        "NOAA-21 moved to NOAA-20's times: 339 tiles, shift 26.5 km, "
        "error 8.6 km (5.4 raw, 23 zonal) at 3.9 km; folded at 9 h 17.5-28 % raw, "
        "0.4-1.3 % smoothed (docs/model.md)",
        checks,
        numbers,
        time.time() - t0,
    )


if __name__ == "__main__":
    sys.exit(main())
