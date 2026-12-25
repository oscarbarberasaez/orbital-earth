"""The clouds of a product moved by the wind to the instant it is meant for.

A daily mosaic shows each cloud when the satellite passed over it: the afternoon pass of that
local date, so neighbouring longitudes are seen ~100 min apart and across the day's jump a day
apart. For a render at `at`, every cloud is moved from its pass's time to `at` along the wind of
its steering height (`winds.steering_height`): backward trajectories (`winds.trace_back`) from
each point of a coarse grid at `at` to the time its source was observed (found by iterating:
the source's pass time decides how far back to trace), the displacements then applied to the
product's cloud maps (semi-Lagrangian: each output texel reads its source). The clear surface,
the relief and the lights do not move.

The pass times are those of the main satellite's drawn passes (`seams.drawn_pass`), of the
next or previous day in a strip of another day; where the gaps between swaths were filled from
the other satellites (~50 min apart) their times are taken as the main one's. Where no pass saw
the ground (the polar night), the clouds stay.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .winds import Winds, steering_height, trace_back

CLOUD_MAPS = ("tops.npy", "thick.npy", "cirrus.npy", "veil_tau.npy", "veil_halo_tau.npy",
              "cot.npy")  # fmt: skip


def pass_times(tle, day, lat, lon, strip=None):
    """Time (s from the `day`'s 00 UTC, NaN where none) of the drawn pass of the main
    satellite at points (lat, lon in deg, 2-D grids); `strip` (lon, side, other day ISO): that
    side of the seam from the other day's passes."""
    from .celestrak import read
    from .seams import drawn_pass, passes

    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    elements = read(tle)
    label, t = drawn_pass(lat, lon, passes(elements, start, step_s=4.0))
    t = np.where(label >= 0, t, np.nan)
    if strip is not None:
        lon_s, side, other = strip
        other_day = datetime.fromisoformat(other).replace(tzinfo=timezone.utc)
        on = lon >= lon_s if side == "east" else lon < lon_s
        if on.any():
            label_o, t_o = drawn_pass(lat, lon, passes(elements, other_day, step_s=4.0))
            shift = (other_day - start).total_seconds()
            t = np.where(on, np.where(label_o >= 0, t_o + shift, np.nan), t)
    return t


def displacement(winds, lat, lon, top, thick, t_obs, t_to, iterations=2, smooth_px=0.0,
                 time_smooth_px=0.0, max_hours=None, return_times=False):  # fmt: skip
    """Source (lat, lon) at the observation of the cloud found at (lat, lon) at `t_to` (s):
    traced back along the wind of the steering height (of the cloud tops `top`, `thick` given on
    the same grid), to the pass time of the source (iterated `iterations` times).
    `time_smooth_px`: the pass times smoothed over that many texels (Gaussian, the observed
    ones only): two neighbouring swaths were seen ~100 min apart, and moving each by its own
    time tears the clouds along the straight edge between them (the wind's ~10-20 m/s for
    100 min, 60-120 km); smoothed, the move changes gradually across the edge, which keeps the
    mismatch the mosaic already had there rather than cutting the clouds. `max_hours`: the
    clouds moved by at most that long (an observation further from `t_to` is moved as if
    made that long before or after it): moved for half a day a jet draws them into streaks
    that no real cloud keeps, rather than nearer their true place. `return_times`: also the
    time (s) each source was traced back to (`t_to` where none was observed)."""
    z_s = steering_height(top, thick)
    dlon = float(lon[0, 1] - lon[0, 0]) if lon.shape[1] > 1 else 360.0
    whole = abs(dlon * lon.shape[1] - 360.0) < 1e-6 * 360.0  # a global grid wraps in longitude
    if time_smooth_px > 0 and np.isfinite(t_obs).any():
        from scipy.ndimage import gaussian_filter

        seen = np.isfinite(t_obs)
        mode = ("nearest", "wrap" if whole else "nearest")
        num = gaussian_filter(np.where(seen, t_obs, 0.0), time_smooth_px, mode=mode)
        den = gaussian_filter(seen.astype(np.float64), time_smooth_px, mode=mode)
        t_obs = np.where(seen, num / np.maximum(den, 1e-9), np.nan)

    def column(lo):  # the nearest column: wrapped on a global grid, clamped on a box
        if whole:
            return np.round(((lo - lon[0, 0]) % 360.0) / dlon).astype(np.int64) % lon.shape[1]
        return np.clip(np.round((lo - lon[0, 0]) / dlon), 0, lon.shape[1] - 1).astype(np.int64)

    if smooth_px > 0:  # a cloud system moves as one: its steering height over its extent
        z_s = cv2.GaussianBlur(z_s.astype(np.float32), (0, 0), smooth_px,
                               borderType=cv2.BORDER_REFLECT)  # fmt: skip
    h, w = lat.shape
    lat_axis = lat[:, 0]

    def height_of(la, lo):  # the steering height of the cloud at a point (nearest texel)
        i = np.clip(np.round((lat_axis[0] - la) / (lat_axis[0] - lat_axis[-1]) * (h - 1)), 0,
                    h - 1).astype(np.int64)  # fmt: skip
        j = column(lo)
        return z_s[i, j]

    if max_hours is not None:
        t_obs = np.clip(t_obs, t_to - 3600.0 * max_hours, t_to + 3600.0 * max_hours)
    src_lat, src_lon = lat.copy(), lon.copy()
    known = np.isfinite(t_obs)
    t_src = np.where(known, t_obs, t_to)
    for _ in range(iterations):
        src_lat, src_lon = trace_back(winds, lat, lon, np.full_like(lat, t_to), t_src, height_of)
        # the source's own pass time (nearest texel of the pass-time grid)
        i = np.clip(np.round((lat_axis[0] - src_lat) / (lat_axis[0] - lat_axis[-1]) * (h - 1)),
                    0, h - 1).astype(np.int64)  # fmt: skip
        j = column(src_lon)
        t_new = t_obs[i, j]
        t_src = np.where(np.isfinite(t_new), t_new, t_src)
    stay = ~known
    out = np.where(stay, lat, src_lat), np.where(stay, lon, src_lon)
    return (*out, np.where(stay, t_to, t_src)) if return_times else out


def _warp(image, src_row, src_col, wrap):
    """`image` (H, W[, C]) read at fractional source rows and columns (H, W)."""
    border = cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE
    return cv2.remap(np.ascontiguousarray(image), src_col.astype(np.float32),
                     src_row.astype(np.float32), cv2.INTER_LINEAR, borderMode=border)  # fmt: skip


def advect_product(folder, winds_path, at, tle, day, strip=None, coarse=2, smooth_km=100.0,
                   wind_smooth_deg=2.0, time_smooth_km=150.0, move_smooth_km=600.0,
                   max_hours=3.0):  # fmt: skip
    """Move the clouds of a product in `folder` (own.png and the cloud maps of `CLOUD_MAPS`
    that exist; its .json gives the box) to the instant `at` (UTC). The displacements are
    traced on the tops' grid made `coarse` times coarser and interpolated, with the steering
    heights smoothed over `smooth_km` and the winds over `wind_smooth_deg`: a cloud system moves
    as one (per-texel heights tear the texture where low and high clouds lie side by side in a
    sheared wind, and the wind's own small-scale shear draws it into threads over hours), and
    the pass times over `time_smooth_km` (see `displacement`: two swaths seen ~100 min apart
    meet at a straight edge, and a move that jumps there tore the clouds along it). The mean
    velocity of the moves (move / time moved) is smoothed over `move_smooth_km` and each
    texel moved by it for its own time: smoothing the moves themselves (until 2026-12-20)
    mixed in those of the neighbouring swath, ~100 min away, up to ~2 x 600 km from a seam
    (NW Ontario, 2026-08-05: 21.6 km in the 11 min since NOAA-21's pass instead of 7.0 km,
    35 m/s where GFS gives ~10.5 m/s at the clouds' 2.2 km).
    Returns a summary for the product's metadata."""
    from .patch import srgb_decode, srgb_encode

    folder = Path(folder)
    meta_path = folder / ("globe.json" if (folder / "globe.json").exists() else "patch.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    box = meta["box_deg"]
    tops = np.load(folder / "tops.npy").astype(np.float32)
    thick = np.load(folder / "thick.npy").astype(np.float32)
    th, tw = tops.shape
    h, w = max(1, th // coarse), max(1, tw // coarse)
    tops_c = cv2.resize(tops, (w, h), interpolation=cv2.INTER_AREA)
    thick_c = cv2.resize(thick, (w, h), interpolation=cv2.INTER_AREA)
    dlat = (box["lat_max"] - box["lat_min"]) / h
    dlon = (box["lon_max"] - box["lon_min"]) / w
    lat = box["lat_max"] - (np.arange(h) + 0.5) * dlat
    lon = box["lon_min"] + (np.arange(w) + 0.5) * dlon
    lon_g, lat_g = np.meshgrid(lon, lat)
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    t_to = (at - start).total_seconds()
    t_obs = pass_times(tle, day, lat_g, lon_g, strip)
    winds = Winds(winds_path, smooth_deg=wind_smooth_deg)
    smooth_px = smooth_km / (dlat * 111.2)
    src_lat, src_lon, t_src = displacement(winds, lat_g, lon_g, tops_c, thick_c, t_obs, t_to,
                                           smooth_px=smooth_px,
                                           time_smooth_px=time_smooth_km / (dlat * 111.2),
                                           max_hours=max_hours, return_times=True)  # fmt: skip
    wrap = abs(box["lon_max"] - box["lon_min"] - 360.0) < 1.0
    if move_smooth_km > 0:
        # the moves' mean velocity smoothed: the clouds go as wide sheets, without the swirls
        # of a jet's shear; each texel moved by it for its own time (t_to - t_src), weighted by
        # the time moved: sum(move x sign) / sum(|time|), so a texel seen at t_to adds nothing
        from scipy.ndimage import gaussian_filter

        sigma = move_smooth_km / (dlat * 111.2)
        mode = ("nearest", "wrap" if wrap else "nearest")
        lag = t_to - t_src
        sign = np.sign(lag)
        weight = gaussian_filter(np.abs(lag), sigma, mode=mode)
        d_lat = gaussian_filter((src_lat - lat_g) * sign, sigma, mode=mode)
        d_lon = gaussian_filter(((src_lon - lon_g + 180.0) % 360.0 - 180.0) * sign, sigma,
                                mode=mode)  # fmt: skip
        per_s = 1.0 / np.maximum(weight, 1e-6)
        src_lat = lat_g + d_lat * per_s * lag
        src_lon = lon_g + d_lon * per_s * lag
    # the field itself, for the blocks of a tiled product (moved when a view assembles them)
    np.savez(folder / "advection.npz", lat=lat.astype(np.float32), lon=lon.astype(np.float32),
             src_lat=src_lat.astype(np.float32), src_lon=src_lon.astype(np.float32),
             at=str(at))  # fmt: skip
    moved_km = np.hypot((src_lat - lat_g) * 111.2,
                        ((src_lon - lon_g + 180) % 360 - 180) * 111.2 * np.cos(np.radians(lat_g)))

    def warp_file(name, decode=False):
        path = folder / name
        if not path.exists():
            return
        if name.endswith(".png"):
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            img = srgb_decode(raw.astype(np.float32) / 255) if decode else raw
        else:
            raw = np.load(path)
            img = raw.astype(np.float32)
        hh, ww = img.shape[:2]
        # the source position of each texel of this map (the coarse field interpolated)
        rows = (box["lat_max"] - src_lat) / (box["lat_max"] - box["lat_min"]) * hh - 0.5
        # rows interpolated as offsets from each texel's own row (resize replicates the edges)
        rows = rows - (np.arange(h)[:, None] + 0.5) / h * hh + 0.5
        cols = ((src_lon - box["lon_min"]) % 360.0 if wrap else (src_lon - box["lon_min"]))
        cols = cols / (box["lon_max"] - box["lon_min"]) * ww - 0.5
        rows = cv2.resize(rows.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
        rows = rows + np.arange(hh, dtype=np.float32)[:, None]
        # columns interpolated as offsets (continuous across the wrap)
        off = cols - (np.arange(w)[None, :] + 0.5) / w * ww + 0.5
        if wrap:  # a source across the wrap: the short way round
            off = (off + ww / 2) % ww - ww / 2
        off = cv2.resize(off.astype(np.float32), (ww, hh), interpolation=cv2.INTER_LINEAR)
        cols = np.arange(ww, dtype=np.float32)[None, :] + off
        if wrap:
            cols = cols % ww
        out = _warp(img, rows, cols, wrap)
        if name.endswith(".png"):
            if decode:
                out = (srgb_encode(np.clip(out, 0, 1)) * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(str(path), out)
        elif name == "cirrus.npy":
            np.save(path, out > 0.5)
        else:
            np.save(path, out.astype(raw.dtype))

    warp_file("own.png", decode=True)
    for name in CLOUD_MAPS:
        warp_file(name)
    summary = {"to_utc": at.isoformat(), "winds": str(winds_path),
               "steering_smooth_km": smooth_km, "wind_smooth_deg": wind_smooth_deg,
               "pass_time_smooth_km": time_smooth_km, "move_smooth_km": move_smooth_km,
               "max_hours": max_hours,
               "moved_km_p50_90_99": np.nanpercentile(moved_km, [50, 90, 99]).round(1).tolist(),
               "unobserved_fraction": float(np.mean(~np.isfinite(t_obs)))}  # fmt: skip
    meta["advection"] = summary
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return summary


__all__ = ["advect_product", "displacement", "pass_times"]
