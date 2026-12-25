"""Winds of the day from NOAA's Global Forecast System (GFS) analyses, to move the clouds of a
daily mosaic to a render's instant.

The mosaic shows each cloud when the satellite passed over it (13:30 local); a render at
another instant needs it where the wind has carried it. A cloud moves with the wind of a thin
layer just below its top (the motion vectors of high clouds, 100-600 hPa, correlate best with
the wind averaged over a layer ~30-60 hPa deep below their assigned height: Velden & Bedka 2009,
sec. 3b, doi:10.1175/2008JAMC1957.1): the steering height is the top less 400 m (half the
thickness for thinner clouds).

Data: GFS 1-degree analyses on the AWS Open Data registry (noaa-gfs-bdp-pds, NOAA open data,
no account), every 6 h from 12 UTC the day before to 12 UTC the day after; of each file only the
messages of the eastward and northward wind and the geopotential height at 925-150 hPa, and the
wind 10 m above the ground, by byte ranges from its .idx (~0.7 MB a time, ~6 MB a day).
`prepare` decodes them (needs the ecCodes Python bindings, `eccodes`) into one compact
winds-<day>.npz that the builder reads. The 10 m wind sets the sea's roughness, hence the
width and the peak of the sun glint (Cox and Munk 1954, who measured the wind 12.5 m above the
sea; the renderer takes the 10 m wind there, x 1.03: `atmosphere.COX_MUNK_WIND`):
`Winds.surface_speed`.

Against displacements along the GFS winds themselves over 12 h at 250 hPa, this frozen-in-
time-interpolated field errs by ~100-140 km (median) where a zonal climatology errs by ~500 km
and not moving the clouds by ~750 km; clouds that grow or decay are not modelled.
"""

import math
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/{h}/atmos/gfs.t{h}z.pgrb2.1p00.f000"
LEVELS = (925, 850, 700, 500, 400, 300, 250, 200, 150)  # hPa
FIELDS = ("UGRD", "VGRD", "HGT")
ATTRIBUTION = "NOAA Global Forecast System (GFS) analyses, NOAA Open Data Dissemination"
AGENT = "orbital-worlds/0.1"


def analysis_times(day, before_h=12, after_h=36):
    """The 6-hourly analyses (UTC datetimes) from `before_h` h before the UTC `day` to
    `after_h` h after its start."""
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    return [start + timedelta(hours=h) for h in range(-before_h, after_h + 1, 6)]


def folder(root):
    return Path(root) / "gfs"


SURFACE = "10 m above ground"  # the level of the surface wind (UGRD, VGRD)


def _wanted(idx_text):
    """(start, end) byte ranges of the wanted messages in a GRIB index (inventory) text."""
    lines = [line.split(":") for line in idx_text.strip().splitlines()]
    ranges = []
    for i, parts in enumerate(lines):
        if len(parts) < 5:
            continue
        name, level = parts[3], parts[4]
        upper = level.endswith(" mb") and float(level.split()[0]) in LEVELS
        surface = level == SURFACE and name in ("UGRD", "VGRD")
        if name in FIELDS and (upper or surface):
            start = int(parts[1])
            end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else None
            ranges.append((start, end))
    return ranges


def download(root, day):
    """Fetch the wanted messages of each analysis into <root>/gfs/<YYYYMMDDHH>.grb2; returns
    {file: bytes or "kept"}. A file already there is kept when its size is that of the
    wanted messages (one fetched before the surface wind was added is fetched again)."""
    out = {}
    target = folder(root)
    target.mkdir(parents=True, exist_ok=True)
    for t in analysis_times(day):
        path = target / f"{t:%Y%m%d%H}.grb2"
        url = BASE.format(d=f"{t:%Y%m%d}", h=f"{t:%H}")
        request = urllib.request.Request(url + ".idx", headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=60) as r:
            ranges = _wanted(r.read().decode())
        complete = all(end is not None for _, end in ranges)
        if complete and path.exists() and path.stat().st_size == sum(
            end - start + 1 for start, end in ranges
        ):
            out[path.name] = "kept"
            continue
        chunks = []
        for start, end in ranges:
            rng = f"bytes={start}-" + ("" if end is None else str(end))
            request = urllib.request.Request(url, headers={"User-Agent": AGENT, "Range": rng})
            with urllib.request.urlopen(request, timeout=60) as r:
                chunks.append(r.read())
        data = b"".join(chunks)
        path.write_bytes(data)
        out[path.name] = len(data)
    return out


def prepare(root, day):
    """Decode the day's analyses into <root>/gfs/winds-<day>.npz: u, v (m/s) and z (m,
    geopotential height) as (time, level, lat, lon) float32 on the 1-degree grid (latitudes
    from 90 down to -90, longitudes from 0 east), the times in s from the day's 00 UTC."""
    import eccodes

    times = analysis_times(day)
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)  # the day's 00 UTC
    cube = {f: None for f in FIELDS}
    surface = {"UGRD": None, "VGRD": None}
    lat = lon = None
    for k, t in enumerate(times):
        path = folder(root) / f"{t:%Y%m%d%H}.grb2"
        with open(path, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    name = eccodes.codes_get(gid, "shortName")
                    level = int(eccodes.codes_get(gid, "level"))
                    field = {"u": "UGRD", "v": "VGRD", "gh": "HGT", "10u": "UGRD",
                             "10v": "VGRD"}.get(name)  # fmt: skip
                    at_surface = (eccodes.codes_get(gid, "typeOfLevel") == "heightAboveGround"
                                  and level == 10)  # fmt: skip
                    if field is None or (level not in LEVELS and not at_surface):
                        continue
                    ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
                    values = eccodes.codes_get_values(gid).reshape(nj, ni).astype(np.float32)
                    if lat is None:
                        la0 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                        la1 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
                        lo0 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                        lat = np.linspace(la0, la1, nj)
                        lon = lo0 + np.arange(ni) * 360.0 / ni
                    if at_surface:
                        if surface[field] is None:
                            surface[field] = np.full((len(times), nj, ni), np.nan, np.float32)
                        surface[field][k] = values
                        continue
                    if cube[field] is None:
                        cube[field] = np.full((len(times), len(LEVELS), nj, ni), np.nan,
                                              np.float32)  # fmt: skip
                    cube[field][k, LEVELS.index(level)] = values
                finally:
                    eccodes.codes_release(gid)
    if any(c is None or np.isnan(c).any() for c in cube.values()):
        raise ValueError("missing GFS messages: run download() again")
    extra = {}
    if all(c is not None and not np.isnan(c).any() for c in surface.values()):
        extra = {"u10": surface["UGRD"], "v10": surface["VGRD"]}
    out = folder(root) / f"winds-{day}.npz"
    np.savez_compressed(out, u=cube["UGRD"], v=cube["VGRD"], z=cube["HGT"], **extra,
                        lat=lat.astype(np.float32), lon=lon.astype(np.float32),
                        levels=np.array(LEVELS, np.float32),
                        times=np.array([(t - start).total_seconds() for t in times], np.float64),
                        day=day)  # fmt: skip
    return out


class Winds:
    """A day's winds (`prepare`): the wind (m/s, east and north) at points, heights (m above
    the geoid) and instants (s from the day's 00 UTC), linear in time and in height between
    the levels' geopotential heights, bilinear in latitude and longitude. `smooth_deg`: the
    horizontal winds smoothed by a Gaussian of that many degrees (a cloud system's texture
    then moves with the flow of its scale instead of being drawn into threads by the shear
    below it, which real clouds outlive by regenerating)."""

    def __init__(self, path, smooth_deg=0.0):
        data = np.load(path)
        self.u, self.v, self.z = data["u"], data["v"], data["z"]
        if smooth_deg > 0:
            from scipy.ndimage import gaussian_filter

            spacing = abs(float(data["lat"][0] - data["lat"][1]))
            sigma = (0, 0, smooth_deg / spacing, smooth_deg / spacing)
            mode = ("nearest", "nearest", "nearest", "wrap")
            self.u = gaussian_filter(self.u, sigma, mode=mode)
            self.v = gaussian_filter(self.v, sigma, mode=mode)
        self.lat, self.lon, self.times = data["lat"], data["lon"], data["times"]
        self.day = str(data["day"])
        self.u10 = data.get("u10")
        self.v10 = data.get("v10")

    def surface_speed(self, t, width=360):
        """The wind speed 10 m above the ground (m/s) at time `t` (s from the day's 00 UTC),
        the components linear in time, on an equirectangular grid of `width` x `width` / 2
        cells (rows from the north, columns from 180 W; cell centres), or None when the
        surface wind was not downloaded."""
        if self.u10 is None:
            return None
        k = int(np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2))
        w = float(np.clip((t - self.times[k]) / (self.times[k + 1] - self.times[k]), 0, 1))
        u = (1 - w) * self.u10[k] + w * self.u10[k + 1]
        v = (1 - w) * self.v10[k] + w * self.v10[k + 1]
        height = width // 2
        lat = 90.0 - (np.arange(height) + 0.5) * 180.0 / height
        lon = -180.0 + (np.arange(width) + 0.5) * 360.0 / width
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        uu = self._bilinear(u[None], la.reshape(-1), lo.reshape(-1))[0]
        vv = self._bilinear(v[None], la.reshape(-1), lo.reshape(-1))[0]
        return np.hypot(uu, vv).reshape(height, width).astype(np.float32)

    def _bilinear(self, field, lat, lon):
        """field (L, nlat, nlon) at points: (L, N)."""
        nlat, nlon = field.shape[-2:]
        y = (self.lat[0] - lat) / (self.lat[0] - self.lat[-1]) * (nlat - 1)
        x = ((lon - self.lon[0]) % 360.0) / 360.0 * nlon
        y0 = np.clip(np.floor(y).astype(np.int64), 0, nlat - 2)
        x0 = np.floor(x).astype(np.int64) % nlon
        x1 = (x0 + 1) % nlon
        fy, fx = np.clip(y - y0, 0, 1), x - np.floor(x)
        return ((field[:, y0, x0] * (1 - fx) + field[:, y0, x1] * fx) * (1 - fy)
                + (field[:, y0 + 1, x0] * (1 - fx) + field[:, y0 + 1, x1] * fx) * fy)  # fmt: skip

    def at(self, lat, lon, height, t):
        """(u, v) at arrays of latitudes, longitudes (deg), heights (m) and times (s)."""
        lat, lon, height, t = (np.asarray(a, np.float64) for a in (lat, lon, height, t))
        lat, lon, height, t = np.broadcast_arrays(lat, lon, height, t)
        shape = lat.shape
        lat, lon, height, t = (a.reshape(-1) for a in (lat, lon, height, t))
        k = np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2)
        w = np.clip((t - self.times[k]) / (self.times[k + 1] - self.times[k]), 0, 1)
        out_u = np.zeros(len(lat))
        out_v = np.zeros(len(lat))
        for kk in np.unique(k):
            sel = k == kk
            for side, weight in ((kk, 1 - w[sel]), (kk + 1, w[sel])):
                z = self._bilinear(self.z[side], lat[sel], lon[sel])  # (L, n), rising with L
                u = self._bilinear(self.u[side], lat[sel], lon[sel])
                v = self._bilinear(self.v[side], lat[sel], lon[sel])
                h = np.clip(height[sel], z[0], z[-1])
                j = np.clip((z < h[None, :]).sum(axis=0) - 1, 0, len(z) - 2)
                n = np.arange(len(h))
                f = np.clip((h - z[j, n]) / np.maximum(z[j + 1, n] - z[j, n], 1.0), 0, 1)
                out_u[sel] += weight * (u[j, n] * (1 - f) + u[j + 1, n] * f)
                out_v[sel] += weight * (v[j, n] * (1 - f) + v[j + 1, n] * f)
        return out_u.reshape(shape), out_v.reshape(shape)


def steering_height(top, thick):
    """The height (m) whose wind carries a cloud of top `top` and geometric thickness `thick`:
    400 m below its top, or half its thickness if thinner."""
    return np.maximum(top - np.minimum(400.0, 0.5 * thick), 0.0)


def trace_back(winds, lat, lon, t_to, t_from, height_of, steps_h=3.0):
    """Where the air at (lat, lon) at time `t_to` (s) was at `t_from` (s, arrays): integrated
    backwards with the midpoint rule in steps of at most `steps_h` hours, the height of each
    point from `height_of(lat, lon)` (m, the steering height there)."""
    lat = np.asarray(lat, np.float64).copy()
    lon = np.asarray(lon, np.float64).copy()
    dt_total = np.asarray(t_from, np.float64) - np.asarray(t_to, np.float64)  # negative: back
    n = max(1, int(math.ceil(np.abs(dt_total).max() / (steps_h * 3600.0))))
    dt = dt_total / n
    t = np.asarray(t_to, np.float64) + np.zeros_like(lat)
    r = 6.371e6
    for _ in range(n):
        u, v = winds.at(lat, lon, height_of(lat, lon), t)
        lat_m = lat + np.degrees(0.5 * dt * v / r)
        lon_m = lon + np.degrees(0.5 * dt * u / (r * np.cos(np.radians(lat))))
        u, v = winds.at(lat_m, lon_m, height_of(lat_m, lon_m), t + 0.5 * dt)
        lat = np.clip(lat + np.degrees(dt * v / r), -89.9, 89.9)
        lon = (lon + np.degrees(dt * u / (r * np.cos(np.radians(lat_m)))) + 180.0) % 360.0 - 180.0
        t = t + dt
    return lat, lon


__all__ = ["ATTRIBUTION", "LEVELS", "Winds", "analysis_times", "download", "prepare",
           "steering_height", "trace_back"]
