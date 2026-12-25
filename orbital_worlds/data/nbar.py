"""The land's albedo from MODIS: the Nadir BRDF-Adjusted Reflectance of MCD43A4 (collection 6.1).

MCD43A4 is the reflectance each 463 m pixel would have seen from the nadir with the Sun at the
local solar noon of the product's day, modelled from the 16 days of Terra and Aqua MODIS
observations centred on it (the RossThick-LiSparse-R inversion of the MCD43 algorithm; Schaaf et
al. 2002; the C6/C6.1 definition of the solar angle, local noon of the central day: the MCD43
user guide of UMass Boston, pages of MCD43A4 and MCD43C4). Of it: bands 1, 4 and 3 (645, 555
and 469 nm: red, green, blue) and their mandatory quality (0: full inversion, 1: magnitude
inversion, both kept; 255: fill), scale 1e-4, fill 32767. It replaces the albedo that the
builder took from GIBS's enhanced true colour, which is biased over dark soils (orbital-earth-
runs publicacion-1218/brdf/informe.md, sec. 13.1); the renderer then gives it its angular shape
(orbital_worlds.brdf, anchored to the nadir at noon).

Source: Microsoft's Planetary Computer, collection `modis-43A4-061`, cloud-optimised GeoTIFFs
in the MODIS sinusoidal grid (tiles hHHvVV of 2400 x 2400 px), read without an account with
an anonymous SAS token. Each COG keeps overviews of 1200, 600 and 300 px (926 m, 1.85 km,
3.7 km; the reflectance's averaged over the valid pixels, the quality's by value): only the one
asked for is read, by HTTP ranges (the IFDs at the head of the file, then the overview's
tiles: ~0.2 GB for the globe at 600 px, ~0.8 GB at 1200 px).

    <root>/mcd43a4/<YYYY-MM-DD>/<px>/hHHvVV.npz   nbar int16 (3, px, px) red, green, blue;
                                                 qa uint8 (3, px, px)
    <root>/mcd43a4/<YYYY-MM-DD>/<px>/index.json   the product, its items and assets
    <root>/mcd43a4/<YYYY-MM-DD>/<px>/SHA256SUMS   the manifest of the folder (data.checksums)

`grid` resamples it onto a builder's latitude-longitude grid (EPSG:4326): an area mean of
s x s samples per texel when the texel is larger than the MODIS pixel, bilinear otherwise,
weighted by the validity; `albedo` makes the land's surface from it.
"""

import json
import math
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"
COLLECTION = "modis-43A4-061"
ATTRIBUTION = "NASA LP DAAC MODIS MCD43A4 v6.1 NBAR (Microsoft Planetary Computer)"
AGENT = "orbital-worlds/0.1"
BANDS = (1, 4, 3)  # red 645 nm, green 555 nm, blue 469 nm
WAVELENGTHS_NM = (645, 555, 469)
NBAR_ASSET = "Nadir_Reflectance_Band{}"
QA_ASSET = "BRDF_Albedo_Band_Mandatory_Quality_Band{}"
SCALE = 1e-4
FILL = 32767
QA_FILL = 255
QA_MAX = 1  # full (0) and magnitude (1) inversions
SIZES = (2400, 1200, 600, 300)
R_SPHERE = 6371007.181  # the MODIS sinusoidal grid's sphere (m)
TILE_M = 2 * math.pi * R_SPHERE / 36  # 1111950.52 m: a tile's side
TEXTURE_KM = 0.5
GAIN_KM = 50.0
TEXTURE_CLIP = (0.7, 1.4)
GAIN_CLIP = (0.25, 4.0)


def folder(root, day, size):
    return Path(root) / "mcd43a4" / str(day) / str(int(size))


def product_id(day):
    """The MCD43A4 product centred on `day` (ISO): AYYYYDDD, DDD its day of the year."""
    d = Date.fromisoformat(str(day))
    return f"A{d.year}{d.timetuple().tm_yday:03d}"


def pixel_km(size):
    return TILE_M / int(size) / 1000.0


def _post(url, body, timeout=120):
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return json.loads(r.read())


def items(day):
    """The STAC items (one per sinusoidal tile) of the product centred on `day`. The collection's
    `datetime` is the central day but a query on it was not honoured on 2026-12-18; its window
    starts 8 days before, and the ids name the product (MCD43A4.AYYYYDDD.hHHvVV...)."""
    start = Date.fromisoformat(str(day)) - timedelta(days=8)
    body = {"collections": [COLLECTION], "limit": 1000,
            "query": {"start_datetime": {"eq": f"{start.isoformat()}T00:00:00Z"}}}
    feats, page = [], _post(STAC, body)
    while True:
        feats += page["features"]
        nxt = [link for link in page.get("links", []) if link["rel"] == "next"]
        if not nxt:
            break
        page = _post(nxt[0]["href"], nxt[0].get("body", body))
    tag = f".{product_id(day)}."
    return sorted((f for f in feats if tag in f["id"]), key=lambda f: f["id"])


def tile_name(item_id):
    """hHHvVV of an item id."""
    part = next(p for p in item_id.split(".") if p.startswith("h") and "v" in p)
    return part[:6]


class _Token:
    def __init__(self):
        self.lock = threading.Lock()
        self.value = None
        self.refresh()

    def refresh(self):
        request = urllib.request.Request(TOKEN, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=60) as r:
            value = json.loads(r.read())["token"]
        with self.lock:
            self.value = value


def _range(url, token, start, length, retries=5):
    """`length` bytes of `url` from `start` (an HTTP range); retried, the token refreshed on a
    403 (it lasts about an hour)."""
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                f"{url}?{token.value}",
                headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=120) as r:
                data = r.read()
            if len(data) != length:
                raise OSError(f"{len(data)} bytes of {length}")
            return data
        except urllib.error.HTTPError as error:
            if error.code == 403:
                token.refresh()
            if attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


_TYPES = {1: "B", 2: "c", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 11: "f", 12: "d",
          16: "Q"}  # fmt: skip


class Cog:
    """A little-endian classic TIFF read by ranges: its IFDs (full image and overviews) and
    one image's deflate-compressed tiles (the layout of MCD43A4's COGs)."""

    def __init__(self, url, token, head=16384):
        self.url, self.token = url, token
        self.buf = _range(url, token, 0, head)
        if self.buf[:4] != b"II*\x00":
            raise ValueError(f"{url}: not a little-endian classic TIFF")

    def _bytes(self, start, length):
        end = start + length
        if end > len(self.buf):
            if end - len(self.buf) <= 1 << 20:  # the header area: extend the buffer
                more = max(end - len(self.buf), len(self.buf))
                self.buf += _range(self.url, self.token, len(self.buf), more)
            else:
                return _range(self.url, self.token, start, length)
        return self.buf[start:end]

    def ifds(self):
        out = []
        offset = struct.unpack("<I", self.buf[4:8])[0]
        while offset:
            n = struct.unpack("<H", self._bytes(offset, 2))[0]
            raw = self._bytes(offset + 2, 12 * n + 4)
            tags = {}
            for i in range(n):
                tag, kind, count = struct.unpack("<HHI", raw[12 * i: 12 * i + 8])
                fmt = _TYPES.get(kind)
                if fmt is None:
                    continue
                size = struct.calcsize("<" + fmt) * count
                value = raw[12 * i + 8: 12 * i + 12]
                data = value if size <= 4 else self._bytes(struct.unpack("<I", value)[0], size)
                tags[tag] = (data[:count] if kind == 2
                             else struct.unpack(f"<{count}{fmt}", data[:size]))  # fmt: skip
            out.append(tags)
            offset = struct.unpack("<I", raw[12 * n: 12 * n + 4])[0]
        return out

    def read(self, size, fill):
        """The image (or overview) `size` px wide, as a (size, size) array."""
        tags = next((t for t in self.ifds() if t[256][0] == size), None)
        if tags is None:
            raise ValueError(f"{self.url}: no image {size} px wide")
        if tags.get(259, (1,))[0] not in (8, 32946) or tags.get(317, (1,))[0] != 1:
            raise ValueError(f"{self.url}: not deflate without a predictor")
        if tags.get(277, (1,))[0] != 1:
            raise ValueError(f"{self.url}: more than one sample per pixel")
        bits, kind = tags[258][0], tags.get(339, (1,))[0]
        dtype = np.dtype({(16, 2): "<i2", (16, 1): "<u2", (8, 1): "u1", (8, 2): "i1"}[(bits,
                                                                                       kind)])
        width, height = tags[256][0], tags[257][0]
        tw, th = tags[322][0], tags[323][0]
        across, down = math.ceil(width / tw), math.ceil(height / th)
        offsets, counts = tags[324], tags[325]
        used = [(o, c) for o, c in zip(offsets, counts, strict=True) if c > 0]
        image = np.full((down * th, across * tw), fill, dtype)
        if used:
            first = min(o for o, _ in used)
            block = _range(self.url, self.token, first, max(o + c for o, c in used) - first)
            for k, (o, c) in enumerate(zip(offsets, counts, strict=True)):
                if c == 0:  # a sparse tile: all fill
                    continue
                tile = np.frombuffer(zlib.decompress(block[o - first: o - first + c]), dtype)
                r, q = divmod(k, across)
                image[r * th: (r + 1) * th, q * tw: (q + 1) * tw] = tile.reshape(th, tw)
        return image[:height, :width]


def _tile(item, size, token):
    nbar = np.stack([Cog(item["assets"][NBAR_ASSET.format(b)]["href"], token).read(size, FILL)
                     for b in BANDS])  # fmt: skip
    qa = np.stack([Cog(item["assets"][QA_ASSET.format(b)]["href"], token).read(size, QA_FILL)
                   for b in BANDS])  # fmt: skip
    return nbar.astype(np.int16), qa.astype(np.uint8)


def download(root, day, size=600, workers=16):
    """Fetch the product centred on `day` at the overview `size` px per tile (600: 1.85 km;
    1200: 926 m; 2400: the full 463 m) into <root>/mcd43a4/<day>/<size>/ (the tiles already
    there kept) and write its index and SHA256SUMS. Returns {"tiles", "new", "bytes"}."""
    from .checksums import write

    if int(size) not in SIZES:
        raise ValueError(f"size {size} not one of {SIZES}")
    out = folder(root, day, size)
    out.mkdir(parents=True, exist_ok=True)
    found = items(day)
    if not found:
        raise SystemExit(f"no MCD43A4 {product_id(day)} in {COLLECTION} (the product of a day "
                         f"is out ~9 days after it)")  # fmt: skip
    token = _Token()

    def one(item):
        path = out / f"{tile_name(item['id'])}.npz"
        if path.exists():
            return 0
        nbar, qa = _tile(item, int(size), token)
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, nbar=nbar, qa=qa)
        tmp.replace(path)
        return 1

    with ThreadPoolExecutor(workers) as pool:
        new = sum(pool.map(one, found))
    index = {"product": f"MCD43A4.{product_id(day)}.061", "collection": COLLECTION,
             "day": str(day), "px": int(size), "pixel_km": round(pixel_km(size), 4),
             "bands": list(BANDS), "wavelengths_nm": list(WAVELENGTHS_NM),
             "scale": SCALE, "fill": FILL, "qa_max": QA_MAX, "attribution": ATTRIBUTION,
             "items": {tile_name(f["id"]): f["id"] for f in found},
             "assets": {tile_name(f["id"]): {a: f["assets"][a]["href"]
                                             for b in BANDS
                                             for a in (NBAR_ASSET.format(b), QA_ASSET.format(b))}
                        for f in found}}  # fmt: skip
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8",
                                    newline="\n")  # fmt: skip
    write(out)
    total = sum(p.stat().st_size for p in out.glob("*.npz"))
    return {"tiles": len(found), "new": new, "bytes": total, "folder": str(out)}


def downloaded(root, day):
    """{px: folder} of the sizes of the product of `day` downloaded under `root`."""
    base = Path(root) / "mcd43a4" / str(day)
    return {int(p.name): p for p in sorted(base.glob("*")) if (p / "index.json").exists()}


def choose(found, texel_km):
    """The folder to resample onto texels of `texel_km`: the coarsest size whose pixel is no
    larger than the texel, else the finest downloaded; None when none is."""
    if not found:
        return None
    fine_enough = [s for s in found if pixel_km(s) <= texel_km * 1.0001]
    return found[min(fine_enough) if fine_enough else max(found)]


class _Tiles:
    """The downloaded tiles of one size, loaded on demand: reflectance (int16) and validity."""

    def __init__(self, path):
        self.path = Path(path)
        self.index = json.loads((self.path / "index.json").read_text(encoding="utf-8"))
        self.size = int(self.index["px"])
        self.cache = {}

    def get(self, h, v):
        key = (int(h), int(v))
        if key not in self.cache:
            path = self.path / f"h{key[0]:02d}v{key[1]:02d}.npz"
            if path.exists():
                with np.load(path) as z:
                    nbar, qa = z["nbar"], z["qa"]
                valid = (nbar != FILL).all(axis=0) & (qa <= QA_MAX).all(axis=0)
                self.cache[key] = (nbar, valid)
            else:
                self.cache[key] = None
        return self.cache[key]

    def sample(self, gx, gy):
        """Reflectance (n, 3) and validity (n,) at the global sinusoidal pixels (gx, gy)."""
        n = self.size
        values = np.zeros((gx.size, 3), np.float32)
        valid = np.zeros(gx.size, bool)
        inside = (gx >= 0) & (gx < 36 * n) & (gy >= 0) & (gy < 18 * n)
        th, tv = gx // n, gy // n
        key = np.where(inside, tv * 36 + th, -1)
        for k in np.unique(key[key >= 0]):
            tile = self.get(k % 36, k // 36)
            if tile is None:
                continue
            sel = np.flatnonzero(key == k)
            r, c = gy[sel] - (k // 36) * n, gx[sel] - (k % 36) * n
            values[sel] = tile[0][:, r, c].T * SCALE
            valid[sel] = tile[1][r, c]
        return values, valid


def grid(path, lat_max, lon_min, h, w, deg, band_rows=256):
    """The NBAR of the folder `path` (one size of a day) on the grid of `h` x `w` texels of
    `deg` degrees from (lat_max, lon_min), rows from the north: (h, w, 3) float32, NaN where
    less than half of the texel's support is valid."""
    tiles = _Tiles(path)
    n = tiles.size
    step = TILE_M / n  # m per sinusoidal pixel
    texel_km = deg * math.pi / 180 * R_SPHERE / 1000
    s = max(1, math.ceil(texel_km / pixel_km(n) - 1e-6))  # samples per texel and axis
    offsets = (np.arange(s) + 0.5) / s
    lon = np.radians(lon_min + (np.arange(w)[:, None] + offsets[None, :]).ravel() * deg)
    out = np.full((h, w, 3), np.nan, np.float32)
    for r0 in range(0, h, band_rows):
        r1 = min(h, r0 + band_rows)
        lat = np.radians(lat_max - (np.arange(r0, r1)[:, None] + offsets[None, :]).ravel() * deg)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        x = R_SPHERE * lo * np.cos(la)
        y = R_SPHERE * la
        fx = (x + 18 * TILE_M) / step - 0.5  # continuous pixel coordinates (centres integer)
        fy = (9 * TILE_M - y) / step - 0.5
        del la, lo, x, y
        if s > 1:  # an area mean of the s x s samples (each the nearest pixel)
            corners = [(np.rint(fx).astype(np.int64), np.rint(fy).astype(np.int64), 1.0)]
        else:  # bilinear between the four nearest pixels
            x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
            ax, ay = (fx - x0).astype(np.float32), (fy - y0).astype(np.float32)
            corners = [(x0, y0, (1 - ax) * (1 - ay)), (x0 + 1, y0, ax * (1 - ay)),
                       (x0, y0 + 1, (1 - ax) * ay), (x0 + 1, y0 + 1, ax * ay)]
        del fx, fy
        num = np.zeros((*corners[0][0].shape, 3), np.float32)
        den = np.zeros(corners[0][0].shape, np.float32)
        for gx, gy, wt in corners:
            values, valid = tiles.sample(gx.ravel(), gy.ravel())
            wv = (valid.reshape(gx.shape) * np.asarray(wt, np.float32)).astype(np.float32)
            num += values.reshape(*gx.shape, 3) * wv[..., None]
            den += wv
        rows = r1 - r0
        num = num.reshape(rows, s, w, s, 3).mean(axis=(1, 3))
        den = den.reshape(rows, s, w, s).mean(axis=(1, 3))
        out[r0:r1] = np.where((den >= 0.5)[..., None], num / np.maximum(den, 1e-6)[..., None],
                              np.nan)  # fmt: skip
    return out


def _local_gain(nbar, surface, valid, sigma_px):
    """The ratio NBAR / surface per channel around each texel, over the valid texels within
    ~`sigma_px` (a Gaussian, on a coarser grid of ~sigma/4 cells); the global median ratio
    where none is near."""
    h, w = valid.shape
    f = max(1, int(sigma_px // 4))
    size = (max(1, w // f), max(1, h // f))
    v = valid.astype(np.float32)
    n = np.where(valid[..., None], np.nan_to_num(nbar), 0).astype(np.float32)
    sv = (surface * v[..., None]).astype(np.float32)
    small = [cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (n, sv, v)]
    sig = max(0.5, sigma_px / f)
    n_s, s_s, v_s = (cv2.GaussianBlur(a, (0, 0), sig) for a in small)
    ratio = (np.nan_to_num(nbar[valid]) / np.maximum(surface[valid], 1e-3) if valid.any()
             else np.ones((1, 3), np.float32))  # fmt: skip
    fallback = np.median(ratio, axis=0).astype(np.float32)
    gain = np.where((v_s > 0.02)[..., None], n_s / np.maximum(s_s, 1e-5), fallback)
    gain = np.clip(gain, *GAIN_CLIP).astype(np.float32)
    return cv2.resize(gain, (w, h), interpolation=cv2.INTER_LINEAR), fallback


def albedo(surface, nbar, km_px, feather_px, texture_km=TEXTURE_KM, gain_km=GAIN_KM):
    """The land's surface reflectance from the NBAR `nbar` (h, w, 3; NaN where invalid) and the
    builder's surface `surface` (the clear-sky composite, the Blue Marble where it has none):
    where the NBAR is valid, NBAR x clip(surface / blur(surface, `texture_km`), 0.7, 1.4) (the
    level and colour of the NBAR, the texture below `texture_km` of the surface); in its gaps
    the surface times its local gain onto the NBAR (Gaussian over `gain_km`); the two joined
    over a `feather_px` Gaussian. `km_px`: the texel's size. Returns (albedo, stats)."""
    surface = surface.astype(np.float32)
    valid = np.isfinite(nbar).all(axis=-1)
    sigma = texture_km / km_px
    if sigma >= 0.3:
        base = cv2.GaussianBlur(surface, (0, 0), sigma)
        texture = np.clip(surface / np.maximum(base, 1e-4), *TEXTURE_CLIP)
        del base
    else:  # the texel is larger than the texture's scale: none to add
        texture = np.ones_like(surface)
    gain, fallback = _local_gain(nbar, surface, valid, gain_km / km_px)
    filled = surface * gain
    level = np.where(valid[..., None], np.nan_to_num(nbar), filled)
    keep = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    mix = cv2.GaussianBlur(keep, (0, 0), feather_px)[..., None] if feather_px > 0 else keep[
        ..., None]
    out = mix * level * texture + (1 - mix) * filled
    stats = {"gap_gain_median": [round(float(x), 4) for x in fallback]}
    return np.clip(out, 0, 1).astype(np.float32), stats
