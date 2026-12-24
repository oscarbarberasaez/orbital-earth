"""The sources of the Moon's product, read (rasterio and imagecodecs are needed here
alone), and `build_moon`, which makes the product from a folder of them:

- relief: SLDEM2015 (LOLA and Kaguya's Terrain Camera, 256 texels/deg, 60 S - 60 N; Barker et al.
  2016) and, beyond, LOLA's polar grids at 120 m (LDEM_60N_120M, LDEM_60S_120M);
- reflectance: LROC WAC's empirically normalised mosaics (WAC_EMP: the radiance factor at
  incidence 30, emission 0 and phase 30 deg, the relief's shading taken out): 643 nm at 304
  texels/deg (or at 64 where those are missing) and 415 and 566 nm at 64 for the colour.

All are public domain (NASA PDS). The arrays decoded from them are kept in <raw>/decoded."""

import os
from pathlib import Path

import numpy as np

from .frames import MOON_RADIUS
from .photometry import CHANNELS

SLDEM = "SLDEM2015_256_60S_60N_000_360.JP2"
IMBRIUM = "https://imbrium.mit.edu/DATA/"
LROC = ("https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/MDR/WAC_EMP/")
QUARTERS = [f"{ns}{lon}" for ns in "NS" for lon in ("0450", "1350", "2250", "3150")]


def files():
    """{file: its address}: what to download."""
    out = {SLDEM: IMBRIUM + "SLDEM2015/GLOBAL/JP2/" + SLDEM}
    for ns in "NS":
        out[f"LDEM_60{ns}_120M.JP2"] = IMBRIUM + f"LOLA_GDR/POLAR/JP2/LDEM_60{ns}_120M.JP2"
    for band, ppd in ((643, "304P"), (643, "064P"), (415, "064P"), (566, "064P")):
        for q in QUARTERS:
            out[f"WAC_EMP_{band}NM_E300{q}_{ppd}.IMG"] = None
    for ns in "NS":
        out[f"WAC_EMP_643NM_P900{ns}0000_304P.IMG"] = None
        for band in (415, 566, 643):
            out[f"WAC_EMP_{band}NM_P900{ns}0000_152P.IMG"] = None
    return {name: url or LROC + name for name, url in out.items()}


def decoded(raw, name, workers=16, log=print):
    """A JPEG2000 source as an array on disk. Decoded whole: OpenJPEG reads the file again for
    every window of it (the relief takes ~20 GB of memory for some minutes, once)."""
    raw = Path(raw)
    target = raw / "decoded" / (name + ".npy")
    if not target.exists():
        import imagecodecs

        target.parent.mkdir(parents=True, exist_ok=True)
        log(f"decoding {name}")
        a = imagecodecs.jpeg2k_decode((raw / name).read_bytes(), numthreads=workers)
        part = target.with_suffix(".part")
        with open(part, "wb") as f:
            np.save(f, a)
        os.replace(part, target)
    return np.load(target, mmap_mode="r")


def halved(a):
    """The mean of every 2 x 2 texels (NaN left out), in strips."""
    h, w = a.shape[0] // 2, a.shape[1] // 2
    out = np.empty((h, w), np.float32)
    for r in range(0, h, 1024):
        n = min(1024, h - r)
        x = np.asarray(a[2 * r : 2 * (r + n), : 2 * w], np.float32).reshape(n, 2, w, 2)
        if np.isnan(x).any():
            good = ~np.isnan(x)
            with np.errstate(invalid="ignore"):
                out[r : r + n] = np.where(good, x, 0).sum((1, 3)) / good.sum((1, 3))
        else:
            out[r : r + n] = x.mean((1, 3))
    return out


def bilinear(a, row, col, wrap=False):
    """`a` at fractional texel centres; `wrap`: around in columns."""
    import cv2

    r0, r1 = int(np.floor(np.nanmin(row))) - 1, int(np.ceil(np.nanmax(row))) + 2
    r0, r1 = min(max(r0, 0), a.shape[0] - 2), min(max(r1, 2), a.shape[0])
    if wrap:
        # (a block spans a third of the turn at most, so it can be brought to one piece)
        middle = col[col.shape[0] // 2, col.shape[1] // 2]
        width = a.shape[1]
        col = (col - middle + width / 2) % width - width / 2 + middle
        c0, c1 = int(np.floor(col.min())) - 1, int(np.ceil(col.max())) + 2
        if c1 - c0 >= 32767:  # cv2.remap's limit
            row = np.broadcast_to(row, col.shape)
            # the rows over the pole, that are half a turn away, apart; then in two halves
            here = (col == col[len(col) // 2]).all(1)
            if not here.all():
                out = np.empty(col.shape, np.float32)
                for s in (here, ~here):
                    out[s] = bilinear(a, row[s], col[s], wrap)
                return out
            half = col.shape[1] // 2
            return np.concatenate([bilinear(a, row[:, s], col[:, s], wrap)
                                   for s in (slice(half), slice(half, None))], 1)  # fmt: skip
        if c1 - c0 < width:
            part = np.asarray(a[r0:r1].take(np.arange(c0, c1), axis=1, mode="wrap")
                              if c0 < 0 or c1 > width else a[r0:r1, c0:c1])  # fmt: skip
        else:
            part = a[r0:r1].take(np.arange(c0, c1), axis=1, mode="wrap")
    else:
        c0, c1 = max(int(col.min()) - 1, 0), min(int(col.max()) + 3, a.shape[1])
        part = np.asarray(a[r0:r1, c0:c1])
    if max(part.shape) >= 32767:
        raise ValueError(f"a piece of {part.shape} texels: too large for cv2.remap")
    part = np.ascontiguousarray(part, np.float32)
    return cv2.remap(part, np.float32(col - c0), np.float32(row - r0), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)  # fmt: skip


class Equirect:
    """A map from the latitude `north` down (`lon0`: its left edge) with its halvings."""

    def __init__(self, a, lon0, levels, scale=1.0, north=60.0):
        self.maps, self.lon0, self.scale, self.north = [a], lon0, scale, north
        for _ in range(levels - 1):
            self.maps.append(halved(self.maps[-1]))

    def __call__(self, lat, lon, level):
        a = self.maps[min(level, len(self.maps) - 1)]
        ppd = a.shape[1] / 360
        row, col = (self.north - lat) * ppd - 0.5, ((lon - self.lon0) % 360) * ppd - 0.5
        return self.scale * bilinear(a, row, col, wrap=True)


class Polar:
    """A polar stereographic map (the sphere's, true at the pole), 60 deg to the pole."""

    def __init__(self, a, metres, north, levels, scale=1.0):
        self.maps, self.metres, self.north, self.scale = [a], metres, north, scale
        for _ in range(levels - 1):
            self.maps.append(halved(self.maps[-1]))

    def __call__(self, lat, lon, level):
        a = self.maps[min(level, len(self.maps) - 1)]
        texel = self.metres * self.maps[0].shape[0] / a.shape[0]
        lat = lat if self.north else -lat
        r = 2 * MOON_RADIUS * np.tan(np.radians(90 - lat) / 2)
        lon = np.radians(lon)
        x, y = r * np.sin(lon), r * np.cos(lon)  # (0 deg down in the north, up in the south)
        col = a.shape[1] / 2 + x / texel - 0.5
        row = a.shape[0] / 2 + (y if self.north else -y) / texel - 0.5
        return self.scale * bilinear(a, row, col)


class Whole:
    """The maps of the middle and of the two caps as one, joined at 60 deg."""

    def __init__(self, middle, north, south):
        self.middle, self.north, self.south = middle, north, south

    def __call__(self, lat, lon, level=0):
        shape = np.shape(lat)
        lat, lon = np.atleast_2d(lat), np.atleast_2d(lon)
        out = np.empty(lat.shape, np.float32)
        caps = ((lat > 60, self.north), (lat < -60, self.south), (np.abs(lat) <= 60, self.middle))
        for where, part in caps:
            rows = np.nonzero(where.any(1))[0]
            if len(rows):  # (a block's rows are of one latitude)
                s = slice(rows[0], rows[-1] + 1)
                out[s] = np.where(where[s], part(lat[s], lon[s], level), out[s])
        return out.reshape(shape)


def _img(path):
    """A WAC_EMP image, its missing texels NaN, and its texel (m)."""
    import rasterio

    with rasterio.open(path) as d:
        a = d.read(1)
        texel = d.transform.a
    a[(a <= 0) | (a > 2)] = np.nan
    return a, texel


def filled(a):
    """`a` with its holes (NaN) filled from its halvings."""
    if not np.isnan(a).any():
        return a
    import cv2

    up = filled(halved(a)) if min(a.shape) > 4 else np.full((2, 2), np.nanmean(a), np.float32)
    up = cv2.resize(up, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.where(np.isnan(a), up, a)


def reflectance(raw, band, ppd, polar_ppd, levels, log=print):
    """The normalised factor of a band over the whole Moon."""
    raw = Path(raw)
    middle = None
    for q in QUARTERS:
        a, _ = _img(raw / f"WAC_EMP_{band}NM_E300{q}_{ppd:03d}P.IMG")
        h, w = a.shape
        if middle is None:  # (on disk: 8 GB at 304/deg)
            target = raw / "decoded" / f"WAC_EMP_{band}NM_{ppd:03d}P.f16"
            target.parent.mkdir(parents=True, exist_ok=True)
            middle = np.memmap(target, np.float16, "w+", shape=(2 * h, 4 * w))
        r = 0 if q[0] == "N" else h
        c = round((int(q[1:]) / 10 - 45) / 90) * w
        middle[r : r + h, c : c + w] = filled(a)
        log(f"{band} nm {q} at {ppd}/deg")
    caps = []
    for ns in "NS":
        a, texel = _img(raw / f"WAC_EMP_{band}NM_P900{ns}0000_{polar_ppd}P.IMG")
        caps.append(Polar(filled(a), texel, ns == "N", levels))
    return Whole(Equirect(middle, 0.0, levels), *caps)


def build_moon(raw, out, workers=8, log=print):
    """The product at `out` from the sources in `raw` (`files`)."""
    from .product import ROWS, Grid, build

    raw = Path(raw)
    levels = Grid(ROWS).levels
    log("relief")
    middle = Equirect(decoded(raw, SLDEM, log=log), -180.0, levels, 0.5)
    caps = [Polar(decoded(raw, f"LDEM_60{ns}_120M.JP2", log=log), 120.0, ns == "N",
                  levels, 0.5) for ns in "NS"]  # fmt: skip
    height = Whole(middle, *caps)
    fine = all((raw / f"WAC_EMP_643NM_E300{q}_304P.IMG").exists() for q in QUARTERS)
    log("reflectance")
    f643 = reflectance(raw, 643, *((304, 304) if fine else (64, 152)), levels, log)
    first = 0 if fine else 2  # (the coarse mosaic is already a level's texel)
    bands = [reflectance(raw, b, 64, 152, 1, log) for b in (415, 566, 643)]

    def colour(lat, lon):
        import cv2

        x = np.stack([b(lat, lon) for b in bands], -1)
        x = cv2.GaussianBlur(x / x[..., 2:], (0, 0), 1.0)
        return x @ CHANNELS.T

    log("blocks")
    build(out, height, lambda lat, lon, level: f643(lat, lon, max(level - first, 0)), colour,
          workers=workers, log=log,
          meta={"relief": "SLDEM2015 256/deg, LOLA 120 m beyond 60 deg",
                "reflectance": f"LROC WAC_EMP 643 nm, {304 if fine else 64}/deg",
                "colour": "LROC WAC_EMP 415, 566 and 643 nm, 64/deg"})  # fmt: skip
