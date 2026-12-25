"""The sources of Mars's product, read (rasterio and netCDF4 are needed here alone), and
`build_mars`, which makes the product from a folder of them:

- relief: the blend of HRSC's and MOLA's models at 200 m (Fergason et al. 2018), heights over the
  areoid (over the ellipsoid here: its distance to the areoid, up to some km over thousands, is
  left out);
- how bright: TES's albedo (Christensen et al. 2001; 8 texels/deg), carried to the radiance factor
  at 620 nm with the spectra of Erard and Calvin 1997 and Hubble's photographs, and on it the finer
  contrasts of HRSC's mosaic (Michael et al. 2025, 2 km) and of the Viking's (MDIM 2.1, 232 m, its
  shading taken out);
- its colour: the ratios of the channels by the brightness, of the same spectra, with HRSC's local
  ones; and the ice of the caps: the south's, HRSC's; the north's, where the Viking's colour mosaic
  (925 m) has it, as bright as OMEGA saw it (Langevin et al. 2005);
- the dust in the air: Montabone et al. 2015, Mars years 24 to 36;
- the clouds of water ice: MARCI's daily maps of that year (Wolff et al. 2019; MSSS);
- the frost of CO2: how likely it is by season (Diniega et al. 2025; ASU).

The maps' latitudes are planetocentric; the product's rows are even in the latitude over the
sphere the ellipsoid is stretched to (frames.STRETCH)."""

from pathlib import Path

import numpy as np

from ..moon.sources import Equirect, bilinear
from .frames import MARS_RADIUS, POLAR_RADIUS, season

USGS = "https://planetarymaps.usgs.gov/mosaic/"
DLR = "https://hrscteam.dlr.de/public/data/global_mosaic/extra/"
ASU = "http://ms-mars.mars.asu.edu/TES_Lambert_Albedo_numeric"
# (the LMD's server is not always up: the Internet Archive's copy)
LMD = "https://web.archive.org/web/2026id_/https://www-mars.lmd.jussieu.fr/mars/dust_climatology/"
FILES = {
    "dem200.tif": USGS + "Mars/HRSC_MOLA_Blend/Mars_HRSC_MOLA_BlendDEM_Global_200mp_v2.tif",
    "mdim232.tif": USGS + "Mars_Viking_MDIM21_Mosaic_global_232m.tif",
    "00-nd-eqc.tif": DLR + "00-nd-eqc.tif", "01-re-eqc.tif": DLR + "01-re-eqc.tif",
    "02-gr-eqc.tif": DLR + "02-gr-eqc.tif", "03-bl-eqc.tif": DLR + "03-bl-eqc.tif",
    "viking925.tif": USGS + "Mars_Viking_ClrMosaic_global_925m.tif",
    "tes_albedo.vic": ASU + "?SERVICE=WMS&REQUEST=GetMap&FORMAT=image/vicar&WIDTH=2880&HEIGHT=1440"
    "&SRS=JMARS:4&BBOX=-180,-90,180,90&STYLES=&VERSION=1.1.1&LAYERS=TES_Lambert_Albedo_numeric",
}  # fmt: skip
# the Mars years with maps of the dust, and the version of each one's (33: the typical year)
YEARS = {24: 0, 25: 0, 26: 0, 27: 0, 28: 0, 29: 0, 30: 0, 31: 0, 32: 0, 33: 1, 34: 5, 35: 5, 36: 5}

MSSS = "https://asimov.msss.com/mro_marci_iceclouds/docs/cld_daily/my33/"
FROST = "thermal_co2_frost_probability_ls_{}-{}_v2"


def _year(y):
    return f"dust/dust_my{y}.nc"


def files():
    """{a file of the raw folder: its address}, all."""
    out = dict(FILES)
    out |= {_year(y): f"{LMD}dataset_v2/dustscenario_MY{y}_v2-{v}.nc" for y, v in YEARS.items()}
    for _, days in cloud_days():
        out |= {f"clouds/{f}": MSSS + f for f in days}
    for a in range(0, 360, 10):
        name = FROST.format(a, a + 10)
        out[f"frost/frost_{a:03d}.vic"] = (
            f"http://ms-mars.mars.asu.edu/{name}?SERVICE=WMS&REQUEST=GetMap&FORMAT=image/vicar"
            "&WIDTH=2880&HEIGHT=1440&SRS=JMARS:4&BBOX=-180,-90,180,90&STYLES=&VERSION=1.1.1"
            f"&LAYERS={name}")  # fmt: skip
    return out


STEP = 1.0  # m, of the heights
BASE = 0.77  # the albedo kept over the red factor (the ice's within its codes)
COLOUR_ROWS = 2048
# the red factor at (30, 0, 30) deg by TES's albedo, and the green and blue over it: the spectra's,
# their levels and slopes corrected with Hubble's visits from 1997 to 2007 (docs/mars.md)
RED, GREEN, BLUE = (0.0485, 0.637), (0.655, -0.602), (0.391, -0.821)
# of clouds: the days a map, and in texels a swath's soft edge and what is wide
DAYS, SOFT, WIDE = 7, 12.0, 24.0
# (from the ground's ice, 2 deg; half the side of the map about a pole)
CAP, AROUND = 16.0, 448
# its days from 19 June 2015 without a map (from, to)
NONE = ((11, 12), (42, 43), (70, 74), (102, 104), (133, 135), (137, 141), (221, 230), (309,
         312), (489, 492), (535, 562), (662, 665))  # fmt: skip
ICE_SCALE = 1.07  # the ice's factor over HRSC's
# the north's lasting ice, at (30, 0, 30) deg: Lambert albedos of 0.50 (OMEGA's at 1.085 um:
# Langevin et al. 2005, Science 307, 1581), 0.38 and 0.29 (from HRSC's contrast between the ice
# and its troughs)
NORTH_ICE = np.array([0.46, 0.35, 0.267], np.float32)
# where the Viking's colour has a place of the finer mosaic, about the north pole (deg from it,
# along 0 E and 90 E): it is some 9 km off
VIKING = (1.0002, -0.0017, 0.0973), (-0.0065, 0.9924, -0.1001)


def _raw(path):
    """An uncompressed GeoTIFF as an array on disk (what is written to it stays in memory)."""
    import rasterio

    with rasterio.open(path) as d:
        first, last = (int(d.get_tag_item(f"BLOCK_OFFSET_0_{n}", "TIFF", bidx=1))
                       for n in (0, d.height - 1))  # fmt: skip
        kind, shape = np.dtype(d.dtypes[0]), d.shape
    if last - first != (shape[0] - 1) * shape[1] * kind.itemsize:
        raise ValueError(f"{path}: its rows are not one after another")
    return np.memmap(path, kind, "c", offset=first, shape=shape)


def closed(a, hole=-32768):
    """The map with its last column, the antimeridian's, closed where it has no data (USGS's
    relief of 200 m, in most of its rows): between its neighbours."""
    last = np.array(a[:, -1])
    if (last == hole).any():
        between = (a[:, -2].astype(np.float64) + a[:, 0]) / 2
        a[:, -1] = np.where(last == hole, between, last)
    return a


def _blur(x, sigma):
    import cv2

    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def _strips(rows, size, margin):
    """(first, last, first with its margin, last with it) over the rows."""
    for r in range(0, rows, size):
        n = min(rows, r + size)
        yield r, n, max(0, r - margin), min(rows, n + margin)


def fine_texture(raw, log=print, sigma=9.0, window=110.0):
    """The logarithm of the Viking's mosaic without what is wider than HRSC's texel (`sigma`, in
    its texels) and without the relief's shading, in 1/200 (int8, on disk). The shading: the
    regression, over `window` texels (its images' Sun changes from one to the next), on the
    slopes of the relief to the east and to the north."""
    import cv2

    target = Path(raw) / "decoded" / "mdim_texture.i8"
    source = _raw(Path(raw) / "mdim232.tif")
    if target.exists():
        return np.memmap(target, np.int8, "r", shape=source.shape)
    dem = closed(_raw(Path(raw) / "dem200.tif"))
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    out = np.memmap(part, np.int8, "w+", shape=source.shape)
    h, w = source.shape
    ppd = w / 360
    before = after = 0.0

    def one(strip):
        r, n, r0, n0 = strip
        img = np.float32(source[r0:n0])
        hole = img < 1
        img[hole] = 128.0
        x = np.log(img + 8)
        x -= _blur(x, sigma)
        lat = 90 - (np.arange(r0, n0) + 0.5) / ppd
        scale = dem.shape[1] / w
        # (in halves: cv2.remap takes 32767 texels a side)
        rows = ((90 - lat) * dem.shape[0] / 180 - 0.5)[:, None]
        z = np.empty_like(x)
        for c in range(0, w, w // 5):
            cols = (np.arange(c, min(c + w // 5, w)) + 0.5) * scale - 0.5
            z[:, c : c + len(cols)] = bilinear(dem, np.repeat(rows, len(cols), 1),
                                               np.repeat(cols[None], len(rows), 0))  # fmt: skip
        z -= _blur(z, 4 * sigma)
        zx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / np.maximum(
            np.cos(np.radians(lat)), 0.05)[:, None]  # fmt: skip
        zy = np.gradient(z, axis=0)
        zx, zy = (np.float32(g - _blur(np.float32(g), sigma)) for g in (zx, zy))
        small = lambda a: cv2.resize(a, None, fx=1 / 16, fy=1 / 16,  # noqa: E731
                                     interpolation=cv2.INTER_AREA)  # fmt: skip
        mean = lambda a: _blur(small(a), window / 16)  # noqa: E731
        xx, yy, xy = mean(zx * zx) + 0.5, mean(zy * zy) + 0.5, mean(zx * zy)
        ax, ay = mean(zx * x), mean(zy * x)
        det = xx * yy - xy * xy
        kx, ky = (ax * yy - ay * xy) / det, (ay * xx - ax * xy) / det
        kx, ky = (cv2.resize(k, (w, n0 - r0), interpolation=cv2.INTER_LINEAR) for k in (kx, ky))
        left = x - kx * zx - ky * zy
        left[hole] = 0
        s = slice(r - r0, n - r0)
        out[r:n] = np.rint(np.clip(200 * left[s], -127, 127))
        return float(np.var(x[s])), float(np.var(left[s]))

    margin = int(4 * window)
    strips = list(_strips(h, 3072, margin))
    for i, strip in enumerate(strips):
        a, b = one(strip)
        before, after = before + a / len(strips), after + b / len(strips)
        log(f"texture {i + 1}/{len(strips)}")
    log(f"the Viking's contrast (rms): {before**0.5:.3f}, {after**0.5:.3f} without the shading")
    out.flush()
    out = None  # (closed: Windows does not move an open file)
    part.replace(target)
    return np.memmap(target, np.int8, "r", shape=source.shape)


def _tes(raw):
    """TES's albedo (1440 x 2880, 90 N, 180 W first)."""
    data = (Path(raw) / "tes_albedo.vic").read_bytes()
    a = np.frombuffer(data[11520 : 11520 + 4 * 1440 * 2880], "<f4").reshape(1440, 2880)
    return np.roll(a, 1440, 1)


def surface(raw, log=print):
    """(5334, 10668, 3) float32: the ground's factor at (30, 0, 30) deg in the camera's channels,
    from 90 N and 180 W, a texel of 2 km."""
    import cv2
    import rasterio

    bands = []
    for name in ("01-re", "02-gr", "03-bl"):
        with rasterio.open(Path(raw) / f"{name}-eqc.tif") as d:
            a = d.read(1)
        a[a < 0] = np.nan
        a = np.where(np.isnan(a), np.nanmedian(a), a)
        bands.append(cv2.resize(a, (10668, 5334), interpolation=cv2.INTER_AREA))
    red, green, blue = bands
    ppd = 10668 / 360
    tes = cv2.resize(_tes(raw), (10668, 5334), interpolation=cv2.INTER_CUBIC)
    # TES's level; finer than ~0.7 deg, HRSC's contrasts (at a scale of 1 - 4 deg one follows the
    # other with a slope of 1: docs/mars.md)
    wide = 0.5 * ppd
    detail = lambda a: np.log(a) - _blur(np.log(a), wide)  # noqa: E731
    albedo = np.clip(_blur(tes, wide) * np.exp(np.clip(detail(red), -0.7, 0.7)), 0.05, 0.36)
    out = np.empty((*albedo.shape, 3), np.float32)
    out[..., 0] = RED[0] + RED[1] * albedo
    for k, (band, (a, b)) in enumerate(((green, GREEN), (blue, BLUE)), 1):
        local = detail(band) - detail(red)
        out[..., k] = out[..., 0] * (a + b * albedo) * np.exp(np.clip(local, -0.3, 0.3))
    # the caps' ice: what is not red there
    # (nearer the equator the mosaic has frosts and clouds of its days)
    lat = 90 - (np.arange(5334) + 0.5)[:, None] / ppd
    x = np.clip((_blur(blue, 1.0) - 0.115) / 0.075, 0, 1)
    x = x * np.clip((-lat - 66) / 4, 0, 1)
    x = (x * x * (3 - 2 * x))[..., None]
    ice = np.clip(ICE_SCALE * np.stack([0.5 * red + 0.5 * green, 0.7 * green + 0.3 * red * 0.8,
                                        blue], -1), 0.05, 0.8)  # fmt: skip
    log(f"ice over {100 * float((x[..., 0] * np.cos(np.radians(lat))).mean() * np.pi / 2):.1f} %")
    out = np.float32((1 - x) * out + x * ice)
    # the north's, that HRSC saw through a haze: its shapes are the Viking's
    north = _north_ice(raw)[..., None]
    out[: len(north)] += north * (NORTH_ICE - out[: len(north)])
    return out


def _north_ice(raw):
    """(593, 10668) float32: the share of the ground under the north's lasting ice, from 90 N to 70
    N, of the Viking's colour mosaic (its violet), put on the finer one's places (`VIKING`)."""
    import cv2
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(Path(raw) / "viking925.tif") as d:
        rows = round(d.height * 24 / 180)
        a = d.read(3, window=((0, rows), (0, d.width)), out_shape=(711, 10668),
                   resampling=Resampling.average)  # fmt: skip
    a = np.pad(np.float32(a), ((0, 0), (2, 2)), "wrap")
    r = (np.arange(593)[:, None] + 0.5) * 180 / 5334
    lon = np.radians((np.arange(10668) + 0.5) * 360 / 10668 - 180)
    (x, y), move = (r * np.cos(lon), r * np.sin(lon)), np.array(VIKING)
    x, y = (m[0] * x + m[1] * y + m[2] for m in move)
    col = (np.degrees(np.arctan2(y, x)) + 180) * 10668 / 360 + 1.5
    a = cv2.remap(a, np.float32(col), np.float32(np.hypot(x, y) * 5334 / 180 - 0.5),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
    return np.clip((a - 85) / 135, 0, 1) * np.float32(np.clip((20 - r) / 2, 0, 1))


def _sols(path):
    """(the Ls (deg) of each sol, the maps (sols, 60, 120) from 90 N and 0 E, NaN where there is
    none): the absorption at 9.3 um at 610 Pa, of a year."""
    import netCDF4

    with netCDF4.Dataset(path) as d:
        ls = np.ma.filled(np.ma.masked_invalid(d["Ls"][:]), np.nan)
        maps = np.ma.filled(np.ma.asarray(d["cdod610"][:], np.float32), np.nan)
    maps = np.where(maps < 0, np.nan, maps)
    # (its columns' centres are at 180 W, 177 W, ...: moved half a texel to the product's)
    maps = np.roll(maps, 60, 2)
    return ls, 0.5 * (maps + np.roll(maps, -1, 2))


def dust_years(raw, out):
    """The product's dust_years.npy, the maps of the years that were measured: one every
    `YEARS_STEP` deg of season, the means of the sols about it; NaN where there is none."""
    from .atmosphere import YEARS_FROM, YEARS_STEP

    n = round(360 / YEARS_STEP)
    maps = np.full((n * len(YEARS), 60, 120), np.nan, np.float16)
    for y in YEARS:
        ls, sols = _sols(Path(raw) / _year(y))
        ls = np.where((ls > 350) & (np.arange(len(ls)) < 9), ls - 360, ls)
        first = n * y - round(YEARS_FROM / YEARS_STEP)
        for k in range(n):
            near = np.abs(ls - k * YEARS_STEP) <= YEARS_STEP / 2
            if near.any():
                maps[first + k] = sols[near].mean(0)
    np.save(Path(out) / "dust_years.npy", maps)


def dust(raw):
    """(the Ls (deg) of each sol, the maps (sols, 60, 120) from 90 N and 0 E): the absorption at
    9.3 um at 610 Pa, of every third sol."""
    ls, maps = _sols(Path(raw) / _year(33))
    n = len(ls) // 3
    return (np.float32(ls[: 3 * n].reshape(n, 3).mean(1)),
            np.float16(maps[: 3 * n].reshape(n, 3, 60, 120).mean(1)))  # fmt: skip


def _fits(path):
    """The images of a FITS file (gzipped), {name: (array, its header)}, their gaps NaN."""
    import gzip

    data = gzip.decompress(Path(path).read_bytes())
    out, at = {}, 0
    while at < len(data):
        head = {}
        while "END" not in head:
            for k in range(at, at + 2880, 80):
                card = data[k : k + 80].decode("ascii", "replace")
                head[card[:8].strip()] = card[10:].split("/")[0].strip().strip("' ")
            at += 2880
        shape = [int(head[f"NAXIS{n}"]) for n in range(int(head["NAXIS"]), 0, -1)]
        kind = {"8": ">u1", "16": ">i2", "32": ">i4", "-32": ">f4", "-64": ">f8"}[head["BITPIX"]]
        n = int(np.prod(shape)) if shape else 0
        if n:
            x = np.frombuffer(data, kind, n, at).reshape(shape)
            gap = x == int(head["BLANK"]) if "BLANK" in head else np.zeros(shape, bool)
            x = np.float32(x) * float(head.get("BSCALE", 1)) + float(head.get("BZERO", 0))
            out[head.get("EXTNAME", "")] = np.where(gap, np.nan, x), head
        at += -(-n * np.dtype(kind).itemsize // 2880) * 2880
    return out


def cloud_days():
    """[(the Ls, the files of the days about it, the nearest first)]: a map every 10 deg."""
    from datetime import datetime, timedelta, timezone

    first = datetime(2015, 6, 19, 12, tzinfo=timezone.utc)  # (Mars year 33)
    days = [first + timedelta(days=n) for n in range(687)
            if not any(a <= n < b for a, b in NONE)]  # fmt: skip
    days = [(season(d), d.strftime("cld_%Y_%j_%j.fits.gz")) for d in days]
    return [(c, [f for _, f in sorted((abs(ls - c), f) for ls, f in days)[:DAYS]])
            for c in range(5, 360, 10)]  # fmt: skip


def _day(path):
    """(the depth of the ice from 90 N and 0 E, where it is good, the ground's ice) of a daily
    map."""
    import cv2

    x = _fits(path)
    ice, cap, hour = (np.roll(x[n][0][::-1], 1440, 1) for n in ("TAUICE", "POLARCAP", "LTST"))
    cap = cap > 0
    good = np.isfinite(ice) & ~cap
    ice = np.float32(np.where(good, np.maximum(ice, 0), 0))
    # (lines of a texel or two are of the instrument)
    good &= ice - cv2.medianBlur(ice, 5) < 0.1
    # (where a swath goes over the one before, the hour jumps)
    seam = np.zeros(ice.shape, bool)
    with np.errstate(invalid="ignore"):
        seam[:, 1:] |= np.abs(np.diff(hour, axis=1)) > 0.2
        seam[1:] |= np.abs(np.diff(hour, axis=0)) > 0.2
    seam[:, 1438:1442] = True  # (its own first and last columns)
    return ice, good & ~seam, cap


def _cloud_map(days):
    """The depth of the clouds on a grid of 0.125 deg, and where a day saw them, from `_day` of
    each day, the best first."""
    import cv2

    # (a day's edge of the polar cap may be missing, and beside it the ground's ice reads as cloud)
    cap = np.uint8(2 * sum(np.uint8(c) for _, _, c in days) < len(days))
    clear = cv2.distanceTransform(cap, cv2.DIST_L2, 5) > CAP if not cap.all() else cap > 0
    days = [(ice, good & clear) for ice, good, _ in days]
    many = np.float32(sum(good for _, good in days))
    mean = _blur(np.float32(sum(ice * good for ice, good in days)), WIDE)
    mean /= np.maximum(_blur(many, WIDE), 1e-3)
    depth, left = np.zeros(many.shape, np.float32), np.ones(many.shape, np.float32)
    for ice, good in days:
        level = _blur(ice * good, WIDE) / np.maximum(_blur(np.float32(good), WIDE), 1e-3)
        edge = cv2.distanceTransform(np.uint8(good), cv2.DIST_L2, 5)
        w = np.clip((edge - 1) / SOFT, 0, 1)
        w = left * w * w * (3 - 2 * w)
        depth += w * np.maximum(ice - level + mean, 0)
        left -= w
    # where no day saw (the ground's ice, the night): what is around it, less the farther
    seen = 1 - left
    far = _blur(depth, 3 * WIDE) / (_blur(seen, 3 * WIDE) + 0.05)
    depth += left * (_blur(depth, WIDE) + 0.05 * far) / (_blur(seen, WIDE) + 0.05)
    return depth, seen


def _polar(x, north):
    """A map from 90 N and 0 E of 0.125 deg about a pole: as far from it, the same deg a texel."""
    import cv2

    at = np.arange(2 * AROUND) - AROUND + 0.5
    row = np.hypot(at[:, None], at) - 0.5
    lon = np.degrees(np.arctan2(at[:, None], at)) % 360
    x = np.pad(np.float32(x), ((0, 0), (2, 2)), "wrap")
    return cv2.remap(x, np.float32(lon / 0.125 + 1.5), np.float32(row if north else 1439 - row),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # fmt: skip


def _from_polar(x, north, rows):
    """`_polar`'s inverse, of the map's `rows` nearest to the pole, the nearest first."""
    import cv2

    r, lon = np.arange(rows)[:, None] + 0.5, np.radians((np.arange(2880) + 0.5) * 0.125)
    at = [np.float32(r * f(lon) + AROUND - 0.5) for f in (np.cos, np.sin)]
    x = cv2.remap(x, *at, cv2.INTER_LINEAR)
    return x if north else x[::-1]


def clouds(raw, out, workers=4, log=print):
    """`out`/ice.npy (36, 1440, 2880) uint8, from 90 N and 0 E: the depth of the clouds of water
    ice in MARCI's daily maps, 4 (code / 255)^2, a day every 10 deg of Ls. Its orbits leave gaps
    between their swaths: the days next to it show through them, their edges soft. What is wider
    than some degrees is the mean of the days': a swath's own level changes across it. Poleward
    of 50 deg all of it is done about the pole, where a degree of longitude is nothing. What they
    have over the ground's ice, and within 2 deg of it, is not taken: neither where their own mask
    says so nor under the frost of `out`/frost.npy."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from .atmosphere import frost_cover

    def one(ls, files):
        paths = [Path(raw) / "clouds" / f for f in files]
        days = [_day(p) for p in paths if p.exists()]
        if not days:
            raise FileNotFoundError(f"{paths[0]}: no day of its map is there (mars-download)")
        frosty = cv2.resize(frost_cover(out, ls), (2880, 1440)) > 0.3
        days = [(ice, good, cap | frosty) for ice, good, cap in days]
        wide = [[np.pad(x, ((0, 0), (256, 256)), "wrap") for x in d] for d in days]
        depth, seen = (x[:, 256:-256].copy() for x in _cloud_map(wide))
        rows = 360  # (to 45 deg)
        w = np.clip((rows - np.arange(rows)[:, None]) / 80, 0, 1)
        w = np.float32(w * w * (3 - 2 * w))
        for north in (True, False):
            near = [(_polar(ice, north), _polar(good, north) > 0.99, _polar(cap, north) > 0.5)
                    for ice, good, cap in days]  # fmt: skip
            at, v = (slice(0, rows), w) if north else (slice(1440 - rows, 1440), w[::-1])
            for x, y in zip((depth, seen), _cloud_map(near), strict=True):
                x[at] += v * (_from_polar(y, north, rows) - x[at])
        return np.uint8(np.rint(255 * np.sqrt(np.clip(depth / 4, 0, 1)))), float(seen.mean())

    maps = np.lib.format.open_memmap(Path(out) / "ice.npy", "w+", np.uint8, (36, 1440, 2880))
    with ThreadPoolExecutor(min(workers, 4)) as pool:
        for i, (m, seen) in enumerate(pool.map(one, *zip(*cloud_days(), strict=True))):
            maps[i] = m
            log(f"clouds {i + 1}/36: {100 * seen:.0f} % seen")
    maps.flush()


def frost(raw, out):
    """`out`/frost.npy (36, 720, 1440) uint8, from 90 N and 0 E: how likely the ground is under
    frost of CO2, over 255, in each 10 deg of Ls."""
    maps = []
    for a in range(0, 360, 10):
        data = (Path(raw) / "frost" / f"frost_{a:03d}.vic").read_bytes()
        if len(data) != 11520 + 4 * 1440 * 2880:
            raise ValueError(f"frost_{a:03d}.vic: not whole, download it again")
        x = np.frombuffer(data[11520:], "<f4").reshape(1440, 2880)
        x = np.roll(np.where((x >= 0) & (x <= 1), x, 0), 1440, 1)
        maps.append(x.reshape(720, 2, 1440, 2).mean((1, 3)))
    np.save(Path(out) / "frost.npy", np.uint8(np.rint(255 * np.array(maps))))


def build_weather(raw, out, workers=8, log=print):
    """The clouds, the frost and the dates' dust of the product at `out`: added to one without."""
    dust_years(raw, out)
    frost(raw, out)
    clouds(raw, out, workers, log)


def planetocentric(lat):
    """The planetocentric latitude (deg) of a row of the product."""
    s = np.sign(lat)
    x = np.radians(np.minimum(np.abs(lat), 89.9999))
    return s * np.degrees(np.arctan(POLAR_RADIUS / MARS_RADIUS * np.tan(x)))


def build_mars(raw, out, workers=8, log=print):
    """The product at `out` from the sources in `raw` (`FILES`: docs/mars.md)."""
    from ..moon.product import ROWS, Grid, build
    from . import optics

    raw, out = Path(raw), Path(out)
    missing = [f for f in files() if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(f"{raw} has not {', '.join(missing[:3])}"
                                f"{' ...' if len(missing) > 3 else ''}: mars-download")  # fmt: skip
    levels = Grid(ROWS, MARS_RADIUS).levels
    log("texture")
    texture = Equirect(fine_texture(raw, log), -180.0, levels, 1 / 200, north=90.0)
    log("surface")
    ground = surface(raw, log)
    red = Equirect(np.ascontiguousarray(ground[..., 0]), -180.0, levels, north=90.0)
    log("relief")
    relief = Equirect(closed(_raw(raw / "dem200.tif")), -180.0, levels, north=90.0)

    def height(lat, lon, level):
        return relief(planetocentric(lat), lon, level)

    def albedo(lat, lon, level):
        at = planetocentric(lat)
        # (the map's 2 km are the third or fourth level's texel)
        return BASE * red(at, lon, max(level - 3, 0)) * np.exp(texture(at, lon, level))

    def colour(lat, lon):
        # (the texel's mean: 0.09 deg over the map's 0.034)
        soft = [_blur(np.ascontiguousarray(ground[..., k]), 1.2) for k in range(3)]
        x = [bilinear(a, (90 - planetocentric(lat)) * 5334 / 180 - 0.5,
                      ((lon + 180) % 360) * 10668 / 360 - 0.5) for a in soft]  # fmt: skip
        return np.stack(x, -1) / x[0][..., None] / BASE

    log("blocks")
    out.mkdir(parents=True, exist_ok=True)
    import cv2

    around = np.roll(cv2.resize(ground, (360, 180), interpolation=cv2.INTER_AREA), 180, 1)
    np.savez(out / "around.npz", cv2.GaussianBlur(around, (0, 0), 1.0))
    ls, maps = dust(raw)
    np.savez(out / "dust.npz", ls=ls, maps=maps)
    log("air")
    import warp as wp

    optics.field(out, "cuda" if wp.is_cuda_available() else "cpu")
    build_weather(raw, out, workers, log)
    build(out, height, albedo, colour, workers=workers, log=log, body="mars",
          radius=MARS_RADIUS, step=STEP, colour_rows=COLOUR_ROWS,
          meta={"maps": ["around", "dust"],
                "relief": "HRSC and MOLA blended, 200 m",
                "reflectance": "TES 8/deg, HRSC 2 km, Viking MDIM 2.1 232 m",
                "dust": "Montabone et al. 2015, Mars years 24 to 36 (CC BY-SA 3.0)"})  # fmt: skip
