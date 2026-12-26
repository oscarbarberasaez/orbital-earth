"""Regional cloud and surface patch from NASA GIBS VIIRS Corrected Reflectance.

The tiles over a box are assembled (EPSG:4326, tile-aligned), the GIBS true-colour
enhancement is undone (assumed: reflectance 0-1.1 scaled to 0-255, then the piecewise-linear
stretch 0 30 60 120 190 255 -> 0 110 160 210 240 255 of the Corrected Reflectance products) and
each pixel's own cloud reflectance is taken against its clear background: r = (R - Rb) / (1 -
Rb) per channel.

- Over water, Rb is a local background (the `background_percentile` of each block of `block`
  pixels, the minimum over 3 x 3 blocks, smoothed; the sun glint, smooth and wide, taken as
  background where the large-scale low percentile is in `glint_range`, the cloud retrieval
  sees no deck there and the satellite's geometry lets the sea glint: the sun glint angle of
  the pass drawn under `glint_tilt`, `seams.glint_tilt_grid`; each test a soft step, as a
  hard one drew polygons with straight edges across cloud decks), at most a hazy ocean
  (`ocean_background_max`), plus the shallow seas' excess over the deep ocean of the Blue
  Marble.
- Over land, Rb is the cloud-free surface pixel by pixel: the month's clear-sky VIIRS composite
  where enough days saw it, the Blue Marble Next Generation mapped onto the day's reflectance
  elsewhere; an excess over it with a saturated colour (season, geometry) stays surface, not
  cloud, and a grey excess is cloud (`land_cloud_weight`).
- The clear surface drawn: over land the composite or the Blue Marble (gain x its linear value
  + offset, one pair for the whole planet); over water a clear ocean's reflectance shaded like
  the Blue Marble's shallow seas. The Blue Marble's mappings onto the day are fitted on the
  pixels the day saw (no data, as the polar night or a gap, would pull them down).
- With the day's MODIS NBAR (data.nbar), the land drawn is its reflectance instead (nadir
  view, Sun at local noon: the renderer's BRDF gives it its angular shape), with the
  composite's texture below 500 m and, in its gaps, the composite scaled to it; Rb over land
  stays the composite's, in GIBS's own coding.
- Permanent ice: land the Blue Marble draws bright and grey that the month's clear composite
  also sees bright and grey (where enough days saw it; poleward of 60 deg the Blue Marble
  alone where they did not). The Blue Marble is of summer, but its patches of late snow are not
  ice in another year: the composite tells them apart. True colour cannot tell clouds from ice,
  so the ice gets no cloud of its own, and its surface is its own mapping of the Blue Marble
  onto the day (the land's single mapping stops short of the ice's white).
- Snow on high ground that neither the Blue Marble nor the month's composite saw (a recent
  snowfall on the Andes' volcanoes): land above `snow_elevation_m` with no cloud in the day's
  retrieval within `snow_clear_km` (its cloud mask tells snow from cloud with the 1.6 um band,
  true colour cannot). That bright excess is surface: the day's colour, no cloud of its own.
- Sea ice the day's MODIS (Terra) saw under a clear sky, grown by a few pixels over the water
  (its 4 km grid left a rim of ice as cloud): surface of the sea ice's reflectance on the day
  (a low percentile of the day over it, per hemisphere), with no cloud of its own (the Blue
  Marble draws it as water, and its white was taken for cloud). With the day's concentration
  from microwaves (`sea_ice_conc`, data.seaice), also the sea ice under the clouds: there the
  background and the surface are concentration x the ice's reflectance + the rest x the sea's,
  and only what is brighter than that is cloud.
- Optional: the seams between the day's passes filled from other VIIRS of the same day
  (`merge_tiles` with their TLEs), the ETOPO relief, and the VIIRS cloud retrievals (cirrus
  mask and veil optical depths, the texture of the optical thickness).

Writes own.png, surface.png, terrain.npy, cirrus.npy, veil_tau.npy, veil_halo_tau.npy, cot.npy,
tops.npy and patch.json (box, resolution, settings, sources) in `output`.
"""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .gibs import ATTRIBUTION, CLOUD_COT, CLOUD_TOP, COLORMAPS, tiles

STRETCH_IN = np.array([0, 30, 60, 120, 190, 255], np.float32)
STRETCH_OUT = np.array([0, 110, 160, 210, 240, 255], np.float32)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def luma(image):
    """The luminance (..., float32 for a float32 image) of an RGB image (..., 3): image @ LUMA
    as a weighted sum (NumPy's stacked matrix product took seconds on a large image)."""
    a, b, c = (np.float32(x) for x in LUMA)
    return image[..., 0] * a + image[..., 1] * b + image[..., 2] * c
DEFAULTS = {
    "block": 32, "background_percentile": 20.0, "glint_block": 256, "glint_range": (0.06, 0.35),
    "veil_halo_km": 25.0, "veil_halo_tau": 0.0, "seam_km": 60.0, "glint_max_cloud": 0.5,
    # the optical depth of the retrieval's high clouds without one (veil_optical_depth)
    "veil_thin_tau": 0.4,
    "glint_tilt": (14.0, 28.0), "glint_soft": 0.05, "strip_blend_tiles": 1,
    "own_chroma": 0.1, "ocean_background_max": 0.15, "ocean_reflectance": (0.002, 0.007, 0.022),
    # which excess over the land's background is cloud (land_cloud_weight): the saturation of
    # the excess itself (land_excess_chroma), or that of the day (land_saturation, earlier)
    "land_cloud_test": "excess", "land_excess_chroma": (0.3, 0.6),
    # a smooth grey offset of the land's background (land_haze): haze, dust, a darker background
    "land_haze_max": 0.03, "land_haze_km": 8.0, "land_haze_percentile": 10.0,
    "land_saturation": (0.08, 0.25),
    # water over a sea floor shallower than this (ETOPO's bathymetry, with `terrain`), grown by
    # `shallow_margin_km`: the `shallow_percentile` of its excess in blocks of `shallow_block_km`
    # is the sea floor's, not cloud (shallow_bottom_clouds), as far as the month's clear days
    # see it too, or up to `shallow_level_max` where they see nothing; 0: off
    "shallow_depth_m": 30.0, "shallow_block_km": 8.0, "shallow_margin_km": 1.0,
    "shallow_percentile": 90.0, "shallow_level_max": 0.1,
    # land surface = gain x the Blue Marble's linear value + offset: medians of the fits over
    # five regions on a VIIRS day (Red Sea, Arabia, India, Sahara, Baja California); with the
    # offset the Arabian sand comes to ~(0.46, 0.32, 0.21), as measured surface reflectances
    "land_gain": (0.595, 0.579, 0.584), "land_offset": (0.056, 0.065, 0.071),
    "composite_min_days": 3, "lake_dark": 0.0, "composite_feather": 4.0, "tile_px": 512,
    # inland water (off the relief's ocean): "water" (its glint; its colour the day's where the
    # day sees it clear, `lake_clear` the own reflectance that counts as cloud, else the
    # clear composite's, else the deep ocean's), or "land" (the rule until 2026-12-20: drawn
    # as land with the composite's colour, no glint)
    "inland_water": "water", "lake_clear": 0.02,
    # a lake's bright excess is cloud as far as it is grey: 1 up to this saturation, 0 from
    # the second (clouds over the boreal lakes ~0.10, 95 % under 0.26; the Dead Sea's
    # evaporation ponds and salt ~0.42, which the land's (0.3, 0.6) took half for cloud)
    "lake_excess_chroma": (0.2, 0.4),
    # shallow sea: the day's excess over the water's background is the bottom, not cloud, as
    # far as it is coloured (its saturation over `shallow_chroma`) where the relief's sea
    # floor is shallower than `shallow_depth` (m, full to the first, none from the second)
    "shallow_chroma": (0.25, 0.45), "shallow_depth": (30.0, 60.0),
    "scale_blocks": True,
    # permanent ice: land the Blue Marble draws bright and grey (linear luminance, saturation;
    # its Antarctic ice is bluish, ~0.15) that the month's composite also sees bright and grey;
    # without the composite's view, the Blue Marble alone poleward of `ice_lat`
    "ice": True, "ice_lat": 60.0, "ice_luminance": 0.5, "ice_saturation": 0.2,
    "ice_composite_luminance": 0.32, "ice_composite_saturation": 0.2, "ice_fallback_gain": 0.85,
    # snow on high ground the day's retrieval sees clear around (0 m: off)
    # (the texels whose own luminance passes `snow_excess`)
    "snow_elevation_m": 4000.0, "snow_clear_km": 10.0, "snow_excess": 0.03,
    # sea ice the day's MODIS saw (clear sky), grown by `sea_ice_grow_px` over the water: no
    # cloud of its own; its surface the `sea_ice_percentile` of the day over it per hemisphere,
    # or this reflectance where the day saw too little of it; with the microwaves' analysis, only
    # within `sea_ice_near_km` of ice in it (MODIS's false ice at cloudy coasts; 0: all of it)
    "sea_ice_near_km": 100.0,
    "sea_ice_reflectance": (0.62, 0.66, 0.72), "sea_ice_grow_px": 2, "sea_ice_percentile": 40.0,
    # cloud tops and geometric thicknesses from the day's retrieval (with `cloud_props`):
    # spread over the clouds, smoothed over `tops_smooth_km` weighted by their cover (no walls
    # where the top jumps), the global layer's maps `tops_downsample` times coarser
    "tops": True, "tops_smooth_km": 5.0, "tops_downsample": 4,
}  # fmt: skip


def lake_floor(values, ys, xs, shape, block, at=None, percentile=10.0, least=200):
    """The clear lakes' floor of reflectance (float32 (m, 3), at the m points `at` = (ys, xs)
    of the grid of `shape`, by default those of the samples): the `percentile` of `values`
    (n, 3, top of the atmosphere, at the points (ys, xs)) over the samples in each block of
    `block` x `block` pixels with at least `least` of them (else over all),
    smoothed over 3 x 3 blocks and bilinear between the blocks' centres. The darkest water of a
    region is taken as deep and clear: its excess over the deep ocean's reflectance is the air's
    path, which the renderer adds itself."""
    h, w = shape
    nbh, nbw = -(-h // block), -(-w // block)
    ids = (ys // block) * nbw + xs // block
    grid = np.full((nbh * nbw, 3), np.nan, np.float32)
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    ends = np.r_[starts[1:], sorted_ids.size]
    for a, b in zip(starts, ends, strict=True):
        if b - a >= least:
            grid[sorted_ids[a]] = np.percentile(values[order[a:b]], percentile, axis=0)
    fallback = np.percentile(values, percentile, axis=0).astype(np.float32)
    grid = np.where(np.isnan(grid), fallback, grid).reshape(nbh, nbw, 3)
    grid = cv2.blur(grid, (3, 3), borderType=cv2.BORDER_REPLICATE)
    if at is not None:
        ys, xs = at
    fy = np.clip((ys + 0.5) / block - 0.5, 0, nbh - 1)
    fx = np.clip((xs + 0.5) / block - 0.5, 0, nbw - 1)
    y0, x0 = np.minimum(fy.astype(np.int64), nbh - 1), np.minimum(fx.astype(np.int64), nbw - 1)
    y1, x1 = np.minimum(y0 + 1, nbh - 1), np.minimum(x0 + 1, nbw - 1)
    wy, wx = (fy - y0)[:, None], (fx - x0)[:, None]
    return ((1 - wy) * ((1 - wx) * grid[y0, x0] + wx * grid[y0, x1])
            + wy * ((1 - wx) * grid[y1, x0] + wx * grid[y1, x1])).astype(np.float32)  # fmt: skip


def land_haze(total, background, deg, o):
    """A smooth grey offset over the land's clear background: the `land_haze_percentile` of the
    day's excess luminance over it in blocks of ~`land_haze_km`, bilinear between the blocks'
    centres, within 0 and `land_haze_max`. The day's haze or dust, or a background a little
    darker than the day, lifts whole regions evenly, where a field of cumulus leaves clear gaps
    between its clouds: the offset takes the first and keeps the second (a deck brighter than the
    offset loses at most `land_haze_max`)."""
    h, w = total.shape[:2]
    n = max(2, int(round(o["land_haze_km"] / (deg * 111.2))))
    hb, wb = -(-h // n), -(-w // n)
    excess = luma(total - background)
    pad = np.pad(excess, ((0, hb * n - h), (0, wb * n - w)), mode="edge")
    low = np.percentile(pad.reshape(hb, n, wb, n), o["land_haze_percentile"], axis=(1, 3))
    low = np.clip(low, 0.0, o["land_haze_max"]).astype(np.float32)
    # block centres at (i + 0.5) n - 0.5 pixels: a resize to the padded size lines them up
    up = cv2.resize(low, (wb * n, hb * n), interpolation=cv2.INTER_LINEAR)
    return up[:h, :w]


def land_cloud_weight(total, own_land, o):
    """The share (0-1) of the excess over the land's clear background `own_land` = (R - Rb) /
    (1 - Rb) that is cloud, from the colour of what the day and the background disagree on:
    clouds are grey, a change of the surface (season, geometry) stays coloured.

    `land_cloud_test` "excess" (the default): the saturation of the excess itself, 1 up to
    `land_excess_chroma`[0] and 0 from [1]. A field of cumulus smaller than the pixel over sand
    adds grey to an orange pixel: the excess is grey, the day stays orange.
    "day_saturation" (the earlier test): the saturation of the day's colour, smoothed over its
    JPEG blocks, 1 up to `land_saturation`[0] and 0 from [1]; it took ~80 % of the reflectance
    of such fields away (a pixel 30 % covered over sand has a saturation ~0.3)."""
    test = o["land_cloud_test"]
    if test == "excess":
        c0, c1 = o["land_excess_chroma"]
        return np.clip((c1 - saturation(own_land)) / (c1 - c0), 0, 1)
    if test == "day_saturation":
        # the day smoothed over its JPEG blocks (their chroma noise inside white clouds read
        # as coloured terrain)
        sat = saturation(cv2.GaussianBlur(total, (0, 0), 3.0))
        s0, s1 = o["land_saturation"]
        return np.clip((s1 - sat) / (s1 - s0), 0, 1)
    raise ValueError(f"land_cloud_test: 'excess' or 'day_saturation', not {test!r}")


def reflectance(image):
    """GIBS true colour (uint8) -> reflectance (float32), undoing the assumed enhancement."""
    if image.dtype == np.uint8:  # a table of the 256 codes
        codes = np.arange(256, dtype=np.float32)
        table = (np.interp(codes, STRETCH_OUT, STRETCH_IN) / 255.0 * 1.1).astype(np.float32)
        return table[image]
    scaled = np.interp(image.astype(np.float32), STRETCH_OUT, STRETCH_IN)
    return scaled / 255.0 * 1.1


def channel_max(image):
    """The maximum over the channels of an RGB image (..., 3), elementwise (a reduction over
    the short last axis took a third of a second on a large image)."""
    return np.maximum(np.maximum(image[..., 0], image[..., 1]), image[..., 2])


def channel_min(image):
    """The minimum over the channels of an RGB image (..., 3), elementwise."""
    return np.minimum(np.minimum(image[..., 0], image[..., 1]), image[..., 2])


def saturation(image):
    """(max - min) / max of the channels, max at least 1e-3."""
    top = channel_max(image)
    return (top - channel_min(image)) / np.maximum(top, 1e-3)


def blur(image, sigma):
    """A Gaussian blur of `sigma` px; a wide one (sigma >= 10) on a grid 1 / (sigma // 3) as
    fine, resampled back (the same within ~1 % of the local range, many times faster)."""
    factor = int(sigma // 3) if sigma >= 10 else 1
    h, w = image.shape[:2]
    if factor <= 1 or min(h, w) < 4 * factor:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    small = cv2.resize(image, (max(1, w // factor), max(1, h // factor)),
                       interpolation=cv2.INTER_AREA)  # fmt: skip
    # the area average has blurred by ~factor / sqrt(12) already
    inner = math.sqrt(max(sigma * sigma - factor * factor / 12.0, 1.0)) / factor
    small = cv2.GaussianBlur(small, (0, 0), inner)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def srgb_decode(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


CODES = np.arange(256, dtype=np.float32)
DECODE = {  # uint8 code -> a quantity linear in the light, increasing
    "stretch": np.interp(CODES, STRETCH_OUT, STRETCH_IN).astype(np.float32),  # GIBS true colour
    "srgb": srgb_decode(CODES / 255.0),  # the Blue Marble
}


def fit(tile, size, coding="stretch"):
    """A 512-pixel tile at `size` pixels (a coarser patch for a large box): the area mean of
    the light, not of the codes (the stretch is concave), coded back; `coding` None for counts
    (nearest)."""
    if tile.shape[0] == size and tile.shape[1] == size:
        return tile
    if coding is None:
        return cv2.resize(tile, (size, size), interpolation=cv2.INTER_NEAREST)
    lut = DECODE[coding]
    light = cv2.resize(lut[tile], (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(np.interp(light, lut, CODES) + 0.5, 0, 255).astype(np.uint8)


READERS = 8  # threads reading and decoding tiles (OpenCV releases the GIL)


def _tiles(rows, cols, read, place):
    """Read the tiles (i, j) of rows x cols with `read(i, j)` in a pool of threads and hand
    each one that exists to `place(i, j, tile)`."""
    jobs = [(i, j) for i in range(len(rows)) for j in range(len(cols))]
    with ThreadPoolExecutor(READERS) as pool:
        for (i, j), tile in zip(jobs, pool.map(lambda ij: read(*ij), jobs), strict=True):
            if tile is not None:
                place(i, j, tile)


def strip_columns(strip, first, n, span):
    """Which of `n` tile columns (the first at index `first`, `span` deg each) come from the
    strip (folder, lon, side): those wholly east ("east") or west ("west") of the tile edge
    nearest `lon`."""
    if not strip:
        return np.zeros(n, bool)
    edge = round((float(strip[1]) + 180.0) / span)  # the tile edge nearest the seam
    index = (first + np.arange(n)) % round(360.0 / span)  # a box may run past +-180 deg
    return index >= edge if (strip[2] if len(strip) > 2 else "west") == "east" else index < edge


def assemble(folder, rows, cols, size=512, strip=None, first=0, span=1.0, coding="stretch"):
    """Tiles row_col.jpg of `folder` over rows x cols -> one RGB uint8 image, each tile at
    `size` pixels; `strip` (folder, lon, "east" or "west"): the tiles on that side of lon from
    another folder (another day's mosaic, `seams.day_seam`)."""
    image = np.zeros((len(rows) * size, len(cols) * size, 3), np.uint8)
    other = strip_columns(strip, first, len(cols), span)

    def read(i, j):
        source = Path(strip[0]) if other[j] else Path(folder)
        path = source / f"{rows[i]}_{cols[j]}.jpg"
        tile = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.exists() else None
        return None if tile is None else fit(tile, size, coding)  # None: a tile no day saw

    def place(i, j, tile):
        image[i * size : (i + 1) * size, j * size : (j + 1) * size] = tile[..., ::-1]

    _tiles(rows, cols, read, place)
    return image


def assemble_days(folder, rows, cols, size=512):
    """The clear composite's per-tile day counts (row_col.days.png) as one uint8 map."""
    days = np.zeros((len(rows) * size, len(cols) * size), np.uint8)

    def read(i, j):
        path = Path(folder) / f"{rows[i]}_{cols[j]}.days.png"
        tile = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        return None if tile is None else fit(tile, size, None)

    def place(i, j, tile):
        days[i * size : (i + 1) * size, j * size : (j + 1) * size] = tile

    _tiles(rows, cols, read, place)
    return days


def read_water_tiles(folder, row, col, level=7):
    """The water (bool, 512 k x 512 k, k = 2^(its level - `level`)) of GIBS's water mask
    (`gibs.WATER_MASK`, PNG with a palette: water drawn (168, 248, 255), the rest black) over
    the level-`level` tile (row, col): its k x k tiles of its own level (the folder's name),
    or None when one of them is missing."""
    folder = Path(folder)
    k = 2 ** (int(folder.name) - level)
    if k < 1:
        raise ValueError(f"the water mask's level {folder.name} is coarser than {level}")
    out = None
    for a in range(k):
        for b in range(k):
            path = folder / f"{k * row + a}_{k * col + b}.png"
            tile = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.exists() else None
            if tile is None:
                return None
            if out is None:
                out = np.zeros((k * tile.shape[0], k * tile.shape[1]), bool)
            n, m = tile.shape[:2]
            out[a * n:(a + 1) * n, b * m:(b + 1) * m] = tile[..., 1] > 128
    return out


def water_fraction(folder, rows, cols, size=512, mask_tiles=None):
    """The area fraction of water (float32 (H, W), 0 to 1) of each pixel at `size` pixels a
    tile: a water mask averaged over each pixel's area; 0 where a tile is missing. The mask is
    GIBS's water mask (`mask_tiles`: its folder of one level, 7 or finer; MODIS and SRTM at
    ~250 m) where downloaded, else that of the Blue Marble's colour (`water_mask` of its own
    tiles in `folder`, 512 pixels, ~490 m at level 7), which misses many lakes. A coarse
    product's coasts and lakes are partly water, not a binary class read from its blurred
    colour."""
    out = np.zeros((len(rows) * size, len(cols) * size), np.float32)

    def read(i, j):
        mask = None
        if mask_tiles is not None:
            mask = read_water_tiles(mask_tiles, rows[i], cols[j])
        if mask is None:
            path = Path(folder) / f"{rows[i]}_{cols[j]}.jpg"
            tile = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.exists() else None
            if tile is None:
                return None
            mask = water_mask(tile[..., ::-1])
        mask = mask.astype(np.float32)
        if mask.shape[0] == size and mask.shape[1] == size:
            return mask
        return cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)

    def place(i, j, tile):
        out[i * size : (i + 1) * size, j * size : (j + 1) * size] = tile

    _tiles(rows, cols, read, place)
    return out


def water_mask(clear):
    """Water of a Blue Marble image (uint8 RGB): dark and blue (its oceans are navy; shallow
    seas lighter but still bluer than red; near some coasts almost black), with JPEG speckle
    removed by a 5 x 5 median."""
    x = clear.astype(np.int16)
    blue = (x[..., 2] > x[..., 0] + 8) & (x[..., 1] < 140)
    dark = (x.max(axis=-1) < 30) & (x[..., 2] >= x[..., 0])
    return cv2.medianBlur((blue | dark).astype(np.uint8) * 255, 5) > 127


def clear_mapping(clear, total, mask, keep=60.0, rounds=5, samples=2_000_000):
    """Per channel, the day's clear reflectance as gain x the Blue Marble's linear value +
    offset, fitted on the pixels under `mask` by trimmed least squares: clouds only brighten,
    so each round keeps the pixels below the `keep` percentile of the residual (the lower
    envelope, the clear ones). Returns the (256, 3) table and the (gain, offset) per channel."""
    lin = srgb_decode(np.arange(256, dtype=np.float32) / 255)
    table = np.zeros((256, 3), np.float32)
    fits = []
    for c in range(3):
        codes = clear[..., c][mask]
        values = total[..., c][mask]
        if codes.size > samples:  # a regular subsample is enough for two parameters
            step = codes.size // samples + 1
            codes, values = codes[::step], values[::step]
        if codes.size < 100:
            raise ValueError("too few pixels to map the Blue Marble onto the VIIRS day")
        x, y = lin[codes], values
        use = np.ones(x.size, bool)
        tie = 1e-9 * max(1.0, float(np.abs(y).max()))  # residuals equal but for rounding
        for _ in range(rounds):
            gain, offset = np.polyfit(x[use], y[use], 1)
            residual = y - (gain * x + offset)
            kept = residual <= np.percentile(residual, keep) + tie
            if np.unique(x[kept]).size < 2:  # a line needs two values of x
                break
            use = kept
        table[:, c] = np.clip(gain * lin + offset, 0, 1)
        fits.append((float(gain), float(offset)))
    return table, fits


def terrain_patch(path, lat_max, lon_min, height, width, deg, floor=0.0):
    """Elevation (m, sea and below at `floor`; None: the sea floor's depth too) of a global
    grid (`terrain.prepare`) on the patch grid (rows from lat_max down, columns from lon_min
    east, `deg` per pixel), bilinear."""
    grid = np.load(path, mmap_mode="r")
    rows_total, cols_total = grid.shape
    d = 360.0 / cols_total
    i0 = max(0, int(math.floor((90.0 - lat_max) / d)) - 1)
    i1 = min(rows_total, int(math.ceil((90.0 - (lat_max - height * deg)) / d)) + 1)
    j0 = int(math.floor((lon_min + 180.0) / d)) - 1
    j1 = int(math.ceil((lon_min + width * deg + 180.0) / d)) + 1
    limit = 32000  # OpenCV's remap takes images below 2^15 pixels a side
    if max(j1 - j0, i1 - i0, width, height) >= limit:
        if (i1 - i0) >= limit or height >= limit:
            raise ValueError("terrain_patch: the box is too tall for one remap")
        # in blocks of columns, each with its own window of the grid
        step = max(1, int(width * (limit / 2) / (j1 - j0)))
        return np.concatenate([terrain_patch(path, lat_max, lon_min + c0 * deg, height,
                                             min(step, width - c0), deg, floor)
                               for c0 in range(0, width, step)], axis=1)  # fmt: skip
    sub = np.asarray(grid[i0:i1][:, np.arange(j0, j1) % cols_total], np.float32)
    rows = ((90.0 - lat_max) + (np.arange(height) + 0.5) * deg) / d - i0 - 0.5
    cols = ((lon_min + 180.0) + (np.arange(width) + 0.5) * deg) / d - j0 - 0.5
    map_x = np.broadcast_to(cols[None, :].astype(np.float32), (height, width))
    map_y = np.broadcast_to(rows[:, None].astype(np.float32), (height, width))
    out = cv2.remap(sub, np.ascontiguousarray(map_x), np.ascontiguousarray(map_y),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
    return out if floor is None else np.maximum(out, floor)


def inland_water(terrain, lat_max, lon_min, height, width, deg):
    """Where water would be inland (bool, the patch grid): off the ocean of the relief's
    ocean mask (terrain.OCEAN_FILE next to `terrain`, the nearest cell), else, without that
    mask, above sea level (elevation > 1 m)."""
    from .terrain import OCEAN_FILE

    ocean_path = Path(terrain).with_name(OCEAN_FILE)
    if not ocean_path.exists():
        return terrain_patch(terrain, lat_max, lon_min, height, width, deg) > 1
    grid = np.load(ocean_path, mmap_mode="r")
    rows_total, cols_total = grid.shape
    d = 360.0 / cols_total
    i = np.clip(((90.0 - lat_max) + (np.arange(height) + 0.5) * deg) // d, 0, rows_total - 1)
    j = (((lon_min + 180.0) + (np.arange(width) + 0.5) * deg) // d) % cols_total
    i, j = i.astype(np.int64), j.astype(np.int64)
    rows = np.asarray(grid[i.min() : i.max() + 1])
    return rows[(i - i.min())[:, None], j[None, :]] == 0


REMAP_BLOCK = 16000  # shallow_share: texels per remap each way


def shallow_share(path, lat_max, lon_min, height, width, deg, depth):
    """The share (0-1) of each texel of the patch grid whose relief (`terrain.prepare`'s grid,
    the ETOPO 2022 surface with its bathymetry) lies above -`depth` m: the sea floor shallow
    enough to be seen (reefs, banks), with land. Averaged over the texel when the texel is
    coarser than the grid, bilinear otherwise."""
    grid = np.load(path, mmap_mode="r")
    rows_total, cols_total = grid.shape
    d = 360.0 / cols_total
    k = max(1, int(round(deg / d)))  # grid cells across a texel
    out = np.empty((height, width), np.float32)
    # by blocks of texels (OpenCV's remap takes fewer than 32767 rows and columns each way)
    step = max(1, int(REMAP_BLOCK / max(1.0, deg / d)))
    for r0 in range(0, height, step):
        hr = min(step, height - r0)
        top = lat_max - r0 * deg
        i0 = max(0, int(math.floor((90.0 - top) / d)) - k)
        i1 = min(rows_total, int(math.ceil((90.0 - (top - hr * deg)) / d)) + k)
        for c0 in range(0, width, step):
            wc = min(step, width - c0)
            lo = lon_min + c0 * deg
            j0 = int(math.floor((lo + 180.0) / d)) - k
            j1 = int(math.ceil((lo + wc * deg + 180.0) / d)) + k
            sub = (np.asarray(grid[i0:i1][:, np.arange(j0, j1) % cols_total]) > -depth)
            sub = sub.astype(np.float32)
            # the mean of the k x k cells around each point: OpenCV's box of an even k covers
            # the cells i - k/2 .. i + k/2 - 1, centred half a cell before i
            half = 0.5 if k % 2 == 0 else 0.0
            if k > 1:
                sub = cv2.blur(sub, (k, k))
            rows = ((90.0 - top) + (np.arange(hr) + 0.5) * deg) / d - i0 - 0.5 + half
            cols = ((lo + 180.0) + (np.arange(wc) + 0.5) * deg) / d - j0 - 0.5 + half
            map_x = np.broadcast_to(cols[None, :].astype(np.float32), (hr, wc))
            map_y = np.broadcast_to(rows[:, None].astype(np.float32), (hr, wc))
            out[r0 : r0 + hr, c0 : c0 + wc] = cv2.remap(
                sub, np.ascontiguousarray(map_x), np.ascontiguousarray(map_y), cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
    return out


def snow_without_cloud(relief, cloud, known, deg, o):
    """Where the bright excess over land is snow, not cloud: ground above `snow_elevation_m`
    (`relief`, m) with no cloud in the day's retrieval (`cloud`, bool) within `snow_clear_km`,
    in the columns the retrieval covers (`known`, bool (W,)). The retrieval's cloud mask tells
    snow from cloud (snow is dark at 1.6 um); true colour cannot, and a recent snowfall is
    neither in the Blue Marble nor in the month's composite. Its satellite passes ~50 min
    before the day's: a cumulus born on a peak in between, far from any other, is lost."""
    k = 2 * max(1, int(round(o["snow_clear_km"] / (deg * 111.2)))) + 1
    near = cv2.dilate(cloud.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return (relief > o["snow_elevation_m"]) & ~near & known[None, :]


def shallow_bottom_clouds(own, water, shallow, deg, km, margin_km, percentile, clear):
    """`own` (H, W, 3) less the excess of a sea floor seen through the water: over the
    shallows (`shallow`, bool, grown by `margin_km`: the bright bottom, misregistered by up to
    ~1 km between the relief and the day, also lifts the water just beside it) a grey
    background b, the `percentile` of the luminance of `own` over the shallows in blocks of
    ~`km` (weighted between the blocks' centres), taken away as r' = (r - b) / (1 - b). A reef
    or an atoll's rim, narrower than the Blue Marble resolves, is brighter on every day and its
    excess was taken for a cloud (a white line along the ring). b is at most the highest
    within `margin_km` of `clear` (H, W, or a number): the excess the month's clear days show
    over the day's background. Without that bound a deck over the whole block was its own
    floor, and the clouds were cut along every coast."""
    h, w = water.shape
    texel_km = deg * 111.2
    r = int(round(margin_km / texel_km))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    zone = (cv2.dilate(shallow.astype(np.uint8), disc) > 0) & water
    if not zone.any():
        return own
    n = max(2, int(round(km / texel_km)))
    hb, wb = -(-h // n), -(-w // n)
    lum = np.where(zone, luma(own), np.nan).astype(np.float32)
    pad = np.pad(lum, ((0, hb * n - h), (0, wb * n - w)), constant_values=np.nan)
    blocks = pad.reshape(hb, n, wb, n).transpose(0, 2, 1, 3).reshape(hb, wb, n * n)
    seen = np.isfinite(blocks).any(axis=-1)
    level = np.zeros((hb, wb), np.float32)
    level[seen] = np.nanpercentile(blocks[seen], percentile, axis=-1)
    # between the blocks' centres, weighted by the blocks that have shallows
    def up(x):
        return cv2.resize(x, (wb * n, hb * n), interpolation=cv2.INTER_LINEAR)[:h, :w]

    weight = up(seen.astype(np.float32))
    b = up(level * seen) / np.maximum(weight, 1e-6)
    b = np.minimum(b, cv2.dilate(np.where(water, clear, 0).astype(np.float32), disc))[..., None]
    lifted = np.clip((own - b) / np.maximum(1 - b, 0.1), 0, 1)
    return np.where(zone[..., None], lifted, own).astype(own.dtype)


def cloud_columns(top, tau, cloudy, deg, own_tau=None, fill_km=3.0, default_top=2000.0,
                  metres_per_tau=150.0):  # fmt: skip
    """Cloud top and geometric thickness (m) on the patch grid from a cloud retrieval of the
    same day (another satellite, minutes away), spread over the patch's own clouds by a
    mask-normalised Gaussian of `fill_km`; thicknesses by the ISCCP classes of top and optical
    thickness (Rossow and Schiffer 1999, fig. 2, p. 2266: optical thickness 3.6 and 23, tops at
    680 and 440 hPa). The classes of top are cut here at 3200 and 6500 m (the heights of 680 and
    440 hPa in the 1976 US standard atmosphere, 3.24 and 6.51 km). Returns (top, thickness,
    cirrus mask: high and thin)."""
    sigma = fill_km * 1000 / (math.radians(deg) * 6.371e6)

    def spread(values):
        known = np.isfinite(values)
        num = blur(np.where(known, values, 0).astype(np.float32), sigma)
        den = blur(known.astype(np.float32), sigma)
        return np.where(den > 0.02, num / np.maximum(den, 1e-6), np.nan)

    t = spread(top)
    k = spread(tau)
    t = np.where(np.isfinite(t), t, default_top)
    k = np.where(np.isfinite(k), k, 5.0)
    thick = np.where(
        t > 6500,
        np.where(k >= 23, t - 1000, np.where(k < 3.6, 1500, 3000)),
        np.where(t > 3200, np.where(k >= 23, t - 800, 2000), np.clip(t - 300, 300, 1500)),
    )
    if own_tau is not None:
        cirrus = (t > 6500) & (k < 3.6)
        cap = np.maximum(300.0, metres_per_tau * own_tau)
        thick = np.where(cirrus, thick, np.minimum(thick, cap))
        low = ~cirrus & (cap < 0.3 * t)  # a thin cloud under a high top: a low cloud
        t = np.where(low, np.minimum(t, default_top + cap), t)
    cirrus = (t > 6500) & (k < 3.6) & cloudy
    t = np.where(cloudy, t, default_top)
    thick = np.where(cloudy, thick, 1000)
    t, thick = column_bounds(t, thick)
    return t, thick, cirrus


def smooth_columns(top, thick, luma_own, deg, smooth_km, cover=(0.03, 0.08)):
    """Cloud tops and thicknesses (m) smoothed over `smooth_km`, each texel weighted by its
    cloud cover (the smooth step of the own luminance over `cover`): a cloud's top is that of
    the clouds around it, not dragged down by the clear texels, and a jump of the top is a slope
    over a few km instead of a wall; far from any cloud, the mean over 4 x the distance."""
    sigma = max(0.5, smooth_km * 1000 / (math.radians(deg) * 6.371e6))
    x = np.clip((luma_own - cover[0]) / (cover[1] - cover[0]), 0, 1).astype(np.float32)
    weight = x * x * (3 - 2 * x)
    out = []
    for field in (top, thick):
        field = field.astype(np.float32)
        num = blur(field * weight, sigma)
        den = blur(weight, sigma)
        num_w = blur(field * weight, 4 * sigma)
        den_w = blur(weight, 4 * sigma)
        wide = np.where(den_w > 1e-4, num_w / np.maximum(den_w, 1e-6), field)
        out.append(np.where(den > 1e-3, num / np.maximum(den, 1e-6), wide).astype(np.float32))
    top_s, thick_s = out
    return column_bounds(top_s, thick_s)


def column_bounds(top, thick, min_thick=50.0, gap=100.0):
    """Tops and thicknesses (m) made consistent: a thickness of at least `min_thick`, the base
    at least `gap` above the ground (a fog under 150 m stands on a top of `min_thick` + `gap`)."""
    thick = np.maximum(np.minimum(thick, top - gap), min_thick)
    return np.maximum(top, thick + gap).astype(np.float32), thick.astype(np.float32)


def veil_halo(top, deg, halo_km, halo_tau, lat_max=0.0, cell_km=2.0):
    """Thin cirrus around every retrieved high cloud (tops above 6.5 km): the passive retrieval
    misses the thin edges of the outflow. Optical depth `halo_tau` exp(-d / `halo_km`), d the
    distance to the nearest high cloud (on cells of ~`cell_km`, the east-west scale of each
    1-degree band of rows its own: rows from `lat_max` down, `deg` per pixel). Fitted to
    GOES-18's clear sea at 22:20 UTC on 2026-09-22 (docs/model.md, Cirrus)."""
    if halo_km <= 0 or halo_tau <= 0:
        return np.zeros(top.shape, np.float32)
    from scipy.ndimage import distance_transform_edt

    h, w = top.shape
    km = math.radians(deg) * 6371.0
    f = max(1, int(cell_km / km))
    high = (np.isfinite(top) & (top > 6500)).astype(np.float32)
    size = (max(1, -(-w // f)), max(1, -(-h // f)))
    coarse = cv2.resize(high, size, interpolation=cv2.INTER_AREA) > 0
    hc = coarse.shape[0]
    dist = np.full(coarse.shape, np.inf, np.float32)
    band = max(1, round(1.0 / (f * deg)))
    pad = int(math.ceil(6 * halo_km / (f * km)))  # beyond, exp(-d / L) < 0.25 %
    for r0 in range(0, hc, band):
        a0, a1 = max(0, r0 - pad), min(hc, r0 + band + pad)
        if not coarse[a0:a1].any():
            continue
        lat = lat_max - (min(r0 + band, hc) + r0) / 2 * f * deg
        cos = max(math.cos(math.radians(lat)), 0.05)
        part = distance_transform_edt(~coarse[a0:a1], sampling=(f * km, f * km * cos))
        dist[r0 : r0 + band] = part[r0 - a0 : r0 - a0 + band]
    halo = (halo_tau * np.exp(-dist / halo_km)).astype(np.float32)
    return cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)


def cot_texture(tau, deg, smooth_km=1.0, mean_km=20.0):
    """Relative texture of the retrieved cloud optical thickness (the relief of the bright
    decks): the thickness smoothed over `smooth_km` over its local mean within `mean_km`,
    clipped to 0.25-4; 0 where the retrieval saw no cloud."""
    known = np.isfinite(tau)
    km = math.radians(deg) * 6.371e3

    def mean(values, scale_km):
        sigma = scale_km / km
        num = blur(np.where(known, values, 0).astype(np.float32), sigma)
        den = blur(known.astype(np.float32), sigma)
        return num / np.maximum(den, 1e-6)

    fine = mean(tau, smooth_km)
    ratio = np.clip(fine / np.maximum(mean(np.where(known, fine, 0), mean_km), 1e-3), 0.25, 4)
    return np.where(known, ratio, 0).astype(np.float32)


def veil_optical_depth(top, tau, deg, thin_tau=0.4, max_tau=8.0, smooth_km=2.0):
    """Optical depth of the high, thin clouds as a veil, from the retrieval alone: tops above
    6.5 km with tau below `max_tau` (thicker ones are anvils, kept in the volume), `thin_tau`
    where the retrieval found a high cloud without an optical thickness; smoothed over
    `smooth_km` and weighted by the local veil fraction. The broad thin veils of photographs
    are mostly gone from the own reflectance (the local background takes them)."""
    high = np.isfinite(top) & (top > 6500)
    t = np.where(np.isfinite(tau), tau, thin_tau)
    veil = high & (t < max_tau)
    sigma = smooth_km * 1000 / (math.radians(deg) * 6.371e6)
    num = blur(np.where(veil, t, 0).astype(np.float32), sigma)
    den = blur(veil.astype(np.float32), sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0) * np.clip(den * 1.5, 0, 1)


def to_patch_grid(values, meta, lat_max, lon_min, h, w, deg):
    """A retrieval grid (cloudprops.decode) resampled (nearest) onto the patch grid."""
    rows = (meta["lat_max"] - (lat_max - (np.arange(h) + 0.5) * deg)) / meta["deg_per_px"]
    cols = ((lon_min + (np.arange(w) + 0.5) * deg) - meta["lon_min"]) / meta["deg_per_px"]
    rows = np.clip(rows.astype(np.int64), 0, values.shape[0] - 1)
    cols = np.clip(cols.astype(np.int64), 0, values.shape[1] - 1)
    return values[rows][:, cols]


def seen(reflectance_image, margin=3):
    """Where a daily mosaic has data (float32 in [0, 1]): not the black of the gaps between
    swaths, the night or a missing tile, with a soft margin of `margin` pixels off their
    edges (their JPEG ringing is not data); holes narrower than twice the margin (the
    shadows of small clouds on a dark sea) are data."""
    valid = (channel_max(reflectance_image) > 0.01).astype(np.uint8)
    if margin > 0:
        kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        valid = cv2.erode(cv2.morphologyEx(valid, cv2.MORPH_CLOSE, kernel), kernel)
        return blur(valid.astype(np.float32), margin / 1.5)
    return valid.astype(np.float32)


def _normalised_blur(values, weight, sigma):
    """The weighted mean of `values` (H, W, C) around each pixel (Gaussian of `sigma` px,
    `weight` (H, W)), and the weight there."""
    small = max(1, int(sigma // 8))  # on a coarser grid: a wide Gaussian costs little there
    h, w = weight.shape
    wv = cv2.resize((values * weight[..., None]).astype(np.float32), (max(1, w // small),
                    max(1, h // small)), interpolation=cv2.INTER_AREA)  # fmt: skip
    ww = cv2.resize(weight.astype(np.float32), (max(1, w // small), max(1, h // small)),
                    interpolation=cv2.INTER_AREA)  # fmt: skip
    wv = cv2.GaussianBlur(wv, (0, 0), sigma / small)
    ww = cv2.GaussianBlur(ww, (0, 0), sigma / small)
    mean = wv.reshape(ww.shape + (-1,)) / np.maximum(ww, 1e-6)[..., None]
    mean = cv2.resize(mean, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, -1)
    return mean, cv2.resize(ww, (w, h), interpolation=cv2.INTER_LINEAR)


def blend(total, keep, others, margin=3, match_px=0.0, max_offset=0.08, shares=False):
    """The main mosaic `total` (H, W, 3) kept with weight `keep` (H, W) times where it has
    data (its edges feathered over `margin` px), the rest filled from `others`, a list of
    (image, weight[, preference]) where they have data: their weights (each near its own
    seams) set how much they fill, their preferences (H, W; default 1) only how that fill is
    shared among them (a satellite with glint or a brighter floor there is used less, but a
    seam of the main mosaic is filled all the same); where nothing fills, the main mosaic,
    which also keeps the weight the others leave (near a seam they share, the antimeridian's,
    all are unsure). `match_px`: each other image first brought to the main
    one's brightness at scales above that many pixels: their difference where both saw the
    ground, averaged over that scale and spread into the gaps (another satellite sees the
    sea's glint and haze from another angle: unmatched, its fills stand out as bands and
    plates with straight edges), at most `max_offset` of reflectance. Returns (merged, share
    taken from the others); with `shares`, also each image's share of every pixel (H, W): the
    main one's, then the others'."""
    main_seen = seen(total, margin)
    keep = keep * main_seen
    num = total * keep[..., None]
    den = keep.copy()
    fills, prefs, images = [], [], []
    for entry in others:
        other, weight = entry[0], entry[1]
        pref = entry[2] if len(entry) > 2 else None
        other_seen = seen(other, margin)
        if match_px > 0:
            both = (main_seen > 0.5) & (other_seen > 0.5)
            if both.any():
                diff, _ = _normalised_blur(np.where(both[..., None], total - other, 0.0),
                                           both.astype(np.float32), match_px)  # fmt: skip
                wide, _ = _normalised_blur(diff, other_seen, 4 * match_px)
                near = _normalised_blur(np.ones_like(diff[..., :1]), both.astype(np.float32),
                                        match_px)[1]  # fmt: skip
                a = np.clip(near / 0.05, 0, 1)[..., None]  # far from any overlap: the wide
                offset = np.clip(a * diff + (1 - a) * wide, -max_offset, max_offset)
                other = np.clip(other + offset, 0.0, None).astype(np.float32)
        fill = weight * (1 - keep) * other_seen
        fills.append(fill)
        prefs.append(fill if pref is None else fill * pref)
        images.append(other)
    total_fill = sum(fills) if fills else np.zeros_like(keep)
    pref_sum = sum(prefs) if prefs else np.zeros_like(keep)
    # the others' fill, shared out by their preferences (by their fills where none is preferred)
    shared = []
    for fill, pref, other in zip(fills, prefs, images, strict=True):
        part = np.where(pref_sum > 1e-6, total_fill * pref / np.maximum(pref_sum, 1e-6),
                        fill).astype(np.float32)  # fmt: skip
        num += other * part[..., None]
        den += part
        shared.append(part)
    fills = shared
    # what the others do not take stays the main one's where it has data: near a seam they
    # all share (the antimeridian's) none is sure, and normalised they took half of it
    rest = np.clip(1 - total_fill, 0, None) * main_seen
    num += total * rest[..., None]
    den += rest
    keep = keep + rest
    share = 1 - keep / np.maximum(den, 1e-6)
    merged = np.where(den[..., None] > 1e-3, num / np.maximum(den, 1e-6)[..., None], total)
    out = merged.astype(np.float32), float(np.mean(share[::7, ::7]))
    if not shares:
        return out
    empty = den <= 1e-3  # nothing filled: the main mosaic
    inv = 1 / np.maximum(den, 1e-6)
    parts = [np.where(empty, 1.0, keep * inv)] + [np.where(empty, 0.0, f * inv) for f in fills]
    return (*out, [x.astype(np.float32) for x in parts])


def _strip_day(strip):
    return (datetime.fromisoformat(strip[3]) if strip and len(strip) > 3
            else None)  # fmt: skip


def _per_day(grid_of, path, day, strip, other):
    """`grid_of(tle, day)` on the patch grid, that of the strip's day in its columns."""
    from .celestrak import read

    x = grid_of(read(path), day)
    other_day = _strip_day(strip)
    if other.any() and other_day is not None:
        x = np.where(other[None, :], grid_of(read(path), other_day), x)
    return x


def glint_weight(tilt, tilt_range):
    """1 where the sea can glint (sun glint angle under tilt_range[0] deg), 0 above
    tilt_range[1], a smooth step between."""
    x = np.clip((tilt_range[1] - tilt) / (tilt_range[1] - tilt_range[0]), 0, 1)
    return (x * x * (3 - 2 * x)).astype(np.float32)


def _dark_floor(image, block):
    """The large-scale floor of an image's luminance: its 10th percentile over blocks of
    `block` px, smoothed, at full size; infinite where the image has no data. The sea's glint
    lifts it; scattered clouds hardly do."""
    h, w = image.shape[:2]
    stride = max(1, block // 16)  # ~16 x 16 samples a block: enough for a 10th percentile
    n = max(1, block // stride)
    hb, wb = max(1, h // (n * stride)), max(1, w // (n * stride))
    sub = image[: hb * n * stride : stride, : wb * n * stride : stride]
    lum = np.where(channel_max(sub) > 0.01, luma(sub), np.inf).astype(np.float32)
    values = np.sort(lum.reshape(hb, n, wb, n).transpose(0, 2, 1, 3).reshape(hb, wb, n * n), -1)
    count = np.isfinite(values).sum(-1)
    k = np.clip((0.1 * (count - 1)).astype(np.int64), 0, n * n - 1)
    low = np.take_along_axis(values, k[..., None], -1)[..., 0]
    low = np.where(count > 0, low, 10.0).astype(np.float32)
    low = cv2.GaussianBlur(low, (0, 0), 1.0)
    return cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)


def merge_seams(total, rows, cols, size, lat_max, lon_min, deg, day, tle, merge_tiles,
                merge_tles, seam_km, strip=None, first=0, span=1.0,
                glint_tilt=(14.0, 28.0), glint_penalty=0.95, dark_scale=0.02):  # fmt: skip
    """The day's mosaic with its seams and its gaps filled from other VIIRS of the same day.
    Within `seam_km` of a seam of the main mosaic its weight falls smoothly to 0 and the others
    fill in, each weighted by its own distance to its seams. The clouds move ~30 km between the
    passes, so the blend is a soft band instead of a straight cut. Where the main mosaic has no
    data (the gaps between its swaths near the equator), the others fill it alone. Returns the
    merged reflectance, the share taken from the others and where the sea can glint
    (`glint_weight` of each image's pass geometry, `seams.glint_tilt_grid`, blended as the
    images are)."""
    from .seams import glint_tilt_grid, seam_km_grid

    h, w = total.shape[:2]
    # with a strip of another day: its columns take that day's seams and its other satellites
    other = np.repeat(strip_columns(strip, first, len(cols), span), size)[:w]

    def weight(path):
        x = _per_day(lambda t, d: seam_km_grid(t, d, lat_max, lon_min, h, w, deg), path, day,
                     strip, other)  # fmt: skip
        x = np.clip(x / seam_km, 0, 1)
        return (x * x * (3 - 2 * x)).astype(np.float32)

    def can_glint(path):
        tilt = _per_day(lambda t, d: glint_tilt_grid(t, d, lat_max, lon_min, h, w, deg), path,
                        day, strip, other)  # fmt: skip
        return glint_weight(tilt, glint_tilt)

    folders = list(strip[4]) if strip and len(strip) > 4 else [None] * len(merge_tiles)
    glints = [can_glint(path) for path in [tle, *merge_tles]]
    # a fill is taken from the satellites that saw no glint there first (in a gap of the main
    # mosaic, another's glint drew a grey band with straight edges)
    others = [(reflectance(assemble(folder, rows, cols, size,
                                    None if folder_other is None
                                    else (folder_other, strip[1], strip[2]), first, span)),
               weight(path), (1 - glint_penalty * glint).astype(np.float32))
              for folder, path, folder_other, glint in zip(merge_tiles, merge_tles, folders,
                                                           glints[1:], strict=True)]  # fmt: skip
    km_px = deg * 111.2
    # and from the darkest at large scale: glint the geometry missed (near the antimeridian
    # the pass drawn is not always the one predicted) lifts an image's floor
    block = max(8, round(30.0 / km_px))
    floors = [_dark_floor(img, block) for img in [total, *(o[0] for o in others)]]
    lowest = np.minimum.reduce(floors)
    # where the main mosaic sees a clear sea (a low floor), a fill brighter at large scale (its
    # glint) fills less: a seam on a clear sea hardly shows (the sea does not move between the
    # passes), the other's glint would; under clouds (a high floor, which also changes with
    # the time of each pass) the others fill (a seam across a cloud deck is a plate with
    # straight edges)
    clear_sea = np.clip((0.12 - floors[0]) / 0.06, 0, 1)  # where the main mosaic's floor is low
    others = [(img, wt * (1 - clear_sea * (1 - np.exp(-np.clip(f - floors[0], 0, None)
                                                       / dark_scale))),
               pref * np.exp(-np.clip(f - lowest, 0, None) / dark_scale))
              for (img, wt, pref), f in zip(others, floors[1:], strict=True)]  # fmt: skip
    del floors, lowest
    merged, share, parts = blend(total, weight(tle), others, margin=max(3, round(10.0 / km_px)),
                                 match_px=80.0 / km_px, shares=True)  # fmt: skip
    glint = sum(part * g for part, g in zip(parts, glints, strict=True))
    return merged, share, glint.astype(np.float32)


def build_patch(tiles_dir, box, output, clear_tiles, clear_composite=None, terrain=None,
                cloud_props=None, cloud_props_date=None, tle=None, merge_tiles=(),
                sea_ice_tiles=None, sea_ice_conc=None,
                merge_tles=(), strip=None, day=None, extras=True, fits=None, nbar=None,
                water_tiles=None, **options):  # fmt: skip
    """Build a patch over `box` (lat_min, lat_max, lon_min, lon_max) from the day's tiles in
    `tiles_dir` (<layer>/<date>/<level>) into `output`; `clear_tiles`: the Blue Marble tiles
    (same grid); the other inputs optional (see the module docstring). `strip`: (tiles of
    another day, the seam's longitude, "east" or "west", that day ISO, its tiles of the
    `merge_tiles` satellites): that side of the seam from that day (`seams.day_seam`); the day's
    cloud retrievals are not used there. `options`: the settings of DEFAULTS. `extras`: also
    write the cloud-retrieval maps and the terrain (not needed for the global layer). `fits`:
    a fits.npz of another build (the global layer's) whose mappings of the Blue Marble onto
    the day, deep ocean and sea-ice colours are used instead of fitting them on this box: the
    blocks of a tiled product then agree at their edges. Every build writes its own fits.npz.
    `nbar`: the MODIS NBAR of the day (data.nbar; a folder of one size, or {size: folder} of
    those downloaded, the one that suits the texel used): the land's surface is then its
    reflectance, with the composite's texture (data.nbar.albedo). `water_tiles`: GIBS's water
    mask (data.gibs.WATER_MASK, a folder of one level): the water's class and shares from it
    instead of the Blue Marble's colour. Returns the patch.json dict."""
    o = {**DEFAULTS, **options}
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown options {sorted(unknown)}")
    if o["inland_water"] not in ("water", "land"):
        raise ValueError(f"inland_water: 'water' or 'land', not {o['inland_water']!r}")
    tiles_dir, output = Path(tiles_dir), Path(output)
    level = int(tiles_dir.name)
    day = datetime.fromisoformat(day or tiles_dir.parent.name)
    todo, span = tiles(box, level)
    rows = sorted({r for r, _ in todo})
    cols_total = round(360 / span)
    first = math.floor((box[2] + 180) / span)
    cols = [c % cols_total for c in range(first, math.floor((box[3] + 180) / span) + 1)]
    size = int(o["tile_px"])  # texel of span / size degrees
    deg = span / size
    if size < 512 and o["scale_blocks"]:
        # a coarser patch: the background and glint blocks keep their ground size (~15 and
        # ~125 km), not their pixel count (the glint of each swath would stay as grey bands)
        for key, least in (("block", 4), ("glint_block", 16)):
            if key not in options:
                o[key] = max(least, round(o[key] * size / 512))
    lat_max = 90.0 - rows[0] * span
    lat_min = 90.0 - (rows[-1] + 1) * span
    lon_min = -180.0 + first * span
    lon_max = lon_min + len(cols) * span

    def mosaic(strip_x):
        """The day's reflectance (merged across its seams) with the strip `strip_x`."""
        t = reflectance(assemble(tiles_dir, rows, cols, size, strip_x, first, span))
        if merge_tiles:
            return merge_seams(t, rows, cols, size, lat_max, lon_min, deg, day, tle,
                               merge_tiles, merge_tles, o["seam_km"], strip_x, first, span,
                               o["glint_tilt"])  # fmt: skip
        return t, None, None

    total, seam_fraction, can_glint = mosaic(strip)
    h, w = total.shape[:2]
    # the junction of the two days' mosaics: a ramp over `strip_blend_tiles` x 2 tiles on the
    # other day's side of it (only there are both days' tiles: the other day's are downloaded
    # on its side alone), the day's mosaic extended across it (their clouds a day apart: a soft
    # change on the night side, where the junction lies, instead of a straight cut that the
    # moonlit clouds showed)
    band = 2 * int(o["strip_blend_tiles"])
    if strip and band > 0:
        edge_lon = -180.0 + round((float(strip[1]) + 180.0) / span) * span
        east = (strip[2] if len(strip) > 2 else "west") == "east"
        lon_px = lon_min + (np.arange(w) + 0.5) * deg
        x = (lon_px - edge_lon + 180.0) % 360.0 - 180.0  # deg east of the junction
        x = x if east else -x  # into the other day's side
        a = np.clip(x / (band * span), 0.0, 1.0)
        if np.any((a > 0) & (a < 1)):
            shift = band * span * (1 if east else -1)
            this_day = (strip[0], float(strip[1]) + shift, *strip[2:])  # the day, extended
            a = (a * a * (3 - 2 * a)).astype(np.float32)[None, :, None]
            total = ((1 - a) * mosaic(this_day)[0] + a * total).astype(np.float32)
    if can_glint is None:
        can_glint = np.ones((h, w), np.float32)
    # the columns of another day's strip: the day's cloud retrievals are not of those clouds
    from_strip = np.repeat(strip_columns(strip, first, len(cols), span), size)[:w]
    if not merge_tiles and tle:
        from .seams import glint_tilt_grid

        can_glint = glint_weight(_per_day(
            lambda t, d: glint_tilt_grid(t, d, lat_max, lon_min, h, w, deg), tle, day, strip,
            from_strip), o["glint_tilt"])
    b = o["block"]
    hb, wb = h // b, w // b
    blocks = total[: hb * b, : wb * b].reshape(hb, b, wb, b, 3)
    low = np.percentile(blocks, o["background_percentile"], axis=(1, 3)).astype(np.float32)
    del blocks
    low = cv2.erode(low, np.ones((3, 3), np.uint8))  # minimum over 3 x 3 blocks
    low = cv2.GaussianBlur(low, (0, 0), 1.5)
    background = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    # the large-scale background: the sun glint of the VIIRS geometry, a wide smooth band
    # brighter than clear ocean (whole cloud decks are brighter and keep the small-scale one)
    g = o["glint_block"]
    hg, wg = h // g, w // g
    if hg == 0 or wg == 0:
        raise ValueError(f"the box is smaller than one glint block ({g} px)")
    large = np.percentile(total[: hg * g, : wg * g].reshape(hg, g, wg, g, 3), 10, axis=(1, 3))
    large = cv2.GaussianBlur(large.astype(np.float32), (0, 0), 1.0)
    large = cv2.resize(large, (w, h), interpolation=cv2.INTER_LINEAR)
    lum_large = luma(large)
    # how much the large-scale low percentile looks like glint: in glint_range, with soft
    # edges `glint_soft` wide (a hard threshold on the blocks' interpolated values drew
    # polygons with straight edges, bright inside and dimmed outside, across cloud decks)
    soft = o["glint_soft"]
    lo, hi = o["glint_range"]
    glint = (np.clip((lum_large - lo) / soft + 0.5, 0, 1)
             * np.clip((hi - lum_large) / soft + 0.5, 0, 1) * can_glint)  # fmt: skip
    del lum_large, can_glint
    props_box = [lat_max - h * deg, lat_max, lon_min, lon_min + w * deg]
    props_box = [x + d for x, d in zip(props_box, (1e-6, -1e-6, 1e-6, -1e-6), strict=True)]
    if cloud_props:
        # a uniform grey deck is as bright and smooth as the glint: where the day's cloud
        # retrieval sees cloud over most of the glint block, it is cloud
        from .cloudprops import decode

        cot, meta = decode(Path(cloud_props) / CLOUD_COT / cloud_props_date / "6",
                           Path(cloud_props) / "colormaps" / f"{COLORMAPS[CLOUD_COT]}.xml",
                           props_box)  # fmt: skip
        retrieved = np.isfinite(to_patch_grid(cot, meta, lat_max, lon_min, h, w, deg))
        retrieved &= ~from_strip[None, :]
        del cot
        cloud = cv2.blur(retrieved.astype(np.float32), (g, g))
        glint *= np.clip((o["glint_max_cloud"] - cloud) / soft + 0.5, 0, 1)
        cot_cloud = retrieved
        del retrieved, cloud
    # under a whole deck the blocks' low percentile is the cloud itself: outside the glint the
    # clear background over water is at most a hazy ocean
    gw = glint[..., None]
    lake_background = background  # a lake's: no satellite glint over the land around it
    background = (gw * np.maximum(background, large)
                  + (1 - gw) * np.minimum(background, o["ocean_background_max"]))  # fmt: skip
    del large, gw
    own = np.clip((total - background) / np.clip(1 - background, 0.1, None), 0, 1)
    output.mkdir(parents=True, exist_ok=True)
    # over land the darkest nearby pixel is not the surface: the cloud-free Blue Marble,
    # mapped onto this day's reflectance, is the clear background pixel by pixel; its maximum
    # over 3 x 3 pixels keeps a misregistration of bright edges out of the clouds
    clear = assemble(clear_tiles, rows, cols, size, coding="srgb")
    # coasts and lakes, by area; water where it is at least half the texel (with GIBS's water
    # mask; else the Blue Marble's colour)
    water_area = water_fraction(clear_tiles, rows, cols, size, water_tiles)
    water = water_area >= 0.5 if water_tiles is not None else water_mask(clear)
    # water the Blue Marble draws as land (lakes it misses, a coast a texel off): its shading
    # of the sea means nothing there (it drew a fringe of the land's colour along the coasts)
    unshaded = water & ~water_mask(clear) if water_tiles is not None else None
    land = ~water
    # inland water stays water (its glint) with a colour of its own (below); "land": drawn
    # as land, the earlier rule (below, with the composite)
    inland = None
    if terrain and o["inland_water"] == "water":
        inland = water & inland_water(terrain, lat_max, lon_min, h, w, deg)
    # the mappings of the Blue Marble onto the day, on the pixels the day saw: where it saw
    # nothing (the polar night, a gap) the day is black, and the Blue Marble's ice white there
    # pulled the land's gain below zero
    saw = channel_max(total) > 0.01

    def fitted(region):
        return region & saw if np.count_nonzero(region & saw) >= 1000 else region

    fixed = None if fits is None else dict(np.load(fits))
    if fixed is not None:
        mapping, water_map = fixed["mapping"], fixed["water_map"]
        land_fit = fixed["land_fit"].tolist()
    else:
        mapping, land_fit = clear_mapping(clear, total, fitted(land))
        water_map, _ = clear_mapping(clear, total, fitted(water))
    lat = lat_max - (np.arange(h) + 0.5) * deg
    surface_land = np.stack([mapping[clear[..., c], c] for c in range(3)], axis=-1)
    comp_ok = mix = comp = comp_white = None
    composite_fraction = None
    if clear_composite:
        # the month's clear-sky VIIRS where enough days saw it and it is not a cloud seen every
        # day (bright and grey); the Blue Marble mapping elsewhere, with a gradual switch
        comp = reflectance(assemble(clear_composite, rows, cols, size))
        days = assemble_days(clear_composite, rows, cols, size)
        sat_c = saturation(comp)
        lum_c = luma(comp)
        comp_ok = (days >= o["composite_min_days"]) & ~((lum_c > 0.32) & (sat_c < 0.12))
        # what the composite sees bright and grey (ice, snow, a cloud every day), None where
        # too few days saw it
        comp_white = np.where(days >= o["composite_min_days"],
                              (lum_c > o["ice_composite_luminance"])
                              & (sat_c < o["ice_composite_saturation"]), -1).astype(np.int8)
        comp_ok = cv2.erode(comp_ok.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        mix = cv2.GaussianBlur(comp_ok.astype(np.float32), (0, 0), o["composite_feather"])
        mix = mix[..., None]
        surface_land = mix * comp + (1 - mix) * surface_land
        del days, sat_c
        if terrain and o["inland_water"] == "land":
            # inland water is drawn with the clear days' own colour, as land; the sea stays
            # water (its glint); `lake_dark` keeps lakes darker than it as water. Inland: not
            # the ocean of the relief (terrain.ocean_connected, the Caspian in it), so the lakes
            # below sea level too (the Dead Sea, the Sea of Galilee); without that mask, above
            # sea level only
            inland = water & inland_water(terrain, lat_max, lon_min, h, w, deg)
            inland &= comp_ok & (lum_c > o["lake_dark"])
            inland = cv2.dilate(inland.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            water &= ~inland
            water_area[inland] = 0.0
            land = ~water
            inland = None  # drawn as land: nothing more of its own
        composite_fraction = float(comp_ok[land][::7].mean()) if land.any() else 0.0
        del lum_c
    rb = cv2.dilate(surface_land, np.ones((3, 3), np.uint8))
    if o["land_haze_max"] > 0:
        rb = rb + land_haze(total, rb, deg, o)[..., None]
    own_land = np.clip((total - rb) / np.clip(1 - rb, 0.1, None), 0, 1)
    own_land *= land_cloud_weight(total, own_land, o)[..., None]
    del rb
    own = np.where(land[..., None], own_land, own)
    ice = np.zeros(land.shape, bool)
    if o["ice"]:
        # true colour cannot tell clouds from the ice under them, and the land's single
        # mapping of the Blue Marble (gain ~0.6) stops short of the ice's white: the ice was
        # taken for cloud. Ice is surface, with no cloud of its own. The Blue Marble (a summer)
        # still draws patches of snow that melt in other years: the month's composite must
        # see it white too; where too few days saw it, the polar Blue Marble alone
        bm = srgb_decode(clear.astype(np.float32) / 255)
        bm_sat = saturation(bm)
        polar = np.broadcast_to((np.abs(lat) >= o["ice_lat"])[:, None], land.shape)
        confirmed = polar if comp_white is None else np.where(comp_white >= 0, comp_white == 1,
                                                              polar)  # fmt: skip
        ice = (land & confirmed & (luma(bm) > o["ice_luminance"])
               & (bm_sat < o["ice_saturation"]))  # fmt: skip
        del bm, bm_sat, confirmed
        own = np.where(ice[..., None], 0.0, own)
    del own_land
    snow = np.zeros(land.shape, bool)
    relief = None
    if terrain:
        relief = terrain_patch(terrain, lat_max, lon_min, h, w, deg)
    if cloud_props and relief is not None and o["snow_elevation_m"] > 0:
        snow = (land & ~ice & (luma(own) > o["snow_excess"])
                & snow_without_cloud(relief, cot_cloud, ~from_strip, deg, o))  # fmt: skip
        own = np.where(snow[..., None], 0.0, own)
    if not extras:
        relief = None
    # water: shallow seas and sediment are background too, as their excess over the deep
    # ocean on the local background
    deep_code = ([int(x) for x in fixed["deep_code"]] if fixed is not None
                 else [int(np.median(clear[..., c][water])) if water.any() else 0
                       for c in range(3)])  # fmt: skip
    rb_water = np.stack([water_map[clear[..., c], c] - water_map[deep_code[c], c]
                         for c in range(3)], axis=-1)  # fmt: skip
    if unshaded is not None:
        rb_water[unshaded] = 0.0
    rb_water = background + cv2.dilate(np.maximum(rb_water, 0), np.ones((3, 3), np.uint8))
    if inland is not None and inland.any():
        # a lake's clear background: the composite's, else the low percentile around it, with
        # no satellite glint taken from the land around it nor shallows from the Blue Marble
        # (which may draw the lake as land); its clouds and glint are the excess over it
        ref = lake_background[inland]
        if comp is not None:
            ref = mix[inland] * comp[inland] + (1 - mix[inland]) * ref
        rb_water[inland] = ref
        del ref
    sea_ice = np.zeros(water.shape, bool)
    if sea_ice_tiles is not None:
        # sea ice seen by the day's MODIS: surface, not cloud (the Blue Marble draws it as water)
        from .cloudprops import mask
        from .gibs import SEA_ICE_LEVEL

        grid, meta = mask(sea_ice_tiles, props_box, SEA_ICE_LEVEL)
        sea_ice = to_patch_grid(grid, meta, lat_max, lon_min, h, w, deg)
        del grid
        grow = int(o["sea_ice_grow_px"])
        if grow > 0 and sea_ice.any():
            kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
            sea_ice = cv2.dilate(sea_ice.astype(np.uint8), kernel) > 0
        sea_ice &= water
        if sea_ice_conc and o["sea_ice_near_km"] > 0 and sea_ice.any():
            # MODIS takes some clouds at the coasts for ice (off Denmark in September): squares
            # of ice on the sea and holes in the clouds, where the microwaves see no ice around
            # (a hemisphere without its file keeps MODIS's)
            from .seaice import concentration_grid, covered

            near = concentration_grid(sea_ice_conc, lat_max, lon_min, h, w, deg,
                                      grow_km=o["sea_ice_near_km"]) >= 0.15
            sea_ice &= near | ~covered(sea_ice_conc, lat)[:, None]
            del near
    # the sea ice's reflectance on the day, per hemisphere: a low percentile of the day over
    # what MODIS saw clear (the clouds that drifted over it since only brighten)
    sea_ice_rgb = {}
    fit_ice_rgb = {}  # the colours this build used (fits.npz)
    ice_rgb = np.empty((h, 1, 3), np.float32)
    for name, hemisphere in (("north", lat >= 0), ("south", lat < 0)):
        day_on = sea_ice & hemisphere[:, None] & saw
        if fixed is not None:
            rgb = np.asarray(fixed[f"ice_rgb_{name}"], np.float32)
        else:
            rgb = (np.percentile(total[day_on], o["sea_ice_percentile"], axis=0)
                   if np.count_nonzero(day_on) >= 1000
                   else np.array(o["sea_ice_reflectance"]))  # fmt: skip
        fit_ice_rgb[name] = np.asarray(rgb, np.float32)
        ice_rgb[hemisphere] = rgb
        if (sea_ice & hemisphere[:, None]).any() or sea_ice_conc:
            sea_ice_rgb[name] = [round(float(x), 4) for x in rgb]
    # the day's concentration from microwaves (through the clouds): under the clouds the
    # background is the ice, not the dark sea (the ice was taken for cloud where MODIS did
    # not see it); below 15 % (the extent's threshold) open water
    conc = np.zeros(water.shape, np.float32)
    if sea_ice_conc:
        from .seaice import concentration_grid

        conc = concentration_grid(sea_ice_conc, lat_max, lon_min, h, w, deg)
        conc = np.where(water & (conc >= 0.15), conc, 0.0).astype(np.float32)
    conc = np.maximum(conc, sea_ice.astype(np.float32))
    rb_water = conc[..., None] * ice_rgb + (1 - conc[..., None]) * rb_water
    own_water = np.clip((total - rb_water) / np.clip(1 - rb_water, 0.1, None), 0, 1)
    # shallow sea: a coloured excess over the water's background is the bottom seen through
    # it (reefs, banks), surface and not cloud; clouds are grey. Only over a shallow sea floor
    # (a coloured haze of dust over the deep sea stays as it was)
    shallow = shallow_rgb = None
    if terrain and o["shallow_depth"]:
        depth = -terrain_patch(terrain, lat_max, lon_min, h, w, deg, floor=None)
        d0, d1 = o["shallow_depth"]
        shallow = np.clip((d1 - depth) / (d1 - d0), 0, 1).astype(np.float32)
        del depth
        # not on the texels beside the land: there the day's coast, a texel off the mask's
        # (geolocation), is a coloured excess too (a fringe of the land's colour on the sea)
        open_sea = cv2.erode(water.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        shallow *= open_sea & (conc == 0)
        del open_sea
        if inland is not None:
            shallow *= ~inland
        excess = np.maximum(total - rb_water, 0.0)
        c0, c1 = o["shallow_chroma"]
        shallow *= np.clip((saturation(excess) - c0) / (c1 - c0), 0, 1)
        own_water *= (1 - shallow)[..., None]
        shallow_rgb = shallow[..., None] * excess
        del excess
    lake_day = None
    if inland is not None and inland.any():
        # the day's colour of a lake where its excess over that background is below
        # `lake_clear`: a cloud or the satellite's glint over it (the renderer draws its own)
        lake_day = np.clip(1 - luma(own_water[inland]) / o["lake_clear"], 0, 1)
    own = np.where(water[..., None], own_water, own)
    own = np.where(sea_ice[..., None], 0.0, own)  # MODIS saw it clear
    if terrain and o["shallow_depth_m"] > 0:
        # a sea floor seen through the water (reefs, atolls' rims, banks) is brighter on every
        # day: the 90th percentile of its excess in each block is the floor's, not cloud, as
        # far as the month's clear days have it over this day's background
        shoal = shallow_share(terrain, lat_max, lon_min, h, w, deg, o["shallow_depth_m"]) > 0.05
        floor = water & ~sea_ice & (inland is None or ~inland) & shoal
        del shoal
        seen_clear = np.float32(o["shallow_level_max"])
        if comp is not None:
            seen_clear = np.where(comp_ok, luma(np.clip(
                (comp - rb_water) / np.clip(1 - rb_water, 0.1, None), 0, 1)), seen_clear)
        own = shallow_bottom_clouds(own, water, floor, deg, o["shallow_block_km"],
                                    o["shallow_margin_km"], o["shallow_percentile"], seen_clear)
        del floor, seen_clear
    del rb_water, own_water, background, lake_background
    # water surface: the Blue Marble's shading of shallow seas relative to its deep ocean (the
    # median of the water), in linear light, on a clear ocean's reflectance
    lin = srgb_decode(clear.astype(np.float32) / 255)
    deep = (np.asarray(fixed["deep"], np.float32) if fixed is not None
            else np.array([np.median(lin[..., c][water]) if water.any() else 1.0
                           for c in range(3)], np.float32))  # fmt: skip
    surface_water = (np.array(o["ocean_reflectance"], np.float32)
                     * lin / np.maximum(deep, 1e-4))  # fmt: skip
    if unshaded is not None:
        surface_water[unshaded] = np.array(o["ocean_reflectance"], np.float32)
        del unshaded
    # at most 0.15 (turbid shallows), scaled as a whole: a clip per channel turned the
    # brightest shallows grey
    surface_water *= np.minimum(1.0, 0.15 / np.maximum(surface_water.max(axis=-1,
                                                                         keepdims=True), 1e-6))
    shallow_fraction = 0.0
    if shallow_rgb is not None:
        surface_water += shallow_rgb  # the bottom of the shallow sea, as the day saw it
        shallow_fraction = float((shallow[::7, ::7] > 0.5).mean())
        del shallow_rgb, shallow
    inland_fraction = 0.0
    if lake_day is not None:
        # inland water: the day's colour where it saw it clear, else the clear composite's
        # (the Blue Marble's shading of the sea means nothing on a lake); both at the top of
        # the atmosphere, taken to the surface as the deep ocean's reflectance plus the excess
        # over the region's darkest lakes (lake_floor); without either, the deep ocean's
        deep_rgb = np.asarray(o["ocean_reflectance"], np.float32)
        ys, xs = np.nonzero(inland)
        seen = lake_day
        lake = total[inland]
        if comp is not None:
            m = mix[inland]
            lake = lake_day[:, None] * lake + (1 - lake_day[:, None]) * comp[inland]
            seen = lake_day + (1 - lake_day) * m[:, 0]
        ok = seen > 0.5
        floor = (lake_floor(lake[ok], ys[ok], xs[ok], (h, w), o["glint_block"], at=(ys, xs))
                 if ok.any() else deep_rgb)  # fmt: skip
        excess = np.maximum(lake - floor, 0.0)
        # a bright grey excess is a cloud the composite kept too (its clear days are few
        # where clouds come every day): bright from `lake_clear` over 0.03 more, grey by its
        # saturation (lake_excess_chroma); a coloured one is the lake (salt pans, evaporation
        # ponds, sediment)
        c0, c1 = o["lake_excess_chroma"]
        cloudy = (np.clip((luma(excess) - o["lake_clear"]) / 0.03, 0, 1)
                  * np.clip((c1 - saturation(excess)) / (c1 - c0), 0, 1))  # fmt: skip
        seen = seen * (1 - cloudy)
        lake = seen[:, None] * (deep_rgb + excess) + (1 - seen[:, None]) * deep_rgb
        surface_water[inland] = np.minimum(lake, 0.15)
        inland_fraction = float(inland[::7, ::7].mean())
        del lake, lake_day, seen, floor, ys, xs, ok, excess, cloudy
    bm_land = np.array(o["land_gain"], np.float32) * lin + np.array(o["land_offset"], np.float32)
    surface_land = bm_land if comp_ok is None else mix * comp + (1 - mix) * bm_land
    nbar_meta = None
    if nbar:
        # the land's level and colour from MODIS's NBAR (GIBS's enhanced true colour is biased
        # over dark soils); the composite's texture below 500 m, and the composite scaled to
        # it in its gaps. The clouds' background (rb, above) keeps GIBS's own coding
        from . import nbar as modis

        km = deg * math.pi / 180 * modis.R_SPHERE / 1000
        source = modis.choose(nbar, km) if isinstance(nbar, dict) else Path(nbar)
        if source is not None:
            grid = modis.grid(source, lat_max, lon_min, h, w, deg)
            surface_land, stats = modis.albedo(surface_land, grid, km, o["composite_feather"])
            ok = np.isfinite(grid).all(axis=-1)
            nbar_meta = {"source": str(source), "product": modis.product_id(day.date()),
                         "px": int(Path(source).name), "pixel_km":
                         round(modis.pixel_km(int(Path(source).name)), 4),
                         "land_valid_fraction": float(ok[land][::7].mean()) if land.any() else 0.0,
                         "texture_km": modis.TEXTURE_KM, "texture_clip": list(modis.TEXTURE_CLIP),
                         "gap_gain_km": modis.GAIN_KM, "attribution": modis.ATTRIBUTION,
                         **stats}  # fmt: skip
            del grid, ok
    ice_fit = None
    ice_table = None
    if ice.any():
        # the ice's own mapping onto the day (its lower envelope: clouds over it only
        # brighten), on the pixels the day saw; a fixed gain where too few or implausible
        ice_seen = ice & (channel_max(total) > 0.05)
        surface_ice = None
        if fixed is not None:
            if fixed["ice_table"].size:
                ice_table = fixed["ice_table"]
                surface_ice = np.stack([ice_table[clear[..., c], c] for c in range(3)], axis=-1)
        elif ice_seen.sum() >= 1000:
            table, ice_fit = clear_mapping(clear, total, ice_seen)
            white = table[255]
            if np.all((white > 0.5) & (white <= 1.0)):
                surface_ice = np.stack([table[clear[..., c], c] for c in range(3)], axis=-1)
                ice_table = table
            else:
                ice_fit = None
        if surface_ice is None:
            surface_ice = o["ice_fallback_gain"] * lin
        surface_land = np.where(ice[..., None], surface_ice, surface_land)
        del ice_seen, surface_ice
    if snow.any():
        # the snow as the day saw it
        surface_land = np.where(snow[..., None], total, surface_land)
    del lin, comp, mix, bm_land, comp_white
    surface_water = conc[..., None] * ice_rgb + (1 - conc[..., None]) * surface_water
    surface_full = np.where(land[..., None], surface_land, surface_water)
    # the shares of each texel's area (fractions.png, 8 bits): R open water (the sun glint),
    # G ice and snow (land ice, and the sea ice's concentration over the water); the rest is
    # snow-free land (its bidirectional reflectance)
    sea_conc = np.where(water, conc, 0.0)
    open_water = water_area * (1 - sea_conc)
    ice_share = (ice | snow) * (1 - water_area) + water_area * sea_conc
    fractions = np.zeros((h, w, 3), np.uint8)
    fractions[..., 0] = np.clip(open_water * 255 + 0.5, 0, 255).astype(np.uint8)
    fractions[..., 1] = np.clip(ice_share * 255 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(str(output / "fractions.png"), fractions[..., ::-1])
    water_area_fraction = float(water_area[::7, ::7].mean())
    del sea_conc, open_water, ice_share, fractions, water_area
    del surface_land, surface_water
    encoded = (srgb_encode(surface_full) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(output / "surface.png"), encoded[..., ::-1])
    np.savez(output / "fits.npz", mapping=mapping, water_map=water_map,
             land_fit=np.asarray(land_fit, np.float64), deep_code=np.asarray(deep_code),
             deep=deep, ice_table=np.zeros(0) if ice_table is None else ice_table,
             **{f"ice_rgb_{k}": v for k, v in fit_ice_rgb.items()})  # fmt: skip
    del surface_full, encoded
    land_fraction = float(land[::7, ::7].mean())
    ice_fraction = float(ice[::7, ::7].mean())
    sea_ice_fraction = float(sea_ice[::7, ::7].mean())
    sea_ice_conc_fraction = float((conc[::7, ::7] > 0).mean())
    del conc
    if terrain and extras:
        # the sea stays flat at 0 m; inland water keeps the relief's level (a lake at 0 m drew
        # cliffs on its shores)
        relief[water if inland is None else water & ~inland] = 0.0
        np.save(output / "terrain.npy", relief.astype(np.float16))
        del relief
    del clear
    columns = None
    if cloud_props and (extras or o["tops"]):
        from .cloudprops import decode

        props = []
        for layer in (CLOUD_TOP, CLOUD_COT):
            grid, meta = decode(Path(cloud_props) / layer / cloud_props_date / "6",
                                Path(cloud_props) / "colormaps" / f"{COLORMAPS[layer]}.xml",
                                props_box)  # fmt: skip
            grid = to_patch_grid(grid, meta, lat_max, lon_min, h, w, deg)
            # the strip of another day: that day's retrieval where it was downloaded
            other = (Path(cloud_props) / layer / strip[3] / "6") if strip and len(strip) > 3 \
                else None  # fmt: skip
            if other is not None and from_strip.any() and other.exists():
                grid_o, meta_o = decode(other, Path(cloud_props) / "colormaps"
                                        / f"{COLORMAPS[layer]}.xml", props_box)  # fmt: skip
                grid_o = to_patch_grid(grid_o, meta_o, lat_max, lon_min, h, w, deg)
                grid[:, from_strip] = grid_o[:, from_strip]
                del grid_o
            else:
                grid[:, from_strip] = np.nan  # another day's clouds there
            props.append(grid)
        luma_own = luma(own)
        r_own = np.clip(luma_own, 0.02, 0.9)
        tau_own = 2 * r_own / ((1 - 0.85) * (1 - r_own))
        top_m, thick_m, cirrus = cloud_columns(props[0], props[1], luma_own > 0.03, deg, tau_own)
        if o["tops"]:
            top_s, thick_s = smooth_columns(top_m, thick_m, luma_own, deg, o["tops_smooth_km"])
            f = 1 if extras else int(o["tops_downsample"])
            if f > 1:
                size_f = (max(1, w // f), max(1, h // f))
                top_s = cv2.resize(top_s, size_f, interpolation=cv2.INTER_AREA)
                thick_s = cv2.resize(thick_s, size_f, interpolation=cv2.INTER_AREA)
            np.save(output / "tops.npy", top_s.astype(np.float16))
            np.save(output / "thick.npy", thick_s.astype(np.float16))
            del top_s, thick_s
        if not extras:  # the global layer: the retrieval's other maps are the patches'
            columns = {"tops": bool(o["tops"]),
                       "top_km_p10_50_90": (np.percentile(top_m[luma_own > 0.03], [10, 50, 90])
                                            / 1000).round(2).tolist()
                       if (luma_own > 0.03).any() else None}  # fmt: skip
            del props, top_m, thick_m, cirrus, luma_own, r_own, tau_own
    if cloud_props and extras:
        np.save(output / "cirrus.npy", cirrus)
        veil_tau = veil_optical_depth(props[0], props[1], deg, thin_tau=o["veil_thin_tau"])
        np.save(output / "veil_tau.npy", veil_tau.astype(np.float16))
        np.save(output / "cot.npy", cot_texture(props[1], deg).astype(np.float16))
        halo = veil_halo(props[0], deg, o["veil_halo_km"], o["veil_halo_tau"], lat_max)
        np.save(output / "veil_halo_tau.npy", halo.astype(np.float16))
        del halo, thick_m
        columns = {"retrieved_fraction": float(np.isfinite(props[0][::7, ::7]).mean()),
                   "veil_fraction": float((veil_tau[::7, ::7] > 0.05).mean()),
                   "cirrus_fraction_of_clouds": float(cirrus[::7, ::7].sum()
                                                      / max(1, (luma_own[::7, ::7] > 0.03).sum())),
                   "top_km_p10_50_90": (np.percentile(top_m[luma_own > 0.03], [10, 50, 90])
                                        / 1000).round(2).tolist()
                   if (luma_own > 0.03).any() else None}  # fmt: skip
        del props, top_m, cirrus, veil_tau
    # clouds are white: the own colour keeps at most +-`own_chroma` of its luminance (per
    # channel, (R - Rb) / (1 - Rb) drew coloured specks where one channel nearly matched)
    lum_own = luma(own)[..., None]
    own = lum_own + np.clip(own - lum_own, -o["own_chroma"] * lum_own, o["own_chroma"] * lum_own)
    del lum_own
    encoded = (srgb_encode(own) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(output / "own.png"), encoded[..., ::-1])
    own_luma = luma(own)
    from .. import __version__

    meta = {
        "box_deg": {"lat_min": lat_min, "lat_max": lat_max, "lon_min": lon_min,
                    "lon_max": lon_max},
        "shape": [h, w], "deg_per_px": deg, "level": level, "day": day.date().isoformat(),
        "source": str(tiles_dir), "tiles": len(rows) * len(cols),
        "stretch_assumed": {"in": STRETCH_IN.tolist(), "out": STRETCH_OUT.tolist(),
                            "full_scale_reflectance": 1.1},
        "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in o.items()},
        "strip": None if not strip else {"tiles": str(strip[0]), "lon": float(strip[1]),
                                         "side": strip[2] if len(strip) > 2 else "west",
                                         "day": strip[3] if len(strip) > 3 else None},
        "glint_fraction": float((glint[::7, ::7] > 0.5).mean()),
        "own_luminance": {f"p{q}": float(np.percentile(own_luma[::7, ::7], q))
                          for q in (50, 75, 90, 99)},
        "encoding": "own reflectance and clear surface, sRGB transfer, 8 bits",
        "clear_tiles": str(clear_tiles), "land_fraction": land_fraction,
        "water_area_fraction": water_area_fraction,
        "fractions": "fractions.png: R open water, G ice and snow (shares of the texel, x 255)",
        "water_mask": str(water_tiles) if water_tiles is not None else "the Blue Marble's colour",
        "inland_water_fraction": inland_fraction, "shallow_sea_fraction": shallow_fraction,
        "land_mapping_rgb": mapping[::16].tolist(), "land_fit_gain_offset": land_fit,
        "ice_fraction": ice_fraction, "ice_fit_gain_offset": ice_fit,
        "sea_ice": str(sea_ice_tiles) if sea_ice_tiles else None,
        "sea_ice_fraction": sea_ice_fraction, "sea_ice_reflectance": sea_ice_rgb,
        "sea_ice_concentration": [str(x) for x in sea_ice_conc] if sea_ice_conc else None,
        "sea_ice_concentration_fraction": sea_ice_conc_fraction,
        "clear_composite": str(clear_composite) if clear_composite else None,
        "composite_land_fraction": composite_fraction,
        "nbar": nbar_meta,
        "terrain": str(terrain) if terrain else None,
        "cloud_props": str(cloud_props) if cloud_props else None,
        "seams": None if seam_fraction is None else {
            "merged": [str(x) for x in merge_tiles], "seam_km": o["seam_km"],
            "share_from_others": seam_fraction},
        "cloud_columns": columns,
        "attribution": ATTRIBUTION + "; NASA Earth Observatory Blue Marble"
                       + ("; NOAA NCEI ETOPO 2022" if terrain else "")
                       + (f"; {nbar_meta['attribution']}" if nbar_meta else ""),
        "command": sys.argv, "orbital_worlds": __version__,
    }  # fmt: skip
    (output / "patch.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta
