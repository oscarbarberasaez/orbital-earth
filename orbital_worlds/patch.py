"""Regional high-resolution patch of clouds and surface (built by `orbital_worlds.data.patch`).

A patch folder holds, on a latitude/longitude grid over a box:

- own.png: the clouds' own reflectance (sRGB-encoded, 8 bits), from a VIIRS day;
- surface.png: the clear surface (land and water), sRGB-encoded;
- terrain.npy: elevation (m, float16) for the relief shading of the land;
- cirrus.npy, veil_tau.npy, veil_halo_tau.npy: the cirrus mask and the optical depths of the
  thin high clouds (from the day's cloud retrieval), drawn as a fibrous veil;
- cot.npy: the relative texture of the retrieved cloud optical thickness (relief of the decks);
- patch.json: the box, the resolution and the provenance.

Inside its box the patch replaces the global clouds and surface. Its clouds stand on a uniform
top (`patch_low_top_m`) as a volume; the cirrus are a two-dimensional veil above them.
"""

import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ._core import EARTH_RADIUS as R0
from ._core import LUMA, blur_edge, pace, srgb_decode_table, texel_load, texel_store, value_noise
from .globe import own_tau_colour


class Patch(NamedTuple):
    """A loaded patch on the device. Angles in radians (0-d float64 tensors on the device: as
    Python floats the compiled kernels took them for constants and were compiled anew for
    every patch, ~35 s); maps (H, W) on the patch grid."""

    lat0: torch.Tensor
    lat1: torch.Tensor
    lon0: torch.Tensor
    span: torch.Tensor
    cover: torch.Tensor  # cloud coverage (float16)
    tau: torch.Tensor  # cloud optical depth (float16)
    atlas: torch.Tensor  # cloud colour pyramid (n, 3, float16)
    levels: torch.Tensor  # (offset, height, width) of each level
    top: torch.Tensor  # cloud top (m, float16)
    clear: tuple  # the clear surface, three (H, W) float16 maps, or ()
    relief: tuple  # cloud relief: height (m), east and north slopes
    terrain: tuple | None  # terrain east and north slopes, or None
    veil: torch.Tensor | None  # cirrus veil optical depth, or None
    thick: torch.Tensor | None = None  # cloud geometric thickness (m, float16), or None
    # fading into the global layer (_core.patch_weight): its texel (m), the width of the
    # fade around the focus (rad) and the focus (lat0, lat1, lon0, span; rad, set for each
    # view), or None (a hard box)
    fade: torch.Tensor | None = None
    feather: torch.Tensor | None = None
    focus: torch.Tensor | None = None
    # the texels' shares of open water and of ice and snow, two (H, W) float16 maps, or ()
    fractions: tuple = ()
    # cumulus smaller than the texel (subtexel_cumulus): (scales (m), seed, width, table,
    # dome), or None; `cover` is then each texel's cloudy share f
    subtexel: tuple | None = None


def _read_rgb(path):
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image[..., ::-1].copy()


PATCH_MAPS = ("tops", "thick", "cirrus", "veil_tau", "veil_halo_tau", "cot", "terrain")


def load_patch(folder, atm, g, texture_dtype=torch.float16):
    """The patch in `folder` for the volume clouds of asymmetry `g`, with the settings of the
    atmosphere `atm` (see `patch_from_arrays`)."""
    folder = Path(folder).expanduser()
    meta = json.loads((folder / "patch.json").read_text(encoding="utf-8"))
    arrays = {"own": _read_rgb(folder / "own.png")}
    if (folder / "surface.png").exists():
        arrays["surface"] = _read_rgb(folder / "surface.png")
    if (folder / "fractions.png").exists():
        arrays["fractions"] = _read_rgb(folder / "fractions.png")[..., :2]
    for name in PATCH_MAPS:
        if (folder / f"{name}.npy").exists():
            arrays[name] = np.load(folder / f"{name}.npy")
    return patch_from_arrays(arrays, meta, atm, g, texture_dtype)


def patch_from_arrays(arrays, meta, atm, g, texture_dtype=torch.float16, veil_wide=None):
    """A patch from its maps (`arrays`: "own" and "surface", 8-bit sRGB codes (H, W, 3, RGB);
    the PATCH_MAPS present; NumPy arrays or tensors) on the grid of `meta` ("box_deg",
    "deg_per_px"), for the volume clouds of asymmetry `g`, with the settings of the
    atmosphere `atm`: coverage (a smooth step of the own luminance over `patch_cover`), optical
    depth and colour from the own reflectance (globe.own_tau_colour, with the satellite's Sun at
    each row's latitude on meta's "day"), and the colour's pyramid (stored as
    `texture_dtype`: float16, or uint8 sRGB codes, see `_core.texel_store`). `veil_wide`: the
    cirrus veil's orientation source around the patch (cirrus_veil's `wide`), or None."""
    device = atm.device
    lut = torch.tensor(srgb_decode_table(), dtype=torch.float32, device=device)
    pixels = torch.as_tensor(arrays["own"], device=device)  # sRGB codes, or linear floats
    height, width = pixels.shape[:2]
    luma = torch.tensor(LUMA, dtype=torch.float32, device=device)
    colour = torch.empty((height, width, 3), dtype=texture_dtype, device=device)
    cover = torch.empty((height, width), dtype=torch.float16, device=device)
    tau_map = torch.empty((height, width), dtype=torch.float16, device=device)
    r_own = torch.empty((height, width), dtype=torch.float16, device=device)
    sub = atm.subtexel
    share = torch.empty((height, width), dtype=torch.float16, device=device) if sub else None
    lat_max = math.radians(meta["box_deg"]["lat_max"])
    lat_step = math.radians(meta["deg_per_px"])
    c0, c1 = atm.patch_cover
    rows = max(1, (1 << 23) // width)
    for r0 in range(0, height, rows):
        own = (pixels[r0 : r0 + rows].float() if pixels.is_floating_point()
               else lut[pixels[r0 : r0 + rows].long()])  # fmt: skip
        lum = torch.clamp(own @ luma, min=1e-4)[..., None]
        tint = torch.clamp(own / lum, 1 - atm.cloud_tint, 1 + atm.cloud_tint)
        r = torch.clamp(lum, 0.02, 0.9)
        n = r.shape[0]
        lat = lat_max - (torch.arange(r0, r0 + n, dtype=torch.float32, device=device)
                         + 0.5) * lat_step  # fmt: skip
        x = torch.clamp((lum[..., 0] - c0) / (c1 - c0), 0, 1)
        c = x * x * (3 - 2 * x)
        cover[r0 : r0 + rows] = c.half()
        r_eff = r
        if sub:  # a texel dimmer than a cumulus: that cumulus over a share of it
            r_eff = torch.clamp(r, min=sub["r_c"])
            share[r0 : r0 + rows] = (c * (r / r_eff)[..., 0]).half()
        tau, white = own_tau_colour(atm, r_eff, g, lat[:, None, None], meta.get("day"))
        colour[r0 : r0 + rows] = texel_store(torch.clamp(white * tint, max=1.0), texture_dtype)
        tau_map[r0 : r0 + rows] = tau[..., 0].half()
        r_own[r0 : r0 + rows] = r[..., 0].half()
        pace()
    del pixels
    blocks, levels, offset, level = [], [], 0, colour
    while True:
        h, w = level.shape[:2]
        blocks.append(level.reshape(-1, 3))
        levels.append((offset, h, w))
        offset += h * w
        if h < 4 or w < 4:
            break
        nxt = torch.empty((h // 2, w // 2, 3), dtype=texture_dtype, device=device)
        step = max(1, (1 << 21) // w)  # by blocks of rows (GPU memory)
        for r in range(0, h // 2, step):
            n = min(step, h // 2 - r)
            src = texel_load(level[2 * r : 2 * (r + n), : w // 2 * 2])
            nxt[r : r + n] = texel_store(src.reshape(n, 2, w // 2, 2, 3).mean(dim=(1, 3)),
                                         texture_dtype)  # fmt: skip
            pace()
        level = nxt
    atlas = torch.cat(blocks)
    pace()
    del blocks, level, colour
    levels = torch.tensor(levels, dtype=torch.int64, device=device)
    box = meta["box_deg"]
    lat0, lat1 = math.radians(box["lat_min"]), math.radians(box["lat_max"])
    lon0 = math.radians((box["lon_min"] + 180.0) % 360.0 - 180.0)
    span = math.radians(box["lon_max"] - box["lon_min"])
    top = torch.full((height, width), atm.low_top, dtype=torch.float16, device=device)
    # without the day's tops and thicknesses: the uniform top, 2 km thick (not the globe's)
    thick = torch.full((height, width), atm.low_top, dtype=torch.float16, device=device)
    if atm.real_tops and "tops" in arrays and "thick" in arrays:
        # the day's retrieved tops and thicknesses (the builder's smooth_columns)
        top = torch.as_tensor(arrays["tops"], device=device).half()
        thick = torch.as_tensor(arrays["thick"], device=device).half()
    clear = ()
    if atm.patch_surface and "surface" in arrays:
        codes = torch.as_tensor(arrays["surface"], device=device)
        clear = []
        for c in range(3):
            clear.append(lut[codes[..., c].long()].half().contiguous())
            pace()
        clear = tuple(clear)
        del codes
    fractions = ()
    if atm.patch_surface and "fractions" in arrays:  # open water and ice, x 255
        codes = torch.as_tensor(arrays["fractions"], device=device)
        fractions = tuple((codes[..., c].float() / 255.0).half().contiguous() for c in range(2))
        del codes
        pace()
    veil_map = None
    if atm.cirrus and "cirrus" in arrays:
        mask = torch.as_tensor(arrays["cirrus"], device=device)
        # the retrieval's thin high clouds, handed over in a list so that cirrus_veil can
        # free them once used
        held = [veil_arrays_tau(atm, arrays, device)]
        deg = meta["deg_per_px"]
        origin = (round((90.0 - meta["box_deg"]["lat_max"]) / deg),
                  round((meta["box_deg"]["lon_min"] + 180.0) / deg))  # fmt: skip
        veil_map = cirrus_veil(atm, mask, r_own, held, origin, veil_wide)
        del mask
    heights = None
    if atm.cot_texture > 0 and "cot" in arrays:
        # float16 on disk, to float32 per block of rows (pointwise: the same values as whole
        # maps, which would not fit the GPU for a large patch)
        cot_all = torch.as_tensor(arrays["cot"], device=device)
        heights = torch.empty((height, width), device=device)
        step = max(1, (1 << 22) // width)
        for r0 in range(0, height, step):
            part = slice(r0, r0 + step)
            cot = cot_all[part].float()
            r = r_own[part].float()
            # bright decks (r from ~0.45, near saturation) where the retrieval saw a cloud: the
            # tops rise and sink with its relative texture, H (1 + k ln ratio), k 0.3 x
            # `cloud_texture_cot` (a doubled thickness ~ +20 %, ~400 m on a deck)
            w = torch.clamp((r - 0.45) / 0.25, 0, 1)
            w = w * w * (3 - 2 * w) * (cot > 0)
            lift = 1 + 0.3 * atm.cot_texture * w * torch.log(torch.clamp(cot, min=0.25))
            heights[part] = atm.relief_m * r * cover[part].float() * lift
            pace()
        del cot_all, cot, r, w, lift
    held = [heights]
    del heights
    relief = relief_maps(atm, cover, r_own, meta, held)
    del r_own
    terrain = (terrain_slopes(arrays["terrain"], meta, device)
               if atm.terrain_shading and "terrain" in arrays else None)  # fmt: skip
    box = [torch.tensor(x, dtype=torch.float64, device=device) for x in (lat0, lat1, lon0, span)]
    subtexel = None
    if sub:  # the clouds' coverage is each texel's cloudy share (the relief keeps the cover)
        cover = share
        subtexel = subtexel_params(sub, device)
    return Patch(*box, cover, tau_map, atlas, levels, top, clear, relief, terrain, veil_map,
                 thick, fractions=fractions, subtexel=subtexel)  # fmt: skip


SUBTEXEL_OCTAVES = 3  # the cumulus' noise: cells of ell, ell / 2, ell / 4, weights 1, 1/2, 1/4
SUBTEXEL_TABLE = 129  # the threshold's table: f = 0, 1/128, ..., 1


def subtexel_noise(unit, scales, seed):
    """The cumulus' noise in [-1, 1] at points of the ground (unit vectors (N, 3), float32):
    value noise (_core.value_noise) of cells `scales` (m) on the sphere of radius R0, octave i
    with seed + i and weight 1 / 2^i, normalised."""
    points = unit * R0
    n = torch.zeros(len(unit), dtype=unit.dtype, device=unit.device)
    norm = 0.0
    for i, scale in enumerate(scales):
        n = n + value_noise(points, scale, seed + i) / 2**i
        norm += 1 / 2**i
    return n / norm


def subtexel_table(scales, seed, width, n=SUBTEXEL_TABLE, samples=1 << 20):
    """The thresholds t (n, float32, CPU) for cloudy shares f = 0, 1/(n-1), ..., 1: the
    cover B = clamp((noise - t) / width + 1/2, 0, 1) has mean f over the ground (the noise's
    distribution sampled on 2^20 points over 1000 x 1000 of its largest cells; bisection)."""
    side = int(round(math.sqrt(samples)))
    span = 1000.0 * max(scales) / R0  # rad
    a = (torch.arange(side, dtype=torch.float64) + 0.5) / side * span
    lat, lon = torch.meshgrid(0.3 + a, 0.7 + a, indexing="ij")
    lat, lon = lat.reshape(-1), lon.reshape(-1)
    unit = torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon),
                        torch.sin(lat)], dim=1).float()  # fmt: skip
    noise = subtexel_noise(unit, scales, seed).double()
    f = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    lo = torch.full((n,), -1.0 - width, dtype=torch.float64)  # mean 1 at t = lo
    hi = torch.full((n,), 1.0 + width, dtype=torch.float64)  # mean 0 at t = hi
    noise, _ = torch.sort(noise)
    sums = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(noise, 0)])
    count = len(noise)

    def mean_cover(t):  # mean of clamp((noise - t) / width + 1/2, 0, 1), from the sorted noise
        a = torch.searchsorted(noise, t - width / 2)
        b = torch.searchsorted(noise, t + width / 2)
        ramp = (sums[b] - sums[a] - (b - a) * (t - width / 2)) / width
        return ((count - b) + ramp) / count

    for _ in range(50):
        t = 0.5 * (lo + hi)
        mean = mean_cover(t)
        more = mean > f  # too much cover: raise the threshold
        lo = torch.where(more, t, lo)
        hi = torch.where(more, hi, t)
    t = 0.5 * (lo + hi)
    t[0], t[-1] = 1.0 + width, -1.0 - width
    return t.float()


_SUBTEXEL_TABLES = {}


def subtexel_params(sub, device):
    """Patch.subtexel from the atmosphere's `subtexel` options (atmosphere.py)."""
    ell = sub["ell_m"]
    scales = tuple(ell / 2**i for i in range(SUBTEXEL_OCTAVES))
    key = (scales, sub["seed"], sub["width"])
    if key not in _SUBTEXEL_TABLES:
        _SUBTEXEL_TABLES[key] = subtexel_table(*key)
    return (scales, sub["seed"], sub["width"], _SUBTEXEL_TABLES[key].to(device),
            sub.get("dome", 0.0))


SUBTEXEL_DOME_MIN = 0.1  # a cumulus' height at its edge, of its column's


def subtexel_cover(f, unit, subtexel):
    """The cloud's cover at ground points (unit vectors (N, 3)) of cloudy shares f (N): the
    noise above the share's threshold (subtexel_table), a soft step of `width`; and the share
    q of its column's thickness the cumulus fills from the base (a dome: sqrt of the noise
    above the threshold over `dome`, at least SUBTEXEL_DOME_MIN; 1 with no dome, a full
    texel, f = 1, or none, f = 0: there the global layer's column blends in unchanged)."""
    scales, seed, width, table, dome = subtexel
    n = subtexel_noise(unit, scales, seed)
    x = torch.clamp(f, 0, 1) * (len(table) - 1)
    i0 = torch.clamp(torch.floor(x).long(), max=len(table) - 2)
    a = x - i0
    above = n - (table[i0] * (1 - a) + table[i0 + 1] * a)
    cover = torch.clamp(above / width + 0.5, 0, 1)
    if dome <= 0:
        return cover, torch.ones_like(cover)
    q = torch.sqrt(torch.clamp(above / dome, SUBTEXEL_DOME_MIN**2, 1.0))
    return cover, torch.where((f >= 1) | (f <= 0), 1.0, q)


VEIL_Q = 8  # the cirrus veil's orientation grid: 1/8 of the texels


def own_reflectance(own):
    """The clouds' own reflectance r (float32) of linear own reflectances (..., 3): the
    luminance clamped to [0.02, 0.9] (patch_from_arrays)."""
    luma = torch.tensor(LUMA, dtype=torch.float32, device=own.device)
    return torch.clamp(torch.clamp(own @ luma, min=1e-4), 0.02, 0.9)


def veil_arrays_tau(atm, arrays, device):
    """The retrieval's veil optical depth of a patch's maps and the halo's (thin outflow
    around the high clouds; None without it or with `cirrus_halo` 0), or None."""
    if "veil_tau" not in arrays:
        return None
    veil_tau = torch.as_tensor(arrays["veil_tau"], device=device).float()
    halo = None
    if atm.cirrus_halo and "veil_halo_tau" in arrays:
        halo = torch.as_tensor(arrays["veil_halo_tau"], device=device).float()
        halo.mul_(atm.cirrus_halo)
    return veil_tau, halo


def veil_source(atm, mask, r_own, veil_tau=None, share=False):
    """The cirrus veil's sheet before its streaks (cirrus_veil): tau_v = max(sheet, alpha
    tau_own,ice, halo) (float32, H x W), r_own the own reflectance (H x W), `veil_tau` the
    retrieval's and the halo's (veil_arrays_tau). `share`: also the share (H x W) of tau_v
    that is cirrus (the retrieval's or the visible texels'), not the halo alone."""
    rows, cols = r_own.shape
    block = max(1, (1 << 22) // cols)
    alpha = blur_edge(mask.float(), 3.0)
    tau_v = torch.empty_like(alpha)
    for r0 in range(0, rows, block):
        r = torch.clamp(r_own[r0 : r0 + block].float(), 0, 0.9)
        tau_v[r0 : r0 + block] = (alpha[r0 : r0 + block] * 2 * r
                                  / ((1 - r) * (1 - atm.cirrus_g)))  # fmt: skip
    pace()
    del alpha, r
    halo = None
    if veil_tau is not None:
        veil_tau, halo = veil_tau if isinstance(veil_tau, tuple) else (veil_tau, None)
        # a continuous sheet: the retrieval is 1 km, stepped by its colormap and minutes away
        # from the image; the fibres give the detail
        sheet = torch.clamp(blur_edge(veil_tau, atm.veil_smooth), max=atm.veil_max_tau)
        del veil_tau
        torch.maximum(tau_v, sheet, out=tau_v)
        del sheet
        pace()
    if halo is None:
        return (tau_v, torch.ones_like(tau_v)) if share else tau_v
    cirrus = tau_v.clone() if share else None
    torch.maximum(tau_v, halo, out=tau_v)  # (the halo is smooth: kilometres, not texels)
    del halo
    if not share:
        return tau_v
    return tau_v, torch.clamp(cirrus / torch.clamp(tau_v, min=1e-6), 0, 1)


def veil_block_coarse(atm, arrays, device):
    """One block's veil sheet (veil_source, the block on its own) averaged over VEIL_Q x VEIL_Q
    texels: the source of the streaks' orientation around a tiled patch (cirrus_veil's
    `wide`), float32 on the host; None without cirrus maps."""
    if "cirrus" not in arrays or "own" not in arrays:
        return None
    lut = torch.tensor(srgb_decode_table(), dtype=torch.float32, device=device)
    own = torch.as_tensor(arrays["own"], device=device)
    own = own.float() if own.is_floating_point() else lut[own.long()]
    r_own = own_reflectance(own).half()  # stored as patch_from_arrays stores it
    del own
    mask = torch.as_tensor(arrays["cirrus"], device=device)
    tau_v = veil_source(atm, mask, r_own, veil_arrays_tau(atm, arrays, device))
    return F.avg_pool2d(tau_v[None, None], VEIL_Q, ceil_mode=True)[0, 0].cpu().numpy()


def cirrus_veil(atm, mask, r_own, veil_tau=None, origin=(0, 0), wide=None):
    """Optical depth (H, W, float16) of the cirrus as a two-dimensional ice veil with fibres.

    tau_v = max(veil_tau, alpha tau_own,ice): the retrieval's thin high clouds (smoothed over
    `cirrus_veil_smooth_texels`, at most `cirrus_veil_max_tau`) and the visible cirrus
    texels' own reflectance turned into an ice optical depth (two-stream inverse with
    `cirrus_g`), alpha their soft-edged mask. The sheet is then smoothed along the streaks
    (curved line-integral convolution) and modulated by filaments: ridged value noise in
    coordinates stretched along the streaks (`filaments`). The streak orientation comes from
    the structure tensor of tau_v at 1/8 resolution, smoothed over ~60 km and blended towards
    its mean over ~240 km where its coherence is low, with a gentle waviness. Synthetic
    detail below the data's 0.5-1 km, oriented by the data.

    Everything is a function of the place, not of the patch: the noises are read at the
    texels' coordinates on the global grid (`origin`: the global row and column of the
    patch's first texel, at its resolution) and every smoothing is local (no wrap, no mean
    over the patch). Two patches over the same ground draw the same veil there: a tiled
    product's patches replace each other without the fibres jumping.

    `wide`: (map, (row, col)), the sheet at 1/VEIL_Q resolution over a region wider than the
    patch (the patch's first coarse texel at row, col of it), from which the orientation is
    taken instead of the patch's own sheet: its smoothings reach ~1800 texels, further than a
    tiled patch's margin, and would see the patch's edges (two boxes, two veils)."""
    if isinstance(veil_tau, list):  # handed over by load_patch: freed here once used
        veil_tau = veil_tau.pop()
    dev = atm.device
    rows, cols = r_own.shape
    block = max(1, (1 << 22) // cols)
    tau_v, own = veil_source(atm, mask, r_own, veil_tau, share=True)
    del veil_tau
    q = VEIL_Q  # orientation at 1/8 resolution
    h8, w8 = -(-rows // q), -(-cols // q)
    if wide is None:
        small, (oy, ox) = F.avg_pool2d(tau_v[None, None], q, ceil_mode=True)[0, 0], (0, 0)
    else:
        small, (oy, ox) = wide
    gy, gx = torch.gradient(small)
    # ~60 km at 1/8 of a ~0.5 km grid: cirrus streaks follow the upper wind over hundreds of km
    sig = 15.0
    jxx, jxy, jyy = (blur_edge(t, sig) for t in (gx * gx, gx * gy, gy * gy))
    trace = jxx + jyy
    coh = torch.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / (trace + 1e-6)
    # where the local direction is weak: the region's, over ~240 km (local, not the patch's)
    mean = [blur_edge(t, 4 * sig) for t in (jxx, jxy, jyy)]
    wgt = coh * coh  # only clear local directions depart from the region's
    jxx, jxy, jyy = (wgt * t + (1 - wgt) * m for t, m in zip((jxx, jxy, jyy), mean,
                                                             strict=True))  # fmt: skip
    del mean
    theta = 0.5 * torch.atan2(2 * jxy, jxx - jyy) + math.pi / 2  # along the streaks
    # double-angle field to full resolution (no wrap of the axial angle), then halved
    dbl = torch.stack([torch.cos(2 * theta), torch.sin(2 * theta), coh])[None]
    dbl = dbl[..., oy : oy + h8, ox : ox + w8]  # the patch's part

    def upsampled(field, channel):
        return F.interpolate(field[:, channel : channel + 1], size=(rows, cols),
                             mode="bilinear", align_corners=False)[0, 0]  # fmt: skip

    ang = 0.5 * torch.atan2(upsampled(dbl, 1), upsampled(dbl, 0))
    coh_f = torch.clamp(upsampled(dbl, 2), 0, 1)
    # gentle waviness of the streaks: +-22 deg over 40-80 km, a value noise of the place
    lattice, size = _noise_lattice(141, dev)
    y8 = origin[0] / q + torch.arange(h8, device=dev, dtype=torch.float32)[:, None]
    x8 = origin[1] / q + torch.arange(w8, device=dev, dtype=torch.float32)[None, :]
    wav = _value_noise(lattice, size, (x8 / 24.0).expand(h8, w8), (y8 / 24.0).expand(h8, w8))
    wav = F.interpolate(wav[None, None], size=(rows, cols), mode="bilinear",
                        align_corners=False)[0, 0]  # fmt: skip
    ang += wav.mul_(math.radians(atm.veil_wave_deg))
    pace()
    del dbl, wav, small, gx, gy, jxx, jxy, jyy, theta, trace, lattice
    held = [tau_v]
    del tau_v
    # edges frayed along the streaks: the sheet smoothed along them, not isotropically
    tau_v = _lic(held, rows, cols, 2, 120, ang, dev).clamp_(min=0.0)
    pace()
    fil = filaments(atm, ang, rows, cols, weights=tau_v, origin=origin)
    pace()
    del ang
    base = atm.veil_sheet
    result = torch.empty((rows, cols), dtype=torch.float16, device=dev)
    for r0 in range(0, rows, block):
        part = slice(r0, r0 + block)
        t_v, f, c, s = tau_v[part], fil[part], coh_f[part], own[part]
        fibres = base + (1 - base) * 2.2 * f * c + (1 - base) * (1 - c) * 0.6
        # frayed edges where the streaks are coherent; elsewhere a thin veil fades smoothly
        edge = torch.clamp(t_v / atm.veil_edge_tau + 0.8 * c * (f - 0.4), 0, 1)
        # fibres and edges only on the cirrus (its share s of tau_v): the halo, a mean of
        # the outflow the retrieval misses, stays a smooth sheet without invented detail
        tau = t_v * (s * fibres * edge * edge * (3 - 2 * edge) + (1 - s))
        result[part] = tau.half()
        pace()
    return result


def _noise_lattice(seed, dev, size=1024):
    """A fixed lattice of uniform values in [-1, 1] (size x size, 1 x 1 x size x size)."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    return torch.rand((1, 1, size, size), generator=gen, device=dev) * 2 - 1, size


def _value_noise(lattice, size, uu, vv):
    """The lattice read bicubically at lattice coordinates (uu, vv), periodic."""
    gx = torch.remainder(uu, size) / (size - 1) * 2 - 1
    gy = torch.remainder(vv, size) / (size - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[None]
    while grid.dim() < 4:
        grid = grid[None]
    out = F.grid_sample(lattice, grid.reshape(1, 1, -1, 2), mode="bicubic",
                        padding_mode="reflection", align_corners=True)  # fmt: skip
    return out.reshape(uu.shape)


# the veil's streaks and fibres (_lic, filaments) on CUDA with NVIDIA Warp installed:
# orbital_worlds.fast.veil, the same maths in one GPU thread per texel (False: PyTorch's code)
WARP_VEIL = True


def _fast_veil(dev):
    """orbital_worlds.fast.veil when it can run on `dev`, else None."""
    if not WARP_VEIL or torch.device(dev).type != "cuda":
        return None
    import importlib.util

    if importlib.util.find_spec("warp") is None:
        return None
    from .fast import veil

    return veil


def _lic(src, rows, cols, level, half_len, angle, dev):
    """Curved line-integral convolution at 1/`level` resolution, upsampled, of the map handed
    over in the list `src` (freed once sampled) along the streak directions `angle`; half_len
    in full-resolution texels; Hann-weighted."""
    h, w = -(-rows // level), -(-cols // level)
    a_l = F.interpolate(angle[None, None], size=(h, w), mode="bilinear",
                        align_corners=False)[0, 0] if level > 1 else angle  # fmt: skip
    vec = torch.stack([torch.cos(2 * a_l), torch.sin(2 * a_l)])[None]
    del a_l
    noise = F.interpolate(src.pop()[None, None], size=(h, w), mode="bilinear",
                          align_corners=False)  # fmt: skip
    steps = max(4, half_len // level)

    def sample(field, px, py):
        grid = torch.stack([px / max(w - 1, 1) * 2 - 1, py / max(h - 1, 1) * 2 - 1],
                           dim=-1)[None]  # fmt: skip
        return F.grid_sample(field, grid, mode="bilinear", padding_mode="border",
                             align_corners=True)[0]  # fmt: skip

    fast = _fast_veil(dev)
    if fast is not None:  # one GPU thread per texel (the same steps, up to rounding)
        out = fast.lic(vec[0], noise[0, 0], steps)
    else:
        out = torch.empty((h, w), device=dev)
        step = max(1, (1 << 22) // w)
        for r0 in range(0, h, step):  # each texel follows its own streamline
            r1 = min(h, r0 + step)
            yy = torch.arange(r0, r1, device=dev, dtype=torch.float32)[:, None]
            yy = yy.expand(r1 - r0, w)
            xx = torch.arange(w, device=dev, dtype=torch.float32)[None, :].expand(r1 - r0, w)
            total = noise[0, 0, r0:r1].clone()
            weight = torch.ones_like(total)
            for direction in (1.0, -1.0):
                px, py = xx.clone(), yy.clone()
                d0 = 0.5 * torch.atan2(sample(vec, px, py)[1], sample(vec, px, py)[0])
                vx, vy = torch.cos(d0) * direction, torch.sin(d0) * direction
                for k in range(1, steps + 1):
                    px = px + vx
                    py = py + vy
                    dd = sample(vec, px, py)
                    a2 = 0.5 * torch.atan2(dd[1], dd[0])
                    nx, ny = torch.cos(a2), torch.sin(a2)
                    flip = torch.sign(nx * vx + ny * vy)  # axial field: keep going forwards
                    flip = torch.where(flip == 0, torch.ones_like(flip), flip)
                    vx, vy = nx * flip, ny * flip
                    wk = 0.5 * (1 + math.cos(math.pi * k / (steps + 1)))  # Hann
                    total += wk * sample(noise, px, py)[0]
                    weight += wk
            out[r0:r1] = total / weight
    del vec, noise
    if level > 1:
        out = F.interpolate(out[None, None], size=(rows, cols), mode="bilinear",
                            align_corners=False)[0, 0]  # fmt: skip
    return out


def filaments(atm, ang, rows, cols, weights=None, origin=(0, 0), directions=8):
    """Cirrus filaments in [0, 1] (H, W): ridged value noise (1 - |n|)^3 over three octaves,
    sampled in coordinates stretched along a direction (aspect `cirrus_aspect`), the
    cross-streak coordinate warped by a smooth noise (wavy, curling fibres) and thinned by a
    slow presence field. Scales in texels of the patch (~0.5 km): across 3, 7, 16; along
    `cirrus_aspect` times that.

    The noise is read at the texels' coordinates on the global grid (`origin`: the global
    row and column of the first texel), in `directions` fixed directions (axial, evenly
    spaced); each texel mixes the two nearest its streak direction `ang` (linear in the
    angle). Nothing depends on the patch: two patches draw the same fibres on the same ground.
    Computed only where `weights` (the veil) is positive."""
    dev = atm.device
    gen = torch.Generator(device=dev).manual_seed(142)

    def lattice(size=1024):
        return torch.rand((1, 1, size, size), generator=gen, device=dev) * 2 - 1, size

    warp_lat, ws = lattice()
    octaves = [((16.0, 0.5), lattice()), ((7.0, 0.8), lattice()), ((3.0, 1.0), lattice())]
    pres_lat, ps = lattice()
    fast = _fast_veil(dev)
    if fast is not None:  # one GPU thread per texel (the same reads, up to rounding)
        lattices = [x[0, 0] for x in (warp_lat, *(o[1][0] for o in octaves), pres_lat)]
        return fast.filaments(ang, weights, lattices, origin, directions, atm.veil_warp,
                              atm.veil_aspect)  # fmt: skip
    width = math.pi / directions
    out = torch.zeros((rows, cols), device=dev)
    step = max(1, (1 << 22) // cols)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        a = ang[r0:r1]
        present = torch.ones_like(a, dtype=torch.bool) if weights is None else weights[r0:r1] > 0
        for k in range(directions):
            phi = k * width
            off = torch.remainder(a - phi + math.pi / 2, math.pi) - math.pi / 2  # axial
            wk = torch.clamp(1 - off.abs() / width, min=0.0)
            where = torch.nonzero((wk > 0) & present, as_tuple=True)
            if len(where[0]) == 0:
                continue
            yy = origin[0] + r0 + where[0].to(torch.float32)
            xx = origin[1] + where[1].to(torch.float32)
            c, s_ = math.cos(phi), math.sin(phi)
            u = xx * c + yy * s_  # along the streaks
            v = -xx * s_ + yy * c  # across
            warp = _value_noise(warp_lat, ws, u / 160.0, v / 160.0) * atm.veil_warp
            total = torch.zeros_like(u)
            norm = 0.0
            for (across, amp), (lat, size) in octaves:
                along = across * atm.veil_aspect
                n = _value_noise(lat, size, u / along, (v + warp * across * 4) / across)
                total += amp * torch.clamp(1 - torch.abs(n) * 1.6, 0, 1) ** 3
                norm += amp
            # broken, uneven fibres: a slow presence field thins some and cuts others
            pres = _value_noise(pres_lat, ps, u / (60.0 * atm.veil_aspect),
                                (v + warp * 40) / 60.0)  # fmt: skip
            pres = torch.clamp((pres + 0.35) * 1.6, 0, 1)
            fib = torch.clamp(total / norm * pres, 0, 1)
            out[r0:r1].index_put_(where, wk[where] * fib, accumulate=True)
    return out


def terrain_slopes(terrain, meta, device):
    """East and north slopes (dz/dx, dz/dy, float16) of the patch's terrain (m, H x W)."""
    height = torch.as_tensor(terrain, device=device)
    rows, cols = height.shape
    deg = meta["deg_per_px"]
    lat = meta["box_deg"]["lat_max"] - (torch.arange(rows, device=device) + 0.5) * deg
    dy = math.radians(deg) * R0
    dx = dy * torch.clamp(torch.cos(torch.deg2rad(lat)), min=0.05)[:, None]
    east = torch.empty((rows, cols), dtype=torch.float16, device=device)
    north = torch.empty((rows, cols), dtype=torch.float16, device=device)
    block = max(1, (1 << 22) // cols)
    for r0 in range(0, rows, block):  # each block with a row of margin for the north gradient
        r1 = min(rows, r0 + block)
        a, b = max(r0 - 1, 0), min(r1 + 1, rows)
        h = height[a:b].float()
        east[r0:r1] = (torch.gradient(h[r0 - a : r1 - a], dim=1)[0] / dx[r0:r1]).half()
        grad = torch.gradient(h, dim=0)[0][r0 - a : r1 - a]
        north[r0:r1] = (-grad / dy).half()  # rows run southwards
        pace()
    del height
    return east, north


def relief_maps(atm, cover, r_own, meta, height=None):
    """Height field of the patch's cloud tops above their layer and its slopes: H =
    `cloud_relief_m` times the cloud's own reflectance r (thicker clouds stand higher), times
    the coverage (or the deck texture of load_patch), smoothed by one texel; slopes east and
    north (m/m) by central differences."""
    if isinstance(height, list):  # handed over by load_patch: freed here once smoothed
        height = height.pop()
    if height is None:
        height = atm.relief_m * r_own.float() * cover.float()
    height = blur_edge(height, 1.0)
    pace()
    rows, cols = height.shape
    step = math.radians(meta["deg_per_px"]) * R0
    lat = math.radians(meta["box_deg"]["lat_max"]) - (
        torch.arange(rows, device=atm.device, dtype=torch.float32) + 0.5
    ) * math.radians(meta["deg_per_px"])
    dx = (step * torch.cos(lat))[:, None]
    east = torch.zeros((rows, cols), dtype=torch.float16, device=atm.device)
    north = torch.zeros((rows, cols), dtype=torch.float16, device=atm.device)
    block = max(1, (1 << 22) // cols)
    for r0 in range(0, rows, block):
        r1 = min(rows, r0 + block)
        h = height[r0:r1]
        east[r0:r1, 1:-1] = ((h[:, 2:] - h[:, :-2]) / (2 * dx[r0:r1])).half()
        lo, hi = max(r0, 1), min(r1, rows - 1)  # row 0 is north
        if lo < hi:
            north[lo:hi] = ((height[lo - 1 : hi - 1] - height[lo + 1 : hi + 1])
                            / (2 * step)).half()  # fmt: skip
        pace()
    return (height.half(), east, north)
