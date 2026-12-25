"""The global layer: the Earth's clear surface and its clouds over the whole globe.

It is the background outside a regional patch (and the coarse pyramid levels seen from far
away): an equirectangular clear surface (bottom-of-atmosphere reflectance) and the clouds' own
reflectance, with a coverage, a uniform cloud top and an optical depth per texel, drawn as a
volume by `clouds`. Built by `orbital_worlds.data.globe` from the same inputs as the patches.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._core import (
    EARTH_RADIUS,
    LUMA,
    blur_wrap,
    geodetic,
    prefiltered,
    srgb_decode_table,
    texel_load,
    texel_store,
)


class Texture:
    """A texture pyramid on the device: `atlas` (n, 3), `levels` (L, 3) (offset, height,
    width) and the `scale` its values are multiplied by when read."""

    def __init__(self, atlas, levels, scale=1.0):
        self.atlas = atlas
        self.levels = levels
        self.scale = float(scale)

    @classmethod
    def from_srgb(cls, image, device, dtype=torch.float32, scale=1.0):
        """Pyramid of an 8-bit sRGB image (H, W, C) decoded to linear values, built on the
        device: level 0 decoded by blocks of rows, each further level the 2 x 2 mean in float32
        of the previous one's float32 values (as `mip_atlas`), stored in `dtype` (uint8: the
        sRGB codes, level 0 the image itself, see `_core.texel_store`)."""
        device = torch.device(device)
        codes = torch.from_numpy(np.ascontiguousarray(image))
        lut = torch.tensor(srgb_decode_table(), device=device)
        return cls._pyramid(codes.shape, lambda a, b: lut[codes[a:b].to(device).long()],
                            device, dtype, scale, codes)  # fmt: skip

    @classmethod
    def from_linear(cls, image, device, dtype=torch.float32, scale=1.0):
        """Pyramid of a linear float image (H, W, C; a NumPy array or a tensor), as
        `from_srgb`."""
        image = torch.as_tensor(image)
        return cls._pyramid(image.shape, lambda a, b: image[a:b].to(device, torch.float32),
                            torch.device(device), dtype, scale)  # fmt: skip

    @classmethod
    def _pyramid(cls, shape, rows_of, device, dtype, scale, codes=None):
        """The pyramid of an image of `shape` whose rows [a, b) are `rows_of(a, b)` (float32,
        linear, on the device); `codes`: its 8-bit sRGB codes, stored as they are for uint8."""
        height, width, c = shape
        atlas, levels = empty_pyramid(height, width, dtype, device, channels=c)
        prev = None
        if len(levels) > 1:
            h1, w1 = int(levels[1, 1]), int(levels[1, 2])
            prev = torch.empty((h1, w1, c), dtype=torch.float32, device=device)
        rows = max(2, (1 << 23) // (width * c) // 2 * 2)
        for r0 in range(0, height, rows):
            part = rows_of(r0, r0 + rows)  # float32
            n = part.shape[0]
            if dtype == torch.uint8 and codes is not None:  # the image's own codes
                atlas[r0 * width : (r0 + n) * width] = codes[r0 : r0 + n].reshape(-1, c).to(
                    device)
            else:
                atlas[r0 * width : (r0 + n) * width] = texel_store(part.reshape(-1, c), dtype)
            if prev is not None:
                pairs = min(n, 2 * h1 - r0) // 2
                if pairs > 0:
                    prev[r0 // 2 : r0 // 2 + pairs] = (part[: 2 * pairs, : 2 * w1]
                                                      .reshape(pairs, 2, w1, 2, c)
                                                      .mean(dim=(1, 3)))  # fmt: skip
            del part
        for level in range(1, len(levels)):
            o, h, w = (int(x) for x in levels[level])
            flat = prev.reshape(-1, c)
            for i in range(0, len(flat), 1 << 22):  # by blocks (GPU memory)
                part = flat[i : i + (1 << 22)]
                atlas[o + i : o + i + len(part)] = texel_store(part, dtype)
            if level + 1 < len(levels):
                h2, w2 = int(levels[level + 1, 1]), int(levels[level + 1, 2])
                prev = prev[: 2 * h2, : 2 * w2].reshape(h2, 2, w2, 2, c).mean(dim=(1, 3))
        return cls(atlas, levels, scale)


def pyramid_levels(height, width):
    """(offset, height, width) of each level of a pyramid down to two rows or columns."""
    levels, offset, h, w = [], 0, height, width
    while True:
        levels.append((offset, h, w))
        offset += h * w
        if h < 4 or w < 4:
            return levels, offset
        h, w = h // 2, w // 2


def empty_pyramid(height, width, dtype, device, channels=3):
    """An uninitialised atlas (n, 3) and its levels; level 0 is atlas[:height * width]."""
    levels, n = pyramid_levels(height, width)
    atlas = torch.empty((n, channels), dtype=dtype, device=device)
    return atlas, torch.tensor(levels, dtype=torch.int64, device=device)


def fill_pyramid(atlas, levels):
    """Levels 1.. of an atlas whose level 0 is set: each the 2 x 2 mean (in float32) of the
    previous one, stored in the atlas's dtype."""
    for level in range(1, len(levels)):
        o0, h0, w0 = (int(x) for x in levels[level - 1])
        o1, h1, w1 = (int(x) for x in levels[level])
        c = atlas.shape[1]
        prev = atlas[o0 : o0 + h0 * w0].view(h0, w0, c)
        rows = max(1, (1 << 22) // (w1 * c))  # by blocks of rows (GPU memory)
        for r in range(0, h1, rows):
            n = min(rows, h1 - r)
            src = texel_load(prev[2 * r : 2 * (r + n), : w1 * 2])
            mean = src.reshape(n, 2, w1, 2, c).mean(dim=(1, 3))
            atlas[o1 + r * w1 : o1 + (r + n) * w1] = texel_store(mean.reshape(-1, c),
                                                                 atlas.dtype)  # fmt: skip
    return atlas


class Globe:
    """The global layer on the device, ready for the volume clouds.

    `ground`: Texture of the clear surface. `own`: (H, W, 3) float32 tensor of the clouds' own
    reflectance, linear (on the grid of `alpha`). `alpha`: (H, W) uint8 cloud mask (0-255).
    `top`: the cloud top (m), a number (uniform) or a map: on the grid of `alpha`, its clear
    texels are filled from the clouds around; on another grid, it is taken as it is (the data
    builder's tops.npy, already filled and smoothed). `thick`: the clouds' geometric thickness
    (m), a map as `top` (default: `thickness_m` everywhere). Volume settings (dict, defaults
    below) and the atmosphere's cloud tint set the clouds' optical depth and colour as in the
    patch (own_tau_colour): the tau whose reflectance as the satellite saw it is the own
    luminance r, and its colour factor. `day`: the image's date (ISO), for the satellite's
    Sun (None: an equinox)."""

    def __init__(self, ground, own, alpha, top, atm, config=None, cloud_scale=1.0,
                 dtype=torch.float32, thick=None, top_filled=False, day=None):  # fmt: skip
        config = dict(config or {})
        self.day = day  # the image's date (ISO): the Sun VIIRS saw the clouds with
        device = own.device
        self.ground = ground
        self.height_scale = float(config.get("height_scale", 1.0))
        self.thickness_m = float(config.get("thickness_m", 2000.0))
        self.steps = int(config.get("volume_steps", 64))
        self.g = float(config.get("asymmetry", 0.85))
        self.edge = float(config.get("volume_edge", 0.3))
        self.amplitude = float(config.get("volume_noise_amplitude", 0.5))
        self.scales = tuple(float(s) for s in config.get("volume_noise_scales_m",
                                                         (6000.0, 2000.0, 700.0)))  # fmt: skip
        self.seed = int(config.get("volume_noise_seed", 134))
        self.taper = tuple(float(x) for x in config.get("volume_taper", (0.15, 0.3)))
        if min(self.taper) < 0 or sum(self.taper) > 1:
            raise ValueError("volume_taper needs low, high >= 0 and low + high <= 1")
        self.shadows = bool(config.get("cloud_shadows", True))
        # the sun glint under a cloud: a direct beam exp(-(1 - f) tau (1 / mu0 + 1 / mu)), f the
        # share of the scattering within the glint's ~10-20 deg that stays in it (single
        # scattering, Reinhardt et al. 2014 eq. 9; 0.60 from Mie droplets and ice: docs/model.md);
        # `glint_forward_peak`: that share, or False for the bare exp(-tau (1 / mu0 + 1 / mu))
        peak = config.get("glint_forward_peak", GLINT_FORWARD_SHARE)
        if peak is True:
            peak = GLINT_FORWARD_SHARE
        self.glint_tau = 1.0 - float(peak or 0.0)
        self.jitter_seed = int(config.get("volume_jitter_seed", 1))
        self.skip_samples = int(config.get("skip_samples", 16))
        self.skip_max_path_m = float(config.get("skip_max_path_m", 60e3))
        a = alpha.to(torch.float32) / 255.0
        self.coverage = blur_wrap(a, float(config.get("coverage_blur_texels", 1.0))).half()
        if torch.is_tensor(top) and (top_filled or top.shape != alpha.shape):  # filled
            self.top = top.to(device=device, dtype=torch.float32)
            self.top_m = float(top.max())
        elif torch.is_tensor(top):
            top_blur = float(config.get("top_blur_texels", 1.5))
            weight = blur_wrap(a, top_blur)
            filled = blur_wrap(top.to(torch.float32) * a, top_blur)
            wide = blur_wrap(a, 4 * top_blur)  # far from any cloud: a wider neighbourhood
            filled_wide = blur_wrap(top.to(torch.float32) * a, 4 * top_blur)
            self.top = torch.where(weight > 1e-3, filled / torch.clamp(weight, min=1e-3),
                                   filled_wide / torch.clamp(wide, min=1e-6))  # fmt: skip
            self.top_m = float(top.max())
            del weight, filled, wide, filled_wide
        else:
            self.top = torch.full((2, 2), float(top), dtype=torch.float32, device=device)
            self.top_m = float(top)
        if thick is None:
            self.thick = torch.full((2, 2), self.thickness_m, dtype=torch.float32, device=device)
        else:
            # at least 50 m thick, the base at least 100 m up (as data.patch.column_bounds)
            self.thick = torch.clamp(torch.minimum(thick.to(device=device, dtype=torch.float32),
                                                   self.top - 100.0), min=50.0)  # fmt: skip
            self.top = torch.maximum(self.top, self.thick + 100.0)
        # for the march's shell per ray: the highest cloud within a few texels (max filter)
        t = (self.top + 0.1 * self.thick)[None, None] if self.top.shape == self.thick.shape \
            else self.top[None, None]  # fmt: skip
        k = 4
        if min(t.shape[-2:]) > 2 * k:
            t = torch.cat([t[..., -k:], t, t[..., :k]], dim=-1)
            t = F.pad(t, (0, 0, k, k), mode="replicate")
            t = F.max_pool2d(t, 2 * k + 1, stride=1)
        self.top_max = t[0, 0]
        self.top_m = max(self.top_m, float(self.top_max.max()))
        del t
        # for the march's pre-pass: the coverage dilated by `skip_dilate_texels` (max filter),
        # kept on a grid 4 times coarser (the maximum of each 4 x 4 block, dilated by two
        # blocks: never below the full-resolution filter, where it says whether a ray can
        # meet a cloud; 1/16 of the memory)
        r = int(config.get("skip_dilate_texels", 3))
        c = self.coverage.to(torch.float32)[None, None]
        f = 4 if (c.shape[-1] % 4 == 0 and c.shape[-2] % 4 == 0 and c.shape[-2] >= 32) else 1
        if f > 1:
            c = F.max_pool2d(c, f, stride=f)
        r = -(-r // f) + (1 if f > 1 else 0)
        if r > 0:
            c = torch.cat([c[..., -r:], c, c[..., :r]], dim=-1)
            c = F.pad(c, (0, 0, r, r), mode="replicate")
            c = F.max_pool2d(c, 2 * r + 1, stride=1)
        self.coverage_max = c[0, 0].half()
        del a, c
        self._clouds(own, atm, float(cloud_scale), dtype)
        self._lights_file = None  # night lights read on first use, see `lights`
        self.lights = None  # night lights (Texture of one channel), see load_globe
        self.wind = None  # the surface wind speed (m/s) map of the sun glint, see load_globe
        self.fractions = None  # shares of open water and of ice (Texture), see load_globe
        self.aod = None  # the day's aerosol optical depth at 550 nm (map), see load_globe
        self.aod_continental = None  # its share of continental species (map), see load_globe
        # the albedo of the multiple scattering's ground (clouds included), on a coarse grid
        level = max(0, round(math.log2(int(ground.levels[0, 2]) / MS_ALBEDO_COLUMNS)))
        self.ms_albedo = ms_albedo_map(ground, own, level)
        self.sky = atm.skylight_on_clouds() if atm.cloud_skylight else None

    @property
    def lights(self):
        """The night lights (Texture of one channel) or None: the product's lights.png, read
        to the device on first use (a view of the day side does not need its memory)."""
        if self._lights is None and self._lights_file is not None:
            path, device, dtype, reduce = self._lights_file
            self._lights_file = None
            self._lights = _lights_texture(path, device, dtype, reduce)
        return self._lights

    @lights.setter
    def lights(self, value):
        self._lights = value
        self._lights_file = None  # set (or cleared) by hand: not read from the product

    def _clouds(self, own, atm, scale, dtype):
        """Optical depth and colour pyramid of the clouds from their own reflectance."""
        height, width = own.shape[:2]
        device = own.device
        luma = torch.tensor(LUMA, dtype=torch.float32, device=device)
        g = self.g
        atlas, levels = empty_pyramid(height, width, dtype, device)
        colour = atlas[: height * width].view(height, width, 3)
        tau_map = torch.empty((height, width), dtype=torch.float16, device=device)
        rows = max(1, (1 << 23) // width)
        for r0 in range(0, height, rows):
            part = own[r0 : r0 + rows].reshape(-1, 3).float()
            lum = torch.clamp(part @ luma, min=1e-4)[:, None]
            tint = torch.clamp(part / lum, 1 - atm.cloud_tint, 1 + atm.cloud_tint)
            r = torch.clamp(lum, 0.02, 0.9)
            n = len(part) // width
            tau, white = own_tau_colour(atm, r, g, rows_lat(r0, n, height, width), self.day)
            colour[r0 : r0 + n] = texel_store((torch.clamp(white * tint, max=1.0) / scale)
                                              .reshape(n, width, 3), dtype)  # fmt: skip
            tau_map[r0 : r0 + n] = tau.reshape(n, width).to(tau_map.dtype)
        del colour
        self.cloud = Texture(fill_pyramid(atlas, levels), levels, scale)
        self.tau = tau_map

    def clean_ground(self, alpha, patch, block=32):
        """Inside the box of `patch`, the ground under the global clouds (alpha > 0) clipped to
        a local clear ocean (the 5th percentile per channel over blocks of `block` texels,
        x 1.1). For a ground texture made by removing clouds from a top-of-atmosphere mosaic,
        whose removal leaves bright smudges that the patch's clouds would show; not needed for
        the clear surfaces of this package. Rebuilds the affected rows of the pyramid."""
        ground = self.ground
        levels = ground.levels
        o0, height, width = (int(x) for x in levels[0])
        lat0, lat1, lon0, span = (float(x) for x in patch[:4])
        ra = max(0, int(math.floor((0.5 - lat1 / math.pi) * height)) - 2)
        rb = min(height, int(math.ceil((0.5 - lat0 / math.pi) * height)) + 2)
        ra, rb = ra // 2 * 2, min(height, (rb + 1) // 2 * 2)
        atlas = ground.atlas
        device = atlas.device
        level0 = atlas[o0 : o0 + height * width].view(height, width, 3)
        part = texel_load(level0[ra:rb])
        b = block
        hb, wb = (rb - ra) // b, width // b
        ocean = torch.empty((hb, wb, 3), device=device)
        group = max(1, (1 << 22) // (wb * b * b * 3))
        for i0 in range(0, hb, group):
            i1 = min(hb, i0 + group)
            blocks = part[i0 * b : i1 * b, : wb * b].reshape(i1 - i0, b, wb, b, 3)
            blocks = blocks.permute(0, 2, 4, 1, 3).reshape(i1 - i0, wb, 3, -1)[..., ::4]
            ocean[i0:i1] = torch.quantile(blocks, 0.05, dim=-1)
        lon = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
        lon = (lon - 0.5) * 2 * math.pi
        in_lon = torch.remainder(lon - lon0, 2 * math.pi) <= span
        step = max(1, (1 << 22) // width)
        for c in range(3):
            sea = F.interpolate(ocean[None, None, :, :, c], size=part.shape[:2], mode="bilinear",
                                align_corners=False)[0, 0]  # fmt: skip
            for r0 in range(0, rb - ra, step):
                r1 = min(rb - ra, r0 + step)
                p = part[r0:r1, :, c]
                mask = (alpha[ra + r0 : ra + r1] > 0) & in_lon[None, :]
                clean = torch.where(mask, torch.minimum(p, 1.1 * sea[r0:r1]), p)
                level0[ra + r0 : ra + r1, :, c] = texel_store(clean, atlas.dtype)
        del part, ocean
        prev_o, prev_w = o0, width
        for level in range(1, len(levels)):
            o, h, w = (int(x) for x in levels[level])
            ra, rb = ra // 2, min(h, (rb + 1) // 2)
            prev = atlas[prev_o : prev_o + (2 * h) * prev_w].view(2 * h, prev_w, 3)
            src = texel_load(prev[2 * ra : 2 * rb, : 2 * w])
            mean = src.reshape(rb - ra, 2, w, 2, 3).mean(dim=(1, 3))
            atlas[o : o + h * w].view(h, w, 3)[ra:rb] = texel_store(mean, atlas.dtype)
            prev_o, prev_w = o, w


# The share of a cloud's scattering that stays within the sun glint's lobe (~10-20 deg): a
# droplet cloud's Mie phase function (r_eff 10 um, 0.55 um) puts 0.54 / 0.60 / 0.66 of it within
# 10 / 15 / 20 deg; ice ~g^2 = 0.56-0.64 (docs/model.md, "The sun glint under a cloud")
GLINT_FORWARD_SHARE = 0.60
MS_ALBEDO_COLUMNS = 960  # the cells of the ground albedo map: 0.375 deg (~40 km)


def rows_lat(r0, n, height, width, lat_max=math.pi / 2, step=None):
    """Geodetic latitude (rad, float32, one per texel: (n * width, 1)) of rows r0 .. r0 + n of
    an equirectangular grid of `height` rows from `lat_max` (`step` rad per row; default the
    whole globe's)."""
    step = math.pi / height if step is None else step
    lat = lat_max - (torch.arange(r0, r0 + n, dtype=torch.float32) + 0.5) * step
    return lat.repeat_interleave(width)[:, None]


def own_tau_colour(atm, r, g, lat, day):
    """The clouds' optical depth and colour factor (both (N, 1), float32) from own luminances r
    (N, 1, clamped) at geodetic latitudes `lat` ((N, 1), rad, any device) on `day`: with the
    reflectance table (cloud_optics), the tau whose reflectance as VIIRS saw it is r and C =
    r / that (<= 1); two-stream, tau = 2 r / ((1 - g)(1 - r)) and C with C (1 - exp(-(2 - g)
    tau)) = r."""
    table = atm.cloud_optics
    if table is None:
        tau = 2 * r / ((1 - g) * (1 - r))
        return tau, r / (1 - torch.exp(-(2 - g) * tau))
    from .cloud_optics import viirs_mu0

    return table.own_tau(r, viirs_mu0(lat.to(r.device), day))


def ms_albedo_map(ground, own, level):
    """The albedo (3, h, w) seen by the multiple scattering's ground bounce: the clear ground
    (the pyramid's `level`) under the clouds' own reflectance r, r + (1 - r) A_ground, the own
    reflectance averaged over the same cells. A map coarser than `level` keeps its size."""
    o, h, w = (int(x) for x in ground.levels[min(level, len(ground.levels) - 1)])
    base = texel_load(ground.atlas[o : o + h * w].view(h, w, -1)) * ground.scale
    height, width = own.shape[:2]
    if height % h or width % w or height * width <= (1 << 22):
        cloud = F.interpolate(own.float().permute(2, 0, 1)[None], size=(h, w), mode="area")
        cloud = cloud[0].permute(1, 2, 0)
    else:
        fy, fx = height // h, width // w
        cloud = torch.zeros((h, w, 3), dtype=torch.float32, device=own.device)
        rows = max(1, (1 << 22) // (width * fy)) * fy
        for r0 in range(0, height, rows):  # by blocks of rows (GPU memory)
            part = own[r0 : r0 + rows].float()
            n = part.shape[0] // fy
            cloud[r0 // fy : r0 // fy + n] = part.reshape(n, fy, w, fx, 3).mean(dim=(1, 3))
    albedo = cloud + (1 - cloud) * base[..., :3]
    return albedo.permute(2, 0, 1).contiguous()


def _lights_texture(path, device, dtype, reduce=1):
    """The pyramid of a one-channel 8-bit sRGB image (the night lights), at 1 / `reduce` of
    its resolution."""
    import cv2

    codes = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[..., None]
    if reduce > 1:
        return Texture.from_linear(srgb_reduced(codes, reduce, device), device, dtype)
    return Texture.from_srgb(codes, device, dtype)


def _fractions_texture(path, device, reduce=1):
    """The pyramid (8-bit storage) of fractions.png (data.patch: R the texel's share of open
    water, G of ice and snow, B 0; linear shares x 255), at 1 / `reduce` of its resolution:
    the shares averaged by area as the albedo."""
    import cv2

    codes = cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]
    # the shares' codes as sRGB codes of the same linear values (the textures' 8-bit storage)
    table = texel_store(torch.arange(256, dtype=torch.float32) / 255.0, torch.uint8).numpy()
    codes = table[codes]
    if reduce > 1:
        return Texture.from_linear(srgb_reduced(codes, reduce, device), device, torch.uint8)
    return Texture.from_srgb(codes, device, torch.uint8)


def srgb_reduced(codes, factor, device="cpu"):
    """The linear float32 image (H / factor, W / factor, C; a tensor on `device`) of 8-bit
    sRGB `codes` (H, W, C), each texel the mean of a factor x factor block in linear light,
    by blocks of rows."""
    device = torch.device(device)
    lut = torch.tensor(srgb_decode_table(), device=device)
    codes = torch.from_numpy(np.ascontiguousarray(codes))
    height, width, c = codes.shape
    h, w = height // factor, width // factor
    out = torch.empty((h, w, c), dtype=torch.float32, device=device)
    step = max(1, (1 << 22) // (width * c * factor))
    for r in range(0, h, step):
        n = min(step, h - r)
        block = lut[codes[r * factor : (r + n) * factor, : w * factor].to(device).long()]
        out[r : r + n] = block.reshape(n, factor, w, factor, c).mean(dim=(1, 3))
    return out


def load_globe(folder, atm, config=None, dtype=torch.float16, reduce=1):
    """The global product of `orbital_worlds.data.globe` in `folder` on the atmosphere's device:
    surface.png (clear surface), own.png (the clouds' own reflectance) and globe.json. The
    cloud coverage is the patch's smooth step of the own luminance (`patch_cover`); every
    cloud stands on the cloud tops of the day's retrieval (tops.npy, thick.npy: top and
    geometric thickness) when the product has them and the atmosphere's `real_tops` (default
    True), else on the uniform top `patch_low_top_m`, as before. The sun glint takes the
    wind over the sea from wind10.npy (m/s, the product's instant) when the product has it,
    else the atmosphere's uniform `wind_m_s`. The texels' shares of open water (the glint's)
    and of ice (no land BRDF) come from fractions.png when the product has it, else from the
    albedo (Atmosphere.surface). The air's aerosol follows the day's optical depth
    at 550 nm from aerosol.npy (data.aerosol: GEOS-FP) when the product has it and the
    atmosphere's `aerosol_map` (default True), else the profile's everywhere (tau550, ~0.13);
    its phase mixes in the continental average by the day's share of continental species
    (aerosol.npy's third map, with the atmosphere's `aerosol_mix`).
    `dtype`: the textures' storage (float16, or
    uint8 for 8-bit sRGB codes); `reduce`: 1, 2 or 4, the layer at that fraction of its
    resolution (the images averaged in linear light; the cloud tops' maps as they are)."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    folder = Path(folder).expanduser()
    meta = json.loads((folder / "globe.json").read_text(encoding="utf-8"))
    device = atm.device
    # the images decoded in parallel (the PNG decoder releases the interpreter's lock)
    names = {"surface": cv2.IMREAD_COLOR, "own": cv2.IMREAD_COLOR}
    with ThreadPoolExecutor(len(names)) as pool:
        jobs = {k: pool.submit(cv2.imread, str(folder / f"{k}.png"), flag)
                for k, flag in names.items()}  # fmt: skip
        images = {k: job.result() for k, job in jobs.items()}
    reduce = int(reduce)
    shape = images["surface"].shape
    if reduce > 1 and (shape[0] % reduce or shape[1] % reduce):
        raise ValueError(f"the layer's {shape[1]} x {shape[0]} texels do not divide by {reduce}")
    if reduce > 1:
        ground = Texture.from_linear(srgb_reduced(images.pop("surface")[..., ::-1], reduce,
                                                  device), device, dtype)  # fmt: skip
        own = srgb_reduced(images.pop("own")[..., ::-1], reduce, device)
    else:
        ground = Texture.from_srgb(images.pop("surface")[..., ::-1], device, dtype)
        codes = torch.as_tensor(np.ascontiguousarray(images.pop("own")[..., ::-1]),
                                device=device)  # fmt: skip
        lut = torch.tensor(srgb_decode_table(), dtype=torch.float32, device=device)
        own = torch.empty(codes.shape, dtype=torch.float32, device=device)
        rows = max(1, (1 << 22) // codes.shape[1])
        for r0 in range(0, codes.shape[0], rows):  # decoded by blocks of rows (GPU memory)
            own[r0 : r0 + rows] = lut[codes[r0 : r0 + rows].long()]
        del codes
    luma = torch.tensor(LUMA, dtype=torch.float32, device=device)
    c0, c1 = atm.patch_cover
    x = torch.clamp((own @ luma - c0) / (c1 - c0), 0, 1)
    alpha = torch.round(x * x * (3 - 2 * x) * 255).to(torch.uint8)
    del x
    top, thick = atm.low_top, None
    if atm.real_tops and (folder / "tops.npy").exists():
        top = torch.as_tensor(np.load(folder / "tops.npy").astype(np.float32), device=device)
        if (folder / "thick.npy").exists():
            thick = torch.as_tensor(np.load(folder / "thick.npy").astype(np.float32),
                                    device=device)  # fmt: skip
    globe = Globe(ground, own, alpha, top, atm, config, dtype=dtype, thick=thick,
                  top_filled=torch.is_tensor(top) and reduce > 1,  # filled and smoothed
                  day=meta.get("day"))  # fmt: skip
    globe.meta = meta
    if (folder / "lights.png").exists():  # city lights (orbital_worlds.data.lights)
        globe._lights_file = (folder / "lights.png", device, dtype, reduce)
    if (folder / "fractions.png").exists():  # open water and ice by area (data.patch)
        globe.fractions = _fractions_texture(folder / "fractions.png", device, reduce)
    if (folder / "wind10.npy").exists():  # the 10 m wind (orbital_worlds.data.winds)
        globe.wind = smooth_wind(torch.as_tensor(np.load(folder / "wind10.npy").astype(
            np.float32), device=device))  # fmt: skip
    if atm.aerosol_map and (folder / "aerosol.npy").exists():  # the day's aerosol
        aerosol = np.load(folder / "aerosol.npy")
        globe.aod = torch.as_tensor(aerosol[0].astype(np.float32), device=device)
        if len(aerosol) > 2 and atm.phase_continental is not None:  # its continental share
            globe.aod_continental = torch.as_tensor(aerosol[2].astype(np.float32),
                                                    device=device)  # fmt: skip
    return globe


def smooth_wind(wind, factor=8, sigma=4.0):
    """A wind speed map (H, W; the GFS's 1 deg) on a grid `factor` times finer, bicubic and
    smoothed over `sigma` of its texels (longitude wrapping). The glint's brightness turns fast
    with the wind: read bilinearly on the 1 deg grid, its kinks at the grid lines drew straight
    edges on the glint along meridians and parallels."""
    h, w = wind.shape
    pad = 2
    x = torch.cat([wind[:, -pad:], wind, wind[:, :pad]], dim=1)[None, None]
    up = F.interpolate(x, scale_factor=factor, mode="bicubic", align_corners=False)[0, 0]
    up = up[:, pad * factor : (pad + w) * factor]
    return torch.clamp(blur_wrap(up, sigma), min=0.0).contiguous()


def ground_albedo(rays, origin, distance, turn, k00, samples, ground, bspline=False):
    """Albedo (N, 3, float32) of the global surface where the rays meet the ground: the
    texture pyramid at the footprint of each sample (the pixel angle times the range, over
    the square root of the incidence cosine, divided by the samples per pixel side);
    `bspline`: read with the cubic B-spline (`_core.prefiltered`)."""
    point = origin + distance[:, None] * rays
    fixed = (point[:, 0:1] * turn.T[0] + point[:, 1:2] * turn.T[1]
             + point[:, 2:3] * turn.T[2]).to(torch.float32)  # fmt: skip
    r = torch.sqrt(point[:, 0] * point[:, 0] + point[:, 1] * point[:, 1]
                   + point[:, 2] * point[:, 2])  # fmt: skip
    normal = point / r[:, None]
    incidence = -(rays[:, 0] * normal[:, 0] + rays[:, 1] * normal[:, 1] + rays[:, 2] * normal[:, 2])
    incidence = torch.clamp(incidence, 0.05, 1.0)
    footprint = (distance / k00 / torch.sqrt(incidence) / samples).to(torch.float32)
    lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / EARTH_RADIUS, -1, 1)))
    lon = torch.atan2(fixed[:, 1], fixed[:, 0])

    base = prefiltered(lat, lon, footprint, ground.atlas, ground.levels, bspline)
    if len(base) == 1:  # a one-channel texture (the night lights): grey
        base = base * 3
    return torch.stack([b * ground.scale for b in base], dim=1)
