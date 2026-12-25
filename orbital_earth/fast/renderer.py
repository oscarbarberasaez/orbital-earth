"""The host side of the monolithic kernel: the parameters of an `EarthRenderer` gathered once
(its tensors wrapped where they lie, no copies), the patch's whenever the renderer holds a new
one, a frame's rays and lights per call, one radiance launch per frame (after two tiny ones at
night: whether the Moon's pass is drawn and the gate of the night lights), no host
synchronisation of its own."""

import math
import weakref
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np
import torch

from ..constants import EARTH_RADIUS
from .launch import Launcher

MOON_GRID = 64  # EarthRenderer.needs_moon's step (pixels)
AIR_ENDS = 4  # the ends of the air tables' marches (kernels.air_read)
AIR_PARTS = 11  # kernels.AIR_PARTS
COVER_MAX_BLOCK = 16  # the patch's cover_max: its blocks' side (texels)
WHITE_GRID = 8  # the adaptive supersampling's white: one pixel in 8 x 8
BORDER = 128  # rays per side of the image whose impact parameters bound the tables'
_BORDER_T = np.linspace(0.0, 1.0, BORDER)
_BORDER_Z = np.zeros(BORDER)
_BORDER_1 = np.ones(BORDER)
_BORDER_ONES = np.ones(4 * BORDER)


@dataclass
class RealtimeOptions:
    """The settings of quality "realtime" (quality settings, not a stable interface): the cloud
    march in the stretches that count, with the air's marches read from tables made per frame
    and light.

    `cloud_stride`: the march between the lowest base and the highest top of the clouds near
    each ray (kernels.cloud_span), in stretches of that many metres of ground, each read at its
    middle: at least `cloud_steps_min` and at most the globe's steps, or `cloud_steps` times them
    with one ray a pixel and no reuse (only grazing rays reach either; what the longer stretches
    miss, neither the reuse nor the supersampling averages out). 0: the exact march, all of the
    globe's steps from the clouds' ceiling to the ground, read at each stretch's end. The
    radiance's GPU time at 1080p with one ray a pixel (RTX 5080) and the mean error against the
    converged march (levels of 255), from the exact march to this one: 50 deg from the nadir
    12.4 -> 4.5 ms, 0.46 -> 0.12; 15 deg 4.8 -> 3.2 ms, 0.32 -> 0.15; the terminator 15.9 ->
    9.0 ms, 0.35 -> 0.18.

    From a camera above the air, a ray's air march depends on the ray through its impact
    parameter and its azimuth about the nadir, and on where it ends (the ground, space, the
    clouds' shell, the cirrus veil). `air_table`: the two air marches of each ray and the veil's
    read bilinearly from a table of the exact march at `air_u` impact parameters by `air_phi`
    azimuths over the range the frame sees, per end (the phase functions and the albedo applied
    per ray). `glow_table`: the night airglow read from a table of `glow_u` impact parameters
    (it depends on nothing else). Both apply to `render` and `environment` above the air.

    `adaptive`: the supersampling (`render` of a whole frame at `supersample` > 1) spent where
    it counts: the first and last sub-rays of every pixel (its opposite corners), their mean
    where they differ by at most `adaptive_levels` levels of 255 in a display of them (over an
    estimate of the automatic exposure's white, to the power 1 / 2.4) in the pixel and its 8
    neighbours, the pixel's every sub-ray elsewhere (the whole pixel's mean to the bit). Off:
    every sub-ray everywhere. On a 1080p orbit at supersample 2 (RTX 5080, the frame's GPU
    time): night 78 -> 53 ms, day 56 -> 52, terminator 49 -> 46, the limb in view 34 -> 37;
    66-70 dB against the exact frame, 1 level at its 99.99th percentile, at most 7 by day (24
    at the terminator, a few pixels a frame)."""

    air_table: bool = True
    air_u: int = 256
    air_phi: int = 64
    glow_table: bool = True
    glow_u: int = 1024
    adaptive: bool = True
    adaptive_levels: float = 2.0
    cloud_stride: float = 300.0
    cloud_steps: float = 0.625
    cloud_steps_min: int = 8

    @classmethod
    def of(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        known = {f.name for f in fields(cls)}
        unknown = set(value) - known
        if unknown:
            raise ValueError(f"RealtimeOptions: unknown settings {sorted(unknown)}")
        return cls(**value)


def _axis(ax, lo, hi, n, cap):
    """An Axis of `n` nodes from `lo` to `hi` (kernels.Axis): half of them on each side of
    u = 0 (the limb) when the range holds it."""
    lo, hi = max(lo, -EARTH_RADIUS), min(hi, cap)
    hi = max(hi, lo + 1.0)
    ax.lo, ax.hi, ax.n = float(lo), float(hi), int(n)
    if lo < 0.0 < hi:
        ax.mid, ax.n_lo = 0.0, (n - 1) // 2
    else:
        ax.mid, ax.n_lo = float(hi), n - 1
    return ax


def _all_day(origin, sun):
    """Whether no ground point seen from `origin` (rendering space, above the ground) has the
    Sun (unit) within kernels.dark_flags' night (its cosine to the vertical below 0.05): all
    are within the horizon's angle of the point below, so the Sun's angle to that point plus
    the horizon's (and a margin) bounds theirs."""
    o = np.array([origin[0], origin[1], origin[2]], np.float64)
    s = np.array([sun[0], sun[1], sun[2]], np.float64)
    rho = float(np.linalg.norm(o))
    if rho <= EARTH_RADIUS:
        return False
    horizon = math.acos(EARTH_RADIUS / rho)
    to_sun = math.acos(float(np.clip(o @ s / (rho * np.linalg.norm(s)), -1.0, 1.0)))
    return horizon + to_sun + 1e-3 < math.pi and math.cos(horizon + to_sun + 1e-3) > 0.05 + 1e-6


class Listed(NamedTuple):
    """A list of pixels made on the device (FastRenderer.compact)."""

    idx: object  # their indices (wp.array of int32), ascending
    count: object  # how many they are, on the device (wp.array of one int32)
    most: int  # a bound of the count, on the host
    over: object  # the pixels that did not fit (uint8, (n,)); None: they all do


class _PatchMaps(NamedTuple):
    """What the kernels need of a patch beyond its maps, made once per patch (`_patch_maps`)."""

    cover_max: torch.Tensor | None
    bounds: torch.Tensor  # (lowest base, highest top) near each block, (h, w, 2) float16
    clouds4: torch.Tensor  # (cover, tau, top, thick) packed, (H, W, 4) float16
    box: tuple  # lat0, lat1, lon0, span (rad; on the host, like the rest)
    fade: tuple | None  # the fade's width (m) and feather (rad), or None
    colour_rows: int  # of the colour's finest level


_PATCH_MAPS = {}  # id(patch.cover) -> (weak references to their sources, _PatchMaps, skip)


def _patch_maps(patch, globe):
    """The patch's `_PatchMaps`, made on the current stream at the first call (for a prefetched
    patch in its thread, `FastRenderer._prepare`: the frame that takes the patch neither makes
    them nor waits for the host values) and kept while the patch's coverage lives."""
    key = id(patch.cover)
    sources = [patch.cover, patch.tau, patch.top, patch.thick, patch.levels, patch.lat0,
               patch.lat1, patch.lon0, patch.span]  # fmt: skip
    if getattr(patch, "fade", None) is not None:
        sources += [patch.fade, patch.feather]
    skip = (globe.skip_max_path_m, globe.skip_samples)  # (cover_max's reach)
    held = _PATCH_MAPS.get(key)
    if held is not None and held[2] == skip and len(held[0]) == len(sources) and all(
            ref() is t for ref, t in zip(held[0], sources, strict=True)):  # fmt: skip
        return held[1]
    from ..clouds import patch_top_tiles

    fade = tuple(float(t) for t in sources[9:]) or None
    maps = _PatchMaps(_cover_max(patch, globe), _bounds(patch, globe),
                      torch.stack([patch.cover, patch.tau, patch.top, patch.thick], dim=-1),
                      patch_top_tiles(patch)[1], fade, int(patch.levels[0, 1]))  # fmt: skip

    def gone(ref):  # with the patch: its memory goes back when the patch's does
        if key in _PATCH_MAPS and _PATCH_MAPS[key][0][0] is ref:
            del _PATCH_MAPS[key]

    _PATCH_MAPS[key] = ([weakref.ref(t, gone) for t in sources], maps, skip)
    return maps


def _cover_max(patch, globe):
    """The patch's coverage for kernels.occupied: the maximum of each f x f block (f the
    largest of 16, 8, 4, 2 dividing its shape), dilated by enough blocks that the block of a
    sample of a ray's path bounds the texels read at every step of its march: the steps are
    within half the samples' spacing of one (skip_max_path_m / (2 skip_samples) at most;
    longer paths always march), in latitude and in longitude at the box's highest latitude,
    with 5 % for the geodetic latitude and the stretched space, and two texels for the
    bilinear reads; the columns wrap as the reads do. None near a pole."""
    h, w = patch.cover.shape
    lat0, lat1 = float(patch.lat0), float(patch.lat1)
    reach = 1.05 * (globe.skip_max_path_m / (2 * globe.skip_samples) + 100.0) / EARTH_RADIUS
    high = max(abs(lat0), abs(lat1)) + reach
    if high > math.radians(85.0):
        return None
    rows = reach / ((lat1 - lat0) / h) + 2.0
    cols = reach / math.cos(high) / (float(patch.span) / w) + 2.0
    f = next(k for k in (COVER_MAX_BLOCK, 8, 4, 2, 1) if h % k == 0 and w % k == 0)
    dr, dc = math.ceil(rows / f), math.ceil(cols / f)
    c = patch.cover.float()[None, None]
    if f > 1:
        c = torch.nn.functional.max_pool2d(c, f, stride=f)
    c = torch.cat([c[..., -dc:], c, c[..., :dc]], dim=-1)
    c = torch.nn.functional.pad(c, (0, 0, dr, dr), mode="replicate")
    c = torch.nn.functional.max_pool2d(c, (2 * dr + 1, 2 * dc + 1), stride=1)
    return c[0, 0].half().contiguous()


def _widest(x, rows, cols):
    """The largest value within `rows` and `cols` texels, the columns wrapping."""
    x = torch.cat([x[..., -cols:], x, x[..., :cols]], dim=-1)
    x = torch.nn.functional.pad(x, (0, 0, rows, rows), mode="replicate")
    return torch.nn.functional.max_pool2d(x, (2 * rows + 1, 2 * cols + 1), stride=1)


def _bounds(patch, globe):
    """The (lowest base, highest top) of the patch's clouds near each block of 8 x 8 texels, for
    kernels.cloud_span: over the ground its samples (at most skip_max_path_m / (2 skip_samples)
    apart) leave between them, and the texels a bilinear read mixes; 0, 0 without clouds."""
    pool = torch.nn.functional.max_pool2d
    h, w = patch.cover.shape
    lat0, lat1 = float(patch.lat0), float(patch.lat1)
    reach = 1.05 * (globe.skip_max_path_m / (4 * globe.skip_samples) + 100.0) / EARTH_RADIUS
    high = min(max(abs(lat0), abs(lat1)) + reach, math.radians(89.99))
    f = next(k for k in (8, 4, 2, 1) if h % k == 0 and w % k == 0)
    rows = math.ceil((reach / ((lat1 - lat0) / h) + 2.0) / f)
    cols = math.ceil((reach / math.cos(high) / (float(patch.span) / w) + 2.0) / f)
    cols = min(cols, w // f // 2)
    cloud = _widest((patch.cover > 0).float()[None, None], 1, 1) > 0  # (read with its neighbours)
    top, thick = patch.top.float()[None, None], patch.thick.float()[None, None]
    low = torch.finfo(torch.float16).min
    tops = _widest(pool(torch.where(cloud, top, 0.0), f, f), rows, cols)
    bases = -_widest(pool(torch.where(cloud, thick - top, low), f, f), rows, cols)
    bases = torch.where(tops > 0, bases, 0.0)
    return torch.stack([bases, tops], dim=-1)[0, 0].half().contiguous()


def _global_bases(globe):
    """The lowest base (with the noise's tenth of the thickness) near each block of 4 x 4 texels
    of the global layer: as far as globe.top_max looks for the tops."""
    if globe.top.shape != globe.thick.shape or min(globe.top.shape) < 32:
        low = float(globe.top.min()) - 1.1 * float(globe.thick.max())
        return torch.full((2, 2), low, dtype=torch.float16, device=globe.top.device)
    f = 4 if globe.top.shape[0] % 4 == 0 and globe.top.shape[1] % 4 == 0 else 1
    down = (1.1 * globe.thick - globe.top).float()[None, None]
    down = torch.nn.functional.max_pool2d(down, f, stride=f)
    reach = 2 if f == 4 else 4
    return -_widest(down, reach, reach)[0, 0].half().contiguous()


def _warp():
    import warp as wp

    wp.config.quiet = True
    wp.init()
    return wp


class FastRenderer:
    """`EarthRenderer.render` and `EarthRenderer.environment` as one NVIDIA Warp kernel per
    frame, on an existing CUDA renderer: its global layer, its patch or tiled product (the
    patch it holds at each frame, after its own `_tiled_patch`), its atmosphere and camera
    model, read in place.

    The same arguments and outputs as the renderer's methods. `jitter`: the cloud march's
    sample offsets, "hash" (default) a hash of each sub-pixel's position in the image
    (independent of the calls; constant from frame to frame, like the reference's), or
    "exact" the reference's own draws (`torch.rand` per call of `chunk` rays from the globe's
    `jitter_seed`), for a frame equal to the renderer's up to rounding. The reference draws
    the night lights in the calls where some ray sees the ground at night; with "exact" so does
    this, with "hash" the gate is the whole frame's (the same as the reference's when the frame
    is one call, as at its default `chunk`), so that no call or rows split shows in the image.
    `early_exit`: stop a ray's cloud march once its transmittance is below it (0, the default:
    the exact march).

    `quality`: "exact" (default: the reference's estimator) or "realtime" (approximations
    judged against a converged reference, for 30 fps video; `realtime`: its settings, a
    `RealtimeOptions` or a dict of them).

    The first launch compiles the kernel (~15 s cold; cached on disk by Warp after that)."""

    def __init__(self, renderer, jitter="hash", early_exit=0.0, quality="exact",
                 realtime=None):  # fmt: skip
        wp = self.wp = _warp()
        from . import kernels

        self.k = kernels
        self.renderer = renderer
        if renderer.device.type not in ("cuda", "cpu"):
            raise ValueError("FastRenderer needs a CUDA (or CPU) renderer")
        if jitter not in ("hash", "exact"):
            raise ValueError('jitter: "hash" or "exact"')
        self.jitter_mode = jitter
        self.options = RealtimeOptions.of(realtime)
        self._tables = {}  # (light slot, kind) -> the table's tensor
        self._air_cache = {}  # slot -> cached (rho, cos_s, top_r, ax, phi_lo, phi_hi, n_phi, tab)
        self._glow_cache = {}  # slot -> cached (rho, glow_away, n_glow, ax, tab)
        self.early_exit = float(early_exit)
        # wrapping a renderer (not its warp backend): render prefetches its tiled patches
        # by itself (EarthRenderer.prefetch), as the warp backend does
        self.auto_prefetch = True
        cuda = renderer.device.type == "cuda"  # (else Warp's CPU backend: slow, for the tests)
        self.device = f"cuda:{renderer.device.index}" if cuda else "cpu"
        self._keep = []  # the tensors the structs point to
        dev = renderer.device
        self._stub = {
            torch.float16: torch.zeros((2, 3), dtype=torch.float16, device=dev),
            torch.uint8: torch.zeros((2, 3), dtype=torch.uint8, device=dev),
        }
        self._lut = self._array(self._decode_table(dev))
        self.air = self._air(renderer.atmosphere)
        self.surface = self._surface(renderer.globe)
        self.clouds = self._clouds(renderer.globe, renderer.atmosphere)
        self.quality = quality
        self._lights_on = False
        self._patch_of = None  # the renderer's patch the struct was built from
        self._patch_keep = []
        self.patch = self._no_patch()
        self._jitter = {}
        self._jitter_stub = self._array(torch.zeros(1, dtype=torch.float32, device=dev))
        # the lights' gate and the Moon's pass (or not) of the views and of the maps apart: a
        # map made between a view's render and its fill leaves the view's as they were
        self._flags = {kind: torch.zeros(1, dtype=torch.int32, device=dev)
                       for kind in ("view", "map")}  # fmt: skip
        self._moon = {kind: torch.zeros(1, dtype=torch.int32, device=dev)
                      for kind in ("view", "map")}  # fmt: skip
        self._moon_wp = {kind: wp.from_torch(t) for kind, t in self._moon.items()}
        self._pick_stub = self._array(torch.zeros(1, dtype=torch.uint8, device=dev),
                                      dtype=wp.uint8)  # fmt: skip
        self._list_stub = self._array(torch.full((1,), -1, dtype=torch.int32, device=dev))
        self._orders = {}  # (width, rows) -> _tile_order
        self._views = 0  # the views rendered (a fill is made before the next one)
        self.lattice = None  # see _geo
        self._streams = {}
        self.launch = Launcher()
        self._no_limit = self._array(torch.full((1,), 2**31 - 1, dtype=torch.int32, device=dev))
        self._sub_buf = None  # scratch (M * n_sub, 3) for compacted sub-ray fill
        self._vec_stub = self._array(torch.zeros((AIR_PARTS * 4, 3), dtype=torch.float32,
                                                 device=dev), dtype=wp.vec3)  # fmt: skip
        self._axis_stub = _axis(self.k.Axis(), 0.0, 1.0, 2, 1.0)
        hooks = getattr(renderer, "patch_hooks", None)
        if hooks is not None:
            hooks.append(self._prepare)

    def for_view(self, renderer):
        """This backend for another view of its scene (a cameras.CameraRenderer)."""
        from ..cameras import for_view

        return for_view(self, renderer)

    @property
    def quality(self):
        """"exact" (the reference's estimator) or "realtime" (see the class)."""
        return self._quality

    @quality.setter
    def quality(self, value):
        if value not in ("exact", "realtime"):
            raise ValueError('quality: "exact" or "realtime"')
        self._quality = value

    # --- parameters ----------------------------------------------------------------------------

    def _array(self, t, dtype=None, keep=None):
        t = t.contiguous()
        (self._keep if keep is None else keep).append(t)
        return self.wp.from_torch(t, dtype=dtype) if dtype else self.wp.from_torch(t)

    @staticmethod
    def _decode_table(device):
        from .._core import texel_load

        return texel_load(torch.arange(256, dtype=torch.uint8, device=device)).contiguous()

    def _tex(self, texture, keep=None, rows=None):
        """The Tex of a globe.Texture (or of a patch's atlas and levels, scale 1); `rows`: its
        finest level's, when known on the host."""
        atlas, levels = texture.atlas, texture.levels
        t = self.k.Tex()
        if atlas.dtype == torch.uint8:
            t.bits8 = 1
            t.a8 = self._array(atlas, keep=keep)
            t.a16 = self._array(self._stub[torch.float16], keep=keep)
        elif atlas.dtype == torch.float16:
            t.bits8 = 0
            t.a16 = self._array(atlas, keep=keep)
            t.a8 = self._array(self._stub[torch.uint8], keep=keep)
        else:
            raise NotImplementedError(f"FastRenderer: textures of {atlas.dtype}")
        t.lut = self._lut
        t.levels = self._array(levels, keep=keep)
        t.count = int(levels.shape[0])
        rows = int(levels[0, 1]) if rows is None else rows
        t.texel = float(np.float32(math.pi * EARTH_RADIUS) / np.float32(rows))
        t.scale = float(getattr(texture, "scale", 1.0))
        return t

    def _air(self, atm):
        wp, k = self.wp, self.k
        if not atm.sun_lut:
            raise NotImplementedError("FastRenderer: the sunlight tables (sun_lut) only")
        if not atm.ms_delta:
            raise NotImplementedError("FastRenderer: ms_delta_scaling only")

        def vec(t):
            return wp.vec3(*(float(x) for x in t.detach().cpu()))

        a = k.Air()
        a.rayleigh, a.ext, a.sca, a.ozone = (vec(atm.rayleigh), vec(atm.ext_rgb),
                                             vec(atm.sca_rgb), vec(atm.ozone))  # fmt: skip
        a.h_rayleigh, a.h_mie, a.h_bg = atm.h_rayleigh, atm.h_mie, atm.h_bg
        a.bg_ratio, a.g, a.top, a.top64 = atm.bg_ratio, atm.g, atm.top, atm.top
        # the aerosol's phase: its table (per sr, theta 0 .. 180 deg) or Henyey-Greenstein
        a.hg = int(atm.phase_table is None)
        if a.hg:
            a.phase = self._array(torch.zeros((2, 3), device=atm.device), dtype=wp.vec3)
            a.phase_n, a.phase_inv_step = 2, 1.0
        else:
            table = (atm.phase_table.T / (4 * math.pi)).contiguous()
            a.phase = self._array(table, dtype=wp.vec3)
            a.phase_n, a.phase_inv_step = int(table.shape[0]), 1.0 / atm.phase_step
        # the continental average's table, mixed in by the day's share (globe.aod_continental)
        a.has_mix = int(not a.hg and atm.phase_continental is not None)
        a.phase_c = (self._array((atm.phase_continental.T / (4 * math.pi)).contiguous(),
                                 dtype=wp.vec3)
                     if a.has_mix else a.phase)  # fmt: skip
        a.tau_inv = 1.0 / atm.tau550
        a.steps = atm.steps
        a.lut_low, a.lut_high = atm._lut_low, atm._lut_high
        a.ms_albedo = atm.ms_albedo
        a.path = vec(atm.path)
        a.water_red = float(atm.water["max_red"])
        a.water_ratio = float(atm.water["blue_over_red"])
        a.brdf_v, a.brdf_g = atm.brdf_v, atm.brdf_g
        a.brdf_max = atm.brdf_max
        a.ice_lo, a.ice_hi = atm.ice_albedo
        a.wind = atm.wind
        a.sun_radius, a.refraction = atm.sun_radius, atm.refraction
        a.limb = wp.vec3(*atm.limb_darkening)
        a.terrain_sky = atm.terrain_sky
        a.relief_diffuse, a.relief_max = atm.relief_diffuse, atm.relief_max
        a.relief_soft = atm.relief_soft
        # the relief shadow's distances, as the reference's float32 (no float64 pow per pixel)
        a.relief_d = self._array(torch.tensor([400.0 * 1.29**k for k in range(16)],
                                              dtype=torch.float32, device=self.renderer.device))
        a.veil_height = atm.veil_height
        a.cirrus_1g = 1.0 - atm.cirrus_g
        a.sun_table = self._array(atm._sun_table_of(atm.ms_extinction)[0])
        light = atm.lost_light if atm.illumination != "direct" else None
        a.light_table = self._array(atm._sun_table_of(light)[0])
        a.multiple = int(atm.ms_lut is not None)
        dummy = torch.zeros((2, 2, 3), dtype=torch.float32, device=atm.device)
        a.ms_lut = self._array(atm.ms_lut if a.multiple else dummy)
        a.ms_lut_ground = self._array(atm.ms_lut_ground if a.multiple else dummy)
        return a

    def _surface(self, globe):
        s = self.k.Surface()
        s.ground = self._tex(globe.ground)
        s.lights = s.ground  # until the night lights are read (`_lights`)
        dev = globe.ground.atlas.device
        s.has_wind = int(globe.wind is not None)
        s.wind = self._array(globe.wind if s.has_wind else torch.zeros((2, 2), device=dev))
        s.has_ms_albedo = int(globe.ms_albedo is not None)
        s.ms_albedo = self._array(globe.ms_albedo if s.has_ms_albedo
                                  else torch.zeros((3, 2, 2), device=dev))  # fmt: skip
        aod = getattr(globe, "aod", None)  # the day's aerosol (clouds.aerosol_scale)
        s.has_aod = int(aod is not None)
        s.aod = self._array(aod if s.has_aod else torch.zeros((2, 2), device=dev))
        share = getattr(globe, "aod_continental", None)  # its share of continental species
        s.has_aod_c = int(s.has_aod and share is not None)
        s.aod_c = self._array(share if s.has_aod_c else torch.zeros((2, 2), device=dev))
        # the land's bidirectional reflectance (Atmosphere.brdf_declination)
        decl = self.renderer.atmosphere.brdf_declination(globe)
        s.brdf = int(decl is not None)
        s.brdf_decl = 0.0 if decl is None else float(decl)
        fractions = getattr(globe, "fractions", None)  # open water and ice by area
        s.has_fractions = int(fractions is not None)
        s.fractions = self._tex(fractions) if s.has_fractions else s.ground
        return s

    def _lights(self):
        """The night lights' texture (globe.lights, read on first use as the renderer does)."""
        if not self._lights_on:
            lights = self.renderer.globe.lights
            if lights is None:
                return False
            if lights.atlas.shape[1] != 1:
                raise NotImplementedError("FastRenderer: one-channel night lights only")
            self.surface.lights = self._tex(lights)
            self._lights_on = True
        return True

    def _clouds(self, globe, atm):
        wp, k = self.wp, self.k
        c = k.Clouds()
        c.on = int(globe.top_m > 0)
        c.coverage, c.coverage_max = self._array(globe.coverage), self._array(globe.coverage_max)
        c.top, c.top_max = self._array(globe.top), self._array(globe.top_max)
        c.base_min = self._array(_global_bases(globe))
        c.thick, c.tau = self._array(globe.thick), self._array(globe.tau)
        c.colour = self._tex(globe.cloud)
        self._top_shell(c, globe.top_m)
        c.height_scale = globe.height_scale
        c.steps = globe.steps
        c.g1 = 1 - globe.g
        c.glint_tau = float(getattr(globe, "glint_tau", 1 - globe.g))
        c.edge, c.amplitude = globe.edge, globe.amplitude
        if len(globe.scales) > 4:
            raise NotImplementedError("FastRenderer: at most 4 noise octaves")
        c.scales = wp.vec4(*(list(globe.scales) + [1.0] * (4 - len(globe.scales))))
        c.n_scales = len(globe.scales)
        c.seed = globe.seed
        c.low, c.high = globe.taper
        c.shadows = int(globe.shadows)
        c.has_sky = int(globe.sky is not None)
        c.sky = wp.vec3(*(globe.sky if globe.sky is not None else (0.0, 0.0, 0.0)))
        c.skip_samples = globe.skip_samples
        c.skip_max_path = globe.skip_max_path_m
        # the fractions of the path of the skip and shell samples, the reference's Python
        # floats (exact float64: no float64 division per sample on the device)
        n = globe.skip_samples
        dev = self.renderer.device
        c.occ_c = self._array(torch.tensor([(j + 0.5) / n for j in range(n)],
                                           dtype=torch.float64, device=dev))
        c.shell_c = self._array(torch.tensor([j / (2 * n) for j in range(2 * n + 1)],
                                             dtype=torch.float64, device=dev))
        c.rayleigh_g = float(atm.rayleigh[1])
        c.mie_scattering = atm.mie_scattering
        c.early_exit = self.early_exit
        c.skip_empty = 1
        self._cloud_table(c, atm)
        return c

    def _cloud_table(self, c, atm):
        """The reflectance table's arrays on the Clouds struct (has_table 0 without it)."""
        wp = self.wp
        optics = atm.cloud_optics
        c.has_table = int(optics is not None)
        if optics is None:
            dev = self.renderer.device
            c.tab_phase = self._array(torch.zeros((2, 3), device=dev), dtype=wp.vec3)
            c.tab_ms = self._array(torch.zeros((16, 3), dtype=torch.float16, device=dev),
                                   dtype=wp.vec3h)  # fmt: skip
            c.tab_nt = c.tab_n0 = c.tab_nv = c.tab_np = 2
            return
        c.tab_phase = self._array(optics.phase.T, dtype=wp.vec3)
        c.tab_inv_phase_step = 1.0 / optics.phase_step
        # float16: half the reads (the radiance to ~5e-4, the table's interpolation ~1e-2)
        c.tab_ms = self._array(optics.ms.reshape(3, -1).T.half(), dtype=wp.vec3h)
        c.tab_log2_lo, c.tab_inv_log2_step = optics.log2_lo, 1.0 / optics.log2_step
        c.tab_tau_lo = 2.0**optics.log2_lo
        c.tab_nt, c.tab_n0, c.tab_nv, c.tab_np = optics.n_tau, optics.n0, optics.nv, optics.np
        c.tab_x0_scale = (optics.n0 - 1) / optics.theta0_max
        c.tab_xv_scale = (optics.nv - 1) / optics.theta_max

    def _top_shell(self, c, top_m):
        """The shell of the highest cloud (clouds.radiance's top_r) and its height."""
        globe = self.renderer.globe
        top_r = EARTH_RADIUS + (top_m + 0.1 * globe.thickness_m) * globe.height_scale + 1.0
        c.top_r = top_r
        c.ceiling = float(top_r - EARTH_RADIUS)

    def _no_patch(self):
        p = self.k.Patch()
        p.on = 0
        h = self._array(torch.zeros((2, 2), dtype=torch.float16, device=self.renderer.device))
        h4 = self._array(torch.zeros((2, 2, 4), dtype=torch.float16, device=self.renderer.device),
                         dtype=self.wp.vec4h)  # fmt: skip
        p.cover = p.cover_max = p.tau = p.top = p.thick = h
        p.clouds4 = h4
        p.bounds = self._array(torch.zeros((2, 2, 2), dtype=torch.float16,
                                           device=self.renderer.device), dtype=self.wp.vec2h)
        p.has_max = 0
        p.clear_r = p.clear_g = p.clear_b = h
        p.relief_h = p.relief_e = p.relief_n = h
        p.terrain_e = p.terrain_n = h
        p.veil = h
        p.frac_w = p.frac_i = h
        p.has_fractions = 0
        p.colour = self.surface.ground
        p.has_clear = p.has_terrain = p.has_veil = p.has_fade = 0
        p.focus = self._array(torch.zeros(4, dtype=torch.float64, device=self.renderer.device))
        self._no_subtexel(p)
        return p

    def _no_subtexel(self, p, keep=None):
        p.has_sub = 0
        p.sub_scales = self.wp.vec3(1.0, 1.0, 1.0)
        p.sub_seed = 0
        p.sub_width = 1.0
        p.sub_dome = 0.0
        p.sub_table = self._array(torch.zeros(2, dtype=torch.float32,
                                              device=self.renderer.device), keep=keep)  # fmt: skip

    def release_patch(self):
        """Let go of the renderer's patch: its Patch, the tensors it points to and the last
        view's fill (whose launch holds the Patch; a fill asked for afterwards does nothing and
        returns False, as once another view is rendered). The renderer gives a patch up
        through this before its memory can go back to the GPU; the next frame builds the
        Patch of the renderer's patch again."""
        self._patch_keep = []
        self.patch = self._no_patch()
        self._patch_of = None
        self._fill = None

    def _sync_patch(self):
        """The Patch of the renderer's current patch (built again when it holds another one),
        and the shell of the highest cloud with its tops."""
        from ..clouds import highest_top

        patch = self.renderer.patch
        if patch is self._patch_of:
            if patch is not None and getattr(patch, "fade", None) is not None:
                # around the view's focus (host values: no synchronisation)
                focus = getattr(self.renderer, "focus_rad", None)
                self._top_shell(self.clouds, highest_top(self.renderer.globe, patch, focus))
            return
        globe = self.renderer.globe
        self._patch_keep = []  # the previous patch's tensors released
        if patch is None:
            self.patch = self._no_patch()
            self._top_shell(self.clouds, globe.top_m)
            self._patch_of = None
            return
        if patch.thick is None:
            raise NotImplementedError("FastRenderer: patches with their thickness map only")
        keep = self._patch_keep
        stub_h = torch.zeros((2, 2), dtype=torch.float16, device=patch.cover.device)
        p = self.k.Patch()
        p.on = 1
        maps = _patch_maps(patch, globe)
        if patch.cover.is_cuda:  # (made on the prefetch's stream: see render._handed_over)
            current = torch.cuda.current_stream(patch.cover.device)
            for t in (maps.cover_max, maps.bounds, maps.clouds4):
                if t is not None:
                    t.record_stream(current)
        lat0, lat1, p.lon0, p.span = maps.box
        p.lat0, p.lat1 = lat0, lat1
        p.mid = 0.5 * (lat0 + lat1)
        p.scale = math.pi / (lat1 - lat0)
        p.cover = self._array(patch.cover, keep=keep)
        cover_max = maps.cover_max
        p.has_max = int(cover_max is not None)
        p.cover_max = self._array(cover_max if p.has_max else stub_h, keep=keep)
        p.bounds = self._array(maps.bounds, dtype=self.wp.vec2h, keep=keep)
        p.clouds4 = self._array(maps.clouds4, dtype=self.wp.vec4h, keep=keep)
        p.tau = self._array(patch.tau, keep=keep)
        p.top = self._array(patch.top, keep=keep)
        if getattr(patch, "subtexel", None) is not None:  # cumulus smaller than the texel
            scales, seed, width, table, dome = patch.subtexel
            p.has_sub = 1
            p.sub_scales = self.wp.vec3(*scales)
            p.sub_seed, p.sub_width, p.sub_dome = int(seed), float(width), float(dome)
            p.sub_table = self._array(table.float().contiguous(), keep=keep)
        else:
            self._no_subtexel(p, keep=keep)
        p.thick = self._array(patch.thick, keep=keep)

        class _T:
            atlas, levels, scale = patch.atlas, patch.levels, 1.0

        p.colour = self._tex(_T, keep=keep, rows=maps.colour_rows)
        stub = self._array(torch.zeros((2, 2), dtype=torch.float16, device=patch.top.device),
                           keep=keep)  # fmt: skip
        p.has_clear = int(bool(patch.clear))
        clear = patch.clear if patch.clear else (stub, stub, stub)
        p.clear_r, p.clear_g, p.clear_b = (m if m is stub else self._array(m, keep=keep)
                                           for m in clear)  # fmt: skip
        p.relief_h, p.relief_e, p.relief_n = (self._array(m, keep=keep) for m in patch.relief)
        p.has_terrain = int(patch.terrain is not None)
        if p.has_terrain:
            p.terrain_e = self._array(patch.terrain[0], keep=keep)
            p.terrain_n = self._array(patch.terrain[1], keep=keep)
        else:
            p.terrain_e = p.terrain_n = stub
        p.has_veil = int(patch.veil is not None)
        p.veil = self._array(patch.veil, keep=keep) if p.has_veil else stub
        fractions = getattr(patch, "fractions", ())
        p.has_fractions = int(bool(fractions))
        p.frac_w, p.frac_i = ((self._array(m, keep=keep) for m in fractions) if fractions
                              else (stub, stub))  # fmt: skip
        p.has_fade = int(getattr(patch, "fade", None) is not None)
        if p.has_fade:
            p.fade, p.feather = maps.fade
            p.focus = self.wp.from_torch(patch.focus)  # set per view by the renderer, in place
        else:
            p.fade, p.feather = 1.0, 1.0
            p.focus = self._array(torch.zeros(4, dtype=torch.float64, device=patch.top.device),
                                  keep=keep)  # fmt: skip
        focus = getattr(self.renderer, "focus_rad", None) if p.has_fade else None
        self._top_shell(self.clouds, highest_top(globe, patch, focus))
        self.patch = p
        self._patch_of = patch

    def _prepare(self, patch):
        """The renderer's hook on each tiled patch it assembles (in the prefetch's thread and
        stream): what the kernels need of it (`_patch_maps`, with the highest-top tiles of
        clouds.patch_top_tiles) made there, not in the frame that takes the patch."""
        if patch.thick is not None:
            _patch_maps(patch, self.renderer.globe)

    # --- a frame ---------------------------------------------------------------------------------

    def _space(self, position, rotation, sun):
        """Into the rendering space (as EarthRenderer.view): z stretched by a / b."""
        s = np.diag([1.0, 1.0, self.renderer.stretch])
        sun = s @ sun
        return s @ position, (None if rotation is None else s @ rotation), sun / np.linalg.norm(
            sun)

    def _light(self, sun, k_rgb, disc, night):
        """A Light: `sun` (unit, rendering space), the camera model's `k_rgb`, the solar disc,
        and with `night` the city lights and the airglow (EarthRenderer._night)."""
        from ..clouds import AIRGLOW_FLOOR
        from ..render import AIRGLOW_LAYERS, NIGHT_LIGHTS_COLOUR, NIGHT_LIGHTS_RADIANCE

        wp = self.wp
        lt = self.k.Light()
        lt.sun = wp.vec3d(*sun)
        lt.k_rgb = wp.vec3(*(float(x) for x in k_rgb))
        lt.disc = int(bool(disc))
        lt.has_lights, lt.n_glow = 0, 0
        lt.lights = lt.glow0 = lt.glow1 = wp.vec3(0.0, 0.0, 0.0)
        lt.glow_h0 = lt.glow_w0 = lt.glow_h1 = lt.glow_w1 = 1.0
        lt.floor = AIRGLOW_FLOOR * max(float(x) for x in k_rgb)
        lt.has_tab = lt.has_glow_tab = lt.glow_away = 0
        lt.tab = lt.glow_tab = self._vec_stub
        lt.axis = lt.glow_axis = self._axis_stub
        lt.n_phi, lt.phi_lo, lt.phi_hi = 2, 0.0, 1.0
        lt.e1, lt.e2 = wp.vec3d(1.0, 0.0, 0.0), wp.vec3d(0.0, 1.0, 0.0)
        if night:
            lum = self.renderer.camera_model.k_luminance
            lt.lights = wp.vec3(*(NIGHT_LIGHTS_RADIANCE * lum * c for c in NIGHT_LIGHTS_COLOUR))
            lt.has_lights = int(self._lights())
            layers = [(wp.vec3(*(z * lum * c for c in colour)), h, w)
                      for z, colour, h, w in AIRGLOW_LAYERS]  # fmt: skip
            if len(layers) > 2:
                raise NotImplementedError("FastRenderer: at most two airglow layers")
            lt.n_glow = len(layers)
            lt.glow0, lt.glow_h0, lt.glow_w0 = layers[0]
            if len(layers) > 1:
                lt.glow1, lt.glow_h1, lt.glow_w1 = layers[1]
        return lt

    def _lights_of(self, when, sun, night, moon, disc, position=None):
        """The Sun's Light, the Moon's (EarthRenderer._passes; the Sun's own where it is not
        needed) and whether all the ground seen from `position` is in daylight (_all_day)."""
        from ..frames import moon_position, moonlight, sun_direction
        from ..render import MOON_COLOUR, sun_k

        r = self.renderer
        sun = sun_direction(when, "ecef") if sun is None else np.asarray(sun, np.float64)
        k_sun = sun_k(r.camera_model.k, when)  # the Sun on the date (the units: at 1 AU)
        sun_light = self._light(self._space(np.zeros(3), None, sun)[2], k_sun, disc,
                                night)  # fmt: skip
        moon_light = sun_light
        day = position is not None and _all_day(position, sun_light.sun)
        if moon and not day:
            direction, _ = moon_position(when)
            ratio = moonlight(when)
            k_moon = tuple(k * ratio * c for k, c in zip(k_sun, MOON_COLOUR,
                                                          strict=True))  # fmt: skip
            moon_light = self._light(self._space(np.zeros(3), None, direction)[2], k_moon, False,
                                     False)  # fmt: skip
        return sun_light, moon_light, day

    def _geo(self, position, rotation, k, mode):
        wp = self.wp
        g = self.k.Geo()
        g.origin = wp.vec3d(*position)
        g.turn = wp.mat33d(*np.eye(3).ravel())
        g.turn32 = wp.mat33(*np.eye(3).ravel())
        g.axis32 = wp.vec3(0.0, 0.0, 1.0)
        g.inv_k = wp.mat33d(*np.linalg.inv(k).ravel())
        g.rotation = wp.mat33d(*np.asarray(rotation, np.float64).ravel())
        g.axes = wp.mat33d(*np.eye(3).ravel())
        g.k00 = float(k[0, 0])
        g.stretch = g.stretch64 = float(self.renderer.stretch)
        g.mode = mode
        g.ss, g.first, g.sub_width, g.step, g.chunk, g.env_height = 1, 0, 1, 1, 1, 1
        g.hash_jitter = int(self.jitter_mode == "hash")
        g.seed = int(self.renderer.globe.jitter_seed)
        # the lattice anchored to the ground (reuse.WorldReuse sets it for a render): (the
        # anchor camera's origin, axes and intrinsics in the rendering space, the class's
        # offset, the image's focal length, its camera, the array of the heights the rays
        # see); None: each pixel's own ray
        g.lattice = 0
        if self.lattice is not None and mode == 0:
            origin, rot, k_anchor, c, k00 = self.lattice[:5]
            g.k00 = float(k00)  # (the footprint: the image's pixel, not the lattice's step)
            rot = np.asarray(rot, np.float64)
            k_anchor = np.asarray(k_anchor, np.float64)
            g.lattice = 1
            g.anchor_origin = wp.vec3d(*np.asarray(origin, np.float64))
            g.anchor_rot = wp.mat33d(*rot.ravel())
            g.anchor_inv_rot = wp.mat33d(*np.linalg.inv(rot).ravel())
            g.anchor_k = wp.mat33d(*k_anchor.ravel())
            g.anchor_inv_k = wp.mat33d(*np.linalg.inv(k_anchor).ravel())
            g.lattice_c = wp.vec2d(float(c[0]), float(c[1]))
            g.seen_h = self.lattice[6]
        return g

    def _jitter_table(self, sizes):
        """The reference's jitter of a frame: one torch.rand draw from the globe's seed per
        call (`sizes`: the rays of each call), concatenated in the order of the rays."""
        key = tuple(sizes)
        table = self._jitter.get(key)
        if table is None:
            dev = self.renderer.device
            parts = []
            for n in sizes:
                gen = torch.Generator(device=dev).manual_seed(self.renderer.globe.jitter_seed)
                parts.append(torch.rand(n, generator=gen, device=dev, dtype=torch.float64)
                             .to(torch.float32))  # fmt: skip
            table = torch.cat(parts)
            self._jitter = {key: table}  # one frame size at a time
        return table

    def _ray_ranges(self, position, rotation, k, width, height):
        """The range of u (kernels.Axis) and of the azimuth about the nadir (unfolded:
        directions about n, e1 and e2 set per light) of the rays of a frame, from rays along
        the image's border (and the nadir's if the image holds it); None if the camera is not
        above the air."""
        atm = self.renderer.atmosphere
        rho = float(np.linalg.norm(position))
        top = EARTH_RADIUS + atm.top
        if rho <= top + 1.0:
            return None
        n = -position / rho
        w, h = float(width), float(height)
        x = np.concatenate([_BORDER_T * w, _BORDER_T * w, _BORDER_Z, _BORDER_1 * w])
        y = np.concatenate([_BORDER_Z, _BORDER_1 * h, _BORDER_T * h, _BORDER_T * h])
        m = rotation @ np.linalg.inv(k)
        rays = (m @ np.vstack([x, y, _BORDER_ONES])).T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        local = np.linalg.solve(m, n)  # the nadir in the pixel grid
        nadir = local[2] > 0 and 0 <= local[0] / local[2] <= w and 0 <= local[1] / local[2] <= h
        cos_t = rays @ n
        p = rho * np.sqrt(np.clip(1.0 - cos_t**2, 0.0, 1.0))
        u = np.where(p < EARTH_RADIUS, -np.sqrt(np.clip(EARTH_RADIUS**2 - p**2, 0.0, None)),
                     np.sqrt(np.clip(p**2 - EARTH_RADIUS**2, 0.0, None)))  # fmt: skip
        away = cos_t <= 0.0
        cap_air = math.sqrt(top**2 - EARTH_RADIUS**2)
        cap_glow = math.sqrt(rho**2 - EARTH_RADIUS**2)
        u_air = np.where(away | (p >= top), cap_air, u)
        u_glow = np.where(away, cap_glow, u)
        lo = -EARTH_RADIUS if nadir else float(min(u_air.min(), u_glow.min()))
        return {"rays": rays, "n": n, "nadir": nadir, "lo": lo, "rho": rho,
                "air_hi": float(u_air.max()), "glow_hi": float(u_glow.max()),
                "cap_air": cap_air, "cap_glow": cap_glow}  # fmt: skip

    def _table(self, key, rows):
        t = self._tables.get(key)
        if t is None or t.shape[0] != rows:
            t = torch.empty((rows, 3), dtype=torch.float32, device=self.renderer.device)
            self._tables[key] = t
        return t

    def _air_tables(self, slot, lt, position, ranges, allow_approx=False):
        """The light's air table and (with its airglow) its airglow table, made on the
        device now (kernels.air_table, glow_table)."""
        from ..render import AIRGLOW_LAYERS

        wp, k, o = self.wp, self.k, self.options
        n = ranges["n"]
        sun = np.array([lt.sun[0], lt.sun[1], lt.sun[2]], np.float64)
        e1 = sun - (sun @ n) * n
        if np.linalg.norm(e1) < 1e-9:  # the light at the nadir or the zenith: any azimuth
            e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        lt.e1, lt.e2 = wp.vec3d(*e1), wp.vec3d(*e2)
        origin = wp.vec3d(*position)
        stream = self._stream()
        span = ranges["air_hi"] - ranges["lo"]
        margin = 0.01 * span + 1.0
        rho = ranges["rho"]
        cos_s = float(sun @ n)
        if o.air_table:
            rays = ranges["rays"]
            if ranges["nadir"]:
                phi_lo, phi_hi = 0.0, math.pi
            else:
                phi = np.arctan2(np.abs(rays @ e2), rays @ e1)
                pad = 2.0 * (phi.max() - phi.min()) / max(o.air_phi - 1, 1) + 0.01
                phi_lo, phi_hi = max(phi.min() - pad, 0.0), min(phi.max() + pad, math.pi)
            req_lo = max(ranges["lo"] - margin, -EARTH_RADIUS)
            req_hi = min(ranges["air_hi"] + margin, ranges["cap_air"])
            top_r = float(self.clouds.top_r)
            k_rgb = (float(lt.k_rgb[0]), float(lt.k_rgb[1]), float(lt.k_rgb[2]))
            cached = self._air_cache.get(slot)
            hit = False
            if cached is not None:
                c_rho, c_cos, c_top, c_krgb, c_ax, c_plo, c_phi, c_np, c_tab = cached
                if (c_top == top_r and c_krgb == k_rgb
                        and c_np == int(o.air_phi) and c_ax.n == int(o.air_u)
                        and req_lo >= c_ax.lo and req_hi <= c_ax.hi
                        and phi_lo >= c_plo and phi_hi <= c_phi
                        and (c_ax.hi - c_ax.lo) <= 1.5 * span + 500.0
                        and (c_phi - c_plo) <= 1.5 * (phi_hi - phi_lo) + 0.1
                        and ((c_rho == rho and c_cos == cos_s)
                             or (allow_approx and abs(c_rho - rho) <= 50.0
                                 and abs(c_cos - cos_s) <= 1e-4))):
                    hit = True
            if hit:
                lt.axis = c_ax
                lt.n_phi, lt.phi_lo, lt.phi_hi = c_np, c_plo, c_phi
                lt.tab = c_tab
            else:
                extra = (0.025 * span + 100.0) if allow_approx else 0.0
                phi_ex = 0.03 if allow_approx else 0.0
                ax_lo = req_lo - extra
                ax_hi = req_hi + extra
                p_lo = max(phi_lo - phi_ex, 0.0)
                p_hi = min(phi_hi + phi_ex, math.pi)
                lt.axis = _axis(k.Axis(), ax_lo, ax_hi, o.air_u, ranges["cap_air"])
                lt.n_phi, lt.phi_lo, lt.phi_hi = int(o.air_phi), float(p_lo), float(p_hi)
                nodes = AIR_ENDS * o.air_u * o.air_phi
                table = self._table((slot, "air"), nodes * AIR_PARTS)
                lt.tab = wp.from_torch(table, dtype=wp.vec3)
                self.launch(k.air_table, dim=nodes,
                            inputs=[origin, lt, self.air, top_r, lt.tab],
                            device=self.device, stream=stream)  # fmt: skip
                self._air_cache[slot] = (rho, cos_s, top_r, k_rgb, lt.axis, lt.phi_lo, lt.phi_hi,
                                         lt.n_phi, lt.tab)  # fmt: skip
            lt.has_tab = 1
        if o.glow_table and lt.n_glow > 0:
            lt.glow_away = int(any(rho - EARTH_RADIUS <= h + 4.0 * w + 1.0
                                   for _, _, h, w in AIRGLOW_LAYERS))  # fmt: skip
            g_span = ranges["glow_hi"] - ranges["lo"]
            g_margin = 0.01 * g_span + 1.0
            g_lo = max(ranges["lo"] - g_margin, -EARTH_RADIUS)
            g_hi = min(ranges["glow_hi"] + g_margin, ranges["cap_glow"])
            g_lum = float(self.renderer.camera_model.k_luminance)
            gc = self._glow_cache.get(slot)
            ghit = False
            if gc is not None:
                c_rho, c_away, c_ng, c_lum, c_ax, c_tab = gc
                if (c_away == lt.glow_away and c_ng == lt.n_glow and c_lum == g_lum
                        and c_ax.n == int(o.glow_u)
                        and g_lo >= c_ax.lo and g_hi <= c_ax.hi
                        and (c_ax.hi - c_ax.lo) <= 1.5 * g_span + 500.0
                        and (c_rho == rho or (allow_approx and abs(c_rho - rho) <= 50.0))):
                    ghit = True
            if ghit:
                lt.glow_axis = c_ax
                lt.glow_tab = c_tab
            else:
                g_ex = (0.025 * g_span + 100.0) if allow_approx else 0.0
                lt.glow_axis = _axis(k.Axis(), g_lo - g_ex, g_hi + g_ex, o.glow_u,
                                     ranges["cap_glow"])  # fmt: skip
                nodes = 2 * 2 * o.glow_u
                table = self._table((slot, "glow"), nodes)
                lt.glow_tab = wp.from_torch(table, dtype=wp.vec3)
                self.launch(k.glow_table, dim=nodes, inputs=[origin, lt, self.air, lt.glow_tab],
                            device=self.device, stream=stream)  # fmt: skip
                self._glow_cache[slot] = (rho, lt.glow_away, lt.n_glow, g_lum, lt.glow_axis,
                                          lt.glow_tab)  # fmt: skip
            lt.has_glow_tab = 1

    def compact(self, mask, fit=None):
        """The indices of `mask`'s marked elements (int32, ascending) without waiting for the GPU
        to know how many they are, as torch.nonzero does: a Listed. A kernel over the list is
        launched with its `most`, and its threads past the count return at once (an empty thread
        costs next to nothing: 33 million, 0.1 ms on an RTX 5080). With `fit`, the list holds
        that many at most and `over` marks the rest."""
        wp = self.wp
        marks = mask if mask.dtype == torch.bool else mask != 0  # (what is summed: 0 or 1)
        marks = marks.reshape(-1).contiguous().view(torch.uint8)
        n = marks.numel()
        ends = torch.cumsum(marks, 0, dtype=torch.int32)
        idx = torch.empty(n, dtype=torch.int32, device=marks.device)
        over = None if fit is None or fit >= n else torch.empty_like(marks)
        w_over = self._pick_stub if over is None else wp.from_torch(over)
        self.launch(self.k.compact_list, dim=n,
                    inputs=[wp.from_torch(marks), wp.from_torch(ends), -1 if over is None else fit,
                            wp.from_torch(idx), w_over],
                    device=self.device, stream=self._stream())  # fmt: skip
        most = n if over is None else fit
        if marks.device.type == "cpu":  # (nothing to wait for)
            most = min(most, int(ends[-1]))
        return Listed(wp.from_torch(idx), wp.from_torch(ends[-1:]), most, over)

    def _stream(self):
        if self.device == "cpu":
            return None
        s = torch.cuda.current_stream(self.renderer.device)
        stream = self._streams.get(s.cuda_stream)
        if stream is None:
            stream = self._streams[s.cuda_stream] = self.wp.stream_from_torch(s)
        return stream

    def _launch(self, geo, sun_light, moon_light, moon, out, n_out, n_rays, calls, sizes,
                whole=None, moon_grid=None, kind="view", hidden=None, adaptive=False,
                trace=True):  # fmt: skip
        """The kernels: whether the Moon's pass is drawn (`moon`; if `moon_grid` = (the
        camera's inverse intrinsics, columns, rows), where EarthRenderer.needs_moon would, on
        the device), the night lights' gate (per call of the reference, or over `whole` = (its
        geometry, its sub-rays): the whole frame) and the radiance (`hidden`: a uint8 tensor
        of the output pixels left out; `adaptive`: the adaptive supersampling, see
        RealtimeOptions). Returns fill(need): the radiance of the pixels `need` marks, launched
        again as it was (every sub-ray of them)."""
        wp, k = self.wp, self.k
        flag_geo, flag_rays = (geo, n_rays) if whole is None else whole
        stream = self._stream()
        self.clouds.early_exit = self.early_exit
        steps, options = int(self.renderer.globe.steps), self.options  # (set at any time)
        stride = options.cloud_stride if self._quality == "realtime" else 0.0
        if stride > 0 and geo.ss == 1 and self.renderer.reuse is None:
            steps = max(round(options.cloud_steps * steps), 1)
        march = (stride, steps, options.cloud_steps_min)
        self._march(march)
        self._moon[kind].zero_()
        if moon and moon_grid is None:
            self._moon[kind].fill_(1)
        elif moon:
            inv_k, cols, rows = moon_grid
            self.launch(k.moon_flag, dim=cols * rows,
                        inputs=[geo, inv_k, MOON_GRID, cols, sun_light.sun, moon_light.sun,
                                self._moon_wp[kind]],
                        device=self.device, stream=stream)  # fmt: skip
        if sun_light.has_lights:
            if self._flags[kind].numel() < calls:
                self._flags[kind] = torch.zeros(calls, dtype=torch.int32,
                                                device=self.renderer.device)  # fmt: skip
            self._flags[kind].zero_()
            flags = wp.from_torch(self._flags[kind])
            if not _all_day(geo.origin, sun_light.sun):
                self.launch(k.dark_flags, dim=flag_rays, inputs=[flag_geo, sun_light.sun, flags],
                            device=self.device, stream=stream)  # fmt: skip
        else:
            flags = wp.from_torch(self._flags[kind])
        table = None
        if self.jitter_mode == "exact" and self.clouds.on:
            table = self._jitter_table(sizes)
            jitter = wp.from_torch(table)
        else:
            jitter = self._jitter_stub
        flat = wp.from_torch(out.view(-1, 3), dtype=wp.vec3)
        inputs = [geo, sun_light, moon_light, self._moon_wp[kind], self.air, self.surface,
                  self.clouds, self.patch, flags, jitter]  # fmt: skip
        pick, mode = self._pick_stub, 0
        if hidden is not None:
            pick, mode = wp.from_torch(hidden.reshape(-1), dtype=wp.uint8), 1
        if geo.tiled:  # whole blocks of 32 x 8 pixels (kernels.tile_pixel)
            n_out = -(-geo.width // 32) * -(-geo.rows // 8) * 256
        if adaptive:
            return self._adaptive(inputs, out, n_out, hidden, geo.width, geo.rows, stream, march)
        none = [self._list_stub, self._vec_stub, self._vec_stub]
        if trace:
            self.launch(k.radiance, dim=n_out, inputs=[*inputs, pick, mode, 0, *none, flat],
                        device=self.device, stream=stream)  # fmt: skip

        def fill(need, dst=None, idx=None):
            self._march(march)
            st = self._stream()
            target = flat if dst is None else wp.from_torch(dst.view(-1, 3), dtype=wp.vec3)
            n_sub = int(geo.ss * geo.ss) if geo.mode == 0 else 1
            over = None
            if idx is None:  # (the buffer below: a ray a pixel of the image)
                idx = self.compact(need, None if n_sub == 1 else max(1, need.numel() // n_sub))
                over = idx.over
            elif torch.is_tensor(idx):  # (every one of them)
                idx = Listed(wp.from_torch(idx), self._no_limit, int(idx.numel()), None)
            w_idx, w_count, m = idx.idx, idx.count, idx.most
            if m == 0:
                return
            if n_sub == 1:
                self.launch(k.radiance_subrays, dim=m,
                            inputs=[*inputs, w_idx, w_count, 1, self._vec_stub, target],
                            device=self.device, stream=st)  # fmt: skip
                return
            total_rays = m * n_sub
            buf = self._sub_buf
            if buf is None or buf.shape[0] < total_rays:
                buf = self._sub_buf = torch.empty((total_rays, 3), dtype=torch.float32,
                                                  device=out.device)  # fmt: skip
            w_sub = wp.from_torch(buf[:total_rays], dtype=wp.vec3)
            self.launch(k.radiance_subrays, dim=total_rays,
                        inputs=[*inputs, w_idx, w_count, n_sub, w_sub, target],
                        device=self.device, stream=st)  # fmt: skip
            self.launch(k.reduce_subrays, dim=m, inputs=[w_idx, w_count, w_sub, n_sub, target],
                        device=self.device, stream=st)  # fmt: skip
            if over is not None:  # the pixels past the buffer: all their sub-rays in a thread
                n_whole = need.numel()
                if geo.tiled:
                    n_whole = -(-geo.width // 32) * -(-geo.rows // 8) * 256
                self.launch(k.radiance, dim=n_whole,
                            inputs=[*inputs, wp.from_torch(over), 2, 0, *none, target],
                            device=self.device, stream=st)  # fmt: skip

        def rerun(dst=None):
            self._march(march)
            target = flat if dst is None else wp.from_torch(dst.view(-1, 3), dtype=wp.vec3)
            self.launch(k.radiance, dim=n_out, inputs=[*inputs, pick, mode, 0, *none, target],
                        device=self.device, stream=self._stream())  # fmt: skip

        fill.rerun = rerun
        fill.keep = (out, table)  # the memory its inputs point to
        fill.geo = geo  # (its launches read it as it is then: reuse.WorldReuse changes it)
        return fill

    def _march(self, march):
        """The clouds' march of a frame: its stride and its steps. Its fills set it again (a map
        made between has its own)."""
        self.clouds.stride, self.clouds.steps, self.clouds.steps_min = march

    def _adaptive(self, inputs, out, n_out, hidden, width, rows, stream, march):
        """_launch's radiance with the adaptive supersampling (RealtimeOptions): the first and
        last sub-rays of every pixel, their mean where they agree (_chosen), the pixel's other
        sub-rays where they do not (the whole pixel's mean, as without it). With `hidden`, the
        pair is drawn as far as the choice of the pixels shown needs (2 pixels into the hidden
        ones) and at the white's grid, so that the frame is the whole one's to the bit;
        fill(need) draws the pairs the choice of `need` needs, then those pixels."""
        wp, k = self.wp, self.k
        pool = torch.nn.functional.max_pool2d
        first, last = torch.empty_like(out), torch.empty_like(out)
        flat = wp.from_torch(out.view(-1, 3), dtype=wp.vec3)
        pair = [wp.from_torch(t.view(-1, 3), dtype=wp.vec3) for t in (first, last)]
        grid = self._white_grid(width, rows)
        hid = None
        if hidden is None:
            drawn = torch.ones((rows, width), dtype=torch.bool, device=out.device)
            pick, mode = self._pick_stub, 0
        else:
            hid = hidden.view(rows, width) != 0
            near = pool((~hid).float()[None, None], 5, 1, 2)[0, 0] > 0
            drawn = ~hid | near | grid
            skip = (~drawn).to(torch.uint8).contiguous()
            pick, mode = wp.from_torch(skip.view(-1), dtype=wp.uint8), 1
        self.launch(k.radiance, dim=n_out,
                    inputs=[*inputs, pick, mode, 1, self._list_stub, *pair, flat],
                    device=self.device, stream=stream)  # fmt: skip
        white = self._adaptive_white(first, grid)
        chosen = self._chosen(first, last, white)
        torch.add(first, last, alpha=1.0, out=out).mul_(0.5)
        if hid is not None:
            chosen = chosen & ~hid
        listed = self._listed(chosen, width, rows)
        self.launch(k.radiance, dim=n_out, inputs=[*inputs, self._pick_stub, 0, 2,
                                                   wp.from_torch(listed), *pair, flat],
                    device=self.device, stream=stream)  # fmt: skip
        if hid is not None:
            out.masked_fill_(hid[..., None], 0.0)
        state = {"drawn": drawn}

        def fill(need, idx=None):
            self._march(march)
            need = need.reshape(rows, width).to(out.device) != 0
            stream = self._stream()
            ring = (pool(need.float()[None, None], 5, 1, 2)[0, 0] > 0) & ~state["drawn"]
            ring_u8 = ring.to(torch.uint8).contiguous()
            self.launch(k.radiance, dim=n_out,
                        inputs=[*inputs, wp.from_torch(ring_u8.view(-1), dtype=wp.uint8), 2, 1,
                                self._list_stub, *pair, flat],
                        device=self.device, stream=stream)  # fmt: skip
            state["drawn"] = state["drawn"] | ring
            out.copy_(torch.where(need[..., None], (first + last) * 0.5, out))
            refine = self._listed(self._chosen(first, last, white) & need, width, rows)
            self.launch(k.radiance, dim=n_out, inputs=[*inputs, self._pick_stub, 0, 2,
                                                       wp.from_torch(refine), *pair, flat],
                        device=self.device, stream=stream)  # fmt: skip

        fill.keep = (out, first, last, white)  # the memory its inputs point to
        return fill

    def _tile_order(self, width, rows):
        """The output pixel of each thread of a tiled launch (kernels.tile_pixel; -1 past the
        image), int32 on the device; cached per size."""
        key = (width, rows)
        order = self._orders.get(key)
        if order is None:
            blocks_x = -(-width // 32)
            t = torch.arange(blocks_x * -(-rows // 8) * 256, device=self.renderer.device)
            block, w, lane = t // 256, (t % 256) // 32, t % 32
            row = (block // blocks_x) * 8 + (w // 4) * 4 + lane // 8
            col = (block % blocks_x) * 32 + (w % 4) * 8 + lane % 8
            order = torch.where((row < rows) & (col < width), row * width + col, -1)
            order = self._orders[key] = order.to(torch.int32)
        return order

    def _white_grid(self, width, rows):
        """The pixels the adaptive supersampling's white is estimated on: one in WHITE_GRID x
        WHITE_GRID (drawn whatever is hidden: the same white). Cached per size."""
        key = ("white", width, rows)
        grid = self._orders.get(key)
        if grid is None:
            grid = torch.zeros((rows, width), dtype=torch.bool, device=self.renderer.device)
            grid[WHITE_GRID // 2 :: WHITE_GRID, WHITE_GRID // 2 :: WHITE_GRID] = True
            self._orders[key] = grid
        return grid

    def _adaptive_white(self, first, grid):
        """An estimate of the automatic exposure's white (look.meter's: the median of the lit
        pixels, those above 1 % of the 99.5th percentile, over MID_GREY) from the first
        sub-rays at the grid's pixels; a device scalar (no host synchronisation)."""
        from ..look import LUMA, MID_GREY

        lum = first.view(grid.shape + (3,))[grid] @ torch.as_tensor(LUMA, device=first.device)
        top = torch.quantile(lum, 0.995)
        lit = torch.where(lum > 1e-2 * top, lum, torch.nan)
        white = torch.nan_to_num(torch.nanquantile(lit, 0.5), nan=0.0) / MID_GREY
        return torch.clamp(white, min=1e-30)

    def _chosen(self, first, last, white):
        """The pixels the adaptive supersampling refines: those whose first and last sub-rays
        differ by more than `adaptive_levels` levels of 255 in a display of them (their
        channels over `white`, to the power 1 / 2.4), and their neighbours."""
        pool = torch.nn.functional.max_pool2d

        def shown(x):
            return torch.clamp(x / white, 0.0, 1.0).pow(1.0 / 2.4)

        gap = (shown(first) - shown(last)).abs().amax(-1)[None, None]
        chosen = pool((gap > self.options.adaptive_levels / 255.0).float(), 3, 1, 1)
        return chosen[0, 0] > 0

    def _listed(self, chosen, width, rows):
        """kernels.radiance's `listed` for the pixels `chosen`: in the tiled launch's order
        (neighbours share their reads and branches), then -1; on the device."""
        order = self._tile_order(width, rows)
        take = (order >= 0) & chosen.reshape(-1)[torch.clamp(order, min=0).long()]
        slot = torch.where(take, torch.cumsum(take, 0) - 1, order.numel())
        listed = torch.full((order.numel() + 1,), -1, dtype=torch.int32, device=chosen.device)
        listed.scatter_(0, slot, order)
        return listed[:-1]

    # --- the renderer's methods ----------------------------------------------------------------

    def render(self, camera, when, supersample=1, rows=None, chunk=None, sun=None, night=True,
               as_tensor=False, scale=1.0, hidden=None, trace=True):  # fmt: skip
        """As EarthRenderer.render: the linear radiance (H, W, 3, float32) of the Earth seen by
        `camera` at `when` (the rows' range, `supersample` rays per pixel side, `scale` with
        the bicubic resampling; `chunk` sets the calls of the reference: with the "exact"
        jitter, their draws; `hidden`: see render_behind; without `trace`, the setup alone, for
        the fill)."""
        from ..frames import as_utc
        from ..render import scaled_camera

        r = self.renderer
        if hidden is not None and (scale != 1.0 or rows is not None):
            raise ValueError("hidden pixels at scale 1 and the whole frame only")
        if scale != 1.0:
            if rows is not None:
                raise ValueError("rows and scale together are not supported")
            low = scaled_camera(camera, scale)
            out = self.render(low, when, supersample, None, chunk, sun, night, True)
            out = torch.nn.functional.interpolate(out.permute(2, 0, 1)[None],
                                                  size=(camera.height, camera.width),
                                                  mode="bicubic", align_corners=False)
            out = torch.clamp(out[0].permute(1, 2, 0), min=0.0).contiguous()
            return out if as_tensor else out.cpu().numpy()
        when = as_utc(when)
        if r.tiled is not None:  # the patch this view needs (the renderer's own logic)
            # (its own when this wraps a renderer: `auto_prefetch`, on by default)
            own = getattr(r, "_fast", None) is self
            auto = r.auto_prefetch if own else self.auto_prefetch
            # (the reuse's samples: the patch the image itself needs, not its wider pixels')
            seen = camera if self.lattice is None else self.lattice[5]
            r._auto_prefetch(seen, when, sun, auto)
            # (prefetching: the patch on its way is not waited for while the current one's
            # margin holds the view)
            r._tiled_patch(r.view(seen, when, sun, host=True), seen, wait=not auto)
        self._sync_patch()
        moon = night and sun is None  # and where needs_moon would: decided on the device
        ss = int(supersample)
        first, last = (0, camera.height) if rows is None else rows
        position, rotation = camera.in_ecef(when)
        sun_vec = None if sun is None else np.asarray(sun, np.float64)
        position, rotation, _ = self._space(position, rotation, np.ones(3))
        k = np.asarray(camera.K, np.float64).copy()
        k[0, :] *= ss
        k[1, :] *= ss
        geo = self._geo(position, rotation, k, 0)
        width = camera.width * ss
        n_sub = (last - first) * ss
        step = max(1, (chunk or r.chunk) // width)
        geo.width, geo.ss, geo.first, geo.sub_width, geo.step = camera.width, ss, first * ss, \
            width, step
        geo.tiled, geo.rows = 1, last - first
        sizes = [min(step, n_sub - r0) * width for r0 in range(0, n_sub, step)]
        sun_light, moon_light, day = self._lights_of(when, sun_vec, night, moon, True, position)
        moon = moon and not day  # (no ground at night in view: needs_moon's answer, on the host)
        out = torch.empty((last - first, camera.width, 3), dtype=torch.float32, device=r.device)
        whole = None
        if self.jitter_mode == "hash":  # the lights' gate of the whole frame (see the class)
            geo.step = 1 << 30
            if sun_light.has_lights and not day:
                whole = self._geo(position, rotation, k, 0)
                whole.width, whole.ss, whole.sub_width = camera.width, ss, width
                whole.step = 1 << 30
                whole = (whole, camera.height * ss * width)
        grid = (self.wp.mat33d(*np.linalg.inv(np.asarray(camera.K, np.float64)).ravel()),
                -(-camera.width // MOON_GRID), -(-camera.height // MOON_GRID))
        if self._quality == "realtime":
            ranges = self._ray_ranges(position, rotation, np.asarray(camera.K, np.float64),
                                      camera.width, camera.height)  # fmt: skip
            if ranges is not None:
                # Multi-frame air/glow table reuse for 1x realtime (iterate); keep exact
                # per-frame tables for supersampled / WorldReuse (production) bit-exactness.
                approx_air = (ss == 1 and self.lattice is None
                              and getattr(self.renderer, "reuse", None) is None)  # fmt: skip
                self._air_tables(0, sun_light, position, ranges, allow_approx=approx_air)
                if moon:
                    self._air_tables(1, moon_light, position, ranges, allow_approx=approx_air)
        self._views += 1
        # (a whole frame: the white it chooses by is the frame's)
        adaptive = (self._quality == "realtime" and self.options.adaptive and ss > 1
                    and rows is None and trace)  # fmt: skip
        self._fill = self._launch(geo, sun_light, moon_light, moon, out,
                                  (last - first) * camera.width, n_sub * width, len(sizes), sizes,
                                  whole, grid, hidden=hidden, adaptive=adaptive,
                                  trace=trace)  # fmt: skip
        return out if as_tensor else out.cpu().numpy()

    def render_behind(self, camera, when, hidden, supersample=1, scale=1.0, sun=None,
                      night=True):  # fmt: skip
        """As EarthRenderer.render_behind."""
        if hidden is None or scale != 1.0:
            return self.render(camera, when, supersample, sun=sun, night=night, as_tensor=True,
                               scale=scale), None  # fmt: skip
        if tuple(hidden.shape) != (camera.height, camera.width):
            raise ValueError(f"hidden {tuple(hidden.shape)} is not the camera's "
                             f"{(camera.height, camera.width)}")  # fmt: skip
        out = self.render(camera, when, supersample, sun=sun, night=night, as_tensor=True,
                          hidden=hidden.to(torch.uint8).contiguous())  # fmt: skip
        views = self._views

        def later(need, listed=None):
            # (the fill read now, not held: a patch given up, release_patch, takes it along)
            fill = self._fill
            if self._views != views or fill is None:  # another view rendered since: its
                return False  # tables in their place
            if listed is None:
                fill(need)
            elif listed.numel():  # (their indices known: not counted on the device)
                fill(need, idx=listed)
            return True

        return out, later

    def environment(self, position, when, axes=None, width=512, frame="ecef", sun=None,
                    chunk=None, night=True, as_tensor=False):  # fmt: skip
        """As EarthRenderer.environment: the equirectangular map (width / 2, width, 3, float32)
        of the radiance arriving at `position` (`as_tensor`: on the device, no copy)."""
        from ..frames import as_utc

        r = self.renderer
        when = as_utc(when)
        position = np.asarray(position, np.float64)
        axes = np.eye(3) if axes is None else np.asarray(axes, np.float64)
        if frame == "eci":
            from ..frames import eci_to_ecef

            m = eci_to_ecef(when)
            position, axes = m @ position, m @ axes
        elif frame != "ecef":
            raise ValueError(f"unknown frame {frame!r}")
        self._sync_patch()
        width = int(width)
        height = width // 2
        position, _, _ = self._space(position, None, np.ones(3))
        k = np.diag([width / (2 * math.pi), width / (2 * math.pi), 1.0])
        geo = self._geo(position, np.eye(3), k, 1)
        geo.axes = self.wp.mat33d(*axes.ravel())
        geo.width, geo.env_height = width, height
        n = width * height
        geo.chunk = chunk or r.chunk
        if self.jitter_mode == "hash":  # the lights' gate of the whole map (see the class)
            geo.chunk = max(geo.chunk, n)
        sizes = [min(geo.chunk, n - r0) for r0 in range(0, n, geo.chunk)]
        sun_vec = None if sun is None else np.asarray(sun, np.float64)
        moon = night and sun is None
        sun_light, moon_light, _ = self._lights_of(when, sun_vec, night, moon, False)
        out = torch.empty((height, width, 3), dtype=torch.float32, device=r.device)
        if self._quality == "realtime":  # the tables of a view that holds every direction
            ranges = self._sphere_ranges(position)
            if ranges is not None:  # (slots of their own: see _launch's kind)
                self._air_tables(2, sun_light, position, ranges)
                if moon:
                    self._air_tables(3, moon_light, position, ranges)
        self._launch(geo, sun_light, moon_light, moon, out, n, n, len(sizes), sizes, kind="map")
        return out if as_tensor else out.cpu().numpy()

    def _sphere_ranges(self, position):
        """_ray_ranges of all the directions from `position` (an environment map): from the
        nadir to the rays that leave the air, every azimuth; None if not above the air."""
        rho = float(np.linalg.norm(position))
        top = EARTH_RADIUS + self.renderer.atmosphere.top
        if rho <= top + 1.0:
            return None
        cap_air = math.sqrt(top**2 - EARTH_RADIUS**2)
        cap_glow = math.sqrt(rho**2 - EARTH_RADIUS**2)
        return {"rays": None, "n": -position / rho, "nadir": True, "lo": -EARTH_RADIUS,
                "rho": rho, "air_hi": cap_air, "glow_hi": cap_glow, "cap_air": cap_air,
                "cap_glow": cap_glow}  # fmt: skip
