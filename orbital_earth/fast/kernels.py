"""The per-pixel radiance of `EarthRenderer.render` as one NVIDIA Warp kernel: each thread follows
its pixel's rays (one per sub-pixel, and a second pass lit by the Moon) through every stage of
`clouds.radiance` in registers (the ground hit, the surface and its patch, the cloud march, the
relief of the patch's clouds, the cloud shadow, the air marches, the night lights, the airglow,
the cirrus veil), reading the renderer's own tensors where they lie.

The maths is that of the PyTorch renderer, operation for operation, with its precisions: the
per-ray geometry (the pixel ray, the sphere crossings, the ground point, the veil's composition)
in float64, a handful of operations per ray; the marches, the texture reads and the shading in
float32, the heights along a ray from (|x|^2 - R^2) / (|x| + R) as in `atmosphere._table_step`
and `clouds._step`. Where the reference gathers rays (`torch.nonzero`, `bool(x.any())`), the
kernel branches per thread on the same conditions; the one condition on a whole call of the
reference (the night lights are drawn when some ray of the call sees the night side) is a flag
per call, set by `dark_flags` before the launch.
"""

# ruff: noqa: UP018 (float(0.0) declares a variable that a Warp loop may change)

import math
from typing import Any

import warp as wp

from ..constants import EARTH_RADIUS

# forward only: no adjoint code (half the compilation)
wp.set_module_options({"enable_backward": False})

R = wp.constant(EARTH_RADIUS)  # float32 in the kernels
R64 = wp.constant(wp.float64(EARTH_RADIUS))
PI = wp.constant(math.pi)
PI64 = wp.constant(wp.float64(math.pi))
MIP_BIAS = wp.constant(-1.0)
MU_MIN = wp.constant(0.02)  # clouds.MU_MIN
CLOUD_SKY_ALBEDO = wp.constant(0.8)  # clouds.CLOUD_SKY_ALBEDO


@wp.struct
class Tex:
    """A texture pyramid (globe.Texture): float16 texels, or 8-bit sRGB codes decoded by `lut`
    (the unused array of the two is a stub)."""

    a16: wp.array2d(dtype=wp.float16)
    a8: wp.array2d(dtype=wp.uint8)
    bits8: int
    lut: wp.array(dtype=float)  # (256,): code -> linear value (_core.texel_load)
    levels: wp.array2d(dtype=wp.int64)
    count: int
    texel: float  # level 0's texel (m)
    scale: float


@wp.struct
class Geo:
    """A frame's rays: the camera's pixels (`mode` 0, `ss` x `ss` sub-pixels each) or the
    directions of an environment map (`mode` 1), in the rendering space (z stretched by a / b),
    and how the reference splits them into calls (the jitter's draws, the lights' flag)."""

    origin: wp.vec3d
    turn: wp.mat33d  # to the Earth-fixed frame
    turn32: wp.mat33
    axis32: wp.vec3  # turn[2] in float32: the Earth's axis (slope_normal)
    inv_k: wp.mat33d  # the inverse intrinsics (sub-pixel grid)
    rotation: wp.mat33d  # frame_from_optical
    axes: wp.mat33d  # the environment map's axes (columns)
    k00: wp.float64  # rays per radian (the footprints)
    stretch: float  # a / b (geodetic latitudes)
    stretch64: wp.float64
    mode: int
    width: int  # output pixels per row
    ss: int
    first: int  # the first sub-row
    sub_width: int  # sub-rays per sub-row
    step: int  # sub-rows per call of the reference (mode 0)
    chunk: int  # rays per call (mode 1)
    env_height: int
    hash_jitter: int  # 0: the reference's draws (`jitter`), 1: a hash of the sub-pixel
    seed: int


@wp.struct
class Light:
    """A lighting pass of `EarthRenderer._passes`: the Sun (or the Moon) and the night's
    emissions drawn with it."""

    sun: wp.vec3d  # unit
    k_rgb: wp.vec3
    disc: int
    lights: wp.vec3  # the city lights' radiance at saturation
    has_lights: int
    n_glow: int  # airglow layers (0 to 2)
    glow0: wp.vec3
    glow1: wp.vec3
    glow_h0: wp.float64
    glow_w0: wp.float64
    glow_h1: wp.float64
    glow_w1: wp.float64
    floor: float  # the airglow is added below this radiance


@wp.struct
class Air:
    """The settings and tables of `atmosphere.Atmosphere`."""

    rayleigh: wp.vec3
    ext: wp.vec3  # the aerosol's extinction per channel
    sca: wp.vec3  # its scattering
    ozone: wp.vec3
    h_rayleigh: float
    h_mie: float
    h_bg: float
    bg_ratio: float
    g: float
    top: float
    top64: wp.float64
    steps: int
    lut_low: float
    lut_high: float
    ms_albedo: float
    multiple: int
    path: wp.vec3
    water_red: float
    water_ratio: float
    wind: float
    sun_radius: float
    refraction: float
    terrain_sky: float
    relief_diffuse: float
    relief_max: float
    relief_soft: float
    relief_d: wp.array(dtype=float)  # (16,) the relief shadow's distances (m)
    veil_height: wp.float64
    cirrus_1g: float  # 1 - cirrus_g
    sun_table: wp.array3d(dtype=float)  # (3, n_h, n_u): the sunlight of the march
    light_table: wp.array3d(dtype=float)  # the sunlight on the surface and the clouds
    ms_lut: wp.array3d(dtype=float)  # (n_h, n_mu, 3)
    ms_lut_ground: wp.array3d(dtype=float)


@wp.struct
class Surface:
    """The global layer's surface: its albedo pyramid, wind map and multiple-scattering albedo,
    and the night lights."""

    ground: Tex
    lights: Tex  # one channel
    wind: wp.array2d(dtype=float)
    has_wind: int
    ms_albedo: wp.array3d(dtype=float)  # (3, h, w)
    has_ms_albedo: int


@wp.struct
class Bounds:
    """Bounds of a grid as a pyramid (`renderer.bound_pyramid`): per cell of each level the
    largest and the smallest value a bilinear read of the grid can take in it."""

    data: wp.array(dtype=wp.vec2)  # (max, min) per cell, the levels one after the other
    levels: wp.array2d(dtype=int)  # per level: offset, rows, columns, cell (texels a side)
    count: int
    height: int  # the grid's rows and columns
    width: int


@wp.struct
class Clouds:
    """The global layer's volume clouds (`globe.Globe`) and the march's settings."""

    on: int  # the globe's top_m > 0
    coverage: wp.array2d(dtype=wp.float16)
    coverage_max: wp.array2d(dtype=wp.float16)  # dilated, coarse: the skip pre-pass
    top: wp.array2d(dtype=float)
    top_max: wp.array2d(dtype=float)  # max-filtered: the shell per ray
    thick: wp.array2d(dtype=float)
    tau: wp.array2d(dtype=wp.float16)
    colour: Tex
    top_r: wp.float64  # radius of the shell of the highest cloud (the patch's included)
    ceiling: float  # its height (share_below)
    height_scale: float
    steps: int
    g1: float  # 1 - asymmetry
    edge: float
    amplitude: float
    scales: wp.vec4  # the noise octaves' cells (m)
    n_scales: int
    seed: int
    low: float  # the profile's tapers
    high: float
    shadows: int
    sky: wp.vec3
    has_sky: int
    skip_samples: int
    skip_max_path: wp.float64
    occ_c: wp.array(dtype=wp.float64)  # (skip_samples,) (j + 0.5) / skip_samples
    shell_c: wp.array(dtype=wp.float64)  # (2 skip_samples + 1,) j / (2 skip_samples)
    rayleigh_g: float  # the green Rayleigh coefficient and the aerosol's (share_below)
    mie_scattering: float
    early_exit: float  # stop marching below this transmittance (0: never, the exact march)
    # quality "realtime" (RealtimeOptions): the hierarchical march
    realtime: int
    rt_coarse: float  # the coarse spans' length (m)
    rt_min_spans: int
    rt_max_spans: int
    rt_fine: int  # fine steps per occupied span (within the patch's share)
    rt_dh: float  # outside it, fewer: ceil(horizontal / rt_dh + vertical / rt_dv) (0: rt_fine)
    rt_dv: float
    rt_skip: int  # skip the spans the bounds show empty (0: march them all, the same image)
    rt_air: int  # the air's steps above the cloud shell and below it (0: air_march twice)
    rt_jitter: int  # the fine steps' samples dithered by the ray's jitter (0: at their ends)
    zb: Bounds  # top + 0.12 thick, top - 1.12 thick (the noise's reach) on the tops' grid
    cb: Bounds  # the coverage
    rt_count: int  # add the march's counts to rt_stats (a diagnostic)
    rt_stats: wp.array(dtype=float)  # rays marched, spans, spans occupied, fine steps


@wp.struct
class Patch:
    """A regional patch (`patch.Patch`): its box (float32, as the reference compares and maps
    in float32), its full-resolution maps, its fade into the global layer."""

    on: int
    lat0: float
    lat1: float
    mid: float  # 0.5 (lat0 + lat1)
    scale: float  # pi / (lat1 - lat0)
    lon0: float
    span: float
    cover: wp.array2d(dtype=wp.float16)
    tau: wp.array2d(dtype=wp.float16)
    top: wp.array2d(dtype=wp.float16)
    thick: wp.array2d(dtype=wp.float16)
    colour: Tex
    has_clear: int
    clear_r: wp.array2d(dtype=wp.float16)
    clear_g: wp.array2d(dtype=wp.float16)
    clear_b: wp.array2d(dtype=wp.float16)
    relief_h: wp.array2d(dtype=wp.float16)
    relief_e: wp.array2d(dtype=wp.float16)
    relief_n: wp.array2d(dtype=wp.float16)
    has_terrain: int
    terrain_e: wp.array2d(dtype=wp.float16)
    terrain_n: wp.array2d(dtype=wp.float16)
    has_veil: int
    veil: wp.array2d(dtype=wp.float16)
    has_fade: int
    fade: float
    feather: float
    focus: wp.array(dtype=wp.float64)  # (lat0, lat1, lon0, span), set per view
    zb: Bounds  # as Clouds' (quality "realtime")
    cb: Bounds


# --- reads ------------------------------------------------------------------------------------


@wp.func
def geodetic(lat: float, k: float):
    """_core.geodetic: the geodetic latitude of a latitude of the stretched space."""
    if k == 1.0:
        return lat
    return wp.clamp(wp.atan2(k * wp.sin(lat), wp.cos(lat)), -PI / 2.0, PI / 2.0)


@wp.func
def wrap(i: int, n: int):
    """i modulo n in [0, n) (torch.remainder)."""
    m = i % n
    if m < 0:
        m = m + n
    return m


@wp.func
def remainder(x: float, m: float):
    """torch.remainder of floats: fmod, moved to the divisor's sign."""
    r = wp.mod(x, m)
    if r != 0.0 and ((r < 0.0) != (m < 0.0)):
        r = r + m
    return r


@wp.func
def grid_bilinear(grid: wp.array2d(dtype=Any), lat: float, lon: float):
    """_core.grid_bilinear: bilinear read of an equirectangular grid (rad)."""
    height = grid.shape[0]
    width = grid.shape[1]
    rows = wp.clamp((0.5 - lat / PI) * float(height) - 0.5, 0.0, float(height - 1))
    cols = (lon / (2.0 * PI) + 0.5) * float(width) - 0.5
    r0 = wp.min(int(wp.floor(rows)), height - 2)
    c0 = int(wp.floor(cols))
    fr = rows - float(r0)
    fc = cols - float(c0)
    c0 = wrap(c0, width)
    c1 = wrap(c0 + 1, width)
    return (float(grid[r0, c0]) * (1.0 - fr) * (1.0 - fc)
            + float(grid[r0, c1]) * (1.0 - fr) * fc
            + float(grid[r0 + 1, c0]) * fr * (1.0 - fc)
            + float(grid[r0 + 1, c1]) * fr * fc)  # fmt: skip


@wp.func
def grid_bilinear3(grid: wp.array3d(dtype=float), lat: float, lon: float):
    """grid_bilinear of the three channels of a (3, H, W) grid."""
    height = grid.shape[1]
    width = grid.shape[2]
    rows = wp.clamp((0.5 - lat / PI) * float(height) - 0.5, 0.0, float(height - 1))
    cols = (lon / (2.0 * PI) + 0.5) * float(width) - 0.5
    r0 = wp.min(int(wp.floor(rows)), height - 2)
    c0 = int(wp.floor(cols))
    fr = rows - float(r0)
    fc = cols - float(c0)
    c0 = wrap(c0, width)
    c1 = wrap(c0 + 1, width)
    out = wp.vec3(0.0)
    for ch in range(3):
        out[ch] = (grid[ch, r0, c0] * (1.0 - fr) * (1.0 - fc) + grid[ch, r0, c1] * (1.0 - fr) * fc
                   + grid[ch, r0 + 1, c0] * fr * (1.0 - fc)
                   + grid[ch, r0 + 1, c1] * fr * fc)  # fmt: skip
    return out


@wp.func
def texel(tex: Tex, i: int, ch: int):
    """The linear value of a texel (_core.texel_load)."""
    if tex.bits8 != 0:
        return tex.lut[int(tex.a8[i, ch])]
    return float(tex.a16[i, ch])


@wp.func
def texel3(tex: Tex, i: int):
    if tex.bits8 != 0:
        return wp.vec3(tex.lut[int(tex.a8[i, 0])], tex.lut[int(tex.a8[i, 1])],
                       tex.lut[int(tex.a8[i, 2])])  # fmt: skip
    return wp.vec3(float(tex.a16[i, 0]), float(tex.a16[i, 1]), float(tex.a16[i, 2]))


@wp.func
def level_cell(tex: Tex, level: int, lat: float, lon: float):
    """The four texel indices and the weights of a bilinear read of one level of a pyramid
    (as in _core.prefiltered)."""
    offset = int(tex.levels[level, 0])
    height = int(tex.levels[level, 1])
    width = int(tex.levels[level, 2])
    rows = wp.max((0.5 - lat / PI) * float(height) - 0.5, 0.0)
    rows = wp.min(rows, float(height - 1))
    cols = (lon / (2.0 * PI) + 0.5) * float(width) - 0.5
    r0 = wp.min(int(wp.floor(rows)), height - 2)
    c0 = int(wp.floor(cols))
    fr = rows - float(r0)
    fc = cols - float(c0)
    c0 = wrap(c0, width)
    c1 = wrap(c0 + 1, width)
    row0 = offset + r0 * width
    row1 = offset + (r0 + 1) * width
    return row0 + c0, row0 + c1, row1 + c0, row1 + c1, fr, fc


@wp.func
def level_read(tex: Tex, level: int, lat: float, lon: float):
    i00, i01, i10, i11, fr, fc = level_cell(tex, level, lat, lon)
    return (texel3(tex, i00) * ((1.0 - fr) * (1.0 - fc)) + texel3(tex, i01) * ((1.0 - fr) * fc)
            + texel3(tex, i10) * (fr * (1.0 - fc)) + texel3(tex, i11) * (fr * fc))  # fmt: skip


@wp.func
def level_read1(tex: Tex, level: int, lat: float, lon: float):
    i00, i01, i10, i11, fr, fc = level_cell(tex, level, lat, lon)
    return (texel(tex, i00, 0) * (1.0 - fr) * (1.0 - fc) + texel(tex, i01, 0) * (1.0 - fr) * fc
            + texel(tex, i10, 0) * fr * (1.0 - fc) + texel(tex, i11, 0) * fr * fc)  # fmt: skip


@wp.func
def mip_level(tex: Tex, footprint: float):
    lam = wp.log2(wp.max(footprint / tex.texel, 1.0e-12)) + MIP_BIAS
    lam = wp.clamp(lam, 0.0, float(tex.count - 1))
    low = wp.min(int(wp.floor(lam)), tex.count - 2)
    return low, lam - float(low)


@wp.func
def prefiltered(tex: Tex, lat: float, lon: float, footprint: float):
    """_core.prefiltered: the trilinear read of a pyramid at the level of a ground footprint."""
    low, t = mip_level(tex, footprint)
    return level_read(tex, low, lat, lon) * (1.0 - t) + level_read(tex, low + 1, lat, lon) * t


@wp.func
def prefiltered1(tex: Tex, lat: float, lon: float, footprint: float):
    """prefiltered of a one-channel pyramid."""
    low, t = mip_level(tex, footprint)
    return level_read1(tex, low, lat, lon) * (1.0 - t) + level_read1(tex, low + 1, lat, lon) * t


@wp.func
def sun_table(lut: wp.array3d(dtype=float), air: Air, h_in: float, cos_sun: float):
    """Atmosphere._sun_table_at: the sunlight table (grid_sample, bilinear, align_corners,
    border) at a height and a cosine of the Sun's zenith angle."""
    h = wp.max(h_in, 0.0)
    dip = wp.atan(wp.sqrt(h * (2.0 * R + h)) / R)
    x = wp.asin(wp.clamp(cos_sun, -1.0, 1.0)) + dip
    if x < air.lut_low:
        return wp.vec3(0.0)
    u = wp.sqrt(wp.clamp((x - air.lut_low) / (air.lut_high - air.lut_low), 0.0, 1.0))
    v = wp.sqrt(wp.clamp(h / air.top, 0.0, 1.0))
    n_h = lut.shape[1]
    n_u = lut.shape[2]
    ix = wp.clamp(((2.0 * u - 1.0) + 1.0) / 2.0 * float(n_u - 1), 0.0, float(n_u - 1))
    iy = wp.clamp(((2.0 * v - 1.0) + 1.0) / 2.0 * float(n_h - 1), 0.0, float(n_h - 1))
    x0 = int(wp.floor(ix))
    y0 = int(wp.floor(iy))
    wx = ix - float(x0)
    wy = iy - float(y0)
    x1 = wp.min(x0 + 1, n_u - 1)
    y1 = wp.min(y0 + 1, n_h - 1)
    out = wp.vec3(0.0)
    for c in range(3):
        out[c] = ((1.0 - wx) * (1.0 - wy) * lut[c, y0, x0] + wx * (1.0 - wy) * lut[c, y0, x1]
                  + (1.0 - wx) * wy * lut[c, y1, x0] + wx * wy * lut[c, y1, x1])  # fmt: skip
    return out


@wp.func
def lut_read(lut: wp.array3d(dtype=float), air: Air, h: float, mu: float):
    """Atmosphere._read_lut: the multiple-scattering table at a height and a Sun cosine."""
    n_h = lut.shape[0]
    n_mu = lut.shape[1]
    x = wp.sqrt(wp.clamp(h / air.top, 0.0, 1.0)) * float(n_h - 1)
    y = (wp.clamp(mu, -1.0, 1.0) + 1.0) / 2.0 * float(n_mu - 1)
    x0 = wp.min(int(wp.floor(x)), n_h - 2)
    y0 = wp.min(int(wp.floor(y)), n_mu - 2)
    fx = x - float(x0)
    fy = y - float(y0)
    out = wp.vec3(0.0)
    for c in range(3):
        y1 = y0 + 1
        out[c] = ((lut[x0, y0, c] * (1.0 - fx) + lut[x0 + 1, y0, c] * fx) * (1.0 - fy)
                  + (lut[x0, y1, c] * (1.0 - fx) + lut[x0 + 1, y1, c] * fx) * fy)  # fmt: skip
    return out


# --- the patch --------------------------------------------------------------------------------


@wp.func
def patch_coords(pt: Patch, lat: float, lon: float):
    """_core.patch_coords: whether a point is inside the patch's box, and its coordinates that
    map the box onto a whole equirectangular grid."""
    dlon = remainder(lon - pt.lon0, 2.0 * PI)
    inside = lat >= pt.lat0 and lat <= pt.lat1 and dlon <= pt.span
    return inside, (lat - pt.mid) * pt.scale, (dlon / pt.span - 0.5) * (2.0 * PI)


@wp.func
def patch_weight(pt: Patch, inside: bool, lat: float, lon: float, footprint: float):
    """_core.patch_weight: the patch's share at a point seen with a ground footprint (its fade
    with the footprint and around the view's focus)."""
    w = float(0.0)
    if inside:
        w = 1.0
    if pt.has_fade == 0:
        return w
    w = w * wp.clamp(2.0 - footprint / pt.fade, 0.0, 1.0)
    lat0 = wp.float32(pt.focus[0])
    lat1 = wp.float32(pt.focus[1])
    lon0 = wp.float32(pt.focus[2])
    span = wp.float32(pt.focus[3])
    dlon = remainder(lon - lon0 + PI, 2.0 * PI) - PI
    outside = wp.max(wp.max(lat0 - lat, lat - lat1), wp.max(-dlon, dlon - span) * wp.cos(lat))
    return w * wp.clamp(1.0 - outside / pt.feather, 0.0, 1.0)


# --- the air ----------------------------------------------------------------------------------


@wp.func
def mie_density(h: float, air: Air):
    return wp.exp(-h / air.h_mie) + air.bg_ratio * wp.exp(-h / air.h_bg)


@wp.func
def extinction(air: Air, h_in: float):
    """Atmosphere.extinction at a height."""
    h = wp.max(h_in, 0.0)
    ozone = wp.max(1.0 - wp.abs(h - 25000.0) / 15000.0, 0.0)
    return wp.exp(-h / air.h_rayleigh) * air.rayleigh + mie_density(h, air) * air.ext + (
        ozone * air.ozone)


@wp.func
def air_step(air: Air, q: float, b32: float, os32: float, rs32: float, p_r: float, p_m: float,
             albedo: wp.vec3, d: float, ds: float, light: wp.vec3, trans: wp.vec3,
             straight: wp.vec3):  # fmt: skip
    """One step of Atmosphere.march at `d` (its middle), `ds` long: the light, transmittance
    and beam's transmittance after it."""
    g = air.g
    above = q + d * (2.0 * b32 + d)
    r = wp.sqrt(above + R * R)
    h = above / (r + R)
    cos_sun = (os32 + d * rs32) / r
    sunlight = sun_table(air.sun_table, air, h, cos_sun)
    hc = wp.max(h, 0.0)
    ray_d = wp.exp(-hc / air.h_rayleigh)
    mie = mie_density(hc, air)
    ozone = wp.max(1.0 - wp.abs(hc - 25000.0) / 15000.0, 0.0)
    ext = ray_d * air.rayleigh + mie * air.ext + ozone * air.ozone
    sigma = ext - mie * air.sca * g  # the delta-scaled extinction (ms_extinction)
    step = wp.vec3(wp.exp(-sigma[0] * ds), wp.exp(-sigma[1] * ds), wp.exp(-sigma[2] * ds))
    straight = wp.cw_mul(straight, wp.vec3(wp.exp(-ext[0] * ds), wp.exp(-ext[1] * ds),
                                           wp.exp(-ext[2] * ds)))  # fmt: skip
    mid = wp.cw_mul(trans, wp.vec3(wp.sqrt(step[0]), wp.sqrt(step[1]), wp.sqrt(step[2])))
    scatter = ray_d * air.rayleigh * p_r + (mie * p_m) * air.sca
    light = light + wp.cw_mul(wp.cw_mul(scatter, mid), sunlight) * ds
    if air.multiple != 0:
        ms_sca = ray_d * air.rayleigh + mie * air.sca * (1.0 - g)
        psi = lut_read(air.ms_lut, air, h, cos_sun) + wp.cw_mul(
            albedo - wp.vec3(air.ms_albedo), lut_read(air.ms_lut_ground, air, h, cos_sun))
        light = light + wp.cw_mul(wp.cw_mul(ms_sca, psi), mid) * ds
    trans = wp.cw_mul(trans, step)
    return light, trans, straight


@wp.func
def air_march(air: Air, ray: wp.vec3d, origin: wp.vec3d, sun: wp.vec3d, end: wp.float64,
              albedo: wp.vec3):  # fmt: skip
    """Atmosphere.march (the table's path, beam=True): the in-scattered radiance per unit
    solar irradiance, the transmittance and the beam's transmittance from `origin` to `end`."""
    b = wp.dot(ray, origin)
    c = wp.dot(origin, origin)
    rs = wp.dot(ray, sun)
    os_ = wp.dot(origin, sun)
    top_r = R64 + air.top64
    disc = b * b - (c - top_r * top_r)
    root = wp.sqrt(wp.max(disc, wp.float64(0.0)))
    start = wp.max(-b - root, wp.float64(0.0))
    stop = wp.min(end, -b + root)
    length = wp.float64(0.0)
    if disc > wp.float64(0.0) and stop > start:
        length = stop - start
    ds = wp.float32(length / wp.float64(air.steps))
    mu = wp.float32(rs)
    p_r = 3.0 / (16.0 * PI) * (1.0 + mu * mu)
    g = air.g
    p_m = (1.0 - g * g) / (4.0 * PI * wp.pow(1.0 + g * g - 2.0 * g * mu, 1.5))
    q = wp.float32(c - R64 * R64)
    b32 = wp.float32(b)
    rs32 = wp.float32(rs)
    os32 = wp.float32(os_)
    start32 = wp.float32(start)
    light = wp.vec3(0.0)
    trans = wp.vec3(1.0)
    straight = wp.vec3(1.0)
    for i in range(air.steps):
        d = start32 + (float(i) + 0.5) * ds
        light, trans, straight = air_step(air, q, b32, os32, rs32, p_r, p_m, albedo, d, ds,
                                          light, trans, straight)  # fmt: skip
    return light, trans, straight


@wp.func
def air_split(air: Air, ray: wp.vec3d, origin: wp.vec3d, sun: wp.vec3d, split: wp.float64,
              end: wp.float64, albedo: wp.vec3, n: int):  # fmt: skip
    """air_march to `split` and to `end` in one march: `n` steps from the top of the air to
    `split` and `n` from there to `end` (the light below added through the transmittance above:
    the same sums as two marches, the part above taken once). Returns the light and the
    transmittance to `split`, the light, the transmittance and the beam's transmittance to
    `end`."""
    b = wp.dot(ray, origin)
    c = wp.dot(origin, origin)
    rs = wp.dot(ray, sun)
    os_ = wp.dot(origin, sun)
    top_r = R64 + air.top64
    disc = b * b - (c - top_r * top_r)
    root = wp.sqrt(wp.max(disc, wp.float64(0.0)))
    start = wp.max(-b - root, wp.float64(0.0))
    stop = wp.min(end, -b + root)
    if not (disc > wp.float64(0.0) and stop > start):
        stop = start
    mid_d = wp.min(wp.max(split, start), stop)
    mu = wp.float32(rs)
    p_r = 3.0 / (16.0 * PI) * (1.0 + mu * mu)
    g = air.g
    p_m = (1.0 - g * g) / (4.0 * PI * wp.pow(1.0 + g * g - 2.0 * g * mu, 1.5))
    q = wp.float32(c - R64 * R64)
    b32 = wp.float32(b)
    rs32 = wp.float32(rs)
    os32 = wp.float32(os_)
    light = wp.vec3(0.0)
    trans = wp.vec3(1.0)
    straight = wp.vec3(1.0)
    light_top = wp.vec3(0.0)
    trans_top = wp.vec3(1.0)
    for part in range(2):
        a = wp.float32(start)
        ds = wp.float32((mid_d - start) / wp.float64(n))
        if part == 1:
            light_top = light
            trans_top = trans
            a = wp.float32(mid_d)
            ds = wp.float32((stop - mid_d) / wp.float64(n))
        if ds > 0.0:
            for i in range(n):
                d = a + (float(i) + 0.5) * ds
                light, trans, straight = air_step(air, q, b32, os32, rs32, p_r, p_m, albedo, d,
                                                  ds, light, trans, straight)  # fmt: skip
    return light_top, trans_top, light, trans, straight


@wp.func
def light_transmittance(air: Air, point: wp.vec3d, sun: wp.vec3d):
    """Atmosphere.light_transmittance at a point below the top of the air (the table)."""
    r = wp.length(point)
    cos_sun = wp.float32(wp.dot(point, sun) / r)
    return sun_table(air.light_table, air, wp.float32(r - R64), cos_sun)


@wp.func
def solar_disc(air: Air, ray: wp.vec3d, sun: wp.vec3d, origin: wp.vec3d, k_rgb: wp.vec3):
    """Atmosphere.sun_disc with the bending of a grazing ray."""
    t = -wp.dot(ray, origin)
    closest = origin + t * ray
    r_c = wp.length(closest)
    h_t = wp.float32(r_c - R64)
    delta = 2.0 * air.refraction * wp.exp(-wp.max(h_t, 0.0) / 8000.0)
    if t <= wp.float64(0.0):
        delta = 0.0
    down = closest / r_c
    dd = wp.float64(delta)
    bent = wp.cos(dd) * ray - wp.sin(dd) * down
    angle = wp.float32(wp.acos(wp.clamp(wp.dot(bent, sun), wp.float64(-1.0), wp.float64(1.0))))
    r = air.sun_radius
    edge = wp.clamp((r - angle) / (0.04 * r) + 0.5, 0.0, 1.0)
    mu = wp.sqrt(wp.clamp(1.0 - (angle / r) * (angle / r), 0.0, 1.0))
    limb = (1.0 - 0.6 * (1.0 - mu)) / (1.0 - 0.6 / 3.0)
    return (edge * limb / (r * r)) * k_rgb


@wp.func
def disc_on(air: Air, ray: wp.vec3d, sun: wp.vec3d):
    """Whether the solar disc can show along a ray: within its radius plus the largest bending
    (beyond it `solar_disc` is exactly 0)."""
    reach = wp.float64(1.05 * air.sun_radius + 2.0 * air.refraction + 1.0e-3)
    return wp.dot(ray, sun) > wp.cos(reach)


@wp.func
def airglow(air: Air, origin: wp.vec3d, ray: wp.vec3d, end: wp.float64, zenith: wp.vec3,
            height: wp.float64, width: wp.float64):  # fmt: skip
    """Atmosphere._airglow: the night airglow's layer along a ray up to `end` (its near and
    far crossings around the tangent point, 16 steps each; the far one dimmed by the air)."""
    b = wp.dot(ray, origin)
    r_t2 = wp.max(wp.dot(origin, origin) - b * b, wp.float64(0.0))
    r_t = wp.sqrt(r_t2)
    h_t = wp.float32(r_t - R64)
    r_t32 = wp.float32(r_t)
    s_t = wp.float32(-b)
    end32 = wp.float32(end)
    lo = R64 + height - wp.float64(4.0) * width
    hi = R64 + height + wp.float64(4.0) * width
    u_lo = wp.float32(wp.sqrt(wp.max(lo * lo - r_t2, wp.float64(0.0))))
    u_hi = wp.float32(wp.sqrt(wp.max(hi * hi - r_t2, wp.float64(0.0))))
    du = (u_hi - u_lo) / 16.0
    h32 = wp.float32(height)
    w32 = wp.float32(width)
    near = float(0.0)
    far = float(0.0)
    for i in range(16):
        u = u_lo + (float(i) + 0.5) * du
        hh = h_t + u * u / (wp.sqrt(r_t32 * r_t32 + u * u) + r_t32)
        x = (hh - h32) / w32
        g = wp.exp(-0.5 * (x * x)) * du
        if s_t - u > 0.0 and s_t - u < end32:
            near = near + g
        if s_t + u > 0.0 and s_t + u < end32:
            far = far + g
    top = R64 + air.top64
    u_top = wp.float32(wp.sqrt(wp.max(top * top - r_t2, wp.float64(0.0))))
    tau = wp.vec3(0.0)
    for i in range(16):
        t = (float(i) + 0.5) / 16.0
        u = u_top * t * t
        hh = h_t + u * u / (wp.sqrt(r_t32 * r_t32 + u * u) + r_t32)
        tau = tau + extinction(air, hh) * (2.0 * u_top * t / 16.0)
    trans = wp.vec3(1.0)
    if s_t > 0.0:
        trans = wp.vec3(wp.exp(-2.0 * tau[0]), wp.exp(-2.0 * tau[1]), wp.exp(-2.0 * tau[2]))
    emission = wp.float32(wp.float64(1.0) / (width * wp.sqrt(wp.float64(2.0) * PI64)))
    total = (wp.vec3(near) + far * trans) * emission
    return wp.cw_mul(total, zenith)


# --- the surface ------------------------------------------------------------------------------


@wp.func
def glint(ray: wp.vec3, normal: wp.vec3, sun: wp.vec3, w_in: float):
    """Atmosphere.glint: Cox and Munk with the Schlick Fresnel reflectance."""
    view = -ray
    half = wp.normalize(view + sun)
    cos_beta = wp.clamp(wp.dot(half, normal), 1.0e-3, 1.0)
    cb2 = cos_beta * cos_beta
    tan2 = (1.0 - cb2) / cb2
    s2 = 0.003 + 0.00512 * w_in
    slope = wp.exp(-tan2 / s2) / (PI * s2)
    cos_w = wp.clamp(wp.dot(half, sun), 0.0, 1.0)
    f = 1.0 - cos_w
    fresnel = 0.02 + 0.98 * (f * f * f * f * f)
    mu_v = wp.clamp(wp.dot(view, normal), 1.0e-3, 1.0)
    mu_s = wp.dot(sun, normal)
    if mu_s > 0.0:
        return fresnel * slope / (4.0 * mu_v * (cb2 * cb2))
    return 0.0


@wp.func
def ground_read(geo: Geo, tex: Tex, ray: wp.vec3d, d: wp.float64):
    """globe.ground_albedo's coordinates and footprint at the ground point of a ray."""
    point = geo.origin + d * ray
    fixed = wp.vec3(geo.turn @ point)
    normal = point / wp.length(point)
    incidence = wp.clamp(-wp.dot(ray, normal), wp.float64(0.05), wp.float64(1.0))
    footprint = wp.float32(d / geo.k00 / wp.sqrt(incidence))
    lat = geodetic(wp.asin(wp.clamp(fixed[2] / R, -1.0, 1.0)), geo.stretch)
    return lat, wp.atan2(fixed[1], fixed[0]), footprint


@wp.func
def slope_normal(up: wp.vec3, axis: wp.vec3, ge: float, gn: float):
    """atmosphere.slope_normal: the normal of terrain of east and north slopes."""
    east = wp.cross(axis, up)
    east = east / wp.max(wp.length(east), 1.0e-9)
    north = wp.cross(up, east)
    n = up - ge * east - gn * north
    return n / wp.length(n)


@wp.func
def surface_radiance(geo: Geo, lt: Light, air: Air, surf: Surface, pt: Patch, ray: wp.vec3d,
                     d: wp.float64):  # fmt: skip
    """ground_albedo + Atmosphere.surface at the ground point of a ray that meets it: the
    radiance of the ground below the air (the patch's clear surface and terrain within it)."""
    point = geo.origin + d * ray
    r = wp.length(point)
    normal = point / r
    lat_a, lon_a, footprint = ground_read(geo, surf.ground, ray, d)
    albedo = prefiltered(surf.ground, lat_a, lon_a, footprint) * surf.ground.scale
    cosine = wp.float32(wp.max(wp.dot(normal, lt.sun), wp.float64(0.0)))
    if cosine <= 0.0:
        albedo = wp.vec3(0.0)
    albedo = wp.max(albedo - air.path, 0.1 * albedo)
    lit_cos = cosine
    fixed = wp.vec3(geo.turn @ point)
    lon = wp.atan2(fixed[1], fixed[0])
    if pt.on != 0 and (pt.has_clear != 0 or pt.has_terrain != 0):
        lat = geodetic(wp.asin(wp.clamp(fixed[2] / wp.length(fixed), -1.0, 1.0)), geo.stretch)
        inside, lat_p, lon_p = patch_coords(pt, lat, lon)
        w = patch_weight(pt, inside, lat, lon, wp.float32(d / geo.k00))
        if pt.has_clear != 0:
            clear = wp.vec3(grid_bilinear(pt.clear_r, lat_p, lon_p),
                            grid_bilinear(pt.clear_g, lat_p, lon_p),
                            grid_bilinear(pt.clear_b, lat_p, lon_p))  # fmt: skip
            albedo = albedo + w * (clear - albedo)
        if pt.has_terrain != 0:
            ge = grid_bilinear(pt.terrain_e, lat_p, lon_p)
            gn = grid_bilinear(pt.terrain_n, lat_p, lon_p)
            n = slope_normal(wp.vec3(normal), geo.axis32, ge, gn)
            slope_cos = wp.max(wp.dot(n, wp.vec3(lt.sun)), 0.0)
            shaded = (1.0 - air.terrain_sky) * slope_cos + air.terrain_sky * cosine
            lit_cos = cosine + w * (shaded - cosine)
    lit = wp.cw_mul(lt.k_rgb, albedo) * lit_cos
    speed = air.wind
    if surf.has_wind != 0:
        lat_w = geodetic(wp.asin(wp.clamp(fixed[2] / wp.length(fixed), -1.0, 1.0)), geo.stretch)
        speed = wp.max(grid_bilinear(surf.wind, lat_w, lon), 0.5)
    if albedo[0] < air.water_red and albedo[2] > air.water_ratio * albedo[0]:
        gl = glint(wp.vec3(ray), wp.vec3(normal), wp.vec3(lt.sun), speed)
        lit = lit + (gl * PI) * lt.k_rgb
    return wp.cw_mul(lit, light_transmittance(air, point, lt.sun))


@wp.func
def ground_ms_albedo(geo: Geo, air: Air, surf: Surface, ray: wp.vec3d, d: wp.float64):
    """The albedo around the ground point for the multiple scattering (globe.ms_albedo)."""
    if surf.has_ms_albedo == 0:
        return wp.vec3(air.ms_albedo)
    fixed = wp.vec3(geo.turn @ (geo.origin + d * ray))
    lat = geodetic(wp.asin(wp.clamp(fixed[2] / wp.length(fixed), -1.0, 1.0)), geo.stretch)
    return grid_bilinear3(surf.ms_albedo, lat, wp.atan2(fixed[1], fixed[0]))


@wp.func
def lat_lon(fixed: wp.vec3, k: float):
    """Geodetic latitude and longitude (rad) of an Earth-fixed point."""
    lat = geodetic(wp.asin(wp.clamp(fixed[2] / wp.length(fixed), -1.0, 1.0)), k)
    return lat, wp.atan2(fixed[1], fixed[0])


@wp.func
def veil_shadow(geo: Geo, lt: Light, air: Air, pt: Patch, ray: wp.vec3d, d: wp.float64):
    """The sunlight's transmission through the cirrus veil to the ground point of a ray
    (clouds.radiance's veil_shadow)."""
    p = geo.origin + d * ray
    normal = p / wp.length(p)
    sun = lt.sun / wp.length(lt.sun)
    mu0 = wp.max(wp.dot(normal, sun), wp.float64(0.05))
    q = p + (air.veil_height / mu0) * sun
    lat, lon = lat_lon(wp.vec3(geo.turn @ q), geo.stretch)
    inside, lat_p, lon_p = patch_coords(pt, lat, lon)
    w = patch_weight(pt, inside, lat, lon, wp.float32(d / geo.k00))
    if w == 0.0:
        return 1.0
    tau = w * grid_bilinear(pt.veil, lat_p, lon_p)
    x = air.cirrus_1g * tau / wp.float32(mu0)
    return 1.0 - x / (1.0 + x)


@wp.func
def veil(geo: Geo, lt: Light, air: Air, pt: Patch, ray: wp.vec3d, final: wp.vec3,
         albedo: wp.vec3):  # fmt: skip
    """clouds.radiance's veil: the cirrus veil over everything at its height, composed in
    float64 (L = Lin_above + T_above [L_below + r max(L_veil - L_below, 0)])."""
    origin = geo.origin
    radius = R64 + air.veil_height
    b = wp.dot(ray, origin)
    disc = b * b - (wp.dot(origin, origin) - radius * radius)
    d = -b - wp.sqrt(wp.max(disc, wp.float64(0.0)))
    hit = disc > wp.float64(0.0) and d > wp.float64(0.0)
    dd = wp.float64(0.0)
    if hit:
        dd = d
    point = origin + dd * ray
    lat, lon = lat_lon(wp.vec3(geo.turn @ point), geo.stretch)
    inside, lat_p, lon_p = patch_coords(pt, lat, lon)
    w = patch_weight(pt, inside and hit, lat, lon, wp.float32(d / geo.k00))
    if w == 0.0:
        return final
    tau = w * grid_bilinear(pt.veil, lat_p, lon_p)
    normal = wp.vec3(point / wp.length(point))
    sun32 = wp.vec3(lt.sun / wp.length(lt.sun))
    mu0 = wp.max(wp.dot(normal, sun32), 0.0)
    muv = wp.max(wp.abs(wp.dot(wp.vec3(ray), normal)), 0.05)
    x = air.cirrus_1g * tau * 0.5 * (1.0 / wp.max(mu0, 0.05) + 1.0 / muv)
    refl = x / (1.0 + x)
    if not (refl > 1.0e-3):
        return final
    t_sun = light_transmittance(air, point, lt.sun)
    light = wp.cw_mul(lt.k_rgb, mu0 * t_sun)
    lin, t_above, s_above = air_march(air, ray, origin, lt.sun, d, albedo)
    above = wp.cw_mul(lin, PI * lt.k_rgb)
    out = wp.vec3(0.0)
    rp = wp.float64(refl)
    for c in range(3):
        a = wp.float64(above[c])
        ta = wp.float64(t_above[c])
        below = (wp.float64(final[c]) - a) / wp.float64(wp.max(t_above[c], 1.0e-3))
        out[c] = wp.float32(a + ta * (below + rp * wp.max(wp.float64(light[c]) - below,
                                                          wp.float64(0.0))))  # fmt: skip
    return out


# --- the clouds -------------------------------------------------------------------------------


@wp.func
def expm1(x: float):
    """exp(x) - 1 accurate near 0 (Kahan: (u - 1) x / log u)."""
    u = wp.exp(x)
    if u == 1.0:
        return x
    um1 = u - 1.0
    if um1 == -1.0:
        return -1.0
    return um1 * x / wp.log(u)


@wp.func
def profile(x: float, low: float, high: float):
    """clouds.profile: the vertical profile (ramps of widths low and high)."""
    if x < 0.0 or x > 1.0:
        return 0.0
    up = 1.0
    if low > 0.0:
        up = wp.clamp(x / low, 0.0, 1.0)
    down = 1.0
    if high > 0.0:
        down = wp.clamp((1.0 - x) / high, 0.0, 1.0)
    return up * down


@wp.func
def profile_integral(x_in: float, low: float, high: float):
    """clouds.profile_integral: P(x), the integral of the profile from 0 to x."""
    x = wp.clamp(x_in, 0.0, 1.0)
    out = 0.0
    if low > 0.0:
        if x < low:  # noqa: SIM108 (a Warp branch)
            out = x * x / (2.0 * low)
        else:
            out = low / 2.0
    flat_end = 1.0 - high
    out = out + wp.max(wp.min(x, flat_end) - low, 0.0)
    if high > 0.0:
        y = wp.clamp(x - flat_end, 0.0, high)
        out = out + y - y * y / (2.0 * high)
    return out


@wp.func
def corner(cx: int, cy: int, cz: int, seed: int):
    """The value in [-1, 1] at a lattice corner (the integer hash of _core.value_noise: its
    low 32 bits only depend on the low 32 bits of the factors, so uint32 arithmetic)."""
    h = (wp.uint32(cx) * wp.uint32(73856093)) ^ (wp.uint32(cy) * wp.uint32(19349663))
    h = h ^ (wp.uint32(cz) * wp.uint32(83492791))
    h = (h ^ wp.uint32(seed)) * wp.uint32(2654435761)
    return wp.float32(h) / 2147483648.0 - 1.0


@wp.func
def value_noise(points: wp.vec3, scale_m: float, seed: int):
    """_core.value_noise: smooth 3-D value noise in [-1, 1] with cells of `scale_m`."""
    p = points / scale_m
    fx = wp.floor(p[0])
    fy = wp.floor(p[1])
    fz = wp.floor(p[2])
    cx = int(fx)
    cy = int(fy)
    cz = int(fz)
    tx = p[0] - fx
    ty = p[1] - fy
    tz = p[2] - fz
    ux = tx * tx * (3.0 - 2.0 * tx)
    uy = ty * ty * (3.0 - 2.0 * ty)
    uz = tz * tz * (3.0 - 2.0 * tz)
    total = float(0.0)
    for dx in range(2):
        wx = 1.0 - ux
        if dx == 1:
            wx = ux
        for dy in range(2):
            wy = 1.0 - uy
            if dy == 1:
                wy = uy
            for dz in range(2):
                wz = 1.0 - uz
                if dz == 1:
                    wz = uz
                total = total + wx * wy * wz * corner(cx + dx, cy + dy, cz + dz, seed)
    return total


@wp.func
def medium(cl: Clouds, pt: Patch, fixed: wp.vec3, z: float, k: float, footprint: float):
    """clouds._medium: at an Earth-fixed point of height z seen with a ground footprint, the
    extinction sigma, the optical depth above, the column's optical depth, the source point on
    the sphere, the relative height h, the coverage factor s and the column's thickness (the
    patch's real clouds blended in by its weight)."""
    lat, lon = lat_lon(fixed, k)
    cl_lat = wp.cos(lat)
    unit = wp.vec3(cl_lat * wp.cos(lon), cl_lat * wp.sin(lon), wp.sin(lat))
    w = float(0.0)
    s_p = float(0.0)
    tau_p = float(0.0)
    thick_p = float(1.0)
    h_p = float(0.0)
    if pt.on != 0:
        inside, lat_p, lon_p = patch_coords(pt, lat, lon)
        w = patch_weight(pt, inside, lat, lon, footprint)
        if w != 0.0:
            s_p = grid_bilinear(pt.cover, lat_p, lon_p)
            tau_p = grid_bilinear(pt.tau, lat_p, lon_p)
            thick_p = grid_bilinear(pt.thick, lat_p, lon_p) * cl.height_scale
            top_p = grid_bilinear(pt.top, lat_p, lon_p) * cl.height_scale
            h_p = (z - (top_p - thick_p)) / thick_p
    s = s_p
    tau = tau_p
    thick = thick_p
    h = h_p
    if w != 1.0:  # the global layer (blended away where the patch's weight is 1)
        cover = grid_bilinear(cl.coverage, lat, lon)
        top = grid_bilinear(cl.top, lat, lon) * cl.height_scale
        tau = grid_bilinear(cl.tau, lat, lon)
        thick = grid_bilinear(cl.thick, lat, lon) * cl.height_scale
        n = float(0.0)
        if cl.amplitude > 0.0 and cl.n_scales > 0:
            points = unit * (R + z)
            norm_w = float(0.0)
            weight = float(1.0)
            for i in range(cl.n_scales):
                n = n + value_noise(points, cl.scales[i], cl.seed + i) / (1.0 / weight)
                norm_w = norm_w + weight
                weight = weight * 0.5
            n = n / norm_w
        s = wp.clamp((cover * (1.0 + cl.amplitude * n) - cl.edge) / (1.0 - cl.edge), 0.0, 1.0)
        h = (z - (top - thick)) / thick
        if cl.amplitude > 0.0:
            h = h + 0.1 * n
        if w != 0.0:
            s = s + w * (s_p - s)
            tau = tau + w * (tau_p - tau)
            thick = thick + w * (thick_p - thick)
            h = h + w * (h_p - h)
    whole = 1.0 - cl.low / 2.0 - cl.high / 2.0
    sigma = tau / (thick * whole) * profile(h, cl.low, cl.high) * s
    above = (whole - profile_integral(h, cl.low, cl.high)) / whole
    tau_above = tau * s * wp.clamp(above, 0.0, 1.0)
    source = unit * R
    return sigma, tau_above, tau, source, h, s, thick


@wp.func
def occupied(geo: Geo, cl: Clouds, pt: Patch, ray: wp.vec3d, start: wp.float64,
             stop: wp.float64):  # fmt: skip
    """clouds._occupied_loop: whether the ray can meet a cloud (the dilated coverage at
    `skip_samples` points of its path passes the edge or a point is in the patch, or its
    path is long)."""
    if stop - start > cl.skip_max_path:
        return True
    n = cl.skip_samples
    for j in range(n):
        d = start + cl.occ_c[j] * (stop - start)
        lat, lon = lat_lon(geo.turn32 @ wp.vec3(geo.origin + d * ray), geo.stretch)
        if grid_bilinear(cl.coverage_max, lat, lon) * (1.0 + cl.amplitude) > cl.edge:
            return True
        if pt.on != 0:  # where the patch has a share (not its box)
            inside, lat_p, lon_p = patch_coords(pt, lat, lon)
            if patch_weight(pt, inside, lat, lon, 0.0) > 0.0:
                return True
    return False


@wp.func
def shell(geo: Geo, cl: Clouds, pt: Patch, ray: wp.vec3d, start: wp.float64,
          stop: wp.float64):  # fmt: skip
    """clouds._shell_loop: the ray's span below the highest cloud near its path."""
    highest = float(0.0)
    n = 2 * cl.skip_samples
    for j in range(n + 1):
        d = start + cl.shell_c[j] * (stop - start)
        lat, lon = lat_lon(geo.turn32 @ wp.vec3(geo.origin + d * ray), geo.stretch)
        top = grid_bilinear(cl.top_max, lat, lon)
        if pt.on != 0:
            inside, lat_p, lon_p = patch_coords(pt, lat, lon)
            if patch_weight(pt, inside, lat, lon, 0.0) > 0.0:  # its share, not its box
                top_p = (grid_bilinear(pt.top, lat_p, lon_p)
                         + 0.1 * grid_bilinear(pt.thick, lat_p, lon_p))  # fmt: skip
                top = wp.max(top, top_p)
        highest = wp.max(highest, top)
    radius = R64 + (wp.float64(highest) * wp.float64(1.05) + wp.float64(200.0)) * wp.float64(
        cl.height_scale)
    b = wp.dot(ray, geo.origin)
    disc = b * b - (wp.dot(geo.origin, geo.origin) - radius * radius)
    root = wp.sqrt(wp.max(disc, wp.float64(0.0)))
    inner_start = wp.max(start, wp.max(-b - root, wp.float64(0.0)))
    inner_stop = wp.min(stop, -b + root)
    if disc > wp.float64(0.0) and inner_stop > inner_start:
        return inner_start, inner_stop
    return start, stop


@wp.func
def step_weight(sun: wp.vec3, normal: wp.vec3, down: float, muv: float, sig: float,
                tau_seg: float, tau_start: float, ds: float, g1: float, trans: float):  # fmt: skip
    """clouds._step's share of a step in the light of one source: trans frac src."""
    mu0 = wp.max(wp.dot(normal, sun), 0.0)
    mu0c = wp.max(mu0, MU_MIN)
    src = mu0 * wp.exp(-g1 * tau_start / mu0c) * (1.0 + g1 * muv / mu0c)
    rate = sig + g1 * sig * down / mu0c
    frac = tau_seg
    if not (wp.abs(rate) * ds < 1.0e-6):
        frac = sig / rate * -expm1(wp.min(-rate * ds, 80.0))
    return trans * frac * src


@wp.func
def cloud_march(geo: Geo, l1: Light, l2: Light, two: int, cl: Clouds, pt: Patch,
                ray64: wp.vec3d, start64: wp.float64, ds: float, jit: float):  # fmt: skip
    """clouds._cloud_march: `steps` of clouds._step from `start`, `ds` apart, dithered by
    `jit`, and the last one over the (1 - jit) ds they leave before the end, in float32, lit
    by `l1` (and by `l2` if `two`: the Moon's pass shares the medium, the colour and the
    transmittance). Returns the light of each, the transmittance, whether
    the ray entered a cloud (its transmittance fell below 0.9) and where."""
    ray = wp.vec3(ray64)
    origin = wp.vec3(geo.origin)
    b = wp.float32(wp.dot(ray64, geo.origin))
    q = wp.float32(wp.dot(geo.origin, geo.origin) - R64 * R64)
    start = wp.float32(start64)
    light1 = wp.vec3(0.0)
    light2 = wp.vec3(0.0)
    trans = float(1.0)
    entered = float(0.0)
    has_entered = bool(False)
    for i in range(cl.steps + 1):
        if trans < cl.early_exit:
            break
        d = start + (float(i) + jit) * ds
        dsi = ds
        if i == cl.steps:  # the tail
            d = start + float(cl.steps) * ds
            dsi = (1.0 - jit) * ds
        light1, light2, trans, has_entered, entered = march_step(
            geo, l1, l2, two, cl, pt, ray, origin, b, q, d, dsi, light1, light2, trans,
            has_entered, entered)  # fmt: skip
    return light1, light2, trans, has_entered, entered


@wp.func
def march_step(geo: Geo, l1: Light, l2: Light, two: int, cl: Clouds, pt: Patch, ray: wp.vec3,
               origin: wp.vec3, b: float, q: float, d: float, dsi: float, light1: wp.vec3,
               light2: wp.vec3, trans: float, has_entered: bool, entered: float):  # fmt: skip
    """clouds._step: the stretch [d - dsi, d] of the ray (from the medium at d), added to the
    march's light of each source, transmittance and entry."""
    sun1 = wp.vec3(l1.sun)
    sun2 = wp.vec3(l2.sun)
    whole = 1.0 - cl.low / 2.0 - cl.high / 2.0
    g1 = cl.g1
    point = origin + d * ray
    radius = wp.length(point)
    z = (q + d * (2.0 * b + d)) / (radius + R)
    normal = point / radius
    footprint = d / wp.float32(geo.k00)
    sigma, tau_above, tau, source, h, s_cov, thick = medium(cl, pt, geo.turn32 @ point, z,
                                                            geo.stretch, footprint)  # fmt: skip
    down = -wp.dot(ray, normal)
    muv = wp.clamp(wp.abs(down), 0.05, 1.0)
    h_start = h + dsi * down / thick
    column = tau * s_cov / whole
    p_h = profile_integral(h, cl.low, cl.high)
    p_start = profile_integral(h_start, cl.low, cl.high)
    tau_seg = sigma * dsi
    if wp.abs(down) > 1.0e-3:
        tau_seg = column * wp.abs(p_h - p_start) / wp.max(wp.abs(down), 1.0e-3)
    sig = tau_seg / dsi
    tau_start = column * (whole - p_start)
    w1 = step_weight(sun1, normal, down, muv, sig, tau_seg, tau_start, dsi, g1, trans)
    w2 = float(0.0)
    if two != 0:
        w2 = step_weight(sun2, normal, down, muv, sig, tau_seg, tau_start, dsi, g1, trans)
    out1 = light1
    out2 = light2
    if w1 != 0.0 or w2 != 0.0:  # (the colour read only where it counts)
        lat_s = wp.asin(wp.clamp(source[2] / R, -1.0, 1.0))
        lon_s = wp.atan2(source[1], source[0])
        w = float(0.0)
        fine = wp.vec3(0.0)
        if pt.on != 0:
            inside, lat_p, lon_p = patch_coords(pt, lat_s, lon_s)
            w = patch_weight(pt, inside, lat_s, lon_s, footprint)
            if w != 0.0:
                fine = prefiltered(pt.colour, lat_p, lon_p, footprint * pt.scale)
        colour = fine
        if w != 1.0:  # (blended away where the patch's weight is 1)
            colour = prefiltered(cl.colour, lat_s, lon_s, footprint) * cl.colour.scale
            if w != 0.0:
                colour = colour + w * (fine - colour)
        out1 = light1 + wp.cw_mul(w1 * colour, l1.k_rgb)
        if two != 0:
            out2 = light2 + wp.cw_mul(w2 * colour, l2.k_rgb)
    after = trans * wp.exp(-tau_seg)
    now_entered = has_entered
    where = entered
    if not has_entered and after < 0.9:
        now_entered = True
        where = d
        if cl.realtime != 0 and tau_seg > 0.0:
            # where in the step the transmittance crossed 0.9 (exponential within it): the
            # entry of a long step not quantised to its sample
            where = d - dsi + dsi * wp.clamp(wp.log(trans / 0.9) / tau_seg, 0.0, 1.0)
    return out1, out2, after, now_entered, where


# --- quality "realtime": the hierarchical cloud march ------------------------------------------


@wp.func
def bounds_query(bd: Bounds, ra: float, rb: float, ca: float, cb: float):
    """The largest and the smallest value a bilinear read of `bd`'s grid takes at rows in
    [ra, rb] and columns in [ca, cb] (grid_bilinear's coordinates, the columns unwrapped):
    one or two cells a side of the finest level whose cells span the range."""
    top = float(-1.0e30)
    low = float(1.0e30)
    ia = int(wp.floor(wp.clamp(ra, 0.0, float(bd.height - 1))))
    ib = int(wp.floor(wp.clamp(rb, 0.0, float(bd.height - 1))))
    ja = int(wp.floor(ca))
    jb = int(wp.floor(cb))
    if jb - ja >= bd.width - 1:  # every column
        ja = 0
        jb = bd.width - 1
    else:
        jw = wrap(ja, bd.width)
        jb = jw + (jb - ja)
        ja = jw
    extent = wp.max(ib - ia, jb - ja) + 1
    level = int(0)
    for k in range(bd.count):
        level = k
        if bd.levels[k, 3] >= extent:
            break
    offset = bd.levels[level, 0]
    cols = bd.levels[level, 2]
    cell = bd.levels[level, 3]
    jb1 = wp.min(jb, bd.width - 1)
    for r in range(ia / cell, ib / cell + 1):
        row = offset + r * cols
        for c in range(ja / cell, jb1 / cell + 1):
            v = bd.data[row + c]
            top = wp.max(top, v[0])
            low = wp.min(low, v[1])
        if jb >= bd.width:  # past the seam: from column 0
            for c in range(0, (jb - bd.width) / cell + 1):
                v = bd.data[row + c]
                top = wp.max(top, v[0])
                low = wp.min(low, v[1])
    return top, low


@wp.func
def span_cap(geo: Geo, a: wp.vec3, b: wp.vec3):
    """The cap of the sphere that holds the radial projection of the segment a-b (rendering
    space): its geodetic latitudes' range, its centre's longitude and the longitudes'
    half-width (-1: all), with margins over float32's rounding."""
    m = wp.normalize(0.5 * (a + b))
    chord = wp.max(wp.length(m - wp.normalize(a)), wp.length(m - wp.normalize(b)))
    rho = 2.0 * wp.asin(wp.min(0.5 * chord, 1.0)) * 1.001 + 2.0e-6
    fixed = geo.turn32 @ m
    psi = wp.asin(wp.clamp(fixed[2] / wp.length(fixed), -1.0, 1.0))
    lon = wp.atan2(fixed[1], fixed[0])
    lat_lo = geodetic(wp.max(psi - rho, -PI / 2.0), geo.stretch)
    lat_hi = geodetic(wp.min(psi + rho, PI / 2.0), geo.stretch)
    half = float(-1.0)
    s = wp.sin(rho)
    c = wp.cos(psi)
    if psi + rho < PI / 2.0 and psi - rho > -PI / 2.0 and s < c:
        half = wp.asin(s / c) * 1.001 + 2.0e-6
    return lat_lo, lat_hi, lon, half


@wp.func
def grid_rows(height: int, lat_lo: float, lat_hi: float):
    return ((0.5 - lat_hi / PI) * float(height) - 0.5, (0.5 - lat_lo / PI) * float(height) - 0.5)


@wp.func
def span_test(geo: Geo, cl: Clouds, pt: Patch, a: wp.vec3, b: wp.vec3, d_a: float, z_lo: float,
              z_hi: float):  # fmt: skip
    """Whether the medium can be non-zero on the span a-b of a ray (`d_a` the distance to a,
    [z_lo, z_hi] the heights its steps reach): the bounds of the global layer and, where the
    patch can have a share, the patch's, with the noise's reach on the heights (never a cloud
    missed); and whether the patch can have a share in it (the fine steps' rule)."""
    lat_lo, lat_hi, lon, half = span_cap(geo, a, b)
    ra, rb = grid_rows(cl.zb.height, lat_lo, lat_hi)
    ca = float(0.0)
    cb = float(cl.zb.width)
    if half >= 0.0:
        ca = ((lon - half) / (2.0 * PI) + 0.5) * float(cl.zb.width) - 0.5
        cb = ((lon + half) / (2.0 * PI) + 0.5) * float(cl.zb.width) - 0.5
    top, base = bounds_query(cl.zb, ra, rb, ca, cb)
    ra, rb = grid_rows(cl.cb.height, lat_lo, lat_hi)
    ca = float(0.0)
    cb = float(cl.cb.width)
    if half >= 0.0:
        ca = ((lon - half) / (2.0 * PI) + 0.5) * float(cl.cb.width) - 0.5
        cb = ((lon + half) / (2.0 * PI) + 0.5) * float(cl.cb.width) - 0.5
    cover, unused = bounds_query(cl.cb, ra, rb, ca, cb)
    hit = cover * (1.0 + cl.amplitude) > cl.edge
    share = bool(False)
    if pt.on != 0:
        share = True
        la = wp.max(lat_lo, pt.lat0)
        lb = wp.min(lat_hi, pt.lat1)
        if la > lb:
            share = False
        if pt.has_fade != 0:
            if d_a / wp.float32(geo.k00) >= 2.0 * pt.fade * 1.001:  # faded out
                share = False
            feather = pt.feather * 1.001
            if lat_hi < wp.float32(pt.focus[0]) - feather:
                share = False
            if lat_lo > wp.float32(pt.focus[1]) + feather:
                share = False
            if half >= 0.0 and half < 1.0:
                widest = wp.max(wp.abs(lat_lo), wp.abs(lat_hi))
                widen = feather / wp.max(wp.cos(wp.min(widest, PI / 2.0)), 1.0e-4)
                if widen < 1.0:
                    dfoc = remainder(lon - wp.float32(pt.focus[2]) + PI, 2.0 * PI) - PI
                    if dfoc + half < -widen or dfoc - half > wp.float32(pt.focus[3]) + widen:
                        share = False
        dlo = float(0.0)
        dhi = pt.span
        if half >= 0.0:
            dc = remainder(lon - pt.lon0, 2.0 * PI)
            if dc > PI + 0.5 * pt.span:
                dc = dc - 2.0 * PI
            dlo = wp.max(dc - half, 0.0)
            dhi = wp.min(dc + half, pt.span)
        if dlo > dhi:
            share = False
        if share:
            ra = (0.5 - (lb - pt.mid) * pt.scale / PI) * float(pt.zb.height) - 0.5
            rb = (0.5 - (la - pt.mid) * pt.scale / PI) * float(pt.zb.height) - 0.5
            ca = dlo / pt.span * float(pt.zb.width) - 0.5
            cb = dhi / pt.span * float(pt.zb.width) - 0.5
            top_p, base_p = bounds_query(pt.zb, ra, rb, ca, cb)
            cover_p, unused_p = bounds_query(pt.cb, ra, rb, ca, cb)
            hit = hit or cover_p > 0.0
            # the blend of the two layers' heights stays within their hull
            top = wp.max(top, top_p)
            base = wp.min(base, base_p)
    occupied = hit and z_hi >= base * cl.height_scale and z_lo <= top * cl.height_scale
    return occupied, share


@wp.func
def height_at(origin: wp.vec3, ray: wp.vec3, b: float, q: float, d: float):
    point = origin + d * ray
    return (q + d * (2.0 * b + d)) / (wp.length(point) + R)


@wp.func
def span_occupied(geo: Geo, cl: Clouds, pt: Patch, origin: wp.vec3, ray: wp.vec3, b: float,
                  q: float, d_a: float, d_b: float):  # fmt: skip
    """span_test of the span [d_a, d_b] of a ray, its heights from its ends and the ray's
    lowest point if inside, with margins: a step's start height is linear in its length
    (below the curved path's by at most span^2 / 2R), and float32's rounding."""
    z_a = height_at(origin, ray, b, q, d_a)
    z_b = height_at(origin, ray, b, q, d_b)
    z_lo = wp.min(z_a, z_b)
    z_hi = wp.max(z_a, z_b)
    if -b > d_a and -b < d_b:
        z_lo = wp.min(z_lo, height_at(origin, ray, b, q, -b))
    span = d_b - d_a
    z_lo = z_lo - span * span / (2.0 * R) - 2.0
    z_hi = z_hi + 2.0
    occupied, share = span_test(geo, cl, pt, origin + d_a * ray, origin + d_b * ray, d_a,
                                z_lo, z_hi)  # fmt: skip
    return occupied


@wp.func
def fine_steps(geo: Geo, cl: Clouds, pt: Patch, origin: wp.vec3, ray: wp.vec3, b: float,
               q: float, d_a: float, d_b: float):  # fmt: skip
    """The fine steps of a span: rt_fine where the patch has a share at its middle (at the
    footprint of its start: never less than its own), elsewhere ceil(horizontal / rt_dh +
    vertical / rt_dv) of its extent, 1 to rt_fine."""
    k = cl.rt_fine
    if cl.rt_dh > 0.0:
        share = bool(False)
        if pt.on != 0:
            lat, lon = lat_lon(geo.turn32 @ (origin + (0.5 * (d_a + d_b)) * ray), geo.stretch)
            inside, lat_p, lon_p = patch_coords(pt, lat, lon)
            share = patch_weight(pt, inside, lat, lon, d_a / wp.float32(geo.k00)) > 0.0
        if not share:
            span = d_b - d_a
            vertical = wp.abs(height_at(origin, ray, b, q, d_b) - height_at(origin, ray, b, q,
                                                                             d_a))  # fmt: skip
            horizontal = wp.sqrt(wp.max(span * span - vertical * vertical, 0.0))
            k = wp.clamp(int(wp.ceil(horizontal / cl.rt_dh + vertical / cl.rt_dv)), 1,
                         cl.rt_fine)  # fmt: skip
    return k


@wp.func
def cloud_march_rt(geo: Geo, l1: Light, l2: Light, two: int, cl: Clouds, pt: Patch,
                   ray64: wp.vec3d, start64: wp.float64, stop64: wp.float64,
                   jit: float):  # fmt: skip
    """The hierarchical march of quality "realtime": the path cut into 2^k coarse spans of
    ~rt_coarse, tested against the bounds pyramids from each end of the ray to its first and
    its last span able to hold a cloud; the spans between them marched with fine steps of
    clouds._step, each step covering the stretch before its sample (no stretch uncovered, no
    jitter: the same image for the same view). The spans outside them would change nothing
    (no medium). Between them every span is marched (rt_skip 1: the rays of a warp, whose
    empty spans differ, step together; on a GPU faster than skipping them) or only those the
    bounds show able to hold a cloud (rt_skip 2); rt_skip 0 marches the whole path. Returns
    as cloud_march."""
    ray = wp.vec3(ray64)
    origin = wp.vec3(geo.origin)
    b = wp.float32(wp.dot(ray64, geo.origin))
    q = wp.float32(wp.dot(geo.origin, geo.origin) - R64 * R64)
    start = wp.float32(start64)
    length = wp.float32(stop64 - start64)
    n = cl.rt_min_spans
    while n < cl.rt_max_spans and length >= float(n) * 1.41421356 * cl.rt_coarse:
        n = n * 2
    span = length / float(n)
    light1 = wp.vec3(0.0)
    light2 = wp.vec3(0.0)
    trans = float(1.0)
    entered = float(0.0)
    has_entered = bool(False)
    first = int(0)
    last = n - 1
    tests = int(0)
    if cl.rt_skip != 0:
        first = n
        for i in range(n):
            tests = tests + 1
            if span_occupied(geo, cl, pt, origin, ray, b, q, start + float(i) * span,
                             start + float(i + 1) * span):  # fmt: skip
                first = i
                break
        last = first
        j = n - 1
        while j > first:
            tests = tests + 1
            if span_occupied(geo, cl, pt, origin, ray, b, q, start + float(j) * span,
                             start + float(j + 1) * span):  # fmt: skip
                last = j
                break
            j = j - 1
        if first == n:
            last = -1
    at = float(1.0)  # where in its step a sample is
    if cl.rt_jitter != 0:
        at = jit
    fine = int(0)
    hits = int(0)
    for i in range(first, last + 1):
        d_a = start + float(i) * span
        d_b = start + float(i + 1) * span
        go = True
        if cl.rt_skip == 2 and i > first and i < last:
            tests = tests + 1
            go = span_occupied(geo, cl, pt, origin, ray, b, q, d_a, d_b)
        if go:
            k = fine_steps(geo, cl, pt, origin, ray, b, q, d_a, d_b)
            ds = span / float(k)
            fine = fine + k
            hits = hits + 1
            for j in range(k):
                d = d_a + (float(j) + at) * ds
                light1, light2, trans, has_entered, entered = march_step(
                    geo, l1, l2, two, cl, pt, ray, origin, b, q, d, ds, light1, light2, trans,
                    has_entered, entered)  # fmt: skip
    if cl.rt_count != 0:
        wp.atomic_add(cl.rt_stats, 0, 1.0)
        wp.atomic_add(cl.rt_stats, 1, float(tests))
        wp.atomic_add(cl.rt_stats, 2, float(hits))
        wp.atomic_add(cl.rt_stats, 3, float(fine))
    return light1, light2, trans, has_entered, entered


@wp.func
def relief_factor(geo: Geo, lt: Light, air: Air, pt: Patch, p: wp.vec3d, mu0: float,
                  footprint: float):  # fmt: skip
    """Atmosphere.relief_factor: the factor on the light of a cloud entered at `p` from the
    patch's cloud relief (its slope to the Sun and the shadow cast along the Sun's azimuth)."""
    fixed = wp.vec3(geo.turn @ p)
    s_fixed = wp.vec3(geo.turn @ lt.sun)
    up = fixed / wp.length(fixed)
    lat = wp.asin(wp.clamp(up[2], -1.0, 1.0))
    lon = wp.atan2(up[1], up[0])
    inside, lat_p, lon_p = patch_coords(pt, geodetic(lat, geo.stretch), lon)
    e_vec = wp.vec3(-wp.sin(lon), wp.cos(lon), 0.0)
    n_vec = wp.cross(up, e_vec)
    s_up = wp.dot(up, s_fixed)
    s_e = wp.dot(e_vec, s_fixed)
    s_n = wp.dot(n_vec, s_fixed)
    w = patch_weight(pt, inside and s_up > -0.05, lat, lon, footprint)
    if w == 0.0:
        return 1.0
    gx = grid_bilinear(pt.relief_e, lat_p, lon_p)
    gy = grid_bilinear(pt.relief_n, lat_p, lon_p)
    cos_n = (-gx * s_e - gy * s_n + s_up) / wp.sqrt(1.0 + gx * gx + gy * gy)
    h0 = grid_bilinear(pt.relief_h, lat_p, lon_p)
    horiz = wp.sqrt(wp.max(s_e * s_e + s_n * s_n, 1.0e-12))
    tan_e = s_up / horiz
    az_e = s_e / horiz
    az_n = s_n / horiz
    lit = float(1.0)
    cos_lat = wp.max(wp.cos(lat), 1.0e-3)
    for k in range(16):
        d = air.relief_d[k]
        dlat = az_n * d / R
        dlon = az_e * d / (R * cos_lat)
        inside_k, lp, lo = patch_coords(pt, geodetic(lat + dlat, geo.stretch), lon + dlon)
        rise = grid_bilinear(pt.relief_h, lp, lo) - h0 - d * tan_e
        lit = wp.min(lit, wp.clamp(1.0 - rise / air.relief_soft, 0.0, 1.0))
    kd = air.relief_diffuse
    mu = wp.max(mu0, 0.02)
    factor = (lit * (1.0 - kd) * wp.max(cos_n, 0.0) + kd * mu) / mu
    factor = wp.min(factor, air.relief_max)
    return 1.0 + w * (factor - 1.0)


@wp.func
def share_below(cl: Clouds, air: Air, top: float):
    """Atmosphere.share_below: the share of the scattering optical depth below `top`."""
    hr = air.h_rayleigh
    whole = cl.rayleigh_g * hr * (1.0 - wp.exp(-cl.ceiling / hr)) + cl.mie_scattering * (
        air.h_mie * (1.0 - wp.exp(-cl.ceiling / air.h_mie))
        + air.bg_ratio * air.h_bg * (1.0 - wp.exp(-cl.ceiling / air.h_bg)))
    whole = wp.max(whole, 1.0e-30)
    z = wp.max(top, 0.0)
    part = cl.rayleigh_g * hr * (1.0 - wp.exp(-z / hr)) + cl.mie_scattering * (
        air.h_mie * (1.0 - wp.exp(-z / air.h_mie))
        + air.bg_ratio * air.h_bg * (1.0 - wp.exp(-z / air.h_bg)))
    return wp.clamp(part / whole, 0.0, 1.0)


@wp.func
def ground_shadow(geo: Geo, lt: Light, cl: Clouds, pt: Patch, air: Air, ray: wp.vec3d,
                  d_ground: wp.float64):  # fmt: skip
    """The cloud shadow on the ground point (two-stream transmission of the column met by the
    Sun ray at the cloud's mid height) and the shade of the air below the cloud top."""
    p = wp.vec3(geo.origin + d_ground * ray)
    sun = wp.vec3(lt.sun)
    normal = p / wp.length(p)
    mu0 = wp.max(wp.dot(normal, sun), MU_MIN)
    seen = wp.float32(d_ground / geo.k00)  # the footprint
    lat, lon = lat_lon(geo.turn32 @ p, geo.stretch)
    top = grid_bilinear(cl.top, lat, lon)
    thick = grid_bilinear(cl.thick, lat, lon)
    if pt.on != 0:  # _top_at: the patch's own tops inside its box
        inside, lat_p, lon_p = patch_coords(pt, lat, lon)
        w = patch_weight(pt, inside, lat, lon, seen)
        if w != 0.0:
            top = top + w * (grid_bilinear(pt.top, lat_p, lon_p) - top)
            thick = thick + w * (grid_bilinear(pt.thick, lat_p, lon_p) - thick)
    top = top * cl.height_scale
    thick = thick * cl.height_scale
    mid = wp.max(top - 0.5 * thick, 0.0)
    q = p + (mid / mu0) * sun
    q = q / wp.length(q) * R
    sigma, column, tau, source, h, s_cov, thk = medium(cl, pt, geo.turn32 @ q, 0.0, geo.stretch,
                                                       seen)  # fmt: skip
    m = (2.0 + 3.0 * mu0) / 5.0
    shade = 2.0 / (2.0 + cl.g1 * column / m)
    share = share_below(cl, air, top)
    return shade, 1.0 - share + share * shade


# --- a lighting pass of one ray ---------------------------------------------------------------


@wp.func
def shade(geo: Geo, lt: Light, air: Air, surf: Surface, cl: Clouds, pt: Patch, ray: wp.vec3d,
          ground: bool, d_ground: wp.float64, reach: bool, d0: wp.float64, root_t: wp.float64,
          march: wp.vec3, trans: float, has_entered: bool, entered: float, emit: int):  # fmt: skip
    """clouds.radiance of one ray lit by one light, given the ray's geometry and its cloud march
    in that light: the ground and its surface, the night lights (`emit`: drawn in this ray's
    call), the clouds, the air, the solar disc, the airglow and the cirrus veil."""
    origin = geo.origin
    k_rgb = lt.k_rgb
    lit = wp.vec3(0.0)
    albedo = wp.vec3(air.ms_albedo)
    end = wp.float64(1.0e12)
    emission = wp.vec3(0.0)
    if ground:
        lit = surface_radiance(geo, lt, air, surf, pt, ray, d_ground)
        if pt.on != 0 and pt.has_veil != 0:
            lit = lit * veil_shadow(geo, lt, air, pt, ray, d_ground)
        albedo = ground_ms_albedo(geo, air, surf, ray, d_ground)
        end = d_ground
        if emit != 0:
            lat_l, lon_l, foot_l = ground_read(geo, surf.lights, ray, d_ground)
            glow_l = prefiltered1(surf.lights, lat_l, lon_l, foot_l) * surf.lights.scale
            emission = glow_l * lt.lights
    final = wp.vec3(0.0)
    if not reach:
        # the ray never reaches the clouds: as done() (the reference's done(d0) gives the same
        # up to rounding: in_top + (in_full - in_top))
        in_air, t_air, s_air = air_march(air, ray, origin, lt.sun, end, albedo)
        final = wp.cw_mul(lit, t_air)
        if not ground and lt.disc != 0:
            if disc_on(air, ray, lt.sun):
                final = final + wp.cw_mul(solar_disc(air, ray, lt.sun, origin, k_rgb), s_air)
        final = final + wp.cw_mul(in_air * PI, k_rgb)
        if emit != 0:
            final = final + wp.cw_mul(t_air, emission)
    else:
        e_sun = PI * k_rgb
        cloud_light = march
        if pt.on != 0 and has_entered:  # the relief of the patch's clouds
            pts = origin + wp.float64(entered) * ray
            mu0 = wp.float32(wp.max(wp.dot(pts / wp.length(pts), lt.sun), wp.float64(0.0)))
            factor = relief_factor(geo, lt, air, pt, pts, mu0,
                                   wp.float32(wp.float64(entered) / geo.k00))  # fmt: skip
            cloud_light = cloud_light * factor
        # the sunlight reaching the cloud where the ray enters it (the shell's top if thin)
        reach_d = d0
        if has_entered:
            reach_d = wp.float64(entered)
        top_point = origin + reach_d * ray
        cloud_light = wp.cw_mul(cloud_light, light_transmittance(air, top_point, lt.sun))
        if cl.has_sky != 0:  # the skylight on the cloud
            up = top_point / wp.length(top_point)
            mu_top = wp.float32(wp.max(wp.dot(up, lt.sun), wp.float64(0.0)))
            opacity = (1.0 - trans) * wp.sqrt(mu_top)
            cloud_light = cloud_light + CLOUD_SKY_ALBEDO * opacity * wp.cw_mul(cl.sky, k_rgb)
        # what is below is seen with the cloud's two-stream transmission
        seen = 2.0 / (2.0 - cl.g1 * wp.log(wp.max(trans, 1.0e-30)))
        cloud_shade = float(1.0)
        air_shade = float(1.0)
        if cl.shadows != 0 and ground:
            cloud_shade, air_shade = ground_shadow(geo, lt, cl, pt, air, ray, d_ground)
        # done(d0): the air to the end, the air to the shell, the cloud between
        if cl.realtime != 0 and cl.rt_air > 0:
            in_top, t_top, in_full, t_full, straight = air_split(
                air, ray, origin, lt.sun, wp.min(d0, end), end, albedo, cl.rt_air)  # fmt: skip
        else:
            in_full, t_full, straight = air_march(air, ray, origin, lt.sun, end, albedo)
            in_top, t_top, s_top = air_march(air, ray, origin, lt.sun, wp.min(d0, end), albedo)
        below = (wp.cw_mul((in_full - in_top), e_sun) * air_shade
                 + wp.cw_mul(t_full, lit) * cloud_shade)  # fmt: skip
        final = wp.cw_mul(in_top, e_sun) + wp.cw_mul(t_top, cloud_light) + seen * below
        if not ground and lt.disc != 0:
            if disc_on(air, ray, lt.sun):
                sd = solar_disc(air, ray, lt.sun, origin, k_rgb)
                final = final + seen * wp.cw_mul(straight, sd)
        if emit != 0:  # the lights through the air and the clouds
            final = final + wp.cw_mul(seen * t_full, emission)
    # the airglow only where the rest is faint enough for it to count
    if lt.n_glow > 0 and wp.max(wp.max(final[0], final[1]), final[2]) < lt.floor:
        glow = airglow(air, origin, ray, end, lt.glow0, lt.glow_h0, lt.glow_w0)
        if lt.n_glow > 1:
            glow = glow + airglow(air, origin, ray, end, lt.glow1, lt.glow_h1, lt.glow_w1)
        final = final + glow
    if pt.on != 0 and pt.has_veil != 0:
        final = veil(geo, lt, air, pt, ray, final, albedo)
    return final


@wp.func
def trace(geo: Geo, l1: Light, l2: Light, two: int, air: Air, surf: Surface, cl: Clouds,
          pt: Patch, ray: wp.vec3d, jit: float, emit: int):  # fmt: skip
    """clouds.radiance of one ray lit by `l1`, plus its pass lit by `l2` if `two` (the Moon's):
    the geometry, the shells and the cloud march are shared by the two passes."""
    origin = geo.origin
    b = wp.dot(ray, origin)
    oo = wp.dot(origin, origin)
    disc = b * b - (oo - R64 * R64)
    d_ground = -b - wp.sqrt(wp.max(disc, wp.float64(0.0)))
    ground = disc > wp.float64(0.0) and d_ground > wp.float64(0.0)
    reach = bool(False)
    d0 = wp.float64(0.0)
    root_t = wp.float64(0.0)
    if cl.on != 0:  # the shell of the highest cloud
        disc_t = b * b - (oo - cl.top_r * cl.top_r)
        root_t = wp.sqrt(wp.max(disc_t, wp.float64(0.0)))
        d0 = wp.max(-b - root_t, wp.float64(0.0))
        reach = disc_t > wp.float64(0.0) and -b + root_t > wp.float64(0.0)
    light1 = wp.vec3(0.0)
    light2 = wp.vec3(0.0)
    trans = float(1.0)
    has_entered = bool(False)
    entered = float(0.0)
    if reach:
        d1 = -b + root_t
        if ground:
            d1 = d_ground
        if cl.realtime != 0:  # (its bounds trim the path: no pre-passes)
            light1, light2, trans, has_entered, entered = cloud_march_rt(
                geo, l1, l2, two, cl, pt, ray, d0, d1, jit)  # fmt: skip
        elif occupied(geo, cl, pt, ray, d0, d1):
            start, stop = shell(geo, cl, pt, ray, d0, d1)
            ds = wp.float32((stop - start) / wp.float64(cl.steps))
            light1, light2, trans, has_entered, entered = cloud_march(
                geo, l1, l2, two, cl, pt, ray, start, ds, jit)  # fmt: skip
    value = shade(geo, l1, air, surf, cl, pt, ray, ground, d_ground, reach, d0, root_t, light1,
                  trans, has_entered, entered, emit)  # fmt: skip
    if two != 0:
        value = value + shade(geo, l2, air, surf, cl, pt, ray, ground, d_ground, reach, d0,
                              root_t, light2, trans, has_entered, entered, 0)  # fmt: skip
    return value


# --- the rays ---------------------------------------------------------------------------------


@wp.func
def mix32(x: wp.uint32):
    """A 32-bit integer hash (lowbias32)."""
    x = x ^ (x >> wp.uint32(16))
    x = x * wp.uint32(0x7FEB352D)
    x = x ^ (x >> wp.uint32(15))
    x = x * wp.uint32(0x846CA68B)
    return x ^ (x >> wp.uint32(16))


@wp.func
def hash_jitter(row: int, col: int, seed: int):
    """A jitter in [0, 1) of a sub-pixel (its row and column in the image's sub-pixel grid)."""
    h = mix32(wp.uint32(col) ^ mix32(wp.uint32(row) ^ mix32(wp.uint32(seed))))
    return wp.float32(h >> wp.uint32(8)) * (1.0 / 16777216.0)


@wp.func
def sub_ray(geo: Geo, sub_row: int, sub_col: int):
    """_core.pixel_rays at the centre of a sub-pixel (rows from the image's top)."""
    uv = wp.vec3d(wp.float64(sub_col) + wp.float64(0.5), wp.float64(sub_row) + wp.float64(0.5),
                  wp.float64(1.0))  # fmt: skip
    ray = geo.rotation @ (geo.inv_k @ uv)
    return ray / wp.length(ray)


@wp.func
def env_ray(geo: Geo, row: int, col: int):
    """The direction of a pixel of an environment map (frames.latlong_directions in its axes,
    into the rendering space)."""
    el = PI64 / wp.float64(2.0) - (wp.float64(row) + wp.float64(0.5)) * PI64 / wp.float64(
        geo.env_height)
    az = PI64 - (wp.float64(col) + wp.float64(0.5)) * wp.float64(2.0) * PI64 / wp.float64(
        geo.width)
    local = wp.vec3d(wp.cos(el) * wp.cos(az), wp.cos(el) * wp.sin(az), wp.sin(el))
    d = geo.axes @ local
    d = wp.vec3d(d[0], d[1], d[2] * geo.stretch64)
    return d / wp.length(d)


@wp.func
def ray_of(geo: Geo, tid: int, s: int):
    """Sub-ray `s` of output pixel `tid`: its direction, its index in the frame's sub-rays and
    the index of its call; and its sub-pixel row and column (absolute, for the hash)."""
    if geo.mode == 1:
        row = tid / geo.width
        col = tid - row * geo.width
        return env_ray(geo, row, col), tid, tid / geo.chunk, row, col
    row = tid / geo.width
    col = tid - row * geo.width
    sy = s / geo.ss
    sx = s - sy * geo.ss
    local = row * geo.ss + sy
    sub_col = col * geo.ss + sx
    sub_row = geo.first + local
    return (sub_ray(geo, sub_row, sub_col), local * geo.sub_width + sub_col, local / geo.step,
            sub_row, sub_col)  # fmt: skip


@wp.kernel
def dark_flags(geo: Geo, sun: wp.vec3d, flags: wp.array(dtype=int)):
    """Per call of the reference: whether some ray of it sees the ground at night (`dark` of
    clouds.radiance), where the night lights are drawn. One thread per sub-ray."""
    tid = wp.tid()
    ss2 = 1
    if geo.mode == 0:
        ss2 = geo.ss * geo.ss
    pixel = tid / ss2
    ray, flat, call, sub_row, sub_col = ray_of(geo, pixel, tid - pixel * ss2)
    b = wp.dot(ray, geo.origin)
    disc = b * b - (wp.dot(geo.origin, geo.origin) - R64 * R64)
    d = -b - wp.sqrt(wp.max(disc, wp.float64(0.0)))
    if disc > wp.float64(0.0) and d > wp.float64(0.0):
        p = geo.origin + d * ray
        if wp.dot(p, sun) < wp.float64(0.05) * wp.length(p):
            flags[call] = 1


@wp.kernel
def moon_flag(geo: Geo, inv_k: wp.mat33d, step: int, cols: int, sun: wp.vec3d, moon: wp.vec3d,
              flag: wp.array(dtype=int)):  # fmt: skip
    """EarthRenderer.needs_moon on the device (no host synchronisation): whether a pixel of
    the grid every `step` pixels (`cols` a row) sees ground at night with the Moon above its
    horizon; flag[0] set if so. One thread per grid pixel."""
    tid = wp.tid()
    row = tid / cols
    col = tid - row * cols
    uv = wp.vec3d(wp.float64(col * step) + wp.float64(0.5), wp.float64(row * step)
                  + wp.float64(0.5), wp.float64(1.0))  # fmt: skip
    ray = geo.rotation @ (inv_k @ uv)
    ray = ray / wp.length(ray)
    b = wp.dot(ray, geo.origin)
    disc = b * b - (wp.dot(geo.origin, geo.origin) - R64 * R64)
    d = -b - wp.sqrt(wp.max(disc, wp.float64(0.0)))
    if disc > wp.float64(0.0) and d > wp.float64(0.0):
        p = geo.origin + d * ray
        up = p / wp.length(p)
        if wp.dot(up, sun) < wp.float64(0.05) and wp.dot(up, moon) > wp.float64(0.0):
            flag[0] = 1


@wp.kernel
def radiance(geo: Geo, sun_light: Light, moon_light: Light, moon: wp.array(dtype=int),
             air: Air, surf: Surface, cl: Clouds, pt: Patch, flags: wp.array(dtype=int),
             jitter: wp.array(dtype=float), out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """EarthRenderer.render (or .environment) of one output pixel: the mean of its sub-rays,
    each the sum of the Sun's pass and, if moon[0], the Moon's."""
    tid = wp.tid()
    two = moon[0]
    n = 1
    if geo.mode == 0:
        n = geo.ss * geo.ss
    total = wp.vec3(0.0)
    for s in range(n):
        ray, flat, call, sub_row, sub_col = ray_of(geo, tid, s)
        jit = float(0.0)
        if geo.hash_jitter != 0:
            jit = hash_jitter(sub_row, sub_col, geo.seed)
        elif cl.on != 0:
            jit = jitter[flat]
        emit = int(0)
        if sun_light.has_lights != 0:
            emit = flags[call]
        total = total + trace(geo, sun_light, moon_light, two, air, surf, cl, pt, ray, jit,
                              emit)  # fmt: skip
    if n > 1:
        total = total / float(n)
    out[tid] = total
