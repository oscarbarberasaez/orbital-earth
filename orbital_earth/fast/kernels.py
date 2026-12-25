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
MU_MIN_VIEW = wp.constant(0.05)  # clouds.MU_MIN_VIEW
SUB_DOME_MIN = wp.constant(0.1)  # patch.SUBTEXEL_DOME_MIN
K_MAX = wp.constant(50.0)  # cloud_optics.K_MAX
CLOUD_SKY_ALBEDO = wp.constant(0.8)  # clouds.CLOUD_SKY_ALBEDO
EDGE_NEAR = wp.constant(4.0e-4)  # cloud_span's reach beyond a patch's edge (rad: 2.5 km)
CLOUD_MARGIN = wp.constant(50.0)  # cloud_span's, over the tops and under the bases (m)
COS_80 = wp.constant(math.cos(math.radians(80.0)))  # brdf.COS_80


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
    tiled: int  # mode 0: 1 the threads by blocks of the image (tile_pixel), 0 by rows
    rows: int  # mode 0 tiled: the output's rows
    # mode 0, lattice 1: the samples on a lattice anchored to the ground (reuse.WorldReuse):
    # a pixel's ray traced through the anchor camera's lattice point of class `lattice_c`
    # nearest to the ground point the pixel's own ray meets (world_lattice_ray)
    lattice: int
    anchor_origin: wp.vec3d
    anchor_inv_rot: wp.mat33d
    anchor_k: wp.mat33d
    anchor_rot: wp.mat33d
    anchor_inv_k: wp.mat33d
    lattice_c: wp.vec2d
    seen_h: wp.array(dtype=float)  # (out) the height of what each of its samples sees (trace)


@wp.struct
class Axis:
    """The nodes of a table over the impact parameter p of the rays from the camera, by
    u = -sqrt(R^2 - p^2) (rays that meet the ground) or sqrt(p^2 - R^2) (the others): `n_lo`
    intervals from `lo` to `mid` and the rest of `n` nodes from `mid` to `hi`."""

    lo: float
    mid: float
    hi: float
    n: int
    n_lo: int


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
    # quality "realtime": the air's marches from a table (air_table, air_read), if has_tab
    has_tab: int
    tab: wp.array(dtype=wp.vec3)  # (4 ends, n_u, n_phi, 6 parts)
    axis: Axis  # its impact parameters
    n_phi: int
    phi_lo: float
    phi_hi: float
    e1: wp.vec3d  # the Sun's direction across the nadir, and the normal of their plane
    e2: wp.vec3d
    # the airglow's layers from a table (glow_table, glow_read), if has_glow_tab
    has_glow_tab: int
    glow_tab: wp.array(dtype=wp.vec3)  # (2 layers, 2 ends, n nodes)
    glow_axis: Axis
    glow_away: int  # a ray away from the Earth has airglow (the camera within a layer)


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
    g: float  # the aerosol's asymmetry (the delta scaling; the Henyey-Greenstein's if hg)
    hg: int  # the aerosol's phase: Henyey-Greenstein (1) or its table (0)
    phase: wp.array(dtype=wp.vec3)  # the table (per sr) per channel, theta 0 .. 180 deg
    phase_n: int
    phase_inv_step: float  # 1 / its step (rad)
    tau_inv: float  # 1 / the profile's optical depth at 550 nm (the day's map over it)
    has_mix: int  # the continental average's table mixed in by the day's share (1) or not
    phase_c: wp.array(dtype=wp.vec3)  # its table, as `phase`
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
    brdf_v: float  # the land's bidirectional reflectance: its weights (brdf.factor)
    brdf_g: float
    brdf_max: float  # its factor's ceiling (Atmosphere.brdf_max)
    ice_lo: float  # the ramp of Atmosphere.ice_share
    ice_hi: float
    wind: float
    sun_radius: float
    limb: wp.vec3  # the solar disc's linear limb darkening per channel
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
    aod: wp.array2d(dtype=float)  # the day's aerosol optical depth at 550 nm
    has_aod: int
    aod_c: wp.array2d(dtype=float)  # its share of continental species
    has_aod_c: int
    brdf: int  # the land's bidirectional reflectance on (1) or Lambertian (0)
    brdf_decl: float  # the declination (rad) of its noon reference
    fractions: Tex  # shares of open water (R) and of ice (G) by area (globe.fractions)
    has_fractions: int


@wp.struct
class Clouds:
    """The global layer's volume clouds (`globe.Globe`) and the march's settings."""

    on: int  # the globe's top_m > 0
    coverage: wp.array2d(dtype=wp.float16)
    coverage_max: wp.array2d(dtype=wp.float16)  # dilated, coarse: the skip pre-pass
    top: wp.array2d(dtype=float)
    top_max: wp.array2d(dtype=float)  # max-filtered: the shell per ray
    base_min: wp.array2d(dtype=wp.float16)  # coarse: the lowest base near each block (cloud_span)
    thick: wp.array2d(dtype=float)
    tau: wp.array2d(dtype=wp.float16)
    colour: Tex
    top_r: wp.float64  # radius of the shell of the highest cloud (the patch's included)
    ceiling: float  # its height (share_below)
    height_scale: float
    steps: int
    g1: float  # 1 - asymmetry
    glint_tau: float  # the glint's direct beam: exp(-glint_tau tau (1 / mu0 + 1 / mu))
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
    # quality "realtime": the march in stretches of `stride` m of ground (at least `steps_min`, at
    # most `steps`), each read at its middle, between cloud_span's heights; 0: the exact march
    stride: float
    steps_min: int
    skip_empty: int  # the march's steps surely without optical depth skipped (exact)
    # the reflectance table (cloud_optics.CloudOptics; has_table 0: the two-stream shading)
    has_table: int
    tab_phase: wp.array(dtype=wp.vec3)  # (n,) the phase function per channel, 0.25 deg steps
    tab_ms: wp.array(dtype=wp.vec3h)  # (nt n0 nv np,) the multiple scattering's radiance
    tab_log2_lo: float
    tab_inv_log2_step: float  # 1 / the log2 tau step
    tab_tau_lo: float  # the thinnest node's tau
    tab_x0_scale: float  # (n0 - 1) / theta0_max: theta0 (rad) to its node coordinate
    tab_xv_scale: float  # (nv - 1) / theta_max
    tab_inv_phase_step: float
    tab_nt: int
    tab_n0: int
    tab_nv: int
    tab_np: int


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
    cover_max: wp.array2d(dtype=wp.float16)  # coarse, dilated: occupied's test (see has_max)
    has_max: int
    bounds: wp.array2d(dtype=wp.vec2h)  # coarse, dilated: the lowest base and the highest top of
    # the cloud near each block (0 and 0: none), cloud_span's
    clouds4: wp.array2d(dtype=wp.vec4h)  # packed (cover, tau, top, thick) float16x4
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
    has_fractions: int  # the shares of open water and of ice (patch.Patch.fractions)
    frac_w: wp.array2d(dtype=wp.float16)
    frac_i: wp.array2d(dtype=wp.float16)
    has_fade: int
    fade: float
    feather: float
    focus: wp.array(dtype=wp.float64)  # (lat0, lat1, lon0, span), set per view
    # cumulus smaller than the texel (patch.Patch.subtexel): cover is then the cloudy share
    has_sub: int
    sub_scales: wp.vec3  # the noise's three cells (m)
    sub_seed: int
    sub_width: float
    sub_dome: float  # 0: flat tops
    sub_table: wp.array(dtype=wp.float32)  # thresholds for shares 0 .. 1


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
def grid_bilinear4(grid: wp.array2d(dtype=wp.vec4h), lat: float, lon: float):
    """Bilinear read of a packed 4-channel float16 equirectangular grid (1 addr calc, 4 loads)."""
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
    w00 = (1.0 - fr) * (1.0 - fc)
    w01 = (1.0 - fr) * fc
    w10 = fr * (1.0 - fc)
    w11 = fr * fc
    v00 = grid[r0, c0]
    v01 = grid[r0, c1]
    v10 = grid[r0 + 1, c0]
    v11 = grid[r0 + 1, c1]
    return wp.vec4(
        float(v00[0]) * w00 + float(v01[0]) * w01 + float(v10[0]) * w10 + float(v11[0]) * w11,
        float(v00[1]) * w00 + float(v01[1]) * w01 + float(v10[1]) * w10 + float(v11[1]) * w11,
        float(v00[2]) * w00 + float(v01[2]) * w01 + float(v10[2]) * w10 + float(v11[2]) * w11,
        float(v00[3]) * w00 + float(v01[3]) * w01 + float(v10[3]) * w10 + float(v11[3]) * w11)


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
def bspline_w(f: float):
    """_core.bspline_weights."""
    g = 1.0 - f
    f2 = f * f
    return wp.vec4(g * g * g / 6.0, (3.0 * f2 * f - 6.0 * f2 + 4.0) / 6.0,
                   (-3.0 * f2 * f + 3.0 * f2 + 3.0 * f + 1.0) / 6.0, f2 * f / 6.0)  # fmt: skip


@wp.func
def level_read1_bspline(tex: Tex, level: int, lat: float, lon: float):
    """_core.bspline_level of a one-channel pyramid."""
    offset = int(tex.levels[level, 0])
    height = int(tex.levels[level, 1])
    width = int(tex.levels[level, 2])
    rows = wp.max((0.5 - lat / PI) * float(height) - 0.5, 0.0)
    rows = wp.min(rows, float(height - 1))
    cols = (lon / (2.0 * PI) + 0.5) * float(width) - 0.5
    r = int(wp.floor(rows))
    c = int(wp.floor(cols))
    wr = bspline_w(rows - float(r))
    wc = bspline_w(cols - float(c))
    out = float(0.0)
    for i in range(4):
        row = offset + wp.clamp(r + i - 1, 0, height - 1) * width
        line = float(0.0)
        for j in range(4):
            line += texel(tex, row + wrap(c + j - 1, width), 0) * wc[j]
        out += line * wr[i]
    return out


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
def prefiltered1_bspline(tex: Tex, lat: float, lon: float, footprint: float):
    """prefiltered1 with each level read by the cubic B-spline (the night lights)."""
    low, t = mip_level(tex, footprint)
    return (level_read1_bspline(tex, low, lat, lon) * (1.0 - t)
            + level_read1_bspline(tex, low + 1, lat, lon) * t)  # fmt: skip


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
def mie_phase(air: Air, mu: float, mix: float):
    """Atmosphere.phase's aerosol part (per sr, per channel) at a scattering cosine: its table
    read linearly in the angle, or the Henyey-Greenstein; `mix` the share of the continental
    average's table (with has_mix)."""
    if air.hg != 0:
        g = air.g
        return wp.vec3((1.0 - g * g) / (4.0 * PI * wp.pow(1.0 + g * g - 2.0 * g * mu, 1.5)))
    x = wp.acos(wp.clamp(mu, -1.0, 1.0)) * air.phase_inv_step
    i0 = wp.min(int(x), air.phase_n - 2)
    w = x - float(i0)
    p = air.phase[i0] * (1.0 - w) + air.phase[i0 + 1] * w
    if air.has_mix != 0 and mix > 0.0:
        c = air.phase_c[i0] * (1.0 - w) + air.phase_c[i0 + 1] * w
        p = p + mix * (c - p)
    return p


@wp.func
def air_step(air: Air, q: float, b32: float, os32: float, rs32: float, p_r: float,
             p_m: wp.vec3, albedo: wp.vec3, aer: float, d: float, ds: float, light: wp.vec3,
             trans: wp.vec3, straight: wp.vec3):  # fmt: skip
    """One step of Atmosphere.march at `d` (its middle), `ds` long: the light, transmittance
    and beam's transmittance after it (the aerosol's density times `aer`)."""
    g = air.g
    above = q + d * (2.0 * b32 + d)
    r = wp.sqrt(above + R * R)
    h = above / (r + R)
    cos_sun = (os32 + d * rs32) / r
    sunlight = sun_table(air.sun_table, air, h, cos_sun)
    hc = wp.max(h, 0.0)
    ray_d = wp.exp(-hc / air.h_rayleigh)
    mie = mie_density(hc, air) * aer
    ozone = wp.max(1.0 - wp.abs(hc - 25000.0) / 15000.0, 0.0)
    ext = ray_d * air.rayleigh + mie * air.ext + ozone * air.ozone
    sigma = ext - mie * air.sca * g  # the delta-scaled extinction (ms_extinction)
    step = wp.vec3(wp.exp(-sigma[0] * ds), wp.exp(-sigma[1] * ds), wp.exp(-sigma[2] * ds))
    straight = wp.cw_mul(straight, wp.vec3(wp.exp(-ext[0] * ds), wp.exp(-ext[1] * ds),
                                           wp.exp(-ext[2] * ds)))  # fmt: skip
    mid = wp.cw_mul(trans, wp.vec3(wp.sqrt(step[0]), wp.sqrt(step[1]), wp.sqrt(step[2])))
    scatter = ray_d * air.rayleigh * p_r + mie * wp.cw_mul(p_m, air.sca)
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
              albedo: wp.vec3, aer: wp.vec2):  # fmt: skip
    """Atmosphere.march (the table's path, beam=True): the in-scattered radiance per unit
    solar irradiance, the transmittance and the beam's transmittance from `origin` to `end`
    (the aerosol times aer[0], its phase with the continental share aer[1])."""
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
    p_m = mie_phase(air, mu, aer[1])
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
        light, trans, straight = air_step(air, q, b32, os32, rs32, p_r, p_m, albedo, aer[0], d,
                                          ds, light, trans, straight)  # fmt: skip
    return light, trans, straight


@wp.func
def height_of(point: wp.vec3d):
    """The height of a point over the sphere (m), in single precision from an exact difference."""
    more = wp.float32(wp.dot(point, point) - R64 * R64)
    return more / (R + wp.sqrt(wp.max(R * R + more, 0.0)))


@wp.func
def light_transmittance(air: Air, point: wp.vec3d, sun: wp.vec3d):
    """Atmosphere.light_transmittance at a point below the top of the air (the table)."""
    p = wp.vec3(point)
    return sun_table(air.light_table, air, height_of(point), wp.dot(p, wp.vec3(sun)) / wp.length(p))


@wp.func
def solar_disc(air: Air, ray: wp.vec3d, sun: wp.vec3d, origin: wp.vec3d, k_rgb: wp.vec3):
    """Atmosphere.sun_disc with the bending of a grazing ray."""
    t = -wp.dot(ray, origin)
    closest = origin + t * ray
    r_c = wp.length(closest)
    h_t = wp.float32(r_c - R64)
    # the refraction's fall with the tangent height (8 km, as Atmosphere.refracted_sun_direction)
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
    u = air.limb
    limb = wp.vec3((1.0 - u[0] * (1.0 - mu)) / (1.0 - u[0] / 3.0),
                   (1.0 - u[1] * (1.0 - mu)) / (1.0 - u[1] / 3.0),
                   (1.0 - u[2] * (1.0 - mu)) / (1.0 - u[2] / 3.0))  # fmt: skip
    return (edge / (r * r)) * wp.cw_mul(limb, k_rgb)


@wp.func
def disc_on(air: Air, ray: wp.vec3d, sun: wp.vec3d):
    """Whether the solar disc can show along a ray: within its radius plus the largest bending
    (beyond it `solar_disc` is exactly 0)."""
    reach = 1.05 * air.sun_radius + 2.0 * air.refraction + 1.0e-3
    return wp.float32(wp.dot(ray, sun)) > wp.cos(reach)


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


# --- quality "realtime": the air from tables made per frame -----------------------------------
#
# From a camera above the air, the air marches of a ray depend on the ray through its impact
# parameter p and its azimuth phi about the nadir from the Sun's side (the march's heights on p,
# its Sun angles on both; the mirror image across the plane of the nadir and the Sun is the same
# march), and on where the march ends: the ground, space, the clouds' shell or the cirrus veil's
# (each the sphere's crossing, continued by the closest approach -b beyond it). The tables hold
# the exact march at nodes over the frame's range of the two, per end, as the parts whose sum
# the phase functions (of the ray's own angle to the Sun) and the albedo weigh; a ray reads them
# bilinearly. The airglow depends on p and the end only (a table of nodes over p). The day's
# aerosol (its profile times aer per ray): the parts also without the aerosol (aer = 0); a ray
# takes the transmittances' optical depths linear in aer (exact) and its light from the two by
# the forms of `aerosol_parts`.

# Rayleigh, Mie, multiple (ms_albedo), its albedo slope, T, beam's T; without the aerosol:
# Rayleigh, multiple, its slope, T (= beam's T); the Mie light the aerosol does not dim
AIR_PARTS = wp.constant(11)


@wp.func
def axis_u(ax: Axis, i: int):
    """The u of node i."""
    if i <= ax.n_lo:
        return ax.lo + (ax.mid - ax.lo) * float(i) / float(wp.max(ax.n_lo, 1))
    return ax.mid + (ax.hi - ax.mid) * float(i - ax.n_lo) / float(wp.max(ax.n - 1 - ax.n_lo, 1))


@wp.func
def axis_index(ax: Axis, u: float):
    """The fractional node of a u (clamped to the axis)."""
    f = float(0.0)
    if u <= ax.mid:
        f = (u - ax.lo) / wp.max(ax.mid - ax.lo, 1.0e-3) * float(ax.n_lo)
    else:
        f = float(ax.n_lo) + (u - ax.mid) / wp.max(ax.hi - ax.mid, 1.0e-3) * float(
            ax.n - 1 - ax.n_lo)
    return wp.clamp(f, 0.0, float(ax.n - 1))


@wp.func
def ray_u(ray: wp.vec3d, origin: wp.vec3d):
    """The u of a ray (see Axis) and its b = ray . origin."""
    b = wp.dot(ray, origin)
    p2 = wp.dot(origin, origin) - b * b
    r2 = R64 * R64
    u = wp.float64(0.0)
    if p2 < r2:
        u = -wp.sqrt(r2 - p2)
    else:
        u = wp.sqrt(p2 - r2)
    return u, b, p2


@wp.func
def node_ray(origin: wp.vec3d, e1: wp.vec3d, e2: wp.vec3d, u: float, phi: float):
    """The ray from the camera towards the Earth of a u and an azimuth phi from e1."""
    rho = wp.length(origin)
    n = -origin / rho
    uu = wp.float64(u)
    p2 = R64 * R64 + uu * uu
    if uu < wp.float64(0.0):
        p2 = R64 * R64 - uu * uu
    sin_t = wp.min(wp.sqrt(p2) / rho, wp.float64(1.0))
    cos_t = wp.sqrt(wp.max(wp.float64(1.0) - sin_t * sin_t, wp.float64(0.0)))
    ph = wp.float64(phi)
    return cos_t * n + sin_t * (wp.cos(ph) * e1 + wp.sin(ph) * e2)


@wp.func
def sphere_end(ray: wp.vec3d, origin: wp.vec3d, radius: wp.float64):
    """The near crossing of a sphere, or the closest approach -b if the ray misses it."""
    b = wp.dot(ray, origin)
    disc = b * b - (wp.dot(origin, origin) - radius * radius)
    return -b - wp.sqrt(wp.max(disc, wp.float64(0.0)))


@wp.func
def air_march_parts(air: Air, ray: wp.vec3d, origin: wp.vec3d, sun: wp.vec3d,
                    end: wp.float64, out: wp.array(dtype=wp.vec3), base: int,
                    aer: float):  # fmt: skip
    """air_march's light in its parts (Rayleigh and Mie without their phase functions, the
    multiple scattering at ms_albedo and its slope in the albedo), its transmittance and the
    beam's; then the same without the aerosol (Rayleigh, multiple, slope, transmittance) and
    the Mie light without the aerosol's dimming: written to out[base ...] (the aerosol times
    `aer`)."""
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
    g = air.g
    q = wp.float32(c - R64 * R64)
    b32 = wp.float32(b)
    rs32 = wp.float32(rs)
    os32 = wp.float32(os_)
    start32 = wp.float32(start)
    l_ray = wp.vec3(0.0)
    l_mie = wp.vec3(0.0)
    l_ms = wp.vec3(0.0)
    l_msg = wp.vec3(0.0)
    trans = wp.vec3(1.0)
    straight = wp.vec3(1.0)
    l_ray0 = wp.vec3(0.0)
    l_ms0 = wp.vec3(0.0)
    l_msg0 = wp.vec3(0.0)
    trans0 = wp.vec3(1.0)
    l_mie0 = wp.vec3(0.0)
    for i in range(air.steps):
        d = start32 + (float(i) + 0.5) * ds
        above = q + d * (2.0 * b32 + d)
        r = wp.sqrt(above + R * R)
        h = above / (r + R)
        cos_sun = (os32 + d * rs32) / r
        sunlight = sun_table(air.sun_table, air, h, cos_sun)
        hc = wp.max(h, 0.0)
        ray_d = wp.exp(-hc / air.h_rayleigh)
        mie = mie_density(hc, air) * aer
        ozone = wp.max(1.0 - wp.abs(hc - 25000.0) / 15000.0, 0.0)
        ext0 = ray_d * air.rayleigh + ozone * air.ozone
        ext = ext0 + mie * air.ext
        sigma = ext - mie * air.sca * g
        step = wp.vec3(wp.exp(-sigma[0] * ds), wp.exp(-sigma[1] * ds), wp.exp(-sigma[2] * ds))
        straight = wp.cw_mul(straight, wp.vec3(wp.exp(-ext[0] * ds), wp.exp(-ext[1] * ds),
                                               wp.exp(-ext[2] * ds)))  # fmt: skip
        step0 = wp.vec3(wp.exp(-ext0[0] * ds), wp.exp(-ext0[1] * ds), wp.exp(-ext0[2] * ds))
        mid = wp.cw_mul(trans, wp.vec3(wp.sqrt(step[0]), wp.sqrt(step[1]), wp.sqrt(step[2])))
        mid0 = wp.cw_mul(trans0, wp.vec3(wp.sqrt(step0[0]), wp.sqrt(step0[1]),
                                         wp.sqrt(step0[2])))  # fmt: skip
        lit = wp.cw_mul(mid, sunlight) * ds
        l_ray = l_ray + wp.cw_mul(ray_d * air.rayleigh, lit)
        l_mie = l_mie + wp.cw_mul(mie * air.sca, lit)
        lit0 = wp.cw_mul(mid0, sunlight) * ds
        l_ray0 = l_ray0 + wp.cw_mul(ray_d * air.rayleigh, lit0)
        l_mie0 = l_mie0 + wp.cw_mul(mie * air.sca, lit0)
        if air.multiple != 0:
            psi = lut_read(air.ms_lut, air, h, cos_sun)
            psi_g = lut_read(air.ms_lut_ground, air, h, cos_sun)
            ms_sca = wp.cw_mul(ray_d * air.rayleigh + mie * air.sca * (1.0 - g), mid) * ds
            l_ms = l_ms + wp.cw_mul(ms_sca, psi)
            l_msg = l_msg + wp.cw_mul(ms_sca, psi_g)
            ms_sca0 = wp.cw_mul(ray_d * air.rayleigh, mid0) * ds
            l_ms0 = l_ms0 + wp.cw_mul(ms_sca0, psi)
            l_msg0 = l_msg0 + wp.cw_mul(ms_sca0, psi_g)
        trans = wp.cw_mul(trans, step)
        trans0 = wp.cw_mul(trans0, step0)
    out[base] = l_ray
    out[base + 1] = l_mie
    out[base + 2] = l_ms
    out[base + 3] = l_msg
    out[base + 4] = trans
    out[base + 5] = straight
    out[base + 6] = l_ray0
    out[base + 7] = l_ms0
    out[base + 8] = l_msg0
    out[base + 9] = trans0
    out[base + 10] = l_mie0


@wp.func
def tab_bilinear(tab: wp.array(dtype=wp.vec3), a: int, row: int, w00: float, w01: float,
                 w10: float, w11: float):  # fmt: skip
    """A part of a table's bilinear read (its four nodes from `a`, a row `row` apart)."""
    return (tab[a] * w00 + tab[a + AIR_PARTS] * w01 + tab[a + row] * w10
            + tab[a + row + AIR_PARTS] * w11)  # fmt: skip


@wp.func
def pow3(x: wp.vec3, k: float):
    return wp.vec3(wp.pow(wp.max(x[0], 1.0e-30), k), wp.pow(wp.max(x[1], 1.0e-30), k),
                   wp.pow(wp.max(x[2], 1.0e-30), k))  # fmt: skip


@wp.func
def decay_ratio(x0: float, x1: float):
    """x1 / x0 in [0, 1], 1 where x0 is 0: the share of a light the aerosol leaves."""
    if x0 <= 0.0:
        return 1.0
    return wp.clamp(x1 / x0, 0.0, 1.0)


@wp.func
def even_ratio(rho: float, k: float):
    """The share at k of a light spread evenly in the aerosol's optical depth tau over [0, t], t
    the one where its share at k = 1, phi(t) = (1 - exp(-t)) / t, is rho; the share at k:
    phi(k t). t starts at 1 / rho - rho (the root of 1 / rho = t / 2 + sqrt(1 + t^2 / 4), which
    has phi's limits at small and large t: within 6 % in the share at k, and 2e-4 for rho
    above 0.99) and takes one Halley step below 0.99: in float32 within 1.5e-5 of the share at
    k (0.1 to 10) for rho below 0.9 and 2e-4 above (measured against float64)."""
    r = wp.clamp(rho, 1.0e-6, 1.0)
    if r > 0.9999:
        return 1.0 - k * (1.0 - r)
    t = 1.0 / r - r
    if r < 0.99:
        e = wp.exp(-t)
        phi = (1.0 - e) / t
        d1 = (e - phi) / t  # phi'
        d2 = (-e - 2.0 * d1) / t  # phi''
        f = phi - r
        t = wp.max(t - 2.0 * f * d1 / (2.0 * d1 * d1 - f * d2), 1.0e-6)
    return (1.0 - wp.exp(-k * t)) / (k * t)


@wp.func
def ends_ratio(rho: float, ta: float, u1: float, uk: float, tk: float):
    """The share at k of a light spread evenly in the aerosol's optical depth over the whole
    ray (0 to x = -log ta) plus a part from its start (if rho is above the even spread's share)
    or from its end (below): the parts that give rho at k = 1. u1 = (1 - ta) / x and uk =
    (1 - tk) / (k x), the even spread's shares at 1 and k, tk = exp(-k x) (spread_pair)."""
    if rho >= u1:
        c = (rho - u1) / wp.max(1.0 - u1, 1.0e-12)
        return c + (1.0 - c) * uk
    c = wp.clamp((u1 - rho) / wp.max(u1 - ta, 1.0e-12), 0.0, 1.0)
    return c * tk + (1.0 - c) * uk


@wp.func
def spread_pair(rho_r: float, rho_m: float, ta: float, k: float):
    """For one channel, the shares at k of the Rayleigh light and of the aerosol's that the
    aerosol times k leaves, from their shares at k = 1 (rho_r, and rho_m the aerosol's light
    over that without its own dimming) and the aerosol's transmittance ta over the ray: each
    the geometric mean of two spreads of the light in the aerosol's optical depth that give its
    rho, a narrow one (even_ratio) and a wide one (ends_ratio). Both are exact at k = 0 and 1;
    they err on opposite sides, and their mean is within 0.5 % of the light of a ray at k = 2
    and 2 % at k = 4 up to the limb (measured on the march; docs/model.md). Returns (the
    Rayleigh's share, k times the aerosol's over rho_m, ta^k); the terms of ta computed once."""
    x = -wp.log(wp.clamp(ta, 1.0e-30, 1.0))
    tk = wp.exp(-k * x)
    end_r = float(0.0)
    end_m = float(0.0)
    if x < 1.0e-4:
        end_r = wp.pow(wp.max(rho_r, 1.0e-30), k)
        end_m = wp.pow(wp.max(rho_m, 1.0e-30), k)
    else:
        u1 = (1.0 - ta) / x  # the even spread's share at k = 1
        uk = (1.0 - tk) / (k * x)
        end_r = ends_ratio(rho_r, ta, u1, uk, tk)
        end_m = ends_ratio(rho_m, ta, u1, uk, tk)
    share_r = wp.sqrt(end_r * even_ratio(rho_r, k))
    share_m = wp.sqrt(end_m * even_ratio(rho_m, k))
    return wp.vec3(share_r, k * share_m / wp.max(rho_m, 1.0e-30), tk)


@wp.func
def aerosol_parts(l_ray: wp.vec3, l_mie: wp.vec3, l_ms: wp.vec3, l_msg: wp.vec3,
                  trans: wp.vec3, straight: wp.vec3, l_ray0: wp.vec3, l_ms0: wp.vec3,
                  l_msg0: wp.vec3, trans0: wp.vec3, l_mie0: wp.vec3, k_map: float):  # fmt: skip
    """The parts of air_march_parts for the aerosol times k from those of the profile and of no
    aerosol (the sunlight's tables are the profile's either way: only the aerosol's own
    scattering and the transmittance on the way out change). The transmittances: exact (their
    optical depths linear in k). The Rayleigh light: x0 times its share at k (spread_pair),
    from rho = x1 / x0 and ta the aerosol's transmittance over the ray. The aerosol's: k m0
    times its share at k from x1 / m0, m0 its light without its own dimming. The multiple
    scattering: its Rayleigh share (x0 rho at the profile's) as the Rayleigh light, the rest as
    the aerosol's. k at least 1e-4 (a map's zero)."""
    k = wp.max(k_map, 1.0e-4)
    ta = wp.cw_div(trans, wp.max(trans0, wp.vec3(1.0e-30)))
    straight_k = wp.cw_mul(trans0, pow3(wp.cw_div(straight, wp.max(trans0, wp.vec3(1.0e-30))),
                                        k))  # fmt: skip
    lit = (wp.abs(l_ray0[0]) + wp.abs(l_ray0[1]) + wp.abs(l_ray0[2]) + wp.abs(l_mie0[0])
           + wp.abs(l_mie0[1]) + wp.abs(l_mie0[2]) + wp.abs(l_ms[0]) + wp.abs(l_ms[1])
           + wp.abs(l_ms[2]) + wp.abs(l_msg[0]) + wp.abs(l_msg[1]) + wp.abs(l_msg[2])
           + wp.abs(l_ms0[0]) + wp.abs(l_ms0[1]) + wp.abs(l_ms0[2]) + wp.abs(l_msg0[0])
           + wp.abs(l_msg0[1]) + wp.abs(l_msg0[2]))  # fmt: skip
    if lit == 0.0:  # no sunlight on the ray (the night): the transmittances alone
        return (wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0),
                wp.cw_mul(trans0, pow3(ta, k)), straight_k)  # fmt: skip
    rho_m = wp.vec3(decay_ratio(l_mie0[0], l_mie[0]), decay_ratio(l_mie0[1], l_mie[1]),
                    decay_ratio(l_mie0[2], l_mie[2]))  # fmt: skip
    rho = wp.vec3(decay_ratio(l_ray0[0], l_ray[0]), decay_ratio(l_ray0[1], l_ray[1]),
                  decay_ratio(l_ray0[2], l_ray[2]))  # fmt: skip
    s0 = spread_pair(rho[0], rho_m[0], ta[0], k)
    s1 = spread_pair(rho[1], rho_m[1], ta[1], k)
    s2 = spread_pair(rho[2], rho_m[2], ta[2], k)
    rho_k = wp.vec3(s0[0], s1[0], s2[0])
    f = wp.vec3(s0[1], s1[1], s2[1])
    ray_k = wp.cw_mul(l_ray0, rho_k)
    mie_k = wp.cw_mul(l_mie, f)
    ms_k = wp.cw_mul(l_ms0, rho_k) + wp.cw_mul(l_ms - wp.cw_mul(l_ms0, rho), f)
    msg_k = wp.cw_mul(l_msg0, rho_k) + wp.cw_mul(l_msg - wp.cw_mul(l_msg0, rho), f)
    trans_k = wp.cw_mul(trans0, wp.vec3(s0[2], s1[2], s2[2]))
    return ray_k, mie_k, ms_k, msg_k, trans_k, straight_k


@wp.struct
class AirRay:
    """What a ray's reads of the air table share, whatever their end (air_ray)."""

    on: int  # (0: no air on the ray)
    node: int  # its cell's first node, in an end's part of the table
    w: wp.vec4  # the weights of the cell's four nodes
    aer: float  # the aerosol over the profile's
    p_r: float  # the phase functions, Rayleigh's and the aerosol's
    p_m: wp.vec3


@wp.func
def air_ray(lt: Light, air: Air, ray: wp.vec3d, origin: wp.vec3d, aer: wp.vec2):
    """A ray's AirRay in a light, with the aerosol times `aer` (aerosol_at)."""
    out = AirRay()
    out.on = 0
    if lt.has_tab == 0:
        return out
    u, b, p2 = ray_u(ray, origin)
    top = R64 + air.top64
    if b >= wp.float64(0.0) or p2 >= top * top:
        return out
    out.on = 1
    fu = axis_index(lt.axis, wp.float32(u))
    phi = wp.atan2(wp.abs(wp.float32(wp.dot(ray, lt.e2))), wp.float32(wp.dot(ray, lt.e1)))
    fp = wp.clamp((phi - lt.phi_lo) / wp.max(lt.phi_hi - lt.phi_lo, 1.0e-6)
                  * float(lt.n_phi - 1), 0.0, float(lt.n_phi - 1))  # fmt: skip
    i0 = wp.min(int(wp.floor(fu)), lt.axis.n - 2)
    j0 = wp.min(int(wp.floor(fp)), lt.n_phi - 2)
    wu = fu - float(i0)
    wf = fp - float(j0)
    out.node = i0 * lt.n_phi + j0
    out.w = wp.vec4((1.0 - wu) * (1.0 - wf), (1.0 - wu) * wf, wu * (1.0 - wf), wu * wf)
    out.aer = aer[0]
    mu = wp.float32(wp.dot(ray, lt.sun))
    out.p_r = 3.0 / (16.0 * PI) * (1.0 + mu * mu)
    out.p_m = mie_phase(air, mu, aer[1])
    return out


@wp.func
def air_read(lt: Light, air: Air, ar: AirRay, end_kind: int, albedo: wp.vec3):
    """air_march from the light's table (`end_kind`: 0 the ground, 1 space, 2 the clouds'
    shell, 3 the veil): the in-scattered light, the transmittance and the beam's."""
    if ar.on == 0:
        return wp.vec3(0.0), wp.vec3(1.0), wp.vec3(1.0)
    w00 = ar.w[0]
    w01 = ar.w[1]
    w10 = ar.w[2]
    w11 = ar.w[3]
    base = (end_kind * lt.axis.n * lt.n_phi + ar.node) * AIR_PARTS
    row = lt.n_phi * AIR_PARTS
    l_ray = tab_bilinear(lt.tab, base, row, w00, w01, w10, w11)
    l_mie = tab_bilinear(lt.tab, base + 1, row, w00, w01, w10, w11)
    l_ms = tab_bilinear(lt.tab, base + 2, row, w00, w01, w10, w11)
    l_msg = tab_bilinear(lt.tab, base + 3, row, w00, w01, w10, w11)
    trans = tab_bilinear(lt.tab, base + 4, row, w00, w01, w10, w11)
    straight = tab_bilinear(lt.tab, base + 5, row, w00, w01, w10, w11)
    if ar.aer != 1.0:
        l_ray0 = tab_bilinear(lt.tab, base + 6, row, w00, w01, w10, w11)
        l_ms0 = tab_bilinear(lt.tab, base + 7, row, w00, w01, w10, w11)
        l_msg0 = tab_bilinear(lt.tab, base + 8, row, w00, w01, w10, w11)
        trans0 = tab_bilinear(lt.tab, base + 9, row, w00, w01, w10, w11)
        l_mie0 = tab_bilinear(lt.tab, base + 10, row, w00, w01, w10, w11)
        l_ray, l_mie, l_ms, l_msg, trans, straight = aerosol_parts(
            l_ray, l_mie, l_ms, l_msg, trans, straight, l_ray0, l_ms0, l_msg0, trans0, l_mie0,
            ar.aer)
    light = (l_ray * ar.p_r + wp.cw_mul(l_mie, ar.p_m) + l_ms
             + wp.cw_mul(albedo - wp.vec3(air.ms_albedo), l_msg))  # fmt: skip
    return light, trans, straight


@wp.func
def glow_read(lt: Light, air: Air, ray: wp.vec3d, origin: wp.vec3d, end: wp.float64,
              to_ground: int):  # fmt: skip
    """The airglow's layers of the light (shade's) from its table, 0 for a ray away from the
    Earth (the layers are below the camera) or the exact airglow if not."""
    u64, b, p2 = ray_u(ray, origin)
    if b >= wp.float64(0.0):
        if lt.glow_away == 0:
            return wp.vec3(0.0)
        glow = airglow(air, origin, ray, end, lt.glow0, lt.glow_h0, lt.glow_w0)
        if lt.n_glow > 1:
            glow = glow + airglow(air, origin, ray, end, lt.glow1, lt.glow_h1, lt.glow_w1)
        return glow
    ax = lt.glow_axis
    f = axis_index(ax, wp.float32(u64))
    i0 = wp.min(int(wp.floor(f)), ax.n - 2)
    w = f - float(i0)
    end_kind = 1 - to_ground
    a = (0 * 2 + end_kind) * ax.n + i0
    glow = wp.cw_mul(lt.glow_tab[a] * (1.0 - w) + lt.glow_tab[a + 1] * w, lt.glow0)
    if lt.n_glow > 1:
        a1 = (1 * 2 + end_kind) * ax.n + i0
        glow = glow + wp.cw_mul(lt.glow_tab[a1] * (1.0 - w) + lt.glow_tab[a1 + 1] * w, lt.glow1)
    return glow


# --- the surface ------------------------------------------------------------------------------


@wp.func
def glint(ray: wp.vec3, normal: wp.vec3, sun: wp.vec3, w_in: float):
    """Atmosphere.glint: Cox and Munk with the Schlick Fresnel reflectance (the 10 m wind
    `w_in` taken to their 12.5 m, x 1.03: atmosphere.COX_MUNK_WIND)."""
    view = -ray
    half = wp.normalize(view + sun)
    cos_beta = wp.clamp(wp.dot(half, normal), 1.0e-3, 1.0)
    cb2 = cos_beta * cos_beta
    tan2 = (1.0 - cb2) / cb2
    s2 = 0.003 + 0.00512 * 1.03 * w_in
    slope = wp.exp(-tan2 / s2) / (PI * s2)
    cos_w = wp.clamp(wp.dot(half, sun), 0.0, 1.0)
    f = 1.0 - cos_w
    fresnel = 0.02 + 0.98 * (f * f * f * f * f)
    mu_v = wp.clamp(wp.dot(view, normal), 1.0e-3, 1.0)
    return fresnel * slope / (4.0 * mu_v * (cb2 * cb2))  # no cut at mu_s = 0 (Atmosphere.glint)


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
def brdf_shape(mu_s_in: float, mu_v_in: float, cos_xi_in: float, v: float, g: float):
    """brdf.shape: 1 + v K_vol + g K_geo (RossThick, LiSparse-R with h/b = 2, b/r = 1), the
    zenith angles held at 80 deg at most (the azimuth kept)."""
    mu_s = wp.min(mu_s_in, 1.0)
    mu_v = wp.min(mu_v_in, 1.0)
    across = wp.sqrt(wp.max(1.0 - mu_s * mu_s, 0.0)) * wp.sqrt(wp.max(1.0 - mu_v * mu_v, 0.0))
    cos_phi = float(1.0)
    if across > 1.0e-6:
        cos_phi = wp.clamp((cos_xi_in - mu_s * mu_v) / across, -1.0, 1.0)
    mu_s = wp.max(mu_s, COS_80)
    mu_v = wp.max(mu_v, COS_80)
    sin_s = wp.sqrt(wp.max(1.0 - mu_s * mu_s, 0.0))
    sin_v = wp.sqrt(wp.max(1.0 - mu_v * mu_v, 0.0))
    cos_xi = wp.clamp(mu_s * mu_v + sin_s * sin_v * cos_phi, -1.0, 1.0)
    xi = wp.acos(cos_xi)
    k_vol = ((PI / 2.0 - xi) * cos_xi + wp.sin(xi)) / (mu_s + mu_v) - PI / 4.0
    tan_s = sin_s / mu_s
    tan_v = sin_v / mu_v
    d2 = wp.max(tan_s * tan_s + tan_v * tan_v - 2.0 * tan_s * tan_v * cos_phi, 0.0)
    sec = 1.0 / mu_s + 1.0 / mu_v
    tt = tan_s * tan_v
    cos_t = wp.clamp(2.0 * wp.sqrt(d2 + tt * tt * (1.0 - cos_phi * cos_phi)) / sec, -1.0, 1.0)
    t = wp.acos(cos_t)
    overlap = (t - wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0)) * cos_t) * sec / PI
    k_geo = overlap - sec + 0.5 * (1.0 + cos_xi) / (mu_s * mu_v)
    return 1.0 + v * k_vol + g * k_geo


@wp.func
def brdf_factor(mu_s: float, mu_v: float, cos_xi: float, mu_noon: float, v: float, g: float):
    """brdf.factor: F(geometry) / F(nadir, the Sun at noon of cosine mu_noon)."""
    return brdf_shape(mu_s, mu_v, cos_xi, v, g) / brdf_shape(mu_noon, 1.0, mu_noon, v, g)


@wp.func
def albedo_shares(air: Air, albedo: wp.vec3):
    """Atmosphere.shares: open water and ice from an albedo with no map of them."""
    water = float(0.0)
    if albedo[0] < air.water_red and albedo[2] > air.water_ratio * albedo[0]:
        water = 1.0
    darkest = wp.min(albedo[0], wp.min(albedo[1], albedo[2]))
    ice = wp.clamp((darkest - air.ice_lo) / (air.ice_hi - air.ice_lo), 0.0, 1.0)
    return wp.vec2(water, (1.0 - water) * ice)


@wp.func
def surface_radiance_at(geo: Geo, lt: Light, air: Air, surf: Surface, pt: Patch, ray: wp.vec3d,
                        d: wp.float64, point: wp.vec3d, normal: wp.vec3, lat: float, lon: float,
                        footprint: float):  # fmt: skip
    """ground_albedo + Atmosphere.surface using precomputed ground (lat, lon, footprint): the
    diffuse light and the sun glint apart (Atmosphere.surface's `split`)."""
    sunlit = light_transmittance(air, point, lt.sun)
    if sunlit[0] == 0.0 and sunlit[1] == 0.0 and sunlit[2] == 0.0:
        return wp.vec3(0.0), wp.vec3(0.0)  # (the light below the table's lowest angle: no reads)
    albedo = prefiltered(surf.ground, lat, lon, footprint) * surf.ground.scale
    sun = wp.vec3(lt.sun)
    cosine = wp.max(wp.dot(normal, sun), 0.0)
    albedo = wp.max(albedo - air.path, 0.1 * albedo)
    share = wp.vec2(0.0)
    have = int(0)
    if surf.has_fractions != 0:
        fr = prefiltered(surf.fractions, lat, lon, footprint)
        share = wp.vec2(fr[0], fr[1])
        have = 1
    lit_cos = cosine
    if pt.on != 0 and (pt.has_clear != 0 or pt.has_terrain != 0 or pt.has_fractions != 0):
        inside, lat_p, lon_p = patch_coords(pt, lat, lon)
        w = patch_weight(pt, inside, lat, lon, wp.float32(d) / wp.float32(geo.k00))
        if pt.has_clear != 0:
            clear = wp.vec3(grid_bilinear(pt.clear_r, lat_p, lon_p),
                            grid_bilinear(pt.clear_g, lat_p, lon_p),
                            grid_bilinear(pt.clear_b, lat_p, lon_p))  # fmt: skip
            if have == 0 and pt.has_fractions != 0:
                share = albedo_shares(air, albedo)  # the global layer's
                have = 1
            albedo = albedo + w * (clear - albedo)
        if pt.has_fractions != 0:
            if have == 0:
                share = albedo_shares(air, albedo)
                have = 1
            mine = wp.vec2(grid_bilinear(pt.frac_w, lat_p, lon_p),
                           grid_bilinear(pt.frac_i, lat_p, lon_p))  # fmt: skip
            share = share + w * (mine - share)
        if pt.has_terrain != 0:
            ge = grid_bilinear(pt.terrain_e, lat_p, lon_p)
            gn = grid_bilinear(pt.terrain_n, lat_p, lon_p)
            n = slope_normal(normal, geo.axis32, ge, gn)
            slope_cos = wp.max(wp.dot(n, sun), 0.0)
            shaded = (1.0 - air.terrain_sky) * slope_cos + air.terrain_sky * cosine
            lit_cos = cosine + w * (shaded - cosine)
    if have == 0:
        share = albedo_shares(air, albedo)
    lit = wp.cw_mul(lt.k_rgb, albedo) * lit_cos
    land = wp.clamp(1.0 - share[0] - share[1], 0.0, 1.0)
    if surf.brdf != 0 and land > 0.0:
        view = -wp.vec3(ray)
        f = brdf_factor(cosine, wp.dot(normal, view), wp.dot(view, sun),
                        wp.cos(lat - surf.brdf_decl), air.brdf_v, air.brdf_g)  # fmt: skip
        f = wp.min(f, air.brdf_max)
        lit = lit * (1.0 + land * (f - 1.0))
    speed = air.wind
    if surf.has_wind != 0:
        speed = wp.max(grid_bilinear(surf.wind, lat, lon), 0.5)
    spec = wp.vec3(0.0)
    if share[0] > 0.0:
        gl = glint(wp.vec3(ray), normal, sun, speed)
        spec = (gl * PI * share[0]) * lt.k_rgb
    return wp.cw_mul(lit, sunlit), wp.cw_mul(spec, sunlit)


@wp.func
def lat_lon(fixed: wp.vec3, k: float):
    """Geodetic latitude and longitude (rad) of an Earth-fixed point:
    geodetic(asin(z/r), k) == atan2(k * z, sqrt(x^2 + y^2))."""
    rho_xy = wp.sqrt(fixed[0] * fixed[0] + fixed[1] * fixed[1])
    lat = wp.clamp(wp.atan2(k * fixed[2], rho_xy), -PI / 2.0, PI / 2.0)
    return lat, wp.atan2(fixed[1], fixed[0])


@wp.func
def aerosol_at(geo: Geo, air: Air, surf: Surface, ray: wp.vec3d, ground: bool, lat: float,
               lon: float):  # fmt: skip
    """clouds.aerosol_scale: the day's aerosol optical depth over the profile's where the ray
    meets the ground (its lat, lon) or at its closest approach if it misses (1 without it), and
    the share of continental species there (0 without it)."""
    if surf.has_aod == 0:
        return wp.vec2(1.0, 0.0)
    la = float(lat)
    lo = float(lon)
    if not ground:
        t = wp.max(-wp.dot(ray, geo.origin), wp.float64(0.0))
        la, lo = lat_lon(wp.vec3(geo.turn @ (geo.origin + t * ray)), geo.stretch)
    share = float(0.0)
    if surf.has_aod_c != 0:
        share = grid_bilinear(surf.aod_c, la, lo)
    return wp.vec2(grid_bilinear(surf.aod, la, lo) * air.tau_inv, share)


@wp.func
def veil_shadow(geo: Geo, lt: Light, air: Air, pt: Patch, point: wp.vec3d, normal: wp.vec3,
                d: wp.float64):  # fmt: skip
    """The sunlight's transmission through the cirrus veil to the ground point of a ray, `d`
    along it (clouds.radiance's veil_shadow)."""
    sun = wp.normalize(wp.vec3(lt.sun))
    mu0 = wp.max(wp.dot(normal, sun), 0.05)
    q = wp.vec3(point) + (wp.float32(air.veil_height) / mu0) * sun
    lat, lon = lat_lon(geo.turn32 @ q, geo.stretch)
    inside, lat_p, lon_p = patch_coords(pt, lat, lon)
    w = patch_weight(pt, inside, lat, lon, wp.float32(d) / wp.float32(geo.k00))
    if w == 0.0:
        return 1.0
    x = air.cirrus_1g * w * grid_bilinear(pt.veil, lat_p, lon_p) / mu0
    return 1.0 - x / (1.0 + x)


@wp.func
def veil(geo: Geo, lt: Light, air: Air, pt: Patch, ray: wp.vec3d, final: wp.vec3,
         albedo: wp.vec3, ar: AirRay, aer: wp.vec2):  # fmt: skip
    """clouds.radiance's veil: the cirrus veil over everything at its height
    (L = Lin_above + T_above [L_below + r max(L_veil - L_below, 0)])."""
    origin = geo.origin
    radius = R64 + air.veil_height
    b = wp.dot(ray, origin)
    disc = b * b - (wp.dot(origin, origin) - radius * radius)
    d = -b - root64(disc)
    if disc <= wp.float64(0.0) or d <= wp.float64(0.0):
        return final
    point = origin + d * ray
    lat, lon = lat_lon(wp.vec3(geo.turn @ point), geo.stretch)
    inside, lat_p, lon_p = patch_coords(pt, lat, lon)
    w = patch_weight(pt, inside, lat, lon, wp.float32(d) / wp.float32(geo.k00))
    if w == 0.0:
        return final
    tau = w * grid_bilinear(pt.veil, lat_p, lon_p)
    normal = wp.normalize(wp.vec3(point))
    mu0 = wp.max(wp.dot(normal, wp.normalize(wp.vec3(lt.sun))), 0.0)
    muv = wp.max(wp.abs(wp.dot(wp.vec3(ray), normal)), 0.05)
    x = air.cirrus_1g * tau * 0.5 * (1.0 / wp.max(mu0, 0.05) + 1.0 / muv)
    refl = x / (1.0 + x)
    if not (refl > 1.0e-3):
        return final
    light = wp.cw_mul(lt.k_rgb, mu0 * light_transmittance(air, point, lt.sun))
    lin = wp.vec3(0.0)
    t_above = wp.vec3(1.0)
    s_above = wp.vec3(1.0)
    if lt.has_tab != 0:
        lin, t_above, s_above = air_read(lt, air, ar, 3, albedo)
    else:
        lin, t_above, s_above = air_march(air, ray, origin, lt.sun, d, albedo, aer)
    out = wp.vec3(0.0)
    for c in range(3):  # (L_below = (final - above) / T_above, T_above at least 1e-3)
        above = lin[c] * PI * lt.k_rgb[c]
        below = (final[c] - above) / wp.max(t_above[c], 1.0e-3)
        out[c] = above + t_above[c] * (below + refl * wp.max(light[c] - below, 0.0))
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
def subtexel_cover(pt: Patch, f: float, lat: float, lon: float):
    """patch.subtexel_cover: the cumulus' cover at a ground point of cloudy share f and the
    share of its column's thickness it fills (f and 1 without them)."""
    if pt.has_sub == 0 or f <= 0.0:
        return wp.vec2(f, 1.0)
    cl_lat = wp.cos(lat)
    points = wp.vec3(cl_lat * wp.cos(lon), cl_lat * wp.sin(lon), wp.sin(lat)) * R
    n = float(0.0)
    norm_w = float(0.0)
    weight = float(1.0)
    for i in range(3):
        n = n + value_noise(points, pt.sub_scales[i], pt.sub_seed + i) * weight
        norm_w = norm_w + weight
        weight = weight * 0.5
    n = n / norm_w
    last = pt.sub_table.shape[0] - 1
    x = wp.clamp(f, 0.0, 1.0) * float(last)
    i0 = wp.min(int(wp.floor(x)), last - 1)
    a = x - float(i0)
    above = n - (pt.sub_table[i0] * (1.0 - a) + pt.sub_table[i0 + 1] * a)
    cover = wp.clamp(above / pt.sub_width + 0.5, 0.0, 1.0)
    q = float(1.0)
    if pt.sub_dome > 0.0 and f < 1.0:
        q = wp.sqrt(wp.clamp(above / pt.sub_dome, SUB_DOME_MIN * SUB_DOME_MIN, 1.0))
    return wp.vec2(cover, q)


@wp.func
def patch_share(pt: Patch, lat: float, lon: float, footprint: float):
    """The patch's weight at a point seen with a ground footprint (0 without a patch) and the
    point's coordinates in the patch."""
    w = float(0.0)
    lat_p = float(0.0)
    lon_p = float(0.0)
    if pt.on != 0:
        inside, la, lo = patch_coords(pt, lat, lon)
        w = patch_weight(pt, inside, lat, lon, footprint)
        lat_p = la
        lon_p = lo
    return w, lat_p, lon_p


@wp.func
def medium(cl: Clouds, pt: Patch, fixed: wp.vec3, z: float, k: float, footprint: float):
    """clouds._medium: at an Earth-fixed point of height z seen with a ground footprint, the
    extinction sigma, the optical depth above, the column's optical depth, the source point on
    the sphere, the relative height h, the coverage factor s and the column's thickness (the
    patch's real clouds blended in by its weight)."""
    lat, lon = lat_lon(fixed, k)
    w, lat_p, lon_p = patch_share(pt, lat, lon, footprint)
    return medium_at(cl, pt, lat, lon, w, lat_p, lon_p, z)


@wp.func
def step_empty(cl: Clouds, pt: Patch, lat: float, lon: float, w: float, lat_p: float,
               lon_p: float, z: float, dsi: float, down: float):  # fmt: skip
    """Whether the march's step [d - dsi, d] at a point (as medium_at's arguments; `down` the
    ray's downward cosine there) surely has no optical depth (march_step's tau_seg exactly 0):
    its relative height and the step's start both on one side of the layer [0, 1], or no
    coverage. Cheap bounds only (no noise, no optical depth read): False when unsure."""
    if w == 1.0:  # the patch alone: march_step's own h and h_start, bit for bit
        thick_p = grid_bilinear(pt.thick, lat_p, lon_p) * cl.height_scale
        top_p = grid_bilinear(pt.top, lat_p, lon_p) * cl.height_scale
        if not (thick_p > 0.0):
            return False
        h = (z - (top_p - thick_p)) / thick_p
        h_start = h + dsi * down / thick_p
        if (h < 0.0 and h_start < 0.0) or (h > 1.0 and h_start > 1.0):
            return True
        return grid_bilinear(pt.cover, lat_p, lon_p) <= 0.0
    # the global layer: its noise n in [-1, 1] moves the coverage by at most the amplitude and
    # h by at most 0.1 (bounds with a margin for rounding)
    cover = grid_bilinear(cl.coverage, lat, lon)
    no_cover = cover * (1.0 + wp.max(cl.amplitude, 0.0)) < cl.edge * 0.9999
    if w != 0.0:  # blended: no coverage in either
        return no_cover and grid_bilinear(pt.cover, lat_p, lon_p) <= 0.0
    if no_cover:
        return True
    thick = grid_bilinear(cl.thick, lat, lon) * cl.height_scale
    if not (thick > 0.0):
        return False
    top = grid_bilinear(cl.top, lat, lon) * cl.height_scale
    h0 = (z - (top - thick)) / thick
    hs0 = h0 + dsi * down / thick
    slack = float(1.0e-3)
    if cl.amplitude > 0.0:
        slack = 0.1 + 1.0e-3
    return (h0 < -slack and hs0 < -slack) or (h0 > 1.0 + slack and hs0 > 1.0 + slack)


@wp.func
def medium_at(cl: Clouds, pt: Patch, lat: float, lon: float, w: float, lat_p: float,
              lon_p: float, z: float):  # fmt: skip
    """medium at a point given by its latitude and longitude and the patch's share there
    (patch_share). Reads packed pt.clouds4 (1 bilinear read instead of 4) and only computes
    trig for value_noise when global noise is actually evaluated."""
    s_p = float(0.0)
    tau_p = float(0.0)
    thick_p = float(1.0)
    h_p = float(0.0)
    if w != 0.0:
        c4 = grid_bilinear4(pt.clouds4, lat_p, lon_p)
        sq = subtexel_cover(pt, c4[0], lat, lon)
        s_p = sq[0]
        tau_p = c4[1]
        top_p = c4[2] * cl.height_scale
        thick_p = c4[3] * cl.height_scale
        base_p = top_p - thick_p
        thick_p = thick_p * sq[1]  # a dome on the column's base, its optical depth kept
        h_p = (z - base_p) / thick_p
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
            cl_lat = wp.cos(lat)
            unit = wp.vec3(cl_lat * wp.cos(lon), cl_lat * wp.sin(lon), wp.sin(lat))
            points = unit * (R + z)
            norm_w = float(0.0)
            weight = float(1.0)
            for i in range(cl.n_scales):
                n = n + value_noise(points, cl.scales[i], cl.seed + i) * weight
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
    return sigma, tau_above, tau, h, s, thick


@wp.func
def root64(x: wp.float64):
    """The square root to ~1e-14: the single precision's and a Newton step (0 below 0)."""
    if x <= wp.float64(0.0):
        return wp.float64(0.0)
    inv = wp.float64(1.0 / wp.sqrt(wp.float32(x)))
    y = x * inv
    return y + wp.float64(0.5) * inv * (x - y * y)


@wp.func
def path_across(geo: Geo, ray: wp.vec3d, start: wp.float64, stop: wp.float64):
    """The length across the ground (m) of a ray's span, by its slope at the middle."""
    p = wp.vec3(geo.origin + wp.float64(0.5) * (start + stop) * ray)
    down = wp.dot(wp.vec3(ray), p) / wp.length(p)
    return wp.float32(stop - start) * wp.sqrt(wp.max(1.0 - down * down, 0.0))


@wp.func
def occupied(geo: Geo, cl: Clouds, pt: Patch, ray: wp.vec3d, start: wp.float64,
             stop: wp.float64):  # fmt: skip
    """clouds._occupied_loop: whether the ray can meet a cloud (the dilated coverage at
    `skip_samples` points of its path passes the edge or a point is in the patch, or its
    path is long). With the patch's `cover_max` (has_max), a ray in the patch's share also
    needs some cloud in it near a sample (the nearest point of the box): without, its march
    has no optical depth at any step (the map bounds every step's reads), and is skipped."""
    if stop - start > cl.skip_max_path:
        return True
    n = cl.skip_samples
    share = bool(False)
    cloud = bool(pt.has_max == 0)
    for j in range(n):
        d = start + cl.occ_c[j] * (stop - start)
        lat, lon = lat_lon(geo.turn32 @ wp.vec3(geo.origin + d * ray), geo.stretch)
        if grid_bilinear(cl.coverage_max, lat, lon) * (1.0 + cl.amplitude) > cl.edge:
            return True
        if pt.on != 0:  # where the patch has a share (not its box)
            inside, lat_p, lon_p = patch_coords(pt, lat, lon)
            if not share:
                share = patch_weight(pt, inside, lat, lon, 0.0) > 0.0
            if not cloud:
                lat_c, lon_c = patch_clamped(pt, lat, lon)
                cloud = grid_bilinear(pt.cover_max, lat_c, lon_c) > 0.0
            if share and cloud:
                return True
    return False


@wp.func
def patch_clamped(pt: Patch, lat: float, lon: float):
    """patch_coords of the point of the patch's box nearest to a point (per coordinate)."""
    dlon = remainder(lon - pt.lon0, 2.0 * PI)
    if dlon > pt.span:
        if dlon - pt.span < 2.0 * PI - dlon:
            dlon = pt.span
        else:
            dlon = 0.0
    lat_b = wp.clamp(lat, pt.lat0, pt.lat1)
    return (lat_b - pt.mid) * pt.scale, (dlon / pt.span - 0.5) * (2.0 * PI)


@wp.func
def patch_away(pt: Patch, lat: float, lon: float):
    """How far a point is outside the patch's box (rad: the larger of its two coordinates')."""
    dlon = remainder(lon - pt.lon0, 2.0 * PI)
    east = wp.max(wp.min(dlon - pt.span, 2.0 * PI - dlon), 0.0) * wp.cos(lat)
    return wp.max(wp.max(pt.lat0 - lat, lat - pt.lat1), east)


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
                c4 = grid_bilinear4(pt.clouds4, lat_p, lon_p)
                top = wp.max(top, c4[2] + 0.1 * c4[3])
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
def cell_of(grid: wp.array2d(dtype=wp.vec2h), lat: float, lon: float):
    """The cell of an equirectangular grid that holds a point."""
    height = grid.shape[0]
    width = grid.shape[1]
    row = wp.clamp(int(wp.floor((0.5 - lat / PI) * float(height))), 0, height - 1)
    col = wrap(int(wp.floor((lon / (2.0 * PI) + 0.5) * float(width))), width)
    return grid[row, col]


@wp.func
def cloud_span(geo: Geo, cl: Clouds, pt: Patch, ray: wp.vec3d, start: wp.float64,
               stop: wp.float64):  # fmt: skip
    """The part of a ray's span between the lowest base and the highest top of the clouds near
    its path (empty without any): what `occupied` and `shell` look for, in one pass over the
    coarse maps and with the bases, since a ray leaves the clouds well above the ground. As many
    samples as keep them, across the ground, no further apart than those two's on the longest
    span they look along (`skip_max_path`): what the maps are dilated for. Where the patch fades
    into the globe the march mixes the heights of both layers, a clear one's too: there, from the
    highest of the two tops to the ground."""
    long = stop - start > cl.skip_max_path  # (sparse samples: the whole span under the tops)
    most = 2 * cl.skip_samples
    share = path_across(geo, ray, start, stop) / wp.float32(cl.skip_max_path)
    n = wp.clamp(int(wp.ceil(1.05 * share * float(most))), 1, most)
    first = geo.turn32 @ wp.vec3(geo.origin + start * ray)
    along = geo.turn32 @ wp.vec3((stop - start) * ray)
    far = wp.float32(start) / wp.float32(geo.k00)
    more = wp.float32(stop - start) / wp.float32(geo.k00)
    highest = float(0.0)
    lowest = float(1.0e9)
    for j in range(n + 1):
        t = float(j) / float(n)
        lat, lon = lat_lon(first + t * along, geo.stretch)
        w = float(0.0)
        cloudy = bool(False)
        if pt.on != 0:
            inside, lat_p, lon_p = patch_coords(pt, lat, lon)
            w = patch_weight(pt, inside, lat, lon, far + t * more)
            edge = bool(False)
            if not inside:  # (its clouds near its edge, between this sample and the next: a hard
                # one's; where it has faded before its box ends, the box tells nothing)
                if patch_away(pt, lat, lon) <= EDGE_NEAR:
                    edge = patch_weight(pt, True, lat, lon, far + t * more) > 0.0
                lat_p, lon_p = patch_clamped(pt, lat, lon)
            if w > 0.0 or edge:
                near = cell_of(pt.bounds, lat_p, lon_p)
                if float(near[1]) > 0.0:
                    cloudy = True
                    lowest = wp.min(lowest, float(near[0]))
                    highest = wp.max(highest, float(near[1]))
        if w < 1.0 and (long or grid_bilinear(cl.coverage_max, lat, lon) * (1.0 + cl.amplitude)
                        > cl.edge):  # fmt: skip
            cloudy = True
            lowest = wp.min(lowest, grid_bilinear(cl.base_min, lat, lon))
            highest = wp.max(highest, grid_bilinear(cl.top_max, lat, lon))
        if cloudy and w > 0.0 and w < 1.0:
            c4 = grid_bilinear4(pt.clouds4, lat_p, lon_p)
            top = wp.max(grid_bilinear(cl.top_max, lat, lon), c4[2] + 0.1 * c4[3])
            highest = wp.max(highest, top)
            lowest = 0.0
    if highest <= 0.0:
        if long:
            return start, stop
        return start, start
    b = wp.dot(ray, geo.origin)
    c = wp.dot(geo.origin, geo.origin) - R64 * R64
    margin = float(CLOUD_MARGIN)
    if long:  # (as the exact march's: a tower may stand between two samples)
        margin = 200.0
    up = wp.float64((highest * 1.05 + margin) * cl.height_scale)
    disc = b * b - (c - up * (wp.float64(2.0) * R64 + up))
    if disc <= wp.float64(0.0):
        if long:
            return start, stop
        return start, start
    root = root64(disc)
    begin = wp.max(start, wp.max(-b - root, wp.float64(0.0)))
    end = wp.min(stop, -b + root)
    if not long:
        up = wp.float64((lowest * 0.95 - CLOUD_MARGIN) * cl.height_scale)
        disc = b * b - (c - up * (wp.float64(2.0) * R64 + up))
        if disc > wp.float64(0.0):
            half = root64(disc)
            if -b - half > begin and -b + half >= stop:  # (and not up into them again)
                end = wp.min(end, -b - half)
    if end <= begin:
        return start, start
    return begin, end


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
                ray64: wp.vec3d, start64: wp.float64, ds: float, jit: float,
                steps: int):  # fmt: skip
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
    acc1 = wp.vec2(0.0)
    acc2 = wp.vec2(0.0)
    for i in range(steps + 1):
        if trans < cl.early_exit:
            break
        d = start + (float(i) + jit) * ds
        dsi = ds
        if i == steps:  # the tail
            d = start + float(steps) * ds
            dsi = (1.0 - jit) * ds
        off = float(0.0)
        if cl.stride > 0.0:
            if i == 0:  # (from the shell's edge)
                dsi = wp.max(jit, 1.0e-3) * ds
            off = 0.5 * dsi
            d = d - off
        light1, light2, trans, has_entered, entered, acc1, acc2 = march_step(
            geo, l1, l2, two, cl, pt, ray, origin, b, q, d, dsi, off, light1, light2, trans,
            has_entered, entered, acc1, acc2)  # fmt: skip
    return light1, light2, trans, has_entered, entered, acc1, acc2


@wp.func
def march_step(geo: Geo, l1: Light, l2: Light, two: int, cl: Clouds, pt: Patch, ray: wp.vec3,
               origin: wp.vec3, b: float, q: float, d: float, dsi: float, off: float,
               light1: wp.vec3, light2: wp.vec3, trans: float, has_entered: bool, entered: float,
               acc1: wp.vec2, acc2: wp.vec2):  # fmt: skip
    """clouds._step: the stretch [d + off - dsi, d + off] of the ray (from the medium at d: its
    end, or its middle with a stride, where the entry is found inside it too), added to the
    march's light of each source, transmittance and entry, and to the sums of each source's
    light-weighted column optical depth (acc: sum w tau_column, sum w)."""
    sun1 = wp.vec3(l1.sun)
    sun2 = wp.vec3(l2.sun)
    whole = 1.0 - cl.low / 2.0 - cl.high / 2.0
    g1 = cl.g1
    point = origin + d * ray
    radius = wp.length(point)
    z = (q + d * (2.0 * b + d)) / (radius + R)
    normal = point / radius
    footprint = d / wp.float32(geo.k00)
    down = -wp.dot(ray, normal)
    lat, lon = lat_lon(geo.turn32 @ point, geo.stretch)
    w_p, lat_p, lon_p = patch_share(pt, lat, lon, footprint)
    # Fused step_empty + medium_at: each cloud map is read AT MOST ONCE per step
    s_cov = float(0.0)
    tau = float(0.0)
    thick = float(1.0)
    h = float(0.0)
    if w_p == 1.0:
        c4 = grid_bilinear4(pt.clouds4, lat_p, lon_p)
        s_cov = c4[0]
        tau = c4[1]
        top_p = c4[2] * cl.height_scale
        thick = c4[3] * cl.height_scale
        h = (z - (top_p - thick)) / thick
        if cl.skip_empty != 0 and thick > 0.0:
            hs_p = h + (dsi - off) * down / thick
            he_p = h - off * down / thick
            if (he_p < 0.0 and hs_p < 0.0) or (he_p > 1.0 and hs_p > 1.0) or s_cov <= 0.0:
                return light1, light2, trans, has_entered, entered, acc1, acc2
        if pt.has_sub != 0:
            sq = subtexel_cover(pt, s_cov, lat, lon)
            s_cov = sq[0]
            if sq[1] != 1.0:  # a dome on the column's base
                base = top_p - thick
                thick = thick * sq[1]
                h = (z - base) / thick
    else:
        cover = grid_bilinear(cl.coverage, lat, lon)
        no_cover = cover * (1.0 + wp.max(cl.amplitude, 0.0)) < cl.edge * 0.9999
        s_p = float(0.0)
        tau_p = float(0.0)
        thick_p = float(1.0)
        h_p = float(0.0)
        if w_p != 0.0:
            c4 = grid_bilinear4(pt.clouds4, lat_p, lon_p)
            s_p = c4[0]
            tau_p = c4[1]
            top_p = c4[2] * cl.height_scale
            thick_p = c4[3] * cl.height_scale
            h_p = (z - (top_p - thick_p)) / thick_p
            if cl.skip_empty != 0 and no_cover and s_p <= 0.0:
                return light1, light2, trans, has_entered, entered, acc1, acc2
            if pt.has_sub != 0:
                sq = subtexel_cover(pt, s_p, lat, lon)
                s_p = sq[0]
                if sq[1] != 1.0:
                    base_p = top_p - thick_p
                    thick_p = thick_p * sq[1]
                    h_p = (z - base_p) / thick_p
        else:
            if cl.skip_empty != 0 and no_cover:
                return light1, light2, trans, has_entered, entered, acc1, acc2
        thick = grid_bilinear(cl.thick, lat, lon) * cl.height_scale
        top = grid_bilinear(cl.top, lat, lon) * cl.height_scale
        h0 = (z - (top - thick)) / thick
        if cl.skip_empty != 0 and w_p == 0.0 and thick > 0.0:
            hs0 = h0 + (dsi - off) * down / thick
            he0 = h0 - off * down / thick
            slack = float(1.0e-3)
            if cl.amplitude > 0.0:
                slack = 0.1 + 1.0e-3
            if (he0 < -slack and hs0 < -slack) or (he0 > 1.0 + slack and hs0 > 1.0 + slack):
                return light1, light2, trans, has_entered, entered, acc1, acc2
        tau = grid_bilinear(cl.tau, lat, lon)
        n = float(0.0)
        if cl.amplitude > 0.0 and cl.n_scales > 0:
            cl_lat = wp.cos(lat)
            unit = wp.vec3(cl_lat * wp.cos(lon), cl_lat * wp.sin(lon), wp.sin(lat))
            points = unit * (R + z)
            norm_w = float(0.0)
            weight = float(1.0)
            for i in range(cl.n_scales):
                n = n + value_noise(points, cl.scales[i], cl.seed + i) * weight
                norm_w = norm_w + weight
                weight = weight * 0.5
            n = n / norm_w
        s_cov = wp.clamp((cover * (1.0 + cl.amplitude * n) - cl.edge) / (1.0 - cl.edge), 0.0, 1.0)
        h = h0
        if cl.amplitude > 0.0:
            h = h + 0.1 * n
        if w_p != 0.0:
            s_cov = s_cov + w_p * (s_p - s_cov)
            tau = tau + w_p * (tau_p - tau)
            thick = thick + w_p * (thick_p - thick)
            h = h + w_p * (h_p - h)
    sigma = tau / (thick * whole) * profile(h, cl.low, cl.high) * s_cov
    muv = wp.clamp(wp.abs(down), 0.05, 1.0)
    h_start = h + (dsi - off) * down / thick
    column = tau * s_cov / whole
    p_h = profile_integral(h - off * down / thick, cl.low, cl.high)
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
    col = tau * s_cov  # the column's optical depth
    out_a1 = acc1 + wp.vec2(w1 * col, w1)
    out_a2 = acc2
    if two != 0:
        out_a2 = acc2 + wp.vec2(w2 * col, w2)
    if w1 > 1.0e-6 or w2 > 1.0e-6:  # (skip 8-tap trilinear colour read when weight is negligible)
        fine = wp.vec3(0.0)
        if w_p != 0.0:
            fine = prefiltered(pt.colour, lat_p, lon_p, footprint * pt.scale)
        colour = fine
        if w_p != 1.0:  # (blended away where the patch's weight is 1)
            colour = prefiltered(cl.colour, lat, lon, footprint) * cl.colour.scale
            if w_p != 0.0:
                colour = colour + w_p * (fine - colour)
        out1 = light1 + wp.cw_mul(w1 * colour, l1.k_rgb)
        if two != 0:
            out2 = light2 + wp.cw_mul(w2 * colour, l2.k_rgb)
    after = trans * wp.exp(-tau_seg)
    now_entered = has_entered
    where = entered
    if not has_entered and after < 0.9:
        now_entered = True
        where = d + off
        if cl.stride > 0.0:
            # inside the stretch: past the part of the layer [0, 1] that takes it to 0.9
            begin = float(0.0)
            end = float(1.0)
            fall = dsi * down / thick
            if wp.abs(fall) > 1.0e-6:
                at_top = (h_start - 1.0) / fall
                at_base = h_start / fall
                begin = wp.clamp(wp.min(at_top, at_base), 0.0, 1.0)
                end = wp.clamp(wp.max(at_top, at_base), 0.0, 1.0)
            part = wp.clamp(wp.log(trans / 0.9) / tau_seg, 0.0, 1.0)
            where = d + off - dsi * (1.0 - begin - (end - begin) * part)
    return out1, out2, after, now_entered, where, out_a1, out_a2


@wp.func
def relief_factor(geo: Geo, lt: Light, air: Air, pt: Patch, p: wp.vec3d, mu0: float,
                  footprint: float):  # fmt: skip
    """Atmosphere.relief_factor: the factor on the light of a cloud entered at `p` from the
    patch's cloud relief (its slope to the Sun and the shadow cast along the Sun's azimuth)."""
    fixed = geo.turn32 @ wp.vec3(p)
    s_fixed = geo.turn32 @ wp.vec3(lt.sun)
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
        if lit <= 0.0:
            break
    kd = air.relief_diffuse
    mu = wp.max(mu0, 0.02)
    factor = (lit * (1.0 - kd) * wp.max(cos_n, 0.0) + kd * mu) / mu
    factor = wp.min(factor, air.relief_max)
    return 1.0 + w * (factor - 1.0)


@wp.func
def one_minus_exp(x: float):
    """1 - exp(-x), accurate for small x (torch.expm1's role)."""
    if x < 1.0e-3:
        return x * (1.0 - x * (0.5 - x / 6.0))
    return 1.0 - wp.exp(-x)


@wp.func
def table_cell(x: float, n: int):
    """The cell and fraction of a table coordinate x on n nodes (clamped)."""
    xc = wp.clamp(x, 0.0, float(n - 1))
    i = wp.min(int(xc), n - 2)
    return i, xc - float(i)


@wp.func
def cloud_factor(cl: Clouds, tau_in: float, mu0_in: float, mu_in: float, cos_s: float):
    """cloud_optics.CloudOptics.factor: the table's radiance over the march's closed form for a
    uniform slab, per channel."""
    mu0 = wp.clamp(mu0_in, MU_MIN, 1.0)
    mu = wp.clamp(mu_in, MU_MIN_VIEW, 1.0)
    tau = wp.max(tau_in, 1.0e-6)
    # the single scattering, closed form
    k, w = table_cell(wp.acos(wp.clamp(cos_s, -1.0, 1.0)) * cl.tab_inv_phase_step,
                      cl.tab_phase.shape[0])  # fmt: skip
    p = cl.tab_phase[k] + w * (cl.tab_phase[k + 1] - cl.tab_phase[k])
    single = p * (mu0 * one_minus_exp(tau * (1.0 / mu0 + 1.0 / mu)) / (4.0 * (mu0 + mu)))
    # the rest, quadrilinear
    s0 = wp.sqrt(wp.max(1.0 - mu0 * mu0, 0.0))
    sv = wp.sqrt(wp.max(1.0 - mu * mu, 0.0))
    cos_phi = wp.clamp((cos_s + mu0 * mu) / wp.max(s0 * sv, 1.0e-6), -1.0, 1.0)
    it, ft = table_cell((wp.log2(tau) - cl.tab_log2_lo) * cl.tab_inv_log2_step, cl.tab_nt)
    i0, f0 = table_cell(wp.acos(mu0) * cl.tab_x0_scale, cl.tab_n0)
    iv, fv = table_cell(wp.acos(mu) * cl.tab_xv_scale, cl.tab_nv)
    ip, fp = table_cell(wp.acos(cos_phi) / PI * float(cl.tab_np - 1), cl.tab_np)
    sp = 1
    sv_ = cl.tab_np
    s0_ = cl.tab_nv * sv_
    st = cl.tab_n0 * s0_
    base = it * st + i0 * s0_ + iv * sv_ + ip * sp
    ms = wp.vec3(0.0)
    for c in range(16):
        bt = c & 1
        b0 = (c >> 1) & 1
        bv = (c >> 2) & 1
        bp = (c >> 3) & 1
        wt = wp.where(bt == 1, ft, 1.0 - ft) * wp.where(b0 == 1, f0, 1.0 - f0)
        wt = wt * wp.where(bv == 1, fv, 1.0 - fv) * wp.where(bp == 1, fp, 1.0 - fp)
        ms = ms + wt * wp.vec3(cl.tab_ms[base + bt * st + b0 * s0_ + bv * sv_ + bp * sp])
    thin = wp.min(tau / cl.tab_tau_lo, 1.0)  # below the thinnest node
    radiance = single + ms * thin
    g1 = cl.g1
    a = 1.0 / mu + g1 / mu0
    closed = mu0 * (1.0 + g1 * mu / mu0) / mu * one_minus_exp(tau * a) / a
    out = radiance / closed
    return wp.vec3(wp.clamp(out[0], 0.0, K_MAX), wp.clamp(out[1], 0.0, K_MAX),
                   wp.clamp(out[2], 0.0, K_MAX))  # fmt: skip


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
def ground_shadow(geo: Geo, lt: Light, cl: Clouds, pt: Patch, air: Air, p: wp.vec3,
                  normal: wp.vec3, lat: float, lon: float, d_ground: wp.float64):  # fmt: skip
    """The cloud shadow on the ground point (two-stream transmission of the column met by the
    Sun ray at the cloud's mid height), the shade of the air below the cloud top and the direct
    beam's transmittance down that column, exp(-s tau / mu0) (the sun glint's, s =
    globe.glint_tau)."""
    sun = wp.vec3(lt.sun)
    mu0 = wp.max(wp.dot(normal, sun), MU_MIN)
    seen = wp.float32(d_ground / geo.k00)  # the footprint
    top = grid_bilinear(cl.top, lat, lon)
    thick = grid_bilinear(cl.thick, lat, lon)
    if pt.on != 0:  # _top_at: the patch's own tops inside its box
        inside, lat_p, lon_p = patch_coords(pt, lat, lon)
        w = patch_weight(pt, inside, lat, lon, seen)
        if w != 0.0:
            c4 = grid_bilinear4(pt.clouds4, lat_p, lon_p)
            top = top + w * (c4[2] - top)
            thick = thick + w * (c4[3] - thick)
    top = top * cl.height_scale
    thick = thick * cl.height_scale
    mid = wp.max(top - 0.5 * thick, 0.0)
    q = p + (mid / mu0) * sun
    q = q / wp.length(q) * R
    sigma, column, tau, h, s_cov, thk = medium(cl, pt, geo.turn32 @ q, 0.0, geo.stretch,
                                               seen)  # fmt: skip
    m = (2.0 + 3.0 * mu0) / 5.0
    shade = 2.0 / (2.0 + cl.g1 * column / m)
    share = share_below(cl, air, top)
    return shade, 1.0 - share + share * shade, wp.exp(-cl.glint_tau * column / mu0)


# --- a lighting pass of one ray ---------------------------------------------------------------


@wp.func
def shade(geo: Geo, lt: Light, air: Air, surf: Surface, cl: Clouds, pt: Patch, ray: wp.vec3d,
          ground: bool, d_ground: wp.float64, reach: bool, d0: wp.float64, root_t: wp.float64,
          march: wp.vec3, trans: float, has_entered: bool, entered: float, acc: wp.vec2,
          emit: int):  # fmt: skip
    """clouds.radiance of one ray lit by one light, given the ray's geometry and its cloud march
    in that light: the ground and its surface, the night lights (`emit`: drawn in this ray's
    call), the clouds, the air, the solar disc, the airglow and the cirrus veil."""
    origin = geo.origin
    k_rgb = lt.k_rgb
    sky = int(1)  # the end of the ray in the air tables: space (1) or the ground (0)
    if ground:
        sky = 0
    lit = wp.vec3(0.0)
    spec = wp.vec3(0.0)  # the sun glint, apart from the diffuse light
    albedo = wp.vec3(air.ms_albedo)
    end = wp.float64(1.0e12)
    emission = wp.vec3(0.0)
    g_point = wp.vec3d(0.0, 0.0, 0.0)
    g_normal = wp.vec3(0.0, 0.0, 1.0)
    ray32 = wp.vec3(ray)
    sun32 = wp.vec3(lt.sun)
    k00 = wp.float32(geo.k00)
    g_lat = float(0.0)
    g_lon = float(0.0)
    if ground:
        g_point = origin + d_ground * ray
        g_normal = wp.normalize(wp.vec3(g_point))
        g_fixed = wp.vec3(geo.turn @ g_point)
        g_lat, g_lon = lat_lon(g_fixed, geo.stretch)
        incidence = wp.clamp(-wp.dot(ray32, g_normal), 0.05, 1.0)
        g_foot = wp.float32(d_ground) / k00 / wp.sqrt(incidence)
        lit, spec = surface_radiance_at(geo, lt, air, surf, pt, ray, d_ground, g_point,
                                        g_normal, g_lat, g_lon, g_foot)  # fmt: skip
        if pt.on != 0 and pt.has_veil != 0:
            v_shadow = veil_shadow(geo, lt, air, pt, g_point, g_normal, d_ground)
            lit = lit * v_shadow
            spec = spec * v_shadow
        if surf.has_ms_albedo != 0:
            albedo = grid_bilinear3(surf.ms_albedo, g_lat, g_lon)
        end = d_ground
        if emit != 0:
            glow_l = prefiltered1_bspline(surf.lights, g_lat, g_lon, g_foot) * surf.lights.scale
            emission = glow_l * lt.lights
    aer = aerosol_at(geo, air, surf, ray, ground, g_lat, g_lon)
    ar = air_ray(lt, air, ray, origin, aer)
    final = wp.vec3(0.0)
    if not reach:
        # the ray never reaches the clouds: as done() (the reference's done(d0) gives the same
        # up to rounding: in_top + (in_full - in_top))
        in_air = wp.vec3(0.0)
        t_air = wp.vec3(1.0)
        s_air = wp.vec3(1.0)
        if lt.has_tab != 0:
            in_air, t_air, s_air = air_read(lt, air, ar, sky, albedo)
        else:
            in_air, t_air, s_air = air_march(air, ray, origin, lt.sun, end, albedo, aer)
        final = wp.cw_mul(lit + spec, t_air)
        if not ground and lt.disc != 0:
            if disc_on(air, ray, lt.sun):
                final = final + wp.cw_mul(solar_disc(air, ray, lt.sun, origin, k_rgb), s_air)
        final = final + wp.cw_mul(in_air * PI, k_rgb)
        if emit != 0:
            final = final + wp.cw_mul(t_air, emission)
    else:
        e_sun = PI * k_rgb
        cloud_light = march
        unlit = march[0] == 0.0 and march[1] == 0.0 and march[2] == 0.0
        if pt.on != 0 and has_entered and not unlit:  # the relief of the patch's clouds
            pts = origin + wp.float64(entered) * ray
            mu0 = wp.max(wp.dot(wp.normalize(wp.vec3(pts)), sun32), 0.0)
            factor = relief_factor(geo, lt, air, pt, pts, mu0, entered / k00)
            cloud_light = cloud_light * factor
        # the sunlight reaching the cloud where the ray enters it (the shell's top if thin)
        reach_d = d0
        if has_entered:
            reach_d = wp.float64(entered)
        top_point = origin + reach_d * ray
        up32 = wp.normalize(wp.vec3(top_point))
        if cl.has_table != 0 and not unlit:  # the slab's angular factor (cloud_optics)
            mu_v = wp.clamp(wp.abs(wp.dot(ray32, up32)), MU_MIN_VIEW, 1.0)
            # the column optical depth weighted by the light the march gathered
            tau_e = -wp.log(wp.max(trans, 1.0e-30)) * mu_v
            if acc[1] > 0.0:
                tau_e = acc[0] / acc[1]
            factor_t = cloud_factor(cl, tau_e, wp.dot(up32, sun32), mu_v, wp.dot(ray32, sun32))
            cloud_light = wp.cw_mul(cloud_light, factor_t)
        cloud_light = wp.cw_mul(cloud_light, light_transmittance(air, top_point, lt.sun))
        if cl.has_sky != 0:  # the skylight on the cloud
            mu_top = wp.max(wp.dot(up32, sun32), 0.0)
            opacity = (1.0 - trans) * wp.sqrt(mu_top)
            cloud_light = cloud_light + CLOUD_SKY_ALBEDO * opacity * wp.cw_mul(cl.sky, k_rgb)
        # what is below is seen with the cloud's two-stream transmission
        seen = 2.0 / (2.0 - cl.g1 * wp.log(wp.max(trans, 1.0e-30)))
        # done(d0): the air to the end, the air to the shell, the cloud between
        in_full = wp.vec3(0.0)
        t_full = wp.vec3(1.0)
        straight = wp.vec3(1.0)
        in_top = wp.vec3(0.0)
        t_top = wp.vec3(1.0)
        s_top = wp.vec3(1.0)
        if lt.has_tab != 0:
            in_full, t_full, straight = air_read(lt, air, ar, sky, albedo)
            in_top, t_top, s_top = air_read(lt, air, ar, 2, albedo)
        else:
            in_full, t_full, straight = air_march(air, ray, origin, lt.sun, end, albedo, aer)
            in_top, t_top, s_top = air_march(air, ray, origin, lt.sun, wp.min(d0, end), albedo,
                                             aer)  # fmt: skip
        cloud_shade = float(1.0)
        air_shade = float(1.0)
        sun_beam = float(1.0)  # the Sun's direct beam through the cloud column (the glint's)
        dark = (lit[0] == 0.0 and lit[1] == 0.0 and lit[2] == 0.0 and spec[0] == 0.0
                and spec[1] == 0.0 and spec[2] == 0.0 and in_full[0] == in_top[0]
                and in_full[1] == in_top[1] and in_full[2] == in_top[2])  # fmt: skip
        if cl.shadows != 0 and ground and not dark:  # (what they shade is 0 if dark)
            cloud_shade, air_shade, sun_beam = ground_shadow(geo, lt, cl, pt, air,
                                                             wp.vec3(g_point), g_normal,
                                                             g_lat, g_lon, d_ground)  # fmt: skip
        below = (wp.cw_mul((in_full - in_top), e_sun) * air_shade
                 + wp.cw_mul(t_full, lit) * cloud_shade)  # fmt: skip
        final = wp.cw_mul(in_top, e_sun) + wp.cw_mul(t_top, cloud_light) + seen * below
        # the glint, an image of the Sun, through the cloud with the direct transmittance of
        # the view ray and of the Sun ray, exp(-s tau (1 / mu + 1 / mu0)), s = 1 - g
        view_beam = wp.exp(cl.glint_tau * wp.log(wp.max(trans, 1.0e-30)))
        final = final + wp.cw_mul(t_full, spec) * (view_beam * sun_beam)
        if not ground and lt.disc != 0:
            if disc_on(air, ray, lt.sun):
                sd = solar_disc(air, ray, lt.sun, origin, k_rgb)
                final = final + seen * wp.cw_mul(straight, sd)
        if emit != 0:  # the lights through the air and the clouds
            final = final + wp.cw_mul(seen * t_full, emission)
    # the airglow only where the rest is faint enough for it to count
    if lt.n_glow > 0 and wp.max(wp.max(final[0], final[1]), final[2]) < lt.floor:
        glow = wp.vec3(0.0)
        if lt.has_glow_tab != 0:
            glow = glow_read(lt, air, ray, origin, end, 1 - sky)
        else:
            glow = airglow(air, origin, ray, end, lt.glow0, lt.glow_h0, lt.glow_w0)
            if lt.n_glow > 1:
                glow = glow + airglow(air, origin, ray, end, lt.glow1, lt.glow_h1, lt.glow_w1)
        final = final + glow
    if pt.on != 0 and pt.has_veil != 0:
        final = veil(geo, lt, air, pt, ray, final, albedo, ar, aer)
    return final


@wp.func
def march_steps(geo: Geo, cl: Clouds, ray: wp.vec3d, start: wp.float64, stop: wp.float64):
    """The march's steps in a ray's span: with a stride, those its path across the ground asks
    for. A stretch's optical depth is exact in height (profile_integral), so that a steep ray,
    over the same texels all along, needs few."""
    if cl.stride <= 0.0:
        return cl.steps
    across = path_across(geo, ray, start, stop)
    return wp.clamp(int(wp.ceil(across / cl.stride)), wp.min(cl.steps_min, cl.steps), cl.steps)


@wp.func
def trace(geo: Geo, l1: Light, l2: Light, two: int, air: Air, surf: Surface, cl: Clouds,
          pt: Patch, ray: wp.vec3d, jit: float, emit: int):  # fmt: skip
    """clouds.radiance of one ray lit by `l1`, plus its pass lit by `l2` if `two` (the Moon's):
    the geometry, the shells and the cloud march are shared by the two passes. And the height of
    what the ray sees (m): where it entered the cloud (0: the ground, or a cloud too thin)."""
    origin = geo.origin
    b = wp.dot(ray, origin)
    oo = wp.dot(origin, origin)
    disc = b * b - (oo - R64 * R64)
    d_ground = -b - root64(disc)
    ground = disc > wp.float64(0.0) and d_ground > wp.float64(0.0)
    reach = bool(False)
    d0 = wp.float64(0.0)
    root_t = wp.float64(0.0)
    if cl.on != 0:  # the shell of the highest cloud
        disc_t = b * b - (oo - cl.top_r * cl.top_r)
        root_t = root64(disc_t)
        d0 = wp.max(-b - root_t, wp.float64(0.0))
        reach = disc_t > wp.float64(0.0) and -b + root_t > wp.float64(0.0)
    light1 = wp.vec3(0.0)
    light2 = wp.vec3(0.0)
    trans = float(1.0)
    has_entered = bool(False)
    entered = float(0.0)
    acc1 = wp.vec2(0.0)
    acc2 = wp.vec2(0.0)
    if reach:
        d1 = -b + root_t
        if ground:
            d1 = d_ground
        start = d0
        stop = d0
        if cl.stride > 0.0:
            start, stop = cloud_span(geo, cl, pt, ray, d0, d1)
        elif occupied(geo, cl, pt, ray, d0, d1):
            start, stop = shell(geo, cl, pt, ray, d0, d1)
        if stop > start:
            steps = march_steps(geo, cl, ray, start, stop)
            ds = wp.float32((stop - start) / wp.float64(steps))
            light1, light2, trans, has_entered, entered, acc1, acc2 = cloud_march(
                geo, l1, l2, two, cl, pt, ray, start, ds, jit, steps)  # fmt: skip
    value = shade(geo, l1, air, surf, cl, pt, ray, ground, d_ground, reach, d0, root_t, light1,
                  trans, has_entered, entered, acc1, emit)  # fmt: skip
    if two != 0:
        value = value + shade(geo, l2, air, surf, cl, pt, ray, ground, d_ground, reach, d0,
                              root_t, light2, trans, has_entered, entered, acc2, 0)  # fmt: skip
    height = float(0.0)
    if has_entered:
        e = wp.float64(entered)
        height = height_of(origin + e * ray)
    return value, height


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
    ray = ray / wp.length(ray)
    if geo.lattice == 1:
        ray = world_lattice_ray(geo, ray)
    return ray


@wp.func
def world_lattice_ray(geo: Geo, ray: wp.vec3d):
    """The ray to the ground point of the anchored lattice nearest to where `ray` meets the
    sphere: that point u in the anchor camera's image, floor(u - c) + 1/2 + c (c the class's
    offset), traced from the anchor camera to the sphere, then seen from this camera; `ray`
    itself where either ray misses the sphere."""
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    b = wp.dot(ray, geo.origin)
    disc = b * b - (wp.dot(geo.origin, geo.origin) - R64 * R64)
    out = ray
    if disc > zero:
        t = -b - wp.sqrt(disc)
        if t > zero:
            x = geo.origin + t * ray
            p = geo.anchor_k @ (geo.anchor_inv_rot @ (x - geo.anchor_origin))
            if p[2] > zero:
                ax = wp.floor(p[0] / p[2] - geo.lattice_c[0])
                ay = wp.floor(p[1] / p[2] - geo.lattice_c[1])
                uv2 = wp.vec3d(ax + half + geo.lattice_c[0], ay + half + geo.lattice_c[1],
                               wp.float64(1.0))  # fmt: skip
                r2 = geo.anchor_rot @ (geo.anchor_inv_k @ uv2)
                r2 = r2 / wp.length(r2)
                b2 = wp.dot(r2, geo.anchor_origin)
                d2 = b2 * b2 - (wp.dot(geo.anchor_origin, geo.anchor_origin) - R64 * R64)
                if d2 > zero:
                    x2 = geo.anchor_origin + (-b2 - wp.sqrt(d2)) * r2
                    v = x2 - geo.origin
                    out = v / wp.length(v)
    return out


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


@wp.func
def call_of(geo: Geo, tid: int, s: int):
    """ray_of's call index alone."""
    if geo.mode == 1:
        return tid / geo.chunk
    row = tid / geo.width
    return (row * geo.ss + s / geo.ss) / geo.step


@wp.func
def tile_pixel(geo: Geo, t: int):
    """The output pixel of thread `t` when the threads go by blocks of the image (`geo.tiled`):
    256 threads a block of 32 x 8 pixels, a warp 8 x 4 of them (neighbours in both directions
    share their texture reads and their branches: ~13 % off a day frame's radiance at 1080p);
    -1 past the image."""
    block = t / 256
    w = (t - block * 256) / 32
    lane = t - block * 256 - w * 32
    blocks_x = (geo.width + 31) / 32
    by = block / blocks_x
    row = by * 8 + (w / 4) * 4 + lane / 8
    col = (block - by * blocks_x) * 32 + (w - (w / 4) * 4) * 8 + lane - (lane / 8) * 8
    if row >= geo.rows or col >= geo.width:
        return -1
    return row * geo.width + col


@wp.kernel
def dark_flags(geo: Geo, sun: wp.vec3d, flags: wp.array(dtype=int)):
    """Per call of the reference: whether some ray of it sees the ground at night (`dark` of
    clouds.radiance), where the night lights are drawn. One thread per sub-ray."""
    tid = wp.tid()
    ss2 = 1
    if geo.mode == 0:
        ss2 = geo.ss * geo.ss
    pixel = tid / ss2
    if flags[call_of(geo, pixel, tid - pixel * ss2)] != 0:
        return  # (its call already set: no ray needed)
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


@wp.func
def sub_value(geo: Geo, sun_light: Light, moon_light: Light, two: int, air: Air, surf: Surface,
              cl: Clouds, pt: Patch, flags: wp.array(dtype=int), jitter: wp.array(dtype=float),
              tid: int, s: int):  # fmt: skip
    """The radiance of sub-ray `s` of output pixel `tid` (both passes)."""
    ray, flat, call, sub_row, sub_col = ray_of(geo, tid, s)
    jit = float(0.0)
    if geo.hash_jitter != 0:
        jit = hash_jitter(sub_row, sub_col, geo.seed)
    elif cl.on != 0:
        jit = jitter[flat]
    emit = int(0)
    if sun_light.has_lights != 0:
        emit = flags[call]
    value, height = trace(geo, sun_light, moon_light, two, air, surf, cl, pt, ray, jit, emit)
    if geo.lattice == 1:
        geo.seen_h[tid] = height
    return value


# 64 registers a thread at most (ptxas spills the rest to the cache): 4 blocks of 256 threads per
# SM of 64 K registers instead of 2 at the 128 it takes by itself, more warps to hide the
# texture reads' latency; ~13 % off a 1080p frame at supersample 2 (day 63 -> 54 ms, night
# 84 -> 75 on an RTX 5080), the same arithmetic (56, 72 or 80 registers: slower)
@wp.kernel(cuda_max_registers=64)
def radiance(geo: Geo, sun_light: Light, moon_light: Light, moon: wp.array(dtype=int),
             air: Air, surf: Surface, cl: Clouds, pt: Patch, flags: wp.array(dtype=int),
             jitter: wp.array(dtype=float), pick: wp.array(dtype=wp.uint8), pick_mode: int,
             part: int, listed: wp.array(dtype=int), first: wp.array(dtype=wp.vec3),
             last: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """EarthRenderer.render (or .environment) of one output pixel: the mean of its sub-rays,
    each the sum of the Sun's pass and, if moon[0], the Moon's. `pick_mode` 1: the pixels
    `pick` marks are left out (0: a target hides them); 2: only those are rendered, the others
    left as they are (the ones of them needed after all). `part`, the adaptive supersampling's
    steps: 0 the whole pixel; 1 its first and last sub-rays alone, into `first` and `last` (0
    where left out); 2 the pixels `listed` (thread t: pixel listed[t], -1 none), their other
    sub-rays with those two: the whole pixel's mean, summed in the same order."""
    tid = wp.tid()
    if part == 2:
        tid = listed[tid]
        if tid < 0:
            return
    elif geo.tiled != 0:
        tid = tile_pixel(geo, tid)
        if tid < 0:
            return
    if pick_mode != 0:
        picked = pick[tid] != wp.uint8(0)
        if pick_mode == 1 and picked:
            if part == 1:
                first[tid] = wp.vec3(0.0)
                last[tid] = wp.vec3(0.0)
            else:
                out[tid] = wp.vec3(0.0)
            return
        if pick_mode == 2 and not picked:
            return
    two = moon[0]
    n = 1
    if geo.mode == 0:
        n = geo.ss * geo.ss
    if part == 1:
        a = sub_value(geo, sun_light, moon_light, two, air, surf, cl, pt, flags, jitter, tid, 0)
        b = a
        if n > 1:
            b = sub_value(geo, sun_light, moon_light, two, air, surf, cl, pt, flags, jitter, tid,
                          n - 1)  # fmt: skip
        first[tid] = a
        last[tid] = b
        return
    total = wp.vec3(0.0)
    s0 = int(0)
    if part == 2:
        s0 = 1
        total = first[tid]
    for s in range(s0, n):
        if part == 2 and s == n - 1:
            total = total + last[tid]
        else:
            total = total + sub_value(geo, sun_light, moon_light, two, air, surf, cl, pt, flags,
                                      jitter, tid, s)  # fmt: skip
    if n > 1:
        total = total / float(n)
    out[tid] = total


@wp.kernel
def compact_list(mask: wp.array(dtype=wp.uint8), ends: wp.array(dtype=int), fit: int,
                 idx: wp.array(dtype=int), over: wp.array(dtype=wp.uint8)):  # fmt: skip
    """The marked elements' indices in order, from the marks' inclusive sum `ends` (its last is
    how many): the list torch.nonzero makes, without the host having to know its length. Those
    past the first `fit` marked in `over` instead (fit < 0: none, `over` not written)."""
    i = wp.tid()
    marked = mask[i] != wp.uint8(0)
    if marked:
        idx[ends[i] - 1] = i
    if fit >= 0:
        over[i] = wp.uint8(0)
        if marked and ends[i] > fit:
            over[i] = wp.uint8(1)


@wp.kernel(cuda_max_registers=64)
def radiance_subrays(geo: Geo, sun_light: Light, moon_light: Light, moon: wp.array(dtype=int),
                     air: Air, surf: Surface, cl: Clouds, pt: Patch, flags: wp.array(dtype=int),
                     jitter: wp.array(dtype=float), active_idx: wp.array(dtype=int),
                     count: wp.array(dtype=int), n_sub: int, sub_out: wp.array(dtype=wp.vec3),
                     out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """Sparse pixel fill with one thread per (active pixel, sub-ray): full warp occupancy and
    parallel sub-rays even for thin masks (e.g. the limb's 4 x 4 rim). When n_sub == 1 writes
    directly to `out[pixel]`; else writes to `sub_out` for `reduce_subrays` to sum in exact
    sub-ray order. The first `count[0]` pixels of the list alone: the launch may be wider (the
    count is the device's, compact_list)."""
    tid = wp.tid()
    pix_i = tid // n_sub
    if pix_i >= count[0]:
        return
    s = tid - pix_i * n_sub
    pixel = active_idx[pix_i]
    val = sub_value(geo, sun_light, moon_light, moon[0], air, surf, cl, pt, flags, jitter, pixel,
                    s)  # fmt: skip
    if n_sub == 1:
        out[pixel] = val
    else:
        sub_out[tid] = val


@wp.kernel
def reduce_subrays(active_idx: wp.array(dtype=int), count: wp.array(dtype=int),
                   sub_out: wp.array(dtype=wp.vec3), n_sub: int,
                   out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """Sum `n_sub` sub-ray samples per active pixel in exact order 0..n_sub-1 and average."""
    pix_i = wp.tid()
    if pix_i >= count[0]:
        return
    base = pix_i * n_sub
    total = wp.vec3(0.0)
    for s in range(n_sub):
        total = total + sub_out[base + s]
    out[active_idx[pix_i]] = total / float(n_sub)


@wp.kernel
def air_table(origin: wp.vec3d, lt: Light, air: Air, shell_r: wp.float64,
              out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """The light's air table (air_read): one thread per node (end, u, phi)."""
    tid = wp.tid()
    j = tid % lt.n_phi
    i = (tid / lt.n_phi) % lt.axis.n
    kind = tid / (lt.n_phi * lt.axis.n)
    u = axis_u(lt.axis, i)
    phi = lt.phi_lo + (lt.phi_hi - lt.phi_lo) * float(j) / float(lt.n_phi - 1)
    ray = node_ray(origin, lt.e1, lt.e2, u, phi)
    end = wp.float64(1.0e12)
    if kind == 0:
        end = sphere_end(ray, origin, R64)
    elif kind == 2:
        end = sphere_end(ray, origin, shell_r)
    elif kind == 3:
        end = sphere_end(ray, origin, R64 + air.veil_height)
    air_march_parts(air, ray, origin, lt.sun, end, out, tid * AIR_PARTS, 1.0)


@wp.kernel
def glow_table(origin: wp.vec3d, lt: Light, air: Air, out: wp.array(dtype=wp.vec3)):
    """The light's airglow table (glow_read): one thread per node (layer, end, u), the
    layer's airglow at a zenith radiance of 1."""
    tid = wp.tid()
    n = lt.glow_axis.n
    i = tid % n
    kind = (tid / n) % 2
    layer = tid / (2 * n)
    ray = node_ray(origin, lt.e1, lt.e2, axis_u(lt.glow_axis, i), 0.0)
    end = wp.float64(1.0e12)
    if kind == 0:
        end = sphere_end(ray, origin, R64)
    h = lt.glow_h0
    w = lt.glow_w0
    if layer == 1:
        h = lt.glow_h1
        w = lt.glow_w1
    out[tid] = airglow(air, origin, ray, end, wp.vec3(1.0), h, w)
