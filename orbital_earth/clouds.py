"""Volumetric clouds and the full radiance of the Earth along camera rays.

Shape. Between the base (top - thickness) and the top of each texel, a continuous extinction
coefficient (1/m)

    sigma = tau / (thickness * P(1)) * p(h) * s

- the top, the coverage and the optical depth tau are read bilinearly;
- p(h), h = (z - base) / thickness (+ 0.1 n): a linear ramp from 0 to 1 over the lowest
  `taper[0]` of the thickness, 1, and a ramp to 0 over the highest `taper[1]`; P(x) its integral
  from 0 (closed form), so a full column holds tau;
- s = clamp((coverage (1 + A n) - edge) / (1 - edge), 0, 1) on the global layer, with n in
  [-1, 1] a fractal 3-D value noise (octaves `volume_noise_scales_m`): synthetic structure
  below the texel; inside a patch, its own coverage (real clouds, no procedural structure).
Optical depth from the cloud's own reflectance R: the tau whose reflectance, as the satellite
saw it (DISORT with Mie water droplets, at its overpass Sun and averaged over its scan;
cloud_optics), is R. With `cloud_shading` "two_stream" (the earlier model, kept for ablations):
two-stream, non-absorbing cloud over a dark surface, R = x / (2 + x), x = (1 - g) tau, so tau =
2 R / ((1 - g)(1 - R)), g = `asymmetry`.

Light. Each ray crosses the shell between the sphere of the highest top (plus the noise's lift)
and the ground (rays above the limb: the whole chord) in `volume_steps` samples, jittered per
ray. Each sample stands for the stretch of length ds of the ray back to the previous sample
(and a last, shorter one at the end of the span for the stretch the jitter leaves there);
its optical depth is the column's between the heights of its two ends, tau s |P(h_end) -
P(h_start)| / (P(1) |muv|) (exact for a horizontally uniform column), and

    S = C mu0 exp(-(1 - g) tau_above(start) / mu0) (1 + (1 - g) muv / mu0)
    kappa = (1 - g) sigma muv / mu0          (decay rate of S along the ray, going down)
    L += T S sigma / (sigma + kappa) (1 - exp(-(sigma + kappa) ds)),   T *= exp(-sigma ds)

C the cloud colour times k_rgb, mu0 the Sun cosine, muv the cosine between the ray and the
local downward vertical. The source decays with the self-shadowing of the transport optical
depth (1 - g) tau, a standard stand-in for multiple scattering, integrated in closed form along
the stretch; the last factor of S makes an optically thick uniform slab reflect C mu0 at any
geometry. The ground under a cloud is shaded by T_d = 2 / (2 + x / m), x = (1 - g) tau s of
the column met by the Sun ray from the ground point at the cloud's mid height and m = (2 + 3
mu0) / 5 (at mu0 = 1 it is 1 - R, the transmission of the same two-stream inversion).

Angular factor. The march's closed form for a uniform slab, mu0 rho_m(tau, mu0, muv), has no
phase function. With `cloud_shading` "table" (the default) each ray's cloud light is multiplied
by K = I_table(tau, mu0, muv, phi) / (mu0 rho_m(tau, mu0, muv)) (cloud_optics): a uniform slab
then sends what DISORT gives for it (forward peak, glory, cloudbow, thin clouds at a low Sun),
with tau = -ln(T) muv from the ray's transmittance and the geometry where it reaches the cloud.

With the atmosphere: L = Lin(cam, top) + T(cam, top) L_cloud + t_cloud [Lin(top, ground) +
T(cam, ground) shade L_ground], t_cloud the two-stream transmission of the cloud, so that the
air below a thin cloud still adds its haze; the clouds are lit through the air above them
(plus the skylight) and the patch's relief changes their light at a low Sun; the cirrus veil
of the patch lies over everything at its own height.

Declared approximations: independent columns (the light reaching a point and the shadow come
from its own vertical column; the patch's relief factor stands in for lit sides and shadows
between clouds); one geometric thickness, one droplet size and one g for every cloud; the
phase function only through the slab's factor K of the ray's own optical depth; no light from
below; the ground seen through a cloud by its two-stream transmission; the sample
jitter is fixed per pixel of a call; the march's step follows the highest top of the layer.
"""

import math

import torch

from ._core import (
    EARTH_RADIUS,
    constant,
    dot,
    fused,
    geodetic,
    graphed,
    grid_bilinear,
    norm,
    patch_coords,
    patch_weight,
    pixel_rays,
    prefiltered,
    ray_sphere,
    times,
    value_noise,
)
from .globe import ground_albedo
from .patch import subtexel_cover

CLOUD_SKY_ALBEDO = 0.8  # a thick cloud reflecting the diffuse skylight
MU_MIN = 0.02  # Sun cosine floor of the normalisation and the shadows (grazing light)
MU_MIN_VIEW = 0.05  # view cosine floor of the march (_step's muv)
AIRGLOW_FLOOR = 1e-5  # radiance (per unit k_rgb) above which the airglow is left out
TOP_TILE_PX = 64  # the tiles of a patch's highest-top grid (a divisor of the tiled blocks)
TOP_QUANTUM_M = 1000.0  # a fading patch's highest top, rounded up (a texel's float rounding)
_TOP_TILES = {}  # id(patch.top) -> (weak reference to it, tiles, box): see patch_top_tiles


def patch_top_tiles(patch):
    """The highest cloud (top + 0.1 thickness, m) of each TOP_TILE_PX square of a patch's grid
    (a (rows, cols) NumPy array, the last tiles partial) and its box (lat0, lat1, lon0, span;
    rad), on the host. Made once per patch (a host synchronisation: a prefetched patch has it
    made in its thread) and kept while the patch lives."""
    import weakref

    import numpy as np
    import torch.nn.functional as F

    key = id(patch.top)
    held = _TOP_TILES.get(key)
    if held is not None and held[0]() is patch.top:
        return held[1], held[2]
    rows = TOP_TILE_PX * max(1, (1 << 21) // (TOP_TILE_PX * patch.top.shape[1]))
    parts = []
    for r in range(0, patch.top.shape[0], rows):
        t = patch.top[r : r + rows].float() + 0.1 * patch.thick[r : r + rows].float()
        parts.append(F.max_pool2d(t[None, None], TOP_TILE_PX, ceil_mode=True)[0, 0])
    tiles = torch.cat(parts).cpu().numpy().astype(np.float64)
    box = tuple(float(x) for x in torch.stack([patch.lat0, patch.lat1, patch.lon0,
                                               patch.span]).cpu())  # fmt: skip
    for k in [k for k, v in _TOP_TILES.items() if v[0]() is None]:
        _TOP_TILES.pop(k, None)
    feather = getattr(patch, "feather", None)
    _TOP_TILES[key] = (weakref.ref(patch.top), tiles, box,
                       None if feather is None else float(feather))  # fmt: skip
    return tiles, box


def highest_top(globe, patch, focus=None):
    """The height (m) of the highest cloud the march must hold (its shell, clouds.radiance's
    top_r): the globe's, or the patch's tops where they can stand higher. A patch that fades
    into the global layer (a tiled product's) counts only around its `focus` (lat0, lat1, lon0,
    span; rad; its own focus when None), where its weight can be positive, rounded up to
    TOP_QUANTUM_M: the same for any patch box that holds the view (the patch's box does not
    change the image). A hard patch counts everywhere in its box."""
    import numpy as np

    top_m = globe.top_m
    if patch is None:
        return top_m
    tiles, box = patch_top_tiles(patch)
    if getattr(patch, "fade", None) is None:
        return max(top_m, float(tiles.max()))
    lat0, lat1, lon0, span = (patch.focus.tolist() if focus is None else focus)
    if lat1 < lat0 or span < 0:  # an empty focus: the global layer everywhere
        return top_m
    f = _TOP_TILES[id(patch.top)][3]  # (`patch.feather`, read once: no synchronisation)
    lo, hi = lat0 - f, lat1 + f
    widen = f / max(math.cos(min(max(abs(lo), abs(hi)), 0.5 * math.pi * 0.999)), 1e-3)
    n_rows, n_cols = tiles.shape
    deg_lat = (box[1] - box[0]) / patch.top.shape[0] * TOP_TILE_PX  # a tile's size (rad)
    deg_lon = box[3] / patch.top.shape[1] * TOP_TILE_PX
    r_a = int(np.clip(math.floor((box[1] - hi) / deg_lat), 0, n_rows - 1))
    r_b = int(np.clip(math.floor((box[1] - lo) / deg_lat), 0, n_rows - 1))
    x_lo = (lon0 - widen - box[2] + math.pi) % (2 * math.pi) - math.pi
    x_hi = x_lo + span + 2 * widen
    c_a = int(np.clip(math.floor(x_lo / deg_lon), 0, n_cols - 1))
    c_b = int(np.clip(math.floor(x_hi / deg_lon), 0, n_cols - 1))
    if x_hi < 0 or x_lo > box[3] or hi < box[0] or lo > box[1]:
        return top_m
    seen = float(tiles[r_a : r_b + 1, c_a : c_b + 1].max())
    # rounded up even below the globe's: a texel a few metres apart in two patches (their
    # resampling's float rounding) gives the same shell unless it crosses a whole quantum
    return max(top_m, math.ceil(seen / TOP_QUANTUM_M) * TOP_QUANTUM_M)


def profile_integral(x, low, high):
    """P(x) = integral from 0 to x of the vertical profile p (ramps of widths low and high)."""
    x = torch.clamp(x, 0.0, 1.0)
    out = torch.zeros_like(x)
    if low > 0:
        out = out + torch.where(x < low, x * x / (2 * low), torch.full_like(x, low / 2))
    flat_end = 1 - high
    out = out + torch.clamp(torch.minimum(x, torch.full_like(x, flat_end)) - low, min=0)
    if high > 0:
        y = torch.clamp(x - flat_end, 0.0, high)  # depth into the upper ramp
        out = out + y - y * y / (2 * high)
    return out


def profile(x, low, high):
    one = torch.ones_like(x)
    up = torch.clamp(x / low, 0, 1) if low > 0 else (x >= 0).to(x.dtype)
    down = torch.clamp((1 - x) / high, 0, 1) if high > 0 else (x <= 1).to(x.dtype)
    return torch.where((x < 0) | (x > 1), 0 * one, up * down)


def _params(globe, patch):
    low, high = globe.taper
    return (globe.height_scale, globe.thick, globe.amplitude, globe.edge, globe.scales,
            globe.seed, low, high, patch)  # fmt: skip


def _maps(globe):
    return globe.coverage, globe.top, globe.tau


@fused
def _medium(fixed, z, coverage, top_map, tau_map, height_scale, thickness, amplitude, edge,
            scales, seed, low, high, patch, footprint=None):  # fmt: skip
    """At Earth-fixed points (N, 3, float32) of height z (N, m): the extinction sigma (1/m), the
    optical depth of the column above, the column's optical depth, the source points on the
    Earth sphere (N, 3) where the colour is read, the relative height h in the column (0 base,
    1 top), the coverage factor s and the column's geometric thickness (m). `thickness`: the
    map of the thicknesses (m)."""
    r = norm(fixed)
    lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / r, -1, 1)))
    lon = torch.atan2(fixed[:, 1], fixed[:, 0])
    cover = grid_bilinear(coverage, lat, lon)
    top = grid_bilinear(top_map, lat, lon) * height_scale
    tau = grid_bilinear(tau_map, lat, lon)
    thick = grid_bilinear(thickness, lat, lon) * height_scale
    unit = torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon),
                        torch.sin(lat)], dim=1)  # fmt: skip
    n = torch.zeros_like(z)
    if amplitude > 0 and scales:
        points = unit * (EARTH_RADIUS + z)[:, None]
        norm_w = 0.0
        for i, scale in enumerate(scales):
            n = n + value_noise(points, scale, seed + i) / 2**i
            norm_w += 1 / 2**i
        n = n / norm_w
    s = torch.clamp((cover * (1 + amplitude * n) - edge) / (1 - edge), 0, 1)
    h = (z - (top - thick)) / thick
    if amplitude > 0:
        h = h + 0.1 * n
    if patch is not None:  # real high-resolution clouds: no procedural structure inside
        inside, lat_p, lon_p = patch_coords(lat, lon, patch)
        w = patch_weight(inside, lat, lon, footprint, patch)
        s_p = grid_bilinear(patch.cover, lat_p, lon_p).float()
        tau_p = grid_bilinear(patch.tau, lat_p, lon_p).float()
        thick_p = grid_bilinear(patch.thick, lat_p, lon_p).float() * height_scale
        top_p = grid_bilinear(patch.top, lat_p, lon_p).float() * height_scale
        base_p = top_p - thick_p
        if patch.subtexel is not None:  # cumulus smaller than the texel, fixed on the ground
            s_p, q = subtexel_cover(s_p, unit, patch.subtexel)
            thick_p = thick_p * q  # a dome on the column's base, its optical depth kept
        h_p = (z - base_p) / thick_p
        s = s + w * (s_p - s)
        tau = tau + w * (tau_p - tau)
        thick = thick + w * (thick_p - thick)
        h = h + w * (h_p - h)
    whole = 1 - low / 2 - high / 2
    sigma = tau / (thick * whole) * profile(h, low, high) * s
    above = (whole - profile_integral(h, low, high)) / whole
    tau_above = tau * s * torch.clamp(above, 0, 1)
    return sigma, tau_above, tau, unit * EARTH_RADIUS, h, s, thick


@fused
def _step(d, ray, origin, b, q, turn32, sun32, ds, light, trans, entered, coverage, top_map,
          tau_map, height_scale, thickness, amplitude, edge, scales, seed, low, high, patch, g1,
          k00, samples, atlas, levels, scale, k_rgb):  # fmt: skip
    """One step of the march for rays (N) at distances d (float32): their light (5, N: RGB and
    the sums of the light-weighted column optical depth) with this step's added, the
    transmittance after it and the distance where each entered the cloud (NaN: not yet). See
    the module docstring.

    All in float32. The height is not |p| - R (two radii of 6.4e6 m: ~0.5 m of rounding, ~0.02
    optical depths in a thick cloud, amplified by 1 / mu0 in the self-shadowing) but
    (|p|^2 - R^2) / (|p| + R) with |p|^2 - R^2 = q + d (2 b + d), q = |o|^2 - R^2 (exact, from
    float64) and b = o . ray per ray: ~0.05 m."""
    point = origin + d[:, None] * ray
    radius = norm(point)
    z = (q + d * (2 * b + d)) / (radius + EARTH_RADIUS)
    normal = point / radius[:, None]
    fixed = times(point, turn32.T)  # (a matrix product here is an sgemm per step)
    footprint = d / k00 / samples
    sigma, _, tau, source, h, s_cov, thick = _medium(
        fixed, z, coverage, top_map, tau_map, height_scale, thickness, amplitude, edge, scales,
        seed, low, high, patch, footprint)  # fmt: skip
    mu0 = torch.clamp((normal * sun32).sum(dim=1), min=0.0)
    down = -(ray.to(torch.float32) * normal).sum(dim=1)  # cosine to the downward vertical
    muv = torch.clamp(down.abs(), MU_MIN_VIEW, 1.0)
    mu0c = torch.clamp(mu0, min=MU_MIN)
    # the stretch back to the previous sample: its optical depth from the column's profile
    # between the heights of its ends, and the optical depth above its start
    h_start = h + ds * down / thick
    whole = 1 - low / 2 - high / 2
    column = tau * s_cov / whole
    slanted = column * (profile_integral(h, low, high) - profile_integral(h_start, low, high)).abs()
    tau_seg = torch.where(down.abs() > 1e-3, slanted / torch.clamp(down.abs(), min=1e-3),
                          sigma * ds)  # fmt: skip
    sig = tau_seg / ds  # mean extinction of the stretch
    tau_start = column * (whole - profile_integral(h_start, low, high))
    src = mu0 * torch.exp(-g1 * tau_start / mu0c) * (1 + g1 * muv / mu0c)
    rate = sig + g1 * sig * down / mu0c
    small = rate.abs() * ds < 1e-6
    frac = torch.where(small, tau_seg, sig / torch.where(small, 1.0, rate)
                       * -torch.expm1(torch.clamp(-rate * ds, max=80.0)))  # fmt: skip
    lat_s = torch.arcsin(torch.clamp(source[:, 2] / EARTH_RADIUS, -1, 1))
    lon_s = torch.atan2(source[:, 1], source[:, 0])
    colour = [c * scale for c in prefiltered(lat_s, lon_s, footprint, atlas, levels)]
    if patch is not None:
        inside, lat_p, lon_p = patch_coords(lat_s, lon_s, patch)
        fine = prefiltered(lat_p, lon_p, footprint * (math.pi / (patch[1] - patch[0])),
                           patch.atlas, patch.levels)  # fmt: skip
        w = patch_weight(inside, lat_s, lon_s, footprint, patch)
        colour = [colour[c] + w * (fine[c] - colour[c]) for c in range(3)]
    weight = trans * frac * src
    # rows 3, 4: the light-weighted column optical depth's sums (cloud_optics' tau)
    light = light + torch.stack([weight * colour[c].to(torch.float32) * k_rgb[c]
                                 for c in range(3)] + [weight * tau * s_cov, weight])  # fmt: skip
    after = trans * torch.exp(-tau_seg)
    entered = torch.where(torch.isnan(entered) & (after < 0.9), d, entered)
    return light, after, entered


def _cloud_march(ray, b, start, jit, ds, origin, q, turn32, sun32, steps, *rest):
    """The march of rays (N) through the cloud shell: `steps` of `_step` from distances `start`
    (float32), `ds` apart, dithered by `jit`, and a last one over the (1 - jit) ds the others
    leave before the end of the span (each step covers the ds before its sample). Returns the
    light (N, 5: RGB, then the sums of w tau_column and of w, w the step's weight), the
    transmittance and the distance where each entered the cloud (NaN: never)."""
    n = ray.shape[0]
    light = torch.zeros((5, n), dtype=torch.float32, device=ray.device)
    trans = torch.ones(n, dtype=torch.float32, device=ray.device)
    entered = torch.full((n,), float("nan"), dtype=torch.float32, device=ray.device)
    for i in range(steps):
        d = start + (i + jit) * ds
        light, trans, entered = _step(d, ray, origin, b, q, turn32, sun32, ds, light, trans,
                                      entered, *rest)  # fmt: skip
    light, trans, entered = _step(start + steps * ds, ray, origin, b, q, turn32, sun32,
                                  (1 - jit) * ds, light, trans, entered, *rest)  # fmt: skip
    return light.T, trans, entered


# replayed as CUDA graphs: its 64 steps' launches in one (the per-frame cost of small images)
_CLOUD_MARCH = graphed(_cloud_march, rays=(0, 1, 2, 3, 4))


def _lat_lon(origin, rays, d, turn32):
    """Geodetic latitude and longitude (rad, float32) of the points at distances d (N,) along
    rays (N, 3) from `origin`, Earth-fixed with `turn32` (elementwise: no matrix product)."""
    p = (origin + d[:, None] * rays).to(torch.float32)
    fixed = (p[:, None, :] * turn32[None, :, :]).sum(dim=2)
    r = norm(fixed)
    lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / r, -1, 1)))
    return lat, torch.atan2(fixed[:, 1], fixed[:, 0])


@fused
def _occupied_sample(origin, rays, d, turn32, coverage_max, amplitude, edge, patch):
    lat, lon = _lat_lon(origin, rays, d, turn32)
    hit = grid_bilinear(coverage_max, lat, lon) * (1 + amplitude) > edge
    if patch is not None:  # where the patch has a share (its box, a fading patch's focus)
        hit = hit | (patch_weight(patch_coords(lat, lon, patch)[0], lat, lon, None, patch) > 0)
    return hit


def _occupied(globe, patch, origin, rays, start, stop, turn32):
    return _OCCUPIED(globe, patch, origin, rays, start, stop, turn32)[0]


def _occupied_loop(globe, patch, origin, rays, start, stop, turn32):
    """Whether each ray can meet a cloud: the dilated coverage at `skip_samples` points along
    its path can pass the edge, or the path enters the patch where it has a share (a fading
    patch: around its focus, whatever its box). Rays with a path longer than
    `skip_max_path_m` (grazing, sparse samples) always march."""
    hit = stop - start > globe.skip_max_path_m
    for j in range(globe.skip_samples):
        d = start + (j + 0.5) / globe.skip_samples * (stop - start)
        hit = hit | _occupied_sample(origin, rays, d, turn32, globe.coverage_max,
                                     globe.amplitude, globe.edge, patch)  # fmt: skip
    return (hit,)


_OCCUPIED = graphed(_occupied_loop, rays=(3, 4, 5))


@fused
def _shell_sample(origin, rays, d, turn32, top_max, patch, highest):
    lat, lon = _lat_lon(origin, rays, d, turn32)
    top = grid_bilinear(top_max, lat, lon)
    if patch is not None:
        inside, lat_p, lon_p = patch_coords(lat, lon, patch)
        top_p = (grid_bilinear(patch.top, lat_p, lon_p).float()
                 + 0.1 * grid_bilinear(patch.thick, lat_p, lon_p).float())  # fmt: skip
        share = patch_weight(inside, lat, lon, None, patch) > 0  # not the box: its share
        top = torch.where(share, torch.maximum(top, top_p), top)
    return torch.maximum(highest, top)


def _shell(globe, patch, origin, rays, start, stop, turn32):
    return _SHELL(globe, patch, origin, rays, start, stop, turn32)


def _shell_loop(globe, patch, origin, rays, start, stop, turn32):
    """The march's span of each ray: the part of [start, stop] (the shell of the highest cloud
    anywhere) below the highest cloud near the ray's path (the globe's `top_max` and the
    patch's tops where it has a share, at `skip_samples` points along it), so that low clouds
    keep the steps of a
    low shell where no storm stands near."""
    highest = torch.zeros(len(rays), dtype=torch.float32, device=rays.device)
    n = 2 * globe.skip_samples
    for j in range(n + 1):
        d = start + j / n * (stop - start)
        highest = _shell_sample(origin, rays, d, turn32, globe.top_max, patch, highest)
    radius = EARTH_RADIUS + (highest.to(torch.float64) * 1.05 + 200.0) * globe.height_scale
    b = (rays * origin).sum(dim=1)
    disc = b * b - ((origin * origin).sum() - radius * radius)
    root = torch.sqrt(torch.clamp(disc, min=0.0))
    inner_start = torch.maximum(start, torch.clamp(-b - root, min=0.0))
    inner_stop = torch.minimum(stop, -b + root)
    keep = (disc > 0) & (inner_stop > inner_start)
    return torch.where(keep, inner_start, start), torch.where(keep, inner_stop, stop)


_SHELL = graphed(_shell_loop, rays=(3, 4, 5))


def _top_at(globe, patch, fixed, footprint=None):
    """Top height and thickness (m, scaled) of the column above Earth-fixed points (seen with
    a ground `footprint`, for the patch's weight)."""
    r = norm(fixed)
    lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / r, -1, 1)))
    lon = torch.atan2(fixed[:, 1], fixed[:, 0])
    top = grid_bilinear(globe.top, lat, lon)
    thick = grid_bilinear(globe.thick, lat, lon)
    if patch is not None:  # the patch's own tops inside its box
        inside, lat_p, lon_p = patch_coords(lat, lon, patch)
        w = patch_weight(inside, lat, lon, footprint, patch)
        top = top + w * (grid_bilinear(patch.top, lat_p, lon_p).float() - top)
        thick = thick + w * (grid_bilinear(patch.thick, lat_p, lon_p).float() - thick)
    return top * globe.height_scale, thick * globe.height_scale


def aerosol_scale(globe, atm, origin, rays, ground, d_ground, turn):
    """Each ray's aerosol over the atmosphere's profile (N,, float32; atmosphere.march): the
    day's optical depth at 550 nm (globe.aod) where the ray meets the ground, or at its closest
    approach to it if it misses, over the profile's `tau550`; None without the day's map. With
    the day's share of continental species (globe.aod_continental) and the atmosphere's
    continental phase, (N, 2): the scale and that share there."""
    if getattr(globe, "aod", None) is None:
        return None
    d = torch.where(ground, d_ground, torch.clamp(-dot(rays, origin), min=0.0))
    fixed = times(origin + d[:, None] * rays, turn.T).to(torch.float32)
    lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / norm(fixed), -1, 1)))
    lon = torch.atan2(fixed[:, 1], fixed[:, 0])
    scale = grid_bilinear(globe.aod, lat, lon) * (1.0 / atm.tau550)
    share = getattr(globe, "aod_continental", None)
    if share is None or atm.phase_continental is None:
        return scale
    return torch.stack([scale, grid_bilinear(share, lat, lon)], dim=1)


def radiance(view, k, u, v, globe, atm, patch, k_rgb, samples=1, chunk=8_000_000, rays=None,
             sun_disc=True, lights=None, airglow=None):  # fmt: skip
    """Radiance (N, 3, float32) seen through pixels (u, v) (N, float64) of a camera with
    intrinsics `k` (3 x 3 float64 tensor). `view`: dict of float64 tensors "frame_from_optical"
    (3 x 3, optical axes as columns), "origin" (3,), "sun" (3,, unit) and "turn" (3 x 3, the
    rotation to the Earth-fixed frame). `samples`: rays per pixel side (sets the footprint of
    the texture reads). `rays`: unit directions (N, 3, float64) instead of the pixels' (u, v
    then only give the device; k[0, 0] is the rays per radian, for the footprint). `sun_disc`:
    draw the solar disc (off for the environment of a scene whose Sun is a light of its own).
    `lights`: radiance (3,) of the night lights at their saturation (globe.lights), seen
    through the clouds and the air; `airglow`: the night airglow's layers, [(zenith radiance
    (3,), height m, Gaussian width m)]."""
    device = u.device
    rotation, origin = view["frame_from_optical"], view["origin"]
    sun, turn = view["sun"], view["turn"]
    if rays is None:
        rays = pixel_rays(rotation, k, u, v)
    ground, d_ground = ray_sphere(origin, rays)
    albedo = ground_albedo(rays, origin, d_ground, turn, k[0, 0], float(samples), globe.ground)
    fractions = getattr(globe, "fractions", None)  # shares of open water and ice, by area
    if fractions is not None:
        fractions = ground_albedo(rays, origin, d_ground, turn, k[0, 0], float(samples),
                                  fractions)[:, :2]  # fmt: skip
    # the ground's diffuse light and its sun glint apart: under a cloud the glint, an image of
    # the Sun, passes with the direct beam's transmittance (`beam`), not the diffuse light's
    surface, specular = atm.surface(albedo, rays, ground, d_ground, origin, sun, k_rgb, turn,
                                    patch, footprint=(d_ground / k[0, 0] / samples).to(
                                        torch.float32), wind=getattr(globe, "wind", None),
                                    brdf=atm.brdf_declination(globe), split=True,
                                    fractions=fractions)  # fmt: skip
    del albedo, fractions
    # the albedo around where each ray meets the ground, for the multiple scattering
    ms_albedo = None
    if getattr(globe, "ms_albedo", None) is not None and bool(ground.any()):
        point = origin + d_ground[:, None] * rays
        fixed = times(point, turn.T).to(torch.float32)
        lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / norm(fixed), -1, 1)))
        lon = torch.atan2(fixed[:, 1], fixed[:, 0])
        ms_albedo = torch.stack([grid_bilinear(m, lat, lon) for m in globe.ms_albedo], dim=1)
        ms_albedo = torch.where(ground[:, None], ms_albedo, atm.ms_albedo)
        del point, fixed, lat, lon
    aerosol = aerosol_scale(globe, atm, origin, rays, ground, d_ground, turn)
    emission = None
    # the night lights where the Sun is (nearly) down at the ground: there the sunlit ground
    # is below ~1e-4 of their brightness (and a view of the day side never reads them)
    ground_point = origin + d_ground[:, None] * rays
    dark = ground & ((ground_point * sun).sum(dim=1) < 0.05 * norm(ground_point))
    del ground_point
    if lights is not None and bool(dark.any()) and getattr(globe, "lights", None) is not None:
        # the lights' texels (~2 km) read with the cubic B-spline: smooth when magnified,
        # their flux kept (bilinearly, each texel drew a lit square)
        glow = ground_albedo(rays, origin, d_ground, turn, k[0, 0], float(samples), globe.lights,
                             bspline=True)  # fmt: skip
        emission = torch.where(ground[:, None], glow * lights[None, :], 0.0)
        del glow
    seen = torch.ones(len(rays), dtype=torch.float32, device=device)
    cloud_light = torch.zeros((len(rays), 3), dtype=torch.float32, device=device)
    cloud_shade = torch.ones(len(rays), dtype=torch.float32, device=device)
    air_shade = torch.ones(len(rays), dtype=torch.float32, device=device)
    # the clouds' direct transmittance to the glint, the view ray's and the Sun ray's: exp(-s tau
    # (1 / mu + 1 / mu0)), s = `globe.glint_tau` (1 - g: the forward peak kept in the beam)
    beam = torch.ones(len(rays), dtype=torch.float32, device=device)
    glint_tau = float(getattr(globe, "glint_tau", 1 - globe.g))

    def veil(final):
        """The cirrus veil (its optical depth tau) at `cirrus_veil_height_m` over everything,
        non-absorbing: L = Lin_above + T_above [L_below + r max(L_veil - L_below, 0)], with the
        two-stream reflectance of an ice layer seen and lit obliquely, x = (1 - g) tau (1 / mu0 +
        1 / muv) / 2, r = x / (1 + x), L_veil = k mu0 T_sun, where the ray crosses its sphere
        (parallax and the limb included: towards the limb the veil thickens). A thin veil can
        only brighten what is below it."""
        if patch is None or patch.veil is None:
            return final
        radius = EARTH_RADIUS + atm.veil_height
        b = dot(rays, origin)
        disc = b * b - (origin @ origin - radius**2)
        d = -b - torch.sqrt(torch.clamp(disc, min=0.0))
        hit = (disc > 0) & (d > 0)
        point = origin + torch.where(hit, d, torch.zeros_like(d))[:, None] * rays
        fixed = times(point, turn.T).to(torch.float32)
        r = norm(fixed)
        lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / r, -1, 1)))
        lon = torch.atan2(fixed[:, 1], fixed[:, 0])
        inside, lat_p, lon_p = patch_coords(lat, lon, patch)
        w = patch_weight(inside & hit, lat, lon, (d / k[0, 0]).to(torch.float32), patch)
        tau = w * grid_bilinear(patch.veil, lat_p, lon_p).float()
        normal = (point / norm(point)[:, None]).to(torch.float32)
        sun32 = (sun / torch.linalg.norm(sun)).to(torch.float32)
        mu0 = torch.clamp(dot(normal, sun32), min=0.0)
        muv = torch.clamp(torch.abs((rays.to(torch.float32) * normal).sum(dim=1)), min=0.05)
        x = (1 - atm.cirrus_g) * tau * 0.5 * (1 / torch.clamp(mu0, min=0.05) + 1 / muv)
        refl = x / (1 + x)
        kk = torch.tensor(k_rgb, dtype=torch.float32, device=device)
        out = final.clone()
        part = torch.nonzero(refl > 1e-3).reshape(-1)
        if len(part):
            # the sunlight on the veil where there is one (elsewhere the point is the camera,
            # above the air, where the transmittance is integrated exactly: costly, unused)
            t_sun = atm.light_transmittance(point[part], sun)
            light = kk[None, :] * (mu0[part][:, None] * t_sun)
            lin, t_above = atm.march(origin, rays[part], d[part], sun,
                                     None if ms_albedo is None else ms_albedo[part],
                                     aerosol=None if aerosol is None else aerosol[part])
            above = lin * (math.pi * kk)[None, :]
            below = (final[part] - above) / torch.clamp(t_above, min=1e-3)
            rp = refl[part][:, None]
            lv = light.to(below.dtype)
            out[part] = above + t_above * (below + rp * torch.clamp(lv - below, min=0.0))
        return out

    def veil_shadow():
        """Transmission (N,) of the sunlight through the cirrus veil to the ground point of each
        ray: 1 - r(mu0), the veil read where the Sun ray from the ground crosses its sphere."""
        ones = torch.ones(len(rays), dtype=torch.float32, device=device)
        if patch is None or patch.veil is None:
            return ones
        p = origin + d_ground[:, None] * rays
        normal = p / norm(p)[:, None]
        sun64 = sun / torch.linalg.norm(sun)
        mu0 = torch.clamp(dot(normal, sun64.to(normal.dtype)), min=0.05)
        q = p + (atm.veil_height / mu0)[:, None] * sun64.to(p.dtype)
        fixed = times(q, turn.T).to(torch.float32)
        r = norm(fixed)
        lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / r, -1, 1)))
        lon = torch.atan2(fixed[:, 1], fixed[:, 0])
        inside, lat_p, lon_p = patch_coords(lat, lon, patch)
        w = patch_weight(inside & ground, lat, lon, (d_ground / k[0, 0]).to(torch.float32),
                         patch)  # fmt: skip
        tau = w * grid_bilinear(patch.veil, lat_p, lon_p).float()
        x = (1 - atm.cirrus_g) * tau / mu0.to(torch.float32)
        return 1 - x / (1 + x)

    def done(d0=None):
        far = torch.full_like(d_ground, 1e12)
        end = torch.where(ground, d_ground, far)
        shadow = veil_shadow()[:, None]
        lit = surface * shadow
        spec = specular * shadow
        k = torch.tensor(k_rgb, dtype=torch.float32, device=device)
        e_sun = math.pi * k
        if d0 is None:  # no ray reaches the clouds
            light, trans, straight = atm.march(origin, rays, end, sun, ms_albedo, beam=True,
                                               aerosol=aerosol)  # fmt: skip
            disc = atm.sun_disc(rays, sun, k_rgb, origin) * (end >= 1e11).to(torch.float32)[:, None]
            disc = disc * float(sun_disc)
            final = (lit + spec) * trans + disc * straight + light * math.pi * k
            if emission is not None:
                final = final + trans * emission
        else:
            in_full, t_full, straight = atm.march(origin, rays, end, sun, ms_albedo, beam=True,
                                                  aerosol=aerosol)  # fmt: skip
            in_top, t_top = atm.march(origin, rays, torch.minimum(d0, end), sun, ms_albedo,
                                      aerosol=aerosol)  # fmt: skip
            below = ((in_full - in_top) * e_sun * air_shade[:, None]
                     + t_full * cloud_shade[:, None] * lit)  # fmt: skip
            final = in_top * e_sun + t_top * cloud_light + seen[:, None] * below
            final = final + t_full * spec * beam[:, None]
            # the solar disc on the rays to space, through the air (and a cloud in front)
            disc = atm.sun_disc(rays, sun, k_rgb, origin) * (~ground).to(torch.float32)[:, None]
            final = final + seen[:, None] * straight * disc * float(sun_disc)
            if emission is not None:  # the lights through the air and the clouds
                final = final + seen[:, None] * t_full * emission
        # the airglow (at most ~1e-7 at the limb) only where the rest is faint enough for it
        # to count (1 % at most elsewhere): on the night side and against space
        floor = AIRGLOW_FLOOR * max(float(x) for x in k_rgb)  # in the camera's units
        faint = torch.nonzero(final.max(dim=1).values < floor).reshape(-1)
        if airglow and len(faint):
            pick = faint.repeat(2) if len(faint) == 1 else faint  # compiled: not one ray
            glow = 0.0
            for zenith, height, width in airglow:
                glow = glow + atm.airglow(origin, rays[pick], end[pick], zenith, height, width)
            final = final.index_add(0, faint, glow[: len(faint)])
        # the veil is composed in float64 (its difference of radiances below the haze)
        return veil(final.to(torch.float64)).to(torch.float32)

    if globe.top_m <= 0:
        return done()
    top_m = highest_top(globe, patch)  # the patch's own tops (full resolution) can be higher
    top_r = EARTH_RADIUS + (top_m + 0.1 * globe.thickness_m) * globe.height_scale + 1.0
    b = dot(rays, origin)
    disc = b * b - (origin @ origin - top_r**2)
    root = torch.sqrt(torch.clamp(disc, min=0.0))
    reach = (disc > 0) & (-b + root > 0)
    which = torch.nonzero(reach).reshape(-1)
    if len(which) == 0:
        return done()
    d0 = torch.clamp(-b - root, min=0.0)
    d1 = torch.where(ground, d_ground, -b + root)
    gen = torch.Generator(device=device).manual_seed(globe.jitter_seed)
    jitter = torch.rand(len(rays), generator=gen, device=device, dtype=torch.float64)
    cloud = globe.cloud
    k_rgb_t = constant(tuple(k_rgb), device)
    g1 = 1 - globe.g
    turn32 = turn.to(torch.float32)
    sun32 = sun.to(torch.float32)
    maps, params = _maps(globe), _params(globe, patch)
    k00 = float(k[0, 0])
    if len(which) == 1:  # the compiled kernels fail on a single ray: duplicate it
        which = which.repeat(2)
    for full in torch.tensor_split(which, -(-len(which) // chunk)):
        # only the rays that can meet a cloud march (the others: sigma = 0 at every step)
        occupied = _occupied(globe, patch, origin, rays[full], d0[full], d1[full], turn32)
        light_full = torch.zeros((3, len(full)), dtype=torch.float32, device=device)
        trans_full = torch.ones(len(full), dtype=torch.float32, device=device)
        part = full[occupied]
        single = len(part) == 1  # duplicated (compiled kernels), the copy dropped after
        if single:
            part = part.repeat(2)
        ray = rays[part]
        start, stop = _shell(globe, patch, origin, ray, d0[part], d1[part], turn32)
        ds = ((stop - start) / globe.steps).to(torch.float32)
        # the march in float32 (see _step): the distances from the start of each ray's span
        b32 = (ray * origin).sum(dim=1).to(torch.float32)
        q32 = ((origin * origin).sum() - EARTH_RADIUS**2).to(torch.float32).reshape(1)
        ray32, origin32 = ray.to(torch.float32), origin.to(torch.float32)
        start32, jit32 = start.to(torch.float32), jitter[part].to(torch.float32)
        rest = (*maps, *params, g1, k00, float(samples), cloud.atlas, cloud.levels,
                cloud.scale, k_rgb_t)  # fmt: skip
        if len(part):
            light, trans, entered = _CLOUD_MARCH(ray32, b32, start32, jit32, ds, origin32, q32,
                                                 turn32, sun32, globe.steps, *rest)  # fmt: skip
            light, acc = light.T[:3], light.T[3:]
        else:
            light = torch.zeros((3, 0), dtype=torch.float32, device=device)
            acc = torch.zeros((2, 0), dtype=torch.float32, device=device)
            trans = torch.ones(0, dtype=torch.float32, device=device)
            entered = torch.full((0,), float("nan"), dtype=torch.float32, device=device)
        entered = entered.to(torch.float64)
        if patch is not None and len(part):
            hit_cloud = ~torch.isnan(entered)
            if bool(hit_cloud.any()):
                where = torch.nonzero(hit_cloud).reshape(-1)
                pts = origin + entered[where][:, None] * ray[where]
                normal = pts / norm(pts)[:, None]
                mu0 = torch.clamp((normal * sun).sum(dim=1), min=0.0).to(torch.float32)
                factor = atm.relief_factor(pts, sun, turn, patch, mu0,
                                           (entered[where] / k00).to(torch.float32))
                light[:, where] = light[:, where] * factor[None, :]
        if single:
            light, trans, acc = light[:, :1], trans[:1], acc[:, :1]
        light_full[:, occupied] = light
        acc_full = torch.zeros((2, len(full)), dtype=torch.float32, device=device)
        acc_full[:, occupied] = acc
        trans_full[occupied] = trans
        entered_full = torch.full((len(full),), float("nan"), dtype=torch.float64, device=device)
        entered_full[occupied] = entered[: len(trans)]
        light, trans, part = light_full, trans_full, full
        # sunlight reaching the cloud where the ray enters it (the top of the shell when it
        # never reaches a 0.9 transmittance: a thin cloud)
        reach = torch.where(torch.isnan(entered_full), d0[part], entered_full)
        top_points = origin + reach[:, None] * rays[part]
        optics = atm.cloud_optics
        if optics is not None:  # the slab's angular factor from the table (cloud_optics)
            up = (top_points / norm(top_points)[:, None]).to(torch.float32)
            ray_p = rays[part].to(torch.float32)
            mu0_p = (up * sun32).sum(dim=1)
            mu_p = torch.clamp((ray_p * up).sum(dim=1).abs(), MU_MIN_VIEW, 1.0)
            # the column optical depth weighted by the light the march gathered (a uniform
            # slab's tau; a ray grazing a deck's tops gets the deck's); without light, the
            # ray's own
            tau_ray = -torch.log(torch.clamp(trans, min=1e-30)) * mu_p
            mean = acc_full[0] / torch.clamp(acc_full[1], min=1e-30)
            tau_p = torch.where(acc_full[1] > 0, mean, tau_ray)
            cos_scat = (ray_p * sun32).sum(dim=1)
            light = light * optics.factor(tau_p, mu0_p, mu_p, cos_scat, g1).T
        light = light * atm.light_transmittance(top_points, sun).T
        if globe.sky is not None:  # skylight on the cloud (not reddened by the Sun's path)
            up = top_points / norm(top_points)[:, None]
            mu_top = torch.clamp((up * sun).sum(dim=1), min=0.0).to(torch.float32)
            sky_c = torch.tensor(globe.sky, dtype=torch.float32, device=device)
            opacity = (1 - trans) * torch.sqrt(mu_top)
            sky_k = (sky_c * k_rgb_t.to(torch.float32))[:, None]
            light = light + (CLOUD_SKY_ALBEDO * opacity[None, :] * sky_k).to(light.dtype)
        # what is below a cloud is seen with its two-stream (direct plus diffuse) transmission
        # 2 / (2 + (1 - g) tau), tau = -ln trans of the ray
        seen[part] = 2 / (2 - g1 * torch.log(torch.clamp(trans, min=1e-30)))
        beam[part] = torch.clamp(trans, min=1e-30) ** glint_tau
        cloud_light[part] = light.T
        shade = torch.ones(len(part), dtype=torch.float32, device=device)
        if globe.shadows:
            hit = ground[part]
            p = (origin + d_ground[part][:, None] * rays[part]).to(torch.float32)
            normal = p / norm(p)[:, None]
            mu0 = torch.clamp((normal * sun32).sum(dim=1), min=MU_MIN)
            seen_m = (d_ground[part] / k00 / samples).to(torch.float32)  # the footprint
            top, thick = _top_at(globe, patch, times(p, turn32.T), seen_m)
            mid = torch.clamp(top - 0.5 * thick, min=0.0)
            q = p + (mid / mu0)[:, None] * sun32  # towards the Sun, at the cloud's mid height
            q = q / norm(q)[:, None] * EARTH_RADIUS  # the column below that point
            # at the ground (below the base) tau_above is the whole column of the drawn cloud
            _, column, *_ = _medium(times(q, turn32.T), torch.zeros_like(mu0), *maps,
                                    *params, seen_m)  # fmt: skip
            m = (2 + 3 * mu0) / 5
            diffuse = 2 / (2 + g1 * column / m)
            shade = torch.where(hit, diffuse, shade)
            # the Sun's direct beam through the column (the glint's way down)
            beam[part] = beam[part] * torch.where(hit, torch.exp(-glint_tau * column
                                                                 / mu0), 1.0)  # fmt: skip
            # the air under the local cloud top shares the ground's shadow: its share of the
            # scattering (mostly below the clouds) from the shell top down
            share = atm.share_below(top, float(top_r - EARTH_RADIUS))
            air_shade[part] = torch.where(hit, 1 - share + share * shade, 1.0)
        cloud_shade[part] = shade
    return done(d0)
