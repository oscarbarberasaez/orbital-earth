"""Shared GPU building blocks: constants, ray geometry, equirectangular reads, noise and blurs.

Conventions used throughout the package:

- the Earth is a sphere of radius ``EARTH_RADIUS`` (the WGS84 equatorial radius);
- equirectangular grids have row 0 at 90 N and column 0 at 180 W, pixel-is-area;
- points and rays are (N, 3) tensors in an Earth-centred frame; ``turn`` is the 3 x 3 rotation
  that takes that frame to the Earth-fixed one (the identity when rendering in ECEF);
- ray geometry runs in float64 (the cancellation of |o|^2 and R^2), texture reads in float32.
"""

import contextlib
import functools
import importlib.util
import math
import os
import threading
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from .constants import EARTH_RADIUS, POLAR_RADIUS  # noqa: F401  (re-exported)

# The WGS84 ellipsoid is rendered as the sphere of radius a in a space stretched by a / b along
# z (the stretch maps the ellipsoid onto it exactly). There the latitude of a point (its
# geocentric one, beta) is the parametric latitude of the ellipsoid, and the geodetic latitude
# of the textures is atan((a / b) tan beta). The stretch in use: 1 for a spherical Earth
SHAPE = {"stretch": 1.0}


@contextlib.contextmanager
def earth_shape(stretch):
    """Render with the ellipsoid of stretch a / b (1: a sphere) in this block."""
    old = SHAPE["stretch"]
    SHAPE["stretch"] = float(stretch)
    try:
        yield
    finally:
        SHAPE["stretch"] = old


def geodetic(lat):
    """Geodetic latitude (rad) of a latitude of the rendering space (the stretched one).
    atan2, not atan(k tan): in float32 arcsin(1) exceeds pi / 2, whose tangent is negative and
    would read the opposite pole within ~1.5 km of each pole."""
    k = SHAPE["stretch"]
    if k == 1.0:
        return lat
    return torch.clamp(torch.atan2(k * torch.sin(lat), torch.cos(lat)), -math.pi / 2, math.pi / 2)

F64, F32 = torch.float64, torch.float32
MASK32 = 0xFFFFFFFF
CORNERS = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
LUMA = (0.2126, 0.7152, 0.0722)
# level L of a texture pyramid read bilinearly averages ~2^(L+1) texels: the level for a
# footprint of F texels is log2(F) - 1, so that the filter is as wide as the footprint
MIP_BIAS = -1.0


def setting(name, default):
    """The environment variable ORBITAL_WORLDS_<name>, or ORBITAL_EARTH_<name> (its name until
    2.0.0), else `default`."""
    return os.environ.get(f"ORBITAL_WORLDS_{name}",
                          os.environ.get(f"ORBITAL_EARTH_{name}", default))  # fmt: skip


@functools.cache
def _triton_available():
    return importlib.util.find_spec("triton") is not None


def _compile_enabled():
    """torch.compile for the long elementwise chains: ORBITAL_WORLDS_COMPILE=1 forces it, 0 turns
    it off; by default it is used when Triton is installed (Linux; eager mode elsewhere)."""
    flag = setting("COMPILE", "auto").lower()
    if flag in ("0", "false", "no"):
        return False
    if flag in ("1", "true", "yes"):
        return True
    return _triton_available()


def fused(fn):
    """`fn` compiled into fused kernels (dynamic shapes) for CUDA tensors, eager otherwise.
    Compiled and eager results differ only in the last bits of floating point."""
    state = {}

    @functools.wraps(fn)
    def call(*args, **kwargs):
        # eager on the CPU; inlined when called from another compiled function (asking for a
        # compilation there would break its graph)
        if not args[0].is_cuda or torch.compiler.is_compiling():
            return fn(*args, **kwargs)
        if "fn" not in state:
            state["fn"] = torch.compile(fn, dynamic=True) if _compile_enabled() else fn
        return state["fn"](*args, **kwargs)

    return call


_GRAPHS = {"allowed": True}


def set_cuda_graphs(allowed):
    """Allow or forbid the CUDA graphs of `graphed` (the renderer sets it from its budget)."""
    _GRAPHS["allowed"] = bool(allowed)


def _graphs_enabled():
    """CUDA graphs for the render's loops: ORBITAL_WORLDS_CUDA_GRAPHS=0 turns them off; by
    default they are used with the compiled kernels, when allowed (`set_cuda_graphs`)."""
    flag = setting("CUDA_GRAPHS", "1").lower()
    return _GRAPHS["allowed"] and flag not in ("0", "false", "no") and _compile_enabled()


def ray_bucket(n, least=1024):
    """The padded size of n rays: the next of 8 to 16 sizes per octave (at most ~12 % more
    rays), at least `least`: a sequence whose ray counts change every frame reuses a few."""
    if n <= least:
        return least
    step = 1 << max(0, n.bit_length() - 4)
    return -(-n // step) * step


_GRAPH_POOL = {}
_GRAPHED = weakref.WeakSet()  # every `graphed`, for `drop_cuda_graphs`
# held while a graph is captured and while another thread puts work on the GPU (a prefetched
# patch): work from another thread during a capture invalidates it
GPU_THREADS_LOCK = threading.RLock()
# the same for a thread's short work (the server's image made behind its answer), apart: it does
# not wait for a patch being assembled. A capture takes both, this one last; no graph is
# captured by a thread that holds it
GPU_SHORT_LOCK = threading.Lock()

_PACED = threading.local()


@contextlib.contextmanager
def paced(stream):
    """In this block, this thread's work on `stream` (a CUDA stream; None: no pacing) advances
    piece by piece: `pace` waits for what it queued. A patch assembled in the background would
    otherwise queue hundreds of short kernels at once, and a frame's kernels wait behind them
    all, whatever the streams' priorities (~90 ms on an RTX 5080, Windows)."""
    old = getattr(_PACED, "stream", None)
    _PACED.stream = stream
    try:
        yield
    finally:
        _PACED.stream = old


def pace():
    """Within `paced`: wait until the GPU has done what this thread queued (without the
    interpreter's lock). Elsewhere: nothing."""
    stream = getattr(_PACED, "stream", None)
    if stream is not None:
        stream.synchronize()


def _graph_key(x):
    """What a captured graph depends on: the address of a tensor (its data is read where it
    was at the capture), the value of anything else."""
    if torch.is_tensor(x):
        return ("T", x.data_ptr(), tuple(x.shape), x.dtype, x.device.index)
    if isinstance(x, (tuple, list)):
        return (type(x).__name__, *(_graph_key(v) for v in x))
    if isinstance(x, (int, float, bool, str, type(None))):
        return x
    return ("id", id(x))


def drop_cuda_graphs():
    """Drop every captured graph of `graphed`: each holds the tensors it reads where they lie
    (a patch's grids), so a patch given up stays in memory while a graph of it is kept; the
    renderer drops them when it gives one up (the next calls capture again)."""
    for g in list(_GRAPHED):
        g.graphs.clear()
    _GRAPH_POOL.clear()  # their pool goes with the last of them: the next capture opens one


class graphed:
    """`fn(*args)` replayed as a CUDA graph on CUDA tensors (with the compiled kernels; else
    called directly). The arguments at the positions `rays` are per-ray tensors (dim 0 the
    rays, the same count in all): padded to `ray_bucket` and copied into the graph's buffers
    at each call, as are the other top-level tensors of at most `small` elements (the camera,
    the Sun); every other tensor (maps, a patch's grids) is read where it lies, and anything
    else is baked in: a change of those captures another graph (at most `keep` held). `fn`
    must not synchronise with the host. Calls of more than `max_rays` rays run directly: there
    the GPU's work outweighs the launches, and a graph would hold their memory. It returns a
    tuple of tensors; those with the padded
    ray count as dim 0 come back cut to the rays, all as copies (the next replay overwrites
    the graph's own). The graphs share one memory pool per device: their intermediates are
    dead between replays."""

    def __init__(self, fn, rays, keep=6, small=64, max_rays=1 << 20):
        self.fn, self.rays, self.keep, self.small = fn, tuple(rays), keep, small
        self.max_rays = max_rays
        self.graphs = {}  # key -> (graph, static inputs, static outputs)
        self.captures = 0
        _GRAPHED.add(self)

    def __call__(self, *args):
        first = args[self.rays[0]]
        n = first.shape[0]
        if (not (first.is_cuda and 0 < n <= self.max_rays and _graphs_enabled())
                or torch.compiler.is_compiling()):  # fmt: skip
            return self.fn(*args)
        nb = ray_bucket(n)
        per_call = [i for i, a in enumerate(args) if torch.is_tensor(a)
                    and (i in self.rays or a.numel() <= self.small)]  # fmt: skip
        key = (nb, *(("C", tuple(a.shape[1:]) if i in self.rays else tuple(a.shape), a.dtype)
                     if i in per_call else _graph_key(a) for i, a in enumerate(args)))  # fmt: skip
        entry = self.graphs.get(key)
        if entry is None:
            entry = self._capture(args, per_call, n, nb)
            if len(self.graphs) >= self.keep:
                self.graphs.pop(next(iter(self.graphs)))
            self.graphs[key] = entry
        else:
            self.graphs[key] = self.graphs.pop(key)  # most recently used last
        graph, static, outputs = entry
        for i in per_call:
            if i in self.rays:
                static[i][:n].copy_(args[i])
            else:
                static[i].copy_(args[i])
        graph.replay()
        return tuple(o[:n].clone() if o.shape[:1] == (nb,) else o.clone() for o in outputs)

    def _capture(self, args, per_call, n, nb):
        self.captures += 1
        static = list(args)
        for i in per_call:
            a = args[i]
            if i in self.rays:  # padded with copies of the first ray (finite values)
                pad = a[:1].expand(nb - n, *a.shape[1:])
                static[i] = torch.cat([a, pad]).contiguous()
            else:
                static[i] = a.clone()
        with GPU_THREADS_LOCK, GPU_SHORT_LOCK:
            return self._captured(args, static)

    def _captured(self, args, static):
        device = args[self.rays[0]].device
        pool = _GRAPH_POOL.get(device.index)
        if pool is None:
            pool = _GRAPH_POOL[device.index] = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):  # a first run off the capture (compilation, workspaces)
            self.fn(*static)
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            outputs = self.fn(*static)
        return graph, static, tuple(outputs)


def tensor(x, device, dtype=F64):
    """Host data on `device`; small arrays through pinned memory without blocking."""
    t = torch.as_tensor(np.asarray(x), dtype=dtype)
    device = torch.device(device)
    if device.type != "cuda":
        return t
    if t.numel() <= 4096:
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


@functools.lru_cache(maxsize=32)
def constant(values, device):
    """A constant vector (tuple) on `device`, copied once."""
    return tensor(values, device)


def inverse(m):
    """Inverse of a small, well-conditioned matrix without a host synchronisation."""
    return torch.linalg.inv_ex(m).inverse


def times(x, m):
    """x @ m for points x (N, 3) and a 3 x 3 matrix, as sums of products (float64 matrix
    products are slow on consumer GPUs)."""
    return x[:, 0:1] * m[0] + x[:, 1:2] * m[1] + x[:, 2:3] * m[2]


def dot(x, v):
    """x @ v for points x (N, 3) and a 3-vector."""
    return x[:, 0] * v[0] + x[:, 1] * v[1] + x[:, 2] * v[2]


def norm(x):
    """Row norms of points x (N, 3), elementwise."""
    return torch.sqrt(x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1] + x[:, 2] * x[:, 2])


def pixel_rays(frame_from_optical, k, u, v):
    """Unit rays (N, 3) through pixel coordinates u, v (N,) of a camera with intrinsics `k` and
    optical axes (x right, y down, z forward) given as the columns of `frame_from_optical`."""
    rays = times(torch.stack([u, v, torch.ones_like(u)], dim=1), inverse(k).T)
    rays = times(rays, frame_from_optical.T)
    return rays / norm(rays)[:, None]


def ray_sphere(origin, rays, radius=EARTH_RADIUS):
    """First crossing (entering from outside) of the sphere of `radius`: (hit, distance)."""
    b = dot(rays, origin)
    c = origin @ origin - radius**2
    disc = b * b - c
    distance = -b - torch.sqrt(torch.clamp(disc, min=0.0))
    return (disc > 0) & (distance > 0), distance


def grid_bilinear(grid, lat, lon):
    """Bilinear read of an equirectangular grid (H, W) at latitudes and longitudes (rad)."""
    height, width = grid.shape
    rows = torch.clamp((0.5 - lat / math.pi) * height - 0.5, 0, height - 1)
    cols = (lon / (2 * math.pi) + 0.5) * width - 0.5
    r0 = torch.clamp(torch.floor(rows).long(), max=height - 2)
    c0 = torch.floor(cols).long()
    fr, fcol = rows - r0, cols - c0
    c0 = torch.remainder(c0, width)
    c1 = torch.remainder(c0 + 1, width)

    def tap(r, c):
        return grid[r, c].to(lat.dtype)

    return (tap(r0, c0) * (1 - fr) * (1 - fcol) + tap(r0, c1) * (1 - fr) * fcol
            + tap(r0 + 1, c0) * fr * (1 - fcol) + tap(r0 + 1, c1) * fr * fcol)  # fmt: skip


def bspline_weights(f):
    """The uniform cubic B-spline's weights (four (N,) tensors) of the taps i - 1 .. i + 2 at
    a fraction f of the way from tap i to i + 1: non-negative, summing to 1, and each tap's
    kernel integrating to one texel (the mean, so a flux, is kept)."""
    g = 1 - f
    f2 = f * f
    return g * g * g / 6, (3 * f2 * f - 6 * f2 + 4) / 6, (-3 * f2 * f + 3 * f2 + 3 * f + 1) / 6, \
        f2 * f / 6


def bspline_level(lat, lon, atlas, offset, height, width, ch=0):
    """The cubic B-spline read (N,) of channel `ch` of one level of a pyramid: 4 x 4 taps,
    rows clamped at the poles, columns wrapping."""
    rows = torch.clamp((0.5 - lat / math.pi) * height - 0.5, min=0)
    rows = torch.minimum(rows, (height - 1).to(lat.dtype))
    cols = (lon / (2 * math.pi) + 0.5) * width - 0.5
    r = torch.floor(rows).long()
    c = torch.floor(cols).long()
    wr = bspline_weights(rows - r)
    wc = bspline_weights(cols - c)
    out = None
    for i in range(4):
        row = offset + torch.minimum(torch.clamp(r + (i - 1), min=0), height - 1) * width
        line = None
        for j in range(4):
            v = texel_load(atlas[row + torch.remainder(c + (j - 1), width), ch], lat.dtype) * wc[j]
            line = v if line is None else line + v
        out = line * wr[i] if out is None else out + line * wr[i]
    return out


def prefiltered(lat, lon, footprint, atlas, levels, bspline=False):
    """Trilinear read (a list of (N,) per channel) of a texture pyramid (`atlas` (n, C) with the
    (offset, height, width) of each level in `levels`) at the level of a ground `footprint` (m):
    level 0 for footprints up to about one texel. `bspline`: each level read with the cubic
    B-spline (`bspline_level`) instead of bilinearly: no texel's square drawn when magnified
    (the night lights)."""
    count = levels.shape[0]
    texel = math.pi * EARTH_RADIUS / levels[0, 1].to(lat.dtype)
    lam = torch.log2(torch.clamp(footprint / texel, min=1e-12)) + MIP_BIAS
    lam = torch.clamp(lam, 0, count - 1)
    low = torch.clamp(torch.floor(lam).long(), max=count - 2)
    t = lam - low
    channels = atlas.shape[1]
    out = None  # lists built anew, not assigned into (that breaks a compiled graph)
    for level, weight in ((low, 1 - t), (low + 1, t)):
        offset, height, width = levels[level, 0], levels[level, 1], levels[level, 2]
        if bspline:
            values = [bspline_level(lat, lon, atlas, offset, height, width, ch) * weight
                      for ch in range(channels)]  # fmt: skip
            out = values if out is None else [o + v for o, v in zip(out, values, strict=True)]
            continue
        rows = torch.clamp((0.5 - lat / math.pi) * height - 0.5, min=0)
        rows = torch.minimum(rows, (height - 1).to(lat.dtype))
        cols = (lon / (2 * math.pi) + 0.5) * width - 0.5
        r0 = torch.minimum(torch.floor(rows).long(), height - 2)
        c0 = torch.floor(cols).long()
        fr, fc_ = rows - r0, cols - c0
        c0 = torch.remainder(c0, width)
        c1 = torch.remainder(c0 + 1, width)
        row0, row1 = offset + r0 * width, offset + (r0 + 1) * width
        values = [
            (texel_load(atlas[row0 + c0, ch], lat.dtype) * (1 - fr) * (1 - fc_)
             + texel_load(atlas[row0 + c1, ch], lat.dtype) * (1 - fr) * fc_
             + texel_load(atlas[row1 + c0, ch], lat.dtype) * fr * (1 - fc_)
             + texel_load(atlas[row1 + c1, ch], lat.dtype) * fr * fc_) * weight
            for ch in range(channels)
        ]  # fmt: skip
        out = values if out is None else [o + v for o, v in zip(out, values, strict=True)]
    return out


def value_noise(points, scale_m, seed):
    """Smooth 3-D value noise in [-1, 1] at points (N, 3, m) with cells of `scale_m`, from an
    integer hash (int64 arithmetic with the wrap-around of two's complement)."""
    p = points / scale_m
    cell = torch.floor(p).long()
    frac = p - cell
    fade = frac * frac * (3 - 2 * frac)
    total = torch.zeros(len(points), dtype=points.dtype, device=points.device)
    for dx, dy, dz in CORNERS:
        h = ((cell[:, 0] + dx) * 73856093) ^ ((cell[:, 1] + dy) * 19349663)
        h = h ^ ((cell[:, 2] + dz) * 83492791)
        h = ((h ^ seed) * 2654435761) & MASK32
        value = h.to(points.dtype) / 2147483648.0 - 1.0
        weight = (
            (fade[:, 0] if dx else 1 - fade[:, 0])
            * (fade[:, 1] if dy else 1 - fade[:, 1])
            * (fade[:, 2] if dz else 1 - fade[:, 2])
        )
        total += weight * value
    return total


def blur_edge(x, sigma):
    """Gaussian blur of a (H, W) map in texels, its edges replicated (a regional patch: its
    sides are not neighbours, unlike the global grid's of `blur_wrap`)."""
    if sigma <= 0:
        return x
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()
    y = x.to(torch.float32)[None, None]
    y = F.pad(y, (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, kernel.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    return F.conv2d(y, kernel.view(1, 1, -1, 1))[0, 0]


def blur_wrap(x, sigma):
    """Gaussian blur of a (H, W) map in texels: longitude wraps, latitude rows are clamped."""
    if sigma <= 0:
        return x
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()
    y = x.to(torch.float32)[None, None]
    y = torch.cat([y[..., -r:], y, y[..., :r]], dim=-1)
    y = F.conv2d(y, kernel.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    return F.conv2d(y, kernel.view(1, 1, -1, 1))[0, 0]


def patch_coords(lat, lon, patch):
    """Whether points lie inside the box of a regional patch, and the coordinates (rad) that
    map the box onto a whole equirectangular grid, so that the global readers (grid_bilinear,
    prefiltered) read the patch's grids."""
    lat0, lat1, lon0, span = patch[0], patch[1], patch[2], patch[3]
    dlon = torch.remainder(lon - lon0, 2 * math.pi)
    inside = (lat >= lat0) & (lat <= lat1) & (dlon <= span)
    lat_p = (lat - 0.5 * (lat0 + lat1)) * (math.pi / (lat1 - lat0))
    lon_p = (dlon / span - 0.5) * (2 * math.pi)
    return inside, lat_p, lon_p


def patch_weight(inside, lat, lon, footprint, patch):
    """The patch's share (0-1) at points (lat, lon in rad; `inside` from patch_coords) seen
    with a ground `footprint` (m, or None). With the patch's `fade` (m, the global layer's
    texel): it falls from 1 at a footprint of `fade` to 0 at twice that, where the global layer
    is as fine as the view (the patch read finer than its pixels shimmered there); and it is 1
    in the patch's `focus` (lat0, lat1, lon0, span; rad: the ground the current view needs at
    full resolution, set for each frame by the renderer) falling to 0 over `feather` (rad)
    outside it. Both follow the camera, not the patch's box: a tiled product's patches
    replace each other with nothing changing where they are seen (no pop). Without `fade`: 1
    inside the box, 0 outside."""
    w = inside.to(lat.dtype)
    fade = getattr(patch, "fade", None)
    if fade is None:
        return w
    if footprint is not None:
        w = w * torch.clamp(2.0 - footprint / fade.to(lat.dtype), 0.0, 1.0)
    focus = patch.focus.to(lat.dtype)
    lat0, lat1, lon0, span = focus[0], focus[1], focus[2], focus[3]
    dlon = torch.remainder(lon - lon0 + math.pi, 2 * math.pi) - math.pi  # from its west edge
    outside = torch.maximum(torch.maximum(lat0 - lat, lat - lat1),
                            torch.maximum(-dlon, dlon - span) * torch.cos(lat))  # fmt: skip
    return w * torch.clamp(1.0 - outside / patch.feather.to(lat.dtype), 0.0, 1.0)


def srgb_decode_table():
    """(256,) float32: 8-bit sRGB code -> linear value."""
    codes = np.arange(256, dtype=np.float64) / 255.0
    return np.where(codes <= 0.04045, codes / 12.92, ((codes + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def texel_store(x, dtype):
    """Linear values `x` in the storage type of a texture: float, or uint8 holding the 8-bit
    sRGB code (the encoding of the source images; ~0.4 % steps at mid-grey)."""
    if dtype != torch.uint8:
        return x.to(dtype)
    x = torch.clamp(x.float(), 0.0, 1.0)
    v = torch.where(x <= 0.0031308, 12.92 * x, 1.055 * torch.pow(x, 1 / 2.4) - 0.055)
    return torch.round(v * 255.0).to(torch.uint8)


def texel_load(t, dtype=torch.float32):
    """The linear values of texels stored by `texel_store`."""
    if t.dtype != torch.uint8:
        return t.to(dtype)
    v = t.to(dtype) / 255.0
    return torch.where(v <= 0.04045, v / 12.92, torch.pow((v + 0.055) / 1.055, 2.4))


def mip_atlas(texture, lut):
    """Pyramid of a linear texture (each level the 2 x 2 mean of the previous one, down to
    two rows) of `texture` (H, W, 3, uint8) decoded by `lut`, flattened into one (n, 3) float32
    array, with the (offset, height, width) of each level."""
    level = lut[texture]
    blocks, levels, offset = [], [], 0
    while True:
        height, width = level.shape[:2]
        blocks.append(level.reshape(-1, 3))
        levels.append((offset, height, width))
        offset += height * width
        if height < 4 or width < 4:
            break
        level = (level[: height // 2 * 2, : width // 2 * 2]
                 .reshape(height // 2, 2, width // 2, 2, 3).astype(np.float64)
                 .mean(axis=(1, 3)).astype(np.float32))  # fmt: skip
    return np.concatenate(blocks), levels
