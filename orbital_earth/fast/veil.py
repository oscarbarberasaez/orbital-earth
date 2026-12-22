"""The cirrus veil's line-integral convolution (patch._lic) and filaments (patch.filaments) as
NVIDIA Warp kernels, one GPU thread per texel: each follows its streamline, or reads its noises,
in registers instead of passes over the whole map (a tiled patch's veil: ~0.35 s and ~0.2 s with
PyTorch, ~4000 and ~12000 PyTorch calls; here ~20 ms and two launches). The same steps and the
same reads (grid_sample: bilinear, border for the streamlines; bicubic, reflection for the
noises; align_corners) as the PyTorch code, up to rounding."""

import math

import torch
import warp as wp

from .._core import pace
from .renderer import _warp

# texels a launch: ~1 ms of GPU each (an RTX 5080), so that a frame rendered while a patch is
# assembled waits for one of them, not for the whole map (_core.pace)
LIC_BAND, FILAMENTS_BAND = 1 << 19, 1 << 21


def _launch_bands(kernel, h, w, band, inputs, stream):
    """`kernel` (its first input the band's first row) over h x w texels, by bands of rows."""
    rows = max(1, band // w)
    for r0 in range(0, h, rows):
        wp.launch(kernel, dim=(min(rows, h - r0), w), inputs=[r0, *inputs], stream=stream)
        pace()


@wp.func
def _bilinear(f: wp.array2d(dtype=wp.float32), x: float, y: float):
    h = f.shape[0]
    w = f.shape[1]
    x = wp.clamp(x, 0.0, float(w - 1))
    y = wp.clamp(y, 0.0, float(h - 1))
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    fx = x - float(x0)
    fy = y - float(y0)
    x1 = wp.min(x0 + 1, w - 1)
    y1 = wp.min(y0 + 1, h - 1)
    top = f[y0, x0] * (1.0 - fx) + f[y0, x1] * fx
    bottom = f[y1, x0] * (1.0 - fx) + f[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


@wp.kernel
def _lic_kernel(row0: int, cos2: wp.array2d(dtype=wp.float32),
                sin2: wp.array2d(dtype=wp.float32), noise: wp.array2d(dtype=wp.float32),
                steps: int, out: wp.array2d(dtype=wp.float32)):  # fmt: skip
    r, x = wp.tid()
    y = row0 + r
    total = noise[y, x]
    weight = float(1.0)
    for side in range(2):
        direction = 1.0 - 2.0 * float(side)
        px = float(x)
        py = float(y)
        d0 = 0.5 * wp.atan2(_bilinear(sin2, px, py), _bilinear(cos2, px, py))
        vx = wp.cos(d0) * direction
        vy = wp.sin(d0) * direction
        for k in range(1, steps + 1):
            px = px + vx
            py = py + vy
            a2 = 0.5 * wp.atan2(_bilinear(sin2, px, py), _bilinear(cos2, px, py))
            nx = wp.cos(a2)
            ny = wp.sin(a2)
            flip = float(1.0)
            if nx * vx + ny * vy < 0.0:  # an axial field: keep going forwards
                flip = -1.0
            vx = nx * flip
            vy = ny * flip
            wk = 0.5 * (1.0 + wp.cos(wp.pi * float(k) / float(steps + 1)))  # Hann
            total += wk * _bilinear(noise, px, py)
            weight += wk
    out[y, x] = total / weight


def lic(vec, noise, steps):
    """patch._lic's loop: `vec` (2, h, w) the doubled streak angle's cosine and sine, `noise`
    (h, w) the map smoothed along them, `steps` per side; float32 CUDA tensors, on the
    current stream. Returns (h, w) float32."""
    _warp()  # (initialised)
    h, w = noise.shape
    cos2, sin2 = (vec[i].float().contiguous() for i in range(2))
    noise = noise.float().contiguous()
    out = torch.empty((h, w), dtype=torch.float32, device=noise.device)
    stream = wp.stream_from_torch(torch.cuda.current_stream(noise.device))
    _launch_bands(_lic_kernel, h, w, LIC_BAND,
                  [wp.from_torch(cos2), wp.from_torch(sin2), wp.from_torch(noise), int(steps),
                   wp.from_torch(out)], stream)  # fmt: skip
    return out


@wp.func
def _cubic1(x: float):  # PyTorch's cubic convolution, A = -0.75, |x| <= 1
    a = -0.75
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0


@wp.func
def _cubic2(x: float):  # 1 < |x| < 2
    a = -0.75
    return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a


@wp.func
def _reflected(i: int, n: int):
    """A tap's index reflected about 0 and n - 1 (grid_sample's reflection, align_corners)."""
    span = n - 1
    j = wp.abs(i)
    flips = j // span
    extra = j - flips * span
    if flips % 2 == 0:
        return extra
    return span - extra


@wp.func
def _row(lat: wp.array2d(dtype=wp.float32), y: int, x0: int, n: int, w0: float, w1: float,
         w2: float, w3: float):  # fmt: skip
    return (lat[y, _reflected(x0 - 1, n)] * w0 + lat[y, _reflected(x0, n)] * w1
            + lat[y, _reflected(x0 + 1, n)] * w2 + lat[y, _reflected(x0 + 2, n)] * w3)  # fmt: skip


@wp.func
def _value_noise(lat: wp.array2d(dtype=wp.float32), uu: float, vv: float):
    """patch._value_noise: the lattice read bicubically at lattice coordinates (uu, vv),
    periodic (through the same normalised coordinates as grid_sample)."""
    n = lat.shape[0]
    size = float(n)
    gx = (uu - size * wp.floor(uu / size)) / (size - 1.0) * 2.0 - 1.0
    gy = (vv - size * wp.floor(vv / size)) / (size - 1.0) * 2.0 - 1.0
    x = (gx + 1.0) / 2.0 * (size - 1.0)
    y = (gy + 1.0) / 2.0 * (size - 1.0)
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    tx = x - float(x0)
    ty = y - float(y0)
    a0 = _cubic2(tx + 1.0)
    a1 = _cubic1(tx)
    a2 = _cubic1(1.0 - tx)
    a3 = _cubic2(2.0 - tx)
    r0 = _row(lat, _reflected(y0 - 1, n), x0, n, a0, a1, a2, a3)
    r1 = _row(lat, _reflected(y0, n), x0, n, a0, a1, a2, a3)
    r2 = _row(lat, _reflected(y0 + 1, n), x0, n, a0, a1, a2, a3)
    r3 = _row(lat, _reflected(y0 + 2, n), x0, n, a0, a1, a2, a3)
    return (r0 * _cubic2(ty + 1.0) + r1 * _cubic1(ty) + r2 * _cubic1(1.0 - ty)
            + r3 * _cubic2(2.0 - ty))  # fmt: skip


@wp.func
def _ridge(lat: wp.array2d(dtype=wp.float32), u: float, v: float, along: float, across: float,
           bend: float):  # fmt: skip
    """One octave of the fibres: (1 - 1.6 |n|)^3 clamped, n the noise stretched along u."""
    n = _value_noise(lat, u / along, (v + bend) / across)
    r = wp.clamp(1.0 - wp.abs(n) * 1.6, 0.0, 1.0)
    return r * r * r


@wp.kernel
def _filaments_kernel(row0: int, ang: wp.array2d(dtype=wp.float32),
                      weights: wp.array2d(dtype=wp.float32),
                      has_weights: int, warp_lat: wp.array2d(dtype=wp.float32),
                      lat16: wp.array2d(dtype=wp.float32), lat7: wp.array2d(dtype=wp.float32),
                      lat3: wp.array2d(dtype=wp.float32), pres_lat: wp.array2d(dtype=wp.float32),
                      origin_y: int, origin_x: int, dirs: wp.array(dtype=wp.vec3),
                      width: float, veil_warp: float, along: wp.vec4,
                      out: wp.array2d(dtype=wp.float32)):  # fmt: skip
    i, c = wp.tid()
    r = row0 + i
    fibres = float(0.0)
    if has_weights == 0 or weights[r, c] > 0.0:
        a = ang[r, c]
        yy = float(origin_y + r)
        xx = float(origin_x + c)
        for k in range(dirs.shape[0]):
            phi = dirs[k][0]
            t = a - phi + wp.pi / 2.0
            off = t - wp.pi * wp.floor(t / wp.pi) - wp.pi / 2.0  # axial
            wk = wp.max(1.0 - wp.abs(off) / width, 0.0)
            if wk > 0.0:
                cs = dirs[k][1]
                sn = dirs[k][2]
                u = xx * cs + yy * sn  # along the streaks
                v = -xx * sn + yy * cs  # across
                bend = _value_noise(warp_lat, u / 160.0, v / 160.0) * veil_warp
                total = (0.5 * _ridge(lat16, u, v, along[0], 16.0, bend * 16.0 * 4.0)
                         + 0.8 * _ridge(lat7, u, v, along[1], 7.0, bend * 7.0 * 4.0)
                         + 1.0 * _ridge(lat3, u, v, along[2], 3.0, bend * 3.0 * 4.0))  # fmt: skip
                pres = _value_noise(pres_lat, u / along[3], (v + bend * 40.0) / 60.0)
                pres = wp.clamp((pres + 0.35) * 1.6, 0.0, 1.0)
                fibres += wk * wp.clamp(total / 2.3 * pres, 0.0, 1.0)
    out[r, c] = fibres


def filaments(ang, weights, lattices, origin, directions, veil_warp, aspect):
    """patch.filaments: `ang` (H, W) the streak directions, `weights` (H, W) or None (computed
    only where positive), `lattices` its five (warp, three octaves, presence; 2-D float32),
    `origin` the global (row, column) of the first texel. CUDA tensors, the current stream.
    Returns (H, W) float32."""
    _warp()
    h, w = ang.shape
    ang = ang.float().contiguous()
    lat = [wp.from_torch(x.float().contiguous()) for x in lattices]
    has_weights = weights is not None
    weights = weights.float().contiguous() if has_weights else ang
    out = torch.empty((h, w), dtype=torch.float32, device=ang.device)
    # (in double on the host, rounded once: as PyTorch's code takes them)
    width = math.pi / directions
    dirs = [(k * width, math.cos(k * width), math.sin(k * width)) for k in range(directions)]
    # (a PyTorch tensor: freed in the order of the stream it is used on; a Warp array would be
    # freed on Warp's own stream, maybe before this launch has run)
    dirs = torch.tensor(dirs, dtype=torch.float32).to(ang.device)
    along = wp.vec4(*(x * aspect for x in (16.0, 7.0, 3.0, 60.0)))
    stream = wp.stream_from_torch(torch.cuda.current_stream(ang.device))
    _launch_bands(_filaments_kernel, h, w, FILAMENTS_BAND,
                  [wp.from_torch(ang), wp.from_torch(weights), int(has_weights), *lat,
                   int(origin[0]), int(origin[1]), wp.from_torch(dirs, dtype=wp.vec3),
                   float(width), float(veil_warp), along, wp.from_torch(out)], stream)  # fmt: skip
    return out
