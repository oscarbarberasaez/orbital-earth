"""Fused NVIDIA Warp CUDA kernels for orbital_worlds._look_torch: replaces the @fused PyTorch
passes (_bloom_source, _wing_source, _finish, _finish_wide, _coloured) so native Windows
(without Triton) runs camera_look in a single pass per stage instead of ~20 eager intermediate
tensors (~600 MB VRAM traffic per 1080p frame)."""

import torch
import warp as wp

from .renderer import _warp


@wp.func
def _exposed_rgb(v: wp.vec3, p: wp.array(dtype=wp.float32), use_toe: int) -> wp.vec3:
    inv_w = p[0]
    exp = p[1]
    x = (v[0] / inv_w) * exp * p[2]
    y = (v[1] / inv_w) * exp * p[3]
    z = (v[2] / inv_w) * exp * p[4]
    if use_toe != 0:
        t = p[5]
        t1 = p[6]
        x = (x * x) / (x + t) * t1
        y = (y * y) / (y + t) * t1
        z = (z * z) / (z + t) * t1
    return wp.vec3(x, y, z)


@wp.func
def _tone(x: wp.vec3) -> wp.vec3:
    """look.tone: the ACES curve on the luminance, the chromaticity kept (not yet clipped:
    _srgb_u8 clips each channel to [0, 1])."""
    y = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]
    a = wp.clamp(y * (2.51 * y + 0.03) / (y * (2.43 * y + 0.59) + 0.14), 0.0, 1.0)
    return x * (a / wp.max(y, 1.0e-9))


@wp.func
def _srgb_u8(v: float, d: float) -> wp.uint8:
    """A linear display value clipped to [0, 1], sRGB and look.quantise's dithered 8-bit code
    (d: the pixel's dither)."""
    y = wp.clamp(v, 0.0, 1.0)
    if y <= 0.0031308:
        srgb = 12.92 * y
    else:
        srgb = 1.055 * wp.pow(y, 1.0 / 2.4) - 0.055
    s = wp.clamp(srgb, 0.0, 1.0) * 255.0
    amp = wp.clamp(wp.min(s, 255.0 - s), 0.0, 1.0)
    return wp.uint8(int(wp.clamp(wp.floor(s + 0.5 + amp * d), 0.0, 255.0)))


@wp.func
def _hash32(i: wp.uint32) -> wp.uint32:
    """look._hash32."""
    i = i ^ (i >> wp.uint32(16))
    i = i * wp.uint32(0x7FEB352D)
    i = i ^ (i >> wp.uint32(15))
    i = i * wp.uint32(0x846CA68B)
    return i ^ (i >> wp.uint32(16))


@wp.func
def _dither(r: int, c: int, w: int) -> float:
    """look.dither at row r, column c of a frame w pixels wide."""
    i = wp.uint32(r * w + c) * wp.uint32(2)
    u = float(_hash32(i)) + float(_hash32(i + wp.uint32(1)))
    return u / 4294967296.0 - 1.0


@wp.func
def _glare_parts(e: wp.vec3, glare_knee: float):
    """look.glare_parts of one exposed pixel: the part above the white (its colour) and the
    bloom's part of it."""
    lum = 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2]
    over = wp.max(lum - 1.0, 0.0)
    bright = e * (over / wp.max(lum, 1.0e-30))
    normal = bright * wp.min(1.0, glare_knee / wp.max(over, 1.0e-30))
    return bright, normal, over


@wp.kernel
def _bloom_source_k(rad: wp.array2d(dtype=wp.vec3), iy: wp.array(dtype=wp.int64),
                    ix: wp.array(dtype=wp.int64), p: wp.array(dtype=wp.float32), use_toe: int,
                    glare_knee: float, out_normal: wp.array3d(dtype=wp.float32),
                    out_peak: wp.array(dtype=wp.float32)):  # fmt: skip
    """Fused reflect-101 gather + expose + toe + clamp -> CHW normal & peak above glare_knee."""
    r, c = wp.tid()
    e = _exposed_rgb(rad[int(iy[r]), int(ix[c])], p, use_toe)
    bright, normal, over = _glare_parts(e, glare_knee)
    out_normal[0, r, c] = normal[0]
    out_normal[1, r, c] = normal[1]
    out_normal[2, r, c] = normal[2]
    if over > glare_knee:
        wp.atomic_max(out_peak, 0, wp.max(wp.max(bright[0], bright[1]), bright[2]))


@wp.kernel
def _wing_source_k(rad: wp.array2d(dtype=wp.vec3), iy: wp.array(dtype=wp.int64),
                   ix: wp.array(dtype=wp.int64), p: wp.array(dtype=wp.float32), use_toe: int,
                   glare_knee: float, out_extra: wp.array3d(dtype=wp.float32)):  # fmt: skip
    """Fused reflect-101 gather + expose + toe -> CHW excess above glare_knee."""
    r, c = wp.tid()
    e = _exposed_rgb(rad[int(iy[r]), int(ix[c])], p, use_toe)
    bright, normal, over = _glare_parts(e, glare_knee)
    out_extra[0, r, c] = bright[0] - normal[0]
    out_extra[1, r, c] = bright[1] - normal[1]
    out_extra[2, r, c] = bright[2] - normal[2]


@wp.kernel
def _finish_k(rad: wp.array2d(dtype=wp.vec3), glare: wp.array3d(dtype=wp.float32),
              vignette: wp.array2d(dtype=wp.float32), p: wp.array(dtype=wp.float32), use_toe: int,
              pad: int, out_srgb: wp.array3d(dtype=wp.uint8)):  # fmt: skip
    """Fused expose + add padded CHW glare + vignette + ACES on the luminance + sRGB uint8."""
    r, c = wp.tid()
    e = _exposed_rgb(rad[r, c], p, use_toe)
    v = vignette[r, c]
    pr = pad + r
    pc = pad + c
    d = _dither(r, c, rad.shape[1])
    t = _tone(wp.vec3((e[0] + glare[0, pr, pc]) * v, (e[1] + glare[1, pr, pc]) * v,
                      (e[2] + glare[2, pr, pc]) * v))  # fmt: skip
    out_srgb[r, c, 0] = _srgb_u8(t[0], d)
    out_srgb[r, c, 1] = _srgb_u8(t[1], d)
    out_srgb[r, c, 2] = _srgb_u8(t[2], d)


@wp.kernel
def _finish_wide_k(rad: wp.array2d(dtype=wp.vec3), glare: wp.array3d(dtype=wp.float32),
                   wide: wp.array3d(dtype=wp.float32), vignette: wp.array2d(dtype=wp.float32),
                   p: wp.array(dtype=wp.float32), use_toe: int, pad: int,
                   out_srgb: wp.array3d(dtype=wp.uint8)):  # fmt: skip
    """Fused expose + add padded CHW glare + wide wings + vignette + ACES on the luminance +
    sRGB uint8."""
    r, c = wp.tid()
    e = _exposed_rgb(rad[r, c], p, use_toe)
    v = vignette[r, c]
    pr = pad + r
    pc = pad + c
    d = _dither(r, c, rad.shape[1])
    t = _tone(wp.vec3((e[0] + glare[0, pr, pc] + wide[0, r, c]) * v,
                      (e[1] + glare[1, pr, pc] + wide[1, r, c]) * v,
                      (e[2] + glare[2, pr, pc] + wide[2, r, c]) * v))  # fmt: skip
    out_srgb[r, c, 0] = _srgb_u8(t[0], d)
    out_srgb[r, c, 1] = _srgb_u8(t[1], d)
    out_srgb[r, c, 2] = _srgb_u8(t[2], d)


@wp.kernel
def _coloured_k(rgb: wp.array(dtype=wp.vec3), g0: float, g1: float, g2: float, glare_knee: float,
                ratio: float, floor: float, has_bg: int, bg: wp.array(dtype=wp.uint8),
                count: wp.array(dtype=wp.int32)):  # fmt: skip
    """Count saturated background pixels above `floor` times the white (for meter)."""
    i = wp.tid()
    if has_bg != 0 and bg[i] == wp.uint8(0):
        return
    v = rgb[i]
    r = v[0] * g0
    g = v[1] * g1
    b = v[2] * g2
    hi = wp.max(wp.max(r, g), b)
    lo = wp.min(wp.min(r, g), b)
    if hi > floor and hi < glare_knee and hi > ratio * lo:
        wp.atomic_add(count, 0, 1)


@wp.kernel
def _meter_k(rad: wp.array2d(dtype=wp.vec3), alpha: wp.array2d(dtype=wp.float32), has_alpha: int,
             stride: int, nx: int, luma: wp.vec3, o: wp.vec3d, m: wp.mat33d, sun: wp.vec3d,
             ground: wp.float64, top: wp.float64, out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """One pixel in stride x stride for the metering of a live sequence: its luminance, what its
    ray meets (1 the ground, 2 the air alone, 4 a target, 0 space) and, on the ground, the cosine
    of the Sun's zenith angle (`m`: the rays' axes per pixel, `ground` and `top` the radii)."""
    i = wp.tid()
    y = i // nx
    r = y * stride + stride // 2
    c = (i - y * nx) * stride + stride // 2
    half = wp.float64(0.5)
    zero = wp.float64(0.0)
    d = m @ wp.vec3d(wp.float64(c) + half, wp.float64(r) + half, wp.float64(1.0))
    d = d / wp.length(d)
    b = wp.dot(d, o)
    oo = wp.dot(o, o)
    kind = float(0.0)
    cosine = float(0.0)
    target = False
    if has_alpha != 0:
        target = alpha[r, c] > 0.5
    disc = b * b - (oo - ground * ground)
    t = -b - wp.sqrt(wp.max(disc, zero))
    disc_top = b * b - (oo - top * top)
    if target:
        kind = 4.0
    elif disc > zero and t > zero:
        kind = 1.0
        p = o + t * d
        cosine = float(wp.max(wp.dot(p, sun) / wp.length(p), zero))
    elif disc_top > zero and -b - wp.sqrt(wp.max(disc_top, zero)) > zero:
        kind = 2.0
    out[i] = wp.vec3(wp.dot(rad[r, c], luma), kind, cosine)


_SCRATCH = {}
_STREAMS = {}


def _stream(device):
    if device.type != "cuda":
        return None
    s = torch.cuda.current_stream(device)
    stream = _STREAMS.get(s.cuda_stream)
    if stream is None:
        stream = _STREAMS[s.cuda_stream] = wp.stream_from_torch(s)
    return stream


def bloom_source(rad, iy, ix, p, toe, glare_knee):
    _warp()
    dev = rad.device
    rad32 = rad.to(torch.float32).contiguous()
    hp, wp_ = int(iy.numel()), int(ix.numel())
    key = ("norm", dev, hp, wp_)
    out = _SCRATCH.get(key)
    if out is None:
        out = _SCRATCH[key] = torch.empty((3, hp, wp_), dtype=torch.float32, device=dev)
    pk_key = ("peak", dev)
    peak = _SCRATCH.get(pk_key)
    if peak is None:
        peak = _SCRATCH[pk_key] = torch.zeros(1, dtype=torch.float32, device=dev)
    else:
        peak.zero_()
    wp.launch(
        _bloom_source_k,
        dim=(hp, wp_),
        inputs=[
            wp.from_torch(rad32, dtype=wp.vec3),
            wp.from_torch(iy.contiguous()),
            wp.from_torch(ix.contiguous()),
            wp.from_torch(p.contiguous()),
            1 if toe else 0,
            float(glare_knee),
            wp.from_torch(out),
            wp.from_torch(peak),
        ],
        device=wp.device_from_torch(dev),
        stream=_stream(dev),
    )
    return out, peak[0]


def wing_source(rad, iy, ix, p, toe, glare_knee):
    _warp()
    dev = rad.device
    rad32 = rad.to(torch.float32).contiguous()
    hp, wp_ = int(iy.numel()), int(ix.numel())
    out = torch.empty((3, hp, wp_), dtype=torch.float32, device=dev)
    wp.launch(
        _wing_source_k,
        dim=(hp, wp_),
        inputs=[
            wp.from_torch(rad32, dtype=wp.vec3),
            wp.from_torch(iy.contiguous()),
            wp.from_torch(ix.contiguous()),
            wp.from_torch(p.contiguous()),
            1 if toe else 0,
            float(glare_knee),
            wp.from_torch(out),
        ],
        device=wp.device_from_torch(dev),
        stream=_stream(dev),
    )
    return out


def finish(rad, glare_padded, vignette, p, toe, pad):
    _warp()
    dev = rad.device
    rad32 = rad.to(torch.float32).contiguous()
    h, w = rad32.shape[:2]
    out = torch.empty((h, w, 3), dtype=torch.uint8, device=dev)
    wp.launch(
        _finish_k,
        dim=(h, w),
        inputs=[
            wp.from_torch(rad32, dtype=wp.vec3),
            wp.from_torch(glare_padded.contiguous()),
            wp.from_torch(vignette.contiguous()),
            wp.from_torch(p.contiguous()),
            1 if toe else 0,
            int(pad),
            wp.from_torch(out),
        ],
        device=wp.device_from_torch(dev),
        stream=_stream(dev),
    )
    return out


def finish_wide(rad, glare_padded, wide, vignette, p, toe, pad):
    _warp()
    dev = rad.device
    rad32 = rad.to(torch.float32).contiguous()
    h, w = rad32.shape[:2]
    out = torch.empty((h, w, 3), dtype=torch.uint8, device=dev)
    wp.launch(
        _finish_wide_k,
        dim=(h, w),
        inputs=[
            wp.from_torch(rad32, dtype=wp.vec3),
            wp.from_torch(glare_padded.contiguous()),
            wp.from_torch(wide.contiguous()),
            wp.from_torch(vignette.contiguous()),
            wp.from_torch(p.contiguous()),
            1 if toe else 0,
            int(pad),
            wp.from_torch(out),
        ],
        device=wp.device_from_torch(dev),
        stream=_stream(dev),
    )
    return out


def meter_samples(rad, alpha, stride, luma, origin, rays, sun, ground, top):
    """(N, 3) float32 tensor of _meter_k over the image `rad` (H, W, 3); `alpha`: (H, W) or None;
    the rest host values. Launched, not waited for."""
    _warp()
    dev = rad.device
    rad32 = rad.to(torch.float32).contiguous()
    h, w = rad32.shape[:2]
    ny, nx = (len(range(stride // 2, n, stride)) for n in (h, w))
    out = torch.empty((ny * nx, 3), dtype=torch.float32, device=dev)
    mask = (torch.empty((1, 1), dtype=torch.float32, device=dev) if alpha is None
            else torch.as_tensor(alpha, device=dev).reshape(h, w).to(torch.float32).contiguous())
    wp.launch(
        _meter_k,
        dim=ny * nx,
        inputs=[
            wp.from_torch(rad32, dtype=wp.vec3), wp.from_torch(mask), 0 if alpha is None else 1,
            int(stride), nx, wp.vec3(*(float(v) for v in luma)), wp.vec3d(*origin),
            wp.mat33d(*rays.ravel()), wp.vec3d(*sun), wp.float64(ground), wp.float64(top),
            wp.from_torch(out, dtype=wp.vec3),
        ],
        device=wp.device_from_torch(dev),
        stream=_stream(dev),
    )
    return out


def coloured_count(rgb, gains, background, glare_knee, ratio, floor):
    _warp()
    dev = rgb.device
    rgb32 = rgb.to(torch.float32).contiguous()
    n = rgb32.shape[0]
    cnt_key = ("cnt", dev)
    cnt = _SCRATCH.get(cnt_key)
    if cnt is None:
        cnt = _SCRATCH[cnt_key] = torch.zeros(1, dtype=torch.int32, device=dev)
    else:
        cnt.zero_()
    has_bg = 1 if (background is not None and background.ndim > 0) else 0
    bg_u8 = (background.contiguous().view(torch.uint8) if has_bg
             else torch.empty(1, dtype=torch.uint8, device=dev))
    g0, g1, g2 = (float(gains[0]), float(gains[1]), float(gains[2]))
    wp.launch(
        _coloured_k,
        dim=n,
        inputs=[
            wp.from_torch(rgb32, dtype=wp.vec3),
            g0, g1, g2, float(glare_knee), float(ratio), float(floor),
            has_bg, wp.from_torch(bg_u8), wp.from_torch(cnt),
        ],
        device=wp.device_from_torch(dev),
        stream=_stream(dev),
    )
    return int(cnt[0].item())
