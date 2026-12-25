"""The camera look of `look` on PyTorch tensors (on the radiance's device): the same exposure,
balance, glare, vignetting, curve and encoding, without the radiance leaving the GPU. `look`'s
functions dispatch here when given a tensor. Results agree with the NumPy/OpenCV ones within
an 8-bit level (percentiles and medians interpolated alike; the blurs with the same kernels,
the image's edges reflected as OpenCV's default does)."""

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import look as L
from ._core import fused

_LUMA = None
_FAST_LOOK_CACHE = {}


def _fast_look(device):
    """orbital_worlds.fast.look on CUDA when warp-lang is installed, else None."""
    if device.type != "cuda":
        return None
    cached = _FAST_LOOK_CACHE.get(device.type)
    if cached is not None:
        return cached or None
    import importlib.util

    if importlib.util.find_spec("warp") is None:
        _FAST_LOOK_CACHE[device.type] = False
        return None
    from .fast import look as fl

    _FAST_LOOK_CACHE[device.type] = fl
    return fl


def _luma(device):
    global _LUMA
    if _LUMA is None or _LUMA.device != device:
        _LUMA = torch.tensor(L.LUMA, dtype=torch.float32, device=device)
    return _LUMA


def _quantile(x, q):
    """np.percentile's linear interpolation (q in 0-1) of a 1-D tensor of any size."""
    n = x.numel()
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    vals = torch.topk(x, n - lo, largest=True, sorted=True).values if n - lo < n // 2 else None
    if vals is not None:  # the upper tail only (the high percentiles of the exposure)
        a, b = vals[-1], vals[-1 - (hi - lo)] if hi > lo else vals[-1]
    else:
        s = torch.sort(x).values
        a, b = s[lo], s[hi]
    return float(a + (b - a) * (pos - lo))


def _radius(sigma):
    """Half-width of look._blur's kernel: out to 7 sigma."""
    return math.ceil(7 * sigma)


def _fft_size(n):
    """The smallest size >= n with no prime factor above 7 (fast for cuFFT and pocketfft)."""
    m = n
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


@functools.lru_cache(maxsize=32)
def _reflect_index(n, start, length, device):
    """Indices of the positions start .. start + length - 1 of a row of n reflected about its
    edge pixels as many times as needed (OpenCV's BORDER_REFLECT_101, periodic)."""
    i = torch.arange(start, start + length, device=device)
    if n == 1:
        return torch.zeros_like(i)
    period = 2 * (n - 1)
    i = torch.remainder(i, period)
    return torch.where(i < n, i, period - i)


@functools.lru_cache(maxsize=32)
def _spectrum(hp, wp, terms, device):
    """Real DFT (hp, wp // 2 + 1) of sum(weight * Gaussian) over `terms` ((sigma, weight),
    ...): look._blur's separable kernels (to 7 sigma, normalised) centred on index 0 of an
    hp x wp periodic grid. Even kernels: their DFT is real."""
    total = torch.zeros((hp, wp // 2 + 1), dtype=torch.float64)
    for sigma, weight in terms:
        r = _radius(sigma)
        t = torch.arange(-r, r + 1)
        k = torch.exp(-0.5 * (t.double() / sigma) ** 2)
        k = k / k.sum()
        ky = torch.zeros(hp, dtype=torch.float64).index_add_(0, torch.remainder(t, hp), k)
        kx = torch.zeros(wp, dtype=torch.float64).index_add_(0, torch.remainder(t, wp), k)
        total += weight * torch.fft.fft(ky).real[:, None] * torch.fft.rfft(kx).real[None, :]
    return total.to(torch.float32).to(device)


def _padded_size(h, w, terms):
    """(pad, hp, wp): the reflected border that every kernel of `terms` reads, and the FFT
    grid that holds the image with it (inside, a linear convolution, not a circular one)."""
    pad = max(_radius(sigma) for sigma, _ in terms)
    return pad, _fft_size(h + 2 * pad), _fft_size(w + 2 * pad)


def _blur_sum(x, terms):
    """sum(weight * look._blur(x, sigma)) over `terms` of (C, H, W) by FFT: the same kernels
    and border (OpenCV's reflect-101), a linear convolution of the padded image: equal up to
    the rounding of float32 FFTs (~1e-7 of the image's largest values)."""
    h, w = x.shape[-2:]
    pad, hp, wp = _padded_size(h, w, terms)
    iy = _reflect_index(h, -pad, hp, x.device)
    ix = _reflect_index(w, -pad, wp, x.device)
    padded = x.index_select(-2, iy).index_select(-1, ix)
    f = torch.fft.rfft2(padded)
    torch.view_as_real(f).mul_(_spectrum(hp, wp, terms, x.device)[..., None])
    return torch.fft.irfft2(f, s=(hp, wp))[..., pad : pad + h, pad : pad + w]


def _kernel(sigma, dtype=torch.float32, device=None):
    """look._blur's 1-D kernel: a Gaussian out to 7 sigma, normalised."""
    r = _radius(sigma)
    t = torch.arange(-r, r + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def _blur(x, sigma):
    """Gaussian blur of (H, W, C) with the kernel out to 7 sigma (as look._blur) and the edges
    reflected without repeating the edge pixel (OpenCV's default border), as direct sums
    (separable convolutions): any dynamic range."""
    r = _radius(sigma)
    k = _kernel(sigma, device=x.device)
    y = x.permute(2, 0, 1)[:, None]  # (C, 1, H, W)
    h, w = y.shape[-2:]
    y = F.conv2d(y.index_select(3, _reflect_index(w, -r, w + 2 * r, x.device)),
                 k.view(1, 1, 1, -1))  # fmt: skip
    y = F.conv2d(y.index_select(2, _reflect_index(h, -r, h + 2 * r, x.device)),
                 k.view(1, 1, -1, 1))  # fmt: skip
    return y[:, 0].permute(1, 2, 0)


def _blur_matrix(n, first, last, sigma, device):
    """(n, last - first): the blur of look._blur along a row of n (reflect-101 border) of a
    row that is zero outside first .. last - 1, as a matrix acting on that part."""
    r = _radius(sigma)
    i = torch.arange(n, device=device)[:, None].expand(n, 2 * r + 1)
    j = torch.arange(-r, r + 1, device=device)[None, :]
    src = _reflect_index(n, -r, n + 2 * r, device)[i + j + r]
    k = _kernel(sigma, device=device)[None, :].expand(n, 2 * r + 1)
    inside = (src >= first) & (src < last)
    m = torch.zeros((n, last - first), dtype=torch.float32, device=device)
    return m.index_put_((i[inside], src[inside] - first), k[inside], accumulate=True)


def _compact_blur(x, terms, box):
    """sum(weight * look._blur) of (C, H, W) that is zero outside `box` (y0, y1, x0, x1): the
    blurs' matrices times that part, direct sums in float32 (any dynamic range, no rounding
    spread over the image as an FFT's)."""
    h, w = x.shape[-2:]
    y0, y1, x0, x1 = box
    part = x[..., y0:y1, x0:x1]
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # full float32 products
    try:
        out = 0
        for sigma, weight in terms:
            ky = _blur_matrix(h, y0, y1, sigma, x.device)
            kx = _blur_matrix(w, x0, x1, sigma, x.device)
            out = out + weight * (ky @ part @ kx.T)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _box(x):
    """Bounding box (y0, y1, x0, x1) of the nonzero part of (..., H, W) (None if none)."""
    nonzero = (x != 0).reshape(-1, *x.shape[-2:]).any(0)
    rows, cols = nonzero.any(1), nonzero.any(0)
    if not bool(rows.any()):
        return None
    ar_r = torch.arange(len(rows), device=x.device)
    ar_c = torch.arange(len(cols), device=x.device)
    y0, y1, x0, x1 = torch.stack([ar_r[rows].min(), ar_r[rows].max(), ar_c[cols].min(),
                                  ar_c[cols].max()]).tolist()  # fmt: skip
    return y0, y1 + 1, x0, x1 + 1


def _tone(x):
    """look.tone: the ACES curve on the luminance, the chromaticity kept, clipped to [0, 1]."""
    luma = [float(c) for c in L.LUMA]
    y = x[..., 0] * luma[0] + x[..., 1] * luma[1] + x[..., 2] * luma[2]
    a = torch.clamp(y * (2.51 * y + 0.03) / (y * (2.43 * y + 0.59) + 0.14), 0, 1)
    return torch.clamp(x * (a / torch.clamp(y, min=1e-9))[..., None], 0, 1)


def _encode(y, d=None):
    """8-bit sRGB codes of linear values; with `d` (H, W) look.quantise's dither."""
    y = torch.clamp(y, 0, 1)
    srgb = torch.where(y <= 0.0031308, 12.92 * y, 1.055 * torch.pow(y, 1 / 2.4) - 0.055)
    if d is None:
        return (torch.clamp(srgb, 0, 1) * 255 + 0.5).to(torch.uint8)
    v = torch.clamp(srgb, 0, 1) * 255.0
    amp = torch.clamp(torch.minimum(v, 255.0 - v), 0.0, 1.0)
    return torch.clamp(torch.floor(v + 0.5 + amp * d[..., None]), 0, 255).to(torch.uint8)


def _hash32(i):
    """look._hash32 on int64 tensors of uint32 values (products taken modulo 2^32)."""
    m = 0xFFFFFFFF
    i = i ^ (i >> 16)
    i = (i * 0x7FEB352D) & m
    i = i ^ (i >> 15)
    i = (i * 0x846CA68B) & m
    return i ^ (i >> 16)


@functools.lru_cache(maxsize=8)
def _dither(h, w, device):
    """look.dither on the device (float32 (H, W))."""
    i = torch.arange(h * w, dtype=torch.int64, device=device).reshape(h, w) * 2
    u = _hash32(i).to(torch.float64) + _hash32(i + 1).to(torch.float64)
    return (u / 2.0**32 - 1.0).to(torch.float32)


# the glare of camera_look as blurs of the part above the white: a bloom of the part up to
# GLARE_KNEE times the white (`normal`), a veiling glare of the rest (`extra`: the solar disc)
# in wings, the narrow ones at full size, the wide ones on a quarter-size image (its pixels)
_BLOOM = ((6.0, 0.25 * 0.6), (30.0, 0.25 * 0.4))
_WINGS = tuple((s, w) for s, w in L.GLARE_WINGS if s < 10)
_WIDE_WINGS = tuple((s / 4, w) for s, w in L.GLARE_WINGS if s >= 10)
_FFT_RANGE = 1e6  # the wings' source by FFT up to this times the white


def _exposed(rad, p, toe):
    """The radiance over the white, times the exposure and the balance, through the toe (p:
    white, exposure, three gains, toe, 1 + toe), in look.camera_look's order of operations."""
    x = rad.to(torch.float32) / p[0] * p[1] * p[2:5]
    if toe:
        x = x * x / (x + p[5]) * p[6]
    return x


def _glare_parts(x):
    """look.glare_parts: the part above the white (its colour), the bloom's part of it and the
    luminance's excess."""
    luma = [float(c) for c in L.LUMA]
    lum = x[..., 0] * luma[0] + x[..., 1] * luma[1] + x[..., 2] * luma[2]
    over = torch.clamp(lum - 1.0, min=0.0)
    bright = x * (over / torch.clamp(lum, min=1e-30))[..., None]
    knee = torch.clamp(L.GLARE_KNEE / torch.clamp(over, min=1e-30), max=1.0)
    return bright, bright * knee[..., None], over


@fused
def _bloom_source(rad, iy, ix, p, toe):
    """The bloom's source (`normal`) on the reflect-padded FFT grid, channels first, and the
    largest channel of the part above the white where its luminance passes the knee (0 if
    nowhere: no wings)."""
    bright, normal, over = _glare_parts(_exposed(rad[iy][:, ix], p, toe))
    peak = torch.where(over > L.GLARE_KNEE, bright.amax(dim=-1), torch.zeros_like(over)).amax()
    return normal.permute(2, 0, 1).contiguous(), peak


@fused
def _wing_source(rad, iy, ix, p, toe):
    """The wings' source (`extra`, the part above GLARE_KNEE times the white) on that grid."""
    bright, normal, _ = _glare_parts(_exposed(rad[iy][:, ix], p, toe))
    return (bright - normal).permute(2, 0, 1).contiguous()


@fused
def _finish(rad, glare, vignette, p, toe, d):
    x = _exposed(rad, p, toe) + glare.permute(1, 2, 0)
    return _encode(_tone(x * vignette[..., None]), d)


@fused
def _finish_wide(rad, glare, wide, vignette, p, toe, d):
    x = _exposed(rad, p, toe) + glare.permute(1, 2, 0) + wide.permute(1, 2, 0)
    return _encode(_tone(x * vignette[..., None]), d)


@functools.lru_cache(maxsize=8)
def _vignette(h, w, device):
    yy = torch.arange(h, dtype=torch.float32, device=device)[:, None]
    xx = torch.arange(w, dtype=torch.float32, device=device)[None, :]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    return 1 - 0.18 * r2


def _params(white, exposure, balance, toe, device):
    """The look's scalars as a float32 tensor on the device, copied without waiting for it."""
    toe = float(toe or 0.0)
    p = torch.tensor([float(white), float(exposure), *map(float, balance), toe, 1.0 + toe],
                     dtype=torch.float32)  # fmt: skip
    if device.type == "cuda":
        return p.pin_memory().to(device, non_blocking=True)
    return p.to(device)


def camera_look(radiance, white, exposure=1.0, toe=L.TOE, balance=L.WHITE_BALANCE, blur=0.0):
    """look.camera_look on a tensor. The glare's blurs (Gaussians of 2 to 180 px, out to 7
    sigma) as products of spectra of the reflect-padded image: look._blur's convolutions up to
    the rounding of float32 FFTs (a solar disc's core apart, see below); around them, two
    fused passes over the image (compiled where Triton is installed).

    On CUDA, the first frame of a size also runs the glare's other branches once (the wings of
    a solar disc, and its core under a dark exposure) on a scratch frame: their compilation and
    FFT plans (~0.5-1 s each) are taken there, not by the frame of a sequence that first shows
    a pixel past the glare's knee (the Sun coming into view, or a lit pixel under an eclipse's
    exposure)."""
    if radiance.is_cuda:
        _warm(tuple(radiance.shape), radiance.dtype, radiance.device, bool(toe))
    return _camera_look(radiance, white, exposure, toe, balance, blur)


@functools.lru_cache(maxsize=16)
def _warm(shape, dtype, device, toe):
    """camera_look's glare branches run once at a frame's shape (see camera_look)."""
    rad = torch.zeros(shape, dtype=dtype, device=device)
    h, w = shape[:2]
    toe = L.TOE if toe else 0.0
    for peak in (5.0 * L.GLARE_KNEE, 100.0 * _FFT_RANGE):  # the wings; the core besides
        rad[h // 2, w // 2] = peak
        _camera_look(rad, 1.0, 1.0, toe, L.WHITE_BALANCE, 0.0)
    return True


def _camera_look(radiance, white, exposure, toe, balance, blur):
    device = radiance.device
    rad = radiance
    p = _params(white, exposure, balance, toe, device)
    if blur > 0 and blur * 7 >= 1:  # the optics' blur, before the toe: of the exposed radiance
        x = rad.to(torch.float32) / float(white) * float(exposure)
        rad = _blur(x * torch.tensor(balance, dtype=torch.float32, device=device), float(blur))
        rad = rad.contiguous()
        p = _params(1.0, 1.0, (1.0, 1.0, 1.0), toe, device)
    h, w = rad.shape[:2]
    pad, hp, wp = _padded_size(h, w, _BLOOM + _WINGS)
    iy, ix = _reflect_index(h, -pad, hp, device), _reflect_index(w, -pad, wp, device)
    toe = bool(toe)
    fl = _fast_look(device)
    if fl is not None:
        normal, peak = fl.bloom_source(rad, iy, ix, p, toe, L.GLARE_KNEE)
    else:
        normal, peak = _bloom_source(rad, iy, ix, p, toe)
    spectrum = torch.fft.rfft2(normal)
    torch.view_as_real(spectrum).mul_(_spectrum(hp, wp, _BLOOM, device)[..., None])
    vignette = _vignette(h, w, device)
    peak = float(peak)
    if not peak > L.GLARE_KNEE:  # no solar disc in the frame: no wings
        glare_full = torch.fft.irfft2(spectrum, s=(hp, wp))
        if fl is not None:
            return fl.finish(rad, glare_full, vignette, p, toe, pad)
        return _finish(rad, glare_full[:, pad : pad + h, pad : pad + w], vignette, p, toe,
                       _dither(h, w, device))  # fmt: skip
    if fl is not None:
        extra = fl.wing_source(rad, iy, ix, p, toe, L.GLARE_KNEE)
    else:
        extra = _wing_source(rad, iy, ix, p, toe)
    # the wings' source up to _FFT_RANGE times the white by FFT; above it (a solar disc's
    # core under a dark exposure) on its bounding box as direct sums: the rounding of an FFT,
    # ~1e-7 of the largest value, is spread over the whole image
    core = None
    if peak - L.GLARE_KNEE > _FFT_RANGE:
        core = (extra - torch.clamp(extra, max=_FFT_RANGE))[:, pad : pad + h, pad : pad + w]
        extra = torch.clamp(extra, max=_FFT_RANGE)
    torch.view_as_real(spectrum).addcmul_(torch.view_as_real(torch.fft.rfft2(extra)),
                                          _spectrum(hp, wp, _WINGS, device)[..., None])
    glare_full = torch.fft.irfft2(spectrum, s=(hp, wp))
    wide = _blur_sum(_quarter(extra[None, :, pad : pad + h, pad : pad + w]), _WIDE_WINGS)
    if core is not None:
        small = _quarter(core[None])
        wide = wide + _compact_blur(small, _WIDE_WINGS, _box(small))
    wide = F.interpolate(wide, size=(h, w), mode="bilinear", align_corners=False)[0]
    if core is not None:
        wide = wide + _compact_blur(core, _WINGS, _box(core))
    if fl is not None:
        return fl.finish_wide(rad, glare_full, wide, vignette, p, toe, pad)
    return _finish_wide(rad, glare_full[:, pad : pad + h, pad : pad + w], wide, vignette, p, toe,
                        _dither(h, w, device))  # fmt: skip


def _quarter(x):
    """look's INTER_AREA quarter size of (1, C, H, W)."""
    h, w = x.shape[-2:]
    if h % 4 == 0 and w % 4 == 0:  # 4 x 4 means
        return F.avg_pool2d(x, 4)
    return F.interpolate(x, size=(max(h // 4, 1), max(w // 4, 1)), mode="area")


def _sorted_at(s, n, q):
    """_quantile of the first n values of an ascending `s`: its two order statistics read
    with one wait, interpolated on the host with the same float32 operations."""
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    a, b = np.array(torch.stack([s[lo], s[min(lo + 1, n - 1)]]).tolist(), np.float32)
    return float(a + (b - a) * np.float32(pos - lo))


@fused
def _coloured(rgb, gains, background):
    """How many background pixels _spare_colour counts as a band of saturated colour."""
    r, g, b = rgb[:, 0] * gains[0], rgb[:, 1] * gains[1], rgb[:, 2] * gains[2]
    high = torch.maximum(torch.maximum(r, g), b)
    low = torch.minimum(torch.minimum(r, g), b)
    coloured = (high > L.COLOUR_FLOOR) & (high < L.GLARE_KNEE) & (high > L.COLOUR_RATIO * low)
    return (coloured & background).sum()


def meter(radiance, alpha=None, mode="average", balance=L.WHITE_BALANCE):
    """look.meter on a tensor: the same order statistics (exact), all read from one sort of
    the background's luminance (no selection of pixels, a few waits for single values)."""
    rgb = radiance.to(torch.float32).reshape(-1, 3)
    luminance = rgb @ _luma(rgb.device)
    n = luminance.numel()
    background = None
    n_target = 0
    if alpha is not None:
        background = torch.as_tensor(alpha, device=rgb.device).reshape(-1) <= 0.5
        n_target = n - int(background.sum())
    if mode != "average":
        return _meter_by_selection(rgb, luminance, background, mode, balance)
    peak = 0.0
    if n_target >= L.MIN_TARGET_PX:
        peak = _quantile(luminance[~background], 0.99)
    if n_target == n:  # the target fills the frame: its highlights (no median of nothing)
        return peak / L.TARGET_LEVEL if peak > 0 else None
    nb = n - n_target
    # the background ascending, the target's pixels after it
    s = torch.sort(luminance if n_target == 0 else
                   torch.where(background, luminance, math.inf)).values[:nb]  # fmt: skip
    reference = peak if peak > 0 else _sorted_at(s, nb, 0.995)
    if reference <= 0:
        return None
    # the lit background is the top of the sorted one: its median is one of its order
    # statistics
    lit = int((s > 1e-2 * reference).sum())
    if lit < L.MIN_LIT_FRACTION * nb:
        return peak / L.TARGET_LEVEL if peak > 0 else None
    white = _sorted_at(s[nb - lit :], lit, 0.5) / L.MID_GREY
    fl = _fast_look(rgb.device)
    if fl is not None:
        gains_np = np.float32(balance) / np.float32(white)
        coloured = fl.coloured_count(rgb, gains_np, background, L.GLARE_KNEE, L.COLOUR_RATIO,
                                     L.COLOUR_FLOOR)  # fmt: skip
    else:
        gains = torch.tensor(np.float32(balance) / np.float32(white), device=rgb.device)
        coloured = int(_coloured(rgb, gains, background if background is not None else
                                 torch.ones((), dtype=torch.bool, device=rgb.device)))  # fmt: skip
    if np.float32(coloured) / np.float32(nb) < L.COLOUR_AREA:
        return white
    return _spare_colour(rgb if background is None else rgb[background], white, balance)


def target_peak(radiance, alpha):
    """look.target_peak on a tensor."""
    rgb = radiance.to(torch.float32).reshape(-1, 3)
    target = (rgb @ _luma(rgb.device))[torch.as_tensor(alpha, device=rgb.device).reshape(-1) > 0.5]
    return _quantile(target, 0.99) if target.numel() >= L.MIN_TARGET_PX else 0.0


def _meter_by_selection(rgb, luminance, background, mode, balance):
    """look.meter by selecting the pixels and sorting each set (the "highlights" mode)."""
    target = luminance[:0]
    mask = None
    if background is not None:
        mask = ~background
        target, luminance = luminance[mask], luminance[~mask]
    if mode == "highlights":
        luminance = luminance[luminance > 0]
        return _quantile(luminance, 0.999) if luminance.numel() else None
    peak = _quantile(target, 0.99) if target.numel() >= L.MIN_TARGET_PX else 0.0
    reference = peak if peak > 0 else (_quantile(luminance, 0.995) if luminance.numel() else 0.0)
    if reference <= 0:
        return None
    lit = luminance[luminance > 1e-2 * reference]
    if lit.numel() >= L.MIN_LIT_FRACTION * luminance.numel():
        white = _quantile(lit, 0.5) / L.MID_GREY
        return _spare_colour(rgb if mask is None else rgb[~mask], white, balance)
    return peak / L.TARGET_LEVEL if peak > 0 else None


def _spare_colour(rgb, white, balance=L.WHITE_BALANCE):
    x = rgb * (torch.tensor(balance, dtype=torch.float32, device=rgb.device) / white)
    high = x.max(dim=1).values
    coloured = ((high > L.COLOUR_FLOOR) & (high < L.GLARE_KNEE)
                & (high > L.COLOUR_RATIO * x.min(dim=1).values))  # fmt: skip
    if float(coloured.float().mean()) < L.COLOUR_AREA:
        return white
    return white * max(1.0, _quantile(high[coloured], 0.995) / L.COLOUR_LEVEL)


def auto_balance(radiance, alpha=None, percentile=30.0):
    rgb = radiance.to(torch.float32).reshape(-1, 3)
    if alpha is not None:
        rgb = rgb[torch.as_tensor(alpha, device=rgb.device).reshape(-1) <= 0.5]
    luminance = rgb @ _luma(rgb.device)
    threshold = _quantile(luminance, percentile / 100.0)
    lit = rgb[(luminance >= threshold) & (luminance > 1e-12)]
    if len(lit) == 0:
        return None
    m = torch.stack([torch.tensor(_quantile(lit[:, c], 0.5)) for c in range(3)])
    if bool((m <= 0).any()):
        return None
    return (float(m[1] / m[0]), 1.0, float(m[1] / m[2]))


def photo_look(radiance, exposure_time, f_number, iso, k_luminance=1.0, response="iso",
               balance=L.WHITE_BALANCE):  # fmt: skip
    rgb = radiance.to(torch.float32)
    luma = _luma(rgb.device)
    lum = rgb @ luma
    exposure = lum / k_luminance * L.SUN_PANEL_CD_M2 * exposure_time * iso / f_number**2
    e18, gamma = L.RESPONSES[response]
    y = L.SOS_GREY * torch.pow(torch.clamp(exposure, min=0) / e18, gamma)
    y = y / torch.pow(1 + y**8, 1 / 8)
    gains = torch.tensor(balance, dtype=torch.float32, device=rgb.device)
    chroma = rgb * gains / torch.clamp((rgb * gains) @ luma, min=1e-20)[..., None]
    return _encode(chroma * y[..., None])
