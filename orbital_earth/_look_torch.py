"""The camera look of `look` on PyTorch tensors (on the radiance's device): the same exposure,
balance, glare, vignetting, curve and encoding, without the radiance leaving the GPU. `look`'s
functions dispatch here when given a tensor. Results agree with the NumPy/OpenCV ones within
an 8-bit level (percentiles and medians interpolated alike; the blurs with the same kernels,
the image's edges reflected as OpenCV's default does)."""

import math

import torch
import torch.nn.functional as F

from . import look as L

_LUMA = None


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


def _blur(x, sigma):
    """Gaussian blur of (H, W, C) with the kernel out to 7 sigma (as look._blur) and the edges
    reflected without repeating the edge pixel (OpenCV's default border)."""
    r = math.ceil(7 * sigma)
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    y = x.permute(2, 0, 1)[:, None]  # (C, 1, H, W)
    h, w = y.shape[-2:]
    y = F.conv2d(y.index_select(3, _reflect101(w, r, x.device)), k.view(1, 1, 1, -1))
    y = F.conv2d(y.index_select(2, _reflect101(h, r, x.device)), k.view(1, 1, -1, 1))
    return y[:, 0].permute(1, 2, 0)


def _reflect101(n, r, device):
    """Indices of a row of n padded by r on each side, reflected about the edge pixels as many
    times as needed (OpenCV's BORDER_REFLECT_101, also when r >= n)."""
    i = torch.arange(-r, n + r, device=device)
    if n == 1:
        return torch.zeros_like(i)
    period = 2 * (n - 1)
    i = torch.remainder(i, period)
    return torch.where(i < n, i, period - i)


def _aces(x):
    return torch.clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def _encode(y):
    y = torch.clamp(y, 0, 1)
    srgb = torch.where(y <= 0.0031308, 12.92 * y, 1.055 * torch.pow(y, 1 / 2.4) - 0.055)
    return (torch.clamp(srgb, 0, 1) * 255 + 0.5).to(torch.uint8)


def camera_look(radiance, white, exposure=1.0, toe=L.TOE, balance=L.WHITE_BALANCE, blur=0.0):
    x = radiance.to(torch.float32) / float(white) * float(exposure)
    x = x * torch.tensor(balance, dtype=torch.float32, device=x.device)
    if blur > 0:
        x = _blur(x, float(blur)) if blur * 7 >= 1 else x
    if toe:
        x = x * x / (x + toe) * (1 + toe)
    bright = torch.clamp(x - 1.0, min=0.0)
    normal = torch.clamp(bright, max=L.GLARE_KNEE)
    x = x + 0.25 * (0.6 * _blur(normal, 6) + 0.4 * _blur(normal, 30))
    extra = bright - normal
    if float(extra.max()) > 0:  # the solar disc: a lens's veiling glare in wings ~ 1 / r^2
        h, w = extra.shape[:2]
        small = F.interpolate(extra.permute(2, 0, 1)[None], size=(max(h // 4, 1), max(w // 4, 1)),
                              mode="area")[0].permute(1, 2, 0)  # fmt: skip
        for sigma, weight in L.GLARE_WINGS:
            if sigma < 10:
                x = x + weight * _blur(extra, sigma)
            else:  # wide wings on a quarter-size image
                wide = F.interpolate(_blur(small, sigma / 4).permute(2, 0, 1)[None], size=(h, w),
                                     mode="bilinear", align_corners=False)[0]  # fmt: skip
                x = x + weight * wide.permute(1, 2, 0)
    h, w = x.shape[:2]
    yy = torch.arange(h, dtype=torch.float32, device=x.device)[:, None]
    xx = torch.arange(w, dtype=torch.float32, device=x.device)[None, :]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    return _encode(_aces(x * (1 - 0.18 * r2)[..., None]))


def meter(radiance, alpha=None, mode="average", balance=L.WHITE_BALANCE):
    rgb = radiance.to(torch.float32).reshape(-1, 3)
    luminance = rgb @ _luma(rgb.device)
    target = luminance[:0]
    mask = None
    if alpha is not None:
        mask = torch.as_tensor(alpha, device=rgb.device).reshape(-1) > 0.5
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
    coloured = (high > 1.0) & (high < L.GLARE_KNEE) & (high > L.COLOUR_RATIO * x.min(dim=1).values)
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
