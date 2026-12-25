"""Fast GPU wind-advection resampling for tiled patches (orbital_worlds.tiled._moved):
bilinear sampling directly from uint8 RGB + sRGB LUT -> float16 (or float16/uint8 scalar ->
float16/bool) without expanding channels to int64/float32 or allocating a 4D grid."""

import torch
import warp as wp

from .renderer import _warp


@wp.kernel
def _warp_own_u8(src: wp.array3d(dtype=wp.uint8), lut: wp.array(dtype=wp.float32),
                 src_r: wp.array2d(dtype=wp.float32), src_c: wp.array2d(dtype=wp.float32),
                 out: wp.array3d(dtype=wp.float16)):  # fmt: skip
    """Bilinear sample uint8 RGB with sRGB decode LUT (align_corners=False, border) -> float16."""
    r, c = wp.tid()
    h = src.shape[0]
    w = src.shape[1]
    y = wp.clamp(src_r[r, c] - 0.5, 0.0, float(h - 1))
    x = wp.clamp(src_c[r, c] - 0.5, 0.0, float(w - 1))
    y0 = int(wp.floor(y))
    x0 = int(wp.floor(x))
    fy = y - float(y0)
    fx = x - float(x0)
    y1 = wp.min(y0 + 1, h - 1)
    x1 = wp.min(x0 + 1, w - 1)
    w00 = (1.0 - fy) * (1.0 - fx)
    w01 = (1.0 - fy) * fx
    w10 = fy * (1.0 - fx)
    w11 = fy * fx
    for ch in range(3):
        v = (lut[int(src[y0, x0, ch])] * w00 + lut[int(src[y0, x1, ch])] * w01
             + lut[int(src[y1, x0, ch])] * w10 + lut[int(src[y1, x1, ch])] * w11)
        out[r, c, ch] = wp.float16(v)


@wp.kernel
def _warp_f16(src: wp.array2d(dtype=wp.float16), src_r: wp.array2d(dtype=wp.float32),
              src_c: wp.array2d(dtype=wp.float32), out: wp.array2d(dtype=wp.float16)):  # fmt: skip
    """Bilinear sample a scalar float16 map (align_corners=False, border) -> float16."""
    r, c = wp.tid()
    h = src.shape[0]
    w = src.shape[1]
    y = wp.clamp(src_r[r, c] - 0.5, 0.0, float(h - 1))
    x = wp.clamp(src_c[r, c] - 0.5, 0.0, float(w - 1))
    y0 = int(wp.floor(y))
    x0 = int(wp.floor(x))
    fy = y - float(y0)
    fx = x - float(x0)
    y1 = wp.min(y0 + 1, h - 1)
    x1 = wp.min(x0 + 1, w - 1)
    v = (float(src[y0, x0]) * ((1.0 - fy) * (1.0 - fx))
         + float(src[y0, x1]) * ((1.0 - fy) * fx)
         + float(src[y1, x0]) * (fy * (1.0 - fx))
         + float(src[y1, x1]) * (fy * fx))
    out[r, c] = wp.float16(v)


@wp.kernel
def _warp_bool_u8(src: wp.array2d(dtype=wp.uint8), src_r: wp.array2d(dtype=wp.float32),
                  src_c: wp.array2d(dtype=wp.float32),
                  out: wp.array2d(dtype=wp.uint8)):  # fmt: skip
    """Bilinear sample a boolean (uint8 0/1) map > 0.5 -> uint8 (0/1)."""
    r, c = wp.tid()
    h = src.shape[0]
    w = src.shape[1]
    y = wp.clamp(src_r[r, c] - 0.5, 0.0, float(h - 1))
    x = wp.clamp(src_c[r, c] - 0.5, 0.0, float(w - 1))
    y0 = int(wp.floor(y))
    x0 = int(wp.floor(x))
    fy = y - float(y0)
    fx = x - float(x0)
    y1 = wp.min(y0 + 1, h - 1)
    x1 = wp.min(x0 + 1, w - 1)
    v = (float(src[y0, x0]) * ((1.0 - fy) * (1.0 - fx))
         + float(src[y0, x1]) * ((1.0 - fy) * fx)
         + float(src[y1, x0]) * (fy * (1.0 - fx))
         + float(src[y1, x1]) * (fy * fx))
    out[r, c] = wp.uint8(1) if v > 0.5 else wp.uint8(0)


def warp_own_u8(src_u8, lut, src_r, src_c):
    _warp()
    h, w = src_r.shape
    out = torch.empty((h, w, 3), dtype=torch.float16, device=src_u8.device)
    st = wp.stream_from_torch(torch.cuda.current_stream(src_u8.device))
    wp.launch(_warp_own_u8, dim=(h, w),
              inputs=[wp.from_torch(src_u8.contiguous()), wp.from_torch(lut.contiguous()),
                      wp.from_torch(src_r.contiguous()), wp.from_torch(src_c.contiguous()),
                      wp.from_torch(out)], stream=st)  # fmt: skip
    return out


def warp_scalar_f16(src_f16, src_r, src_c):
    _warp()
    h, w = src_r.shape
    out = torch.empty((h, w), dtype=torch.float16, device=src_f16.device)
    st = wp.stream_from_torch(torch.cuda.current_stream(src_f16.device))
    wp.launch(_warp_f16, dim=(h, w),
              inputs=[wp.from_torch(src_f16.contiguous()), wp.from_torch(src_r.contiguous()),
                      wp.from_torch(src_c.contiguous()), wp.from_torch(out)],
              stream=st)
    return out


def warp_bool(src_bool, src_r, src_c):
    _warp()
    h, w = src_r.shape
    out = torch.empty((h, w), dtype=torch.uint8, device=src_bool.device)
    st = wp.stream_from_torch(torch.cuda.current_stream(src_bool.device))
    wp.launch(_warp_bool_u8, dim=(h, w),
              inputs=[wp.from_torch(src_bool.contiguous().view(torch.uint8)),
                      wp.from_torch(src_r.contiguous()), wp.from_torch(src_c.contiguous()),
                      wp.from_torch(out)], stream=st)  # fmt: skip
    return out.view(torch.bool)
