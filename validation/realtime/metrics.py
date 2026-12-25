"""Image and clip metrics of a candidate against the reference, on PyTorch tensors (GPU when
available: a 1080p frame in milliseconds).

On the 8-bit sRGB images after the look (the candidate encoded with the reference's white):
PSNR; the absolute error in 8-bit codes (per pixel the largest over the channels: mean, 95th,
99.9th percentile, max); CIEDE2000 (scikit-image's `rgb2lab` (D65) and `deltaE_ciede2000`:
mean, 99th percentile).

On the linear radiance: the luminance error relative to the white (|Yc - Yr| / white:
percentiles; and the signed mean, a bias of brightness).

Temporal (`Temporal`): on the luma of the 8-bit codes Y (0.2126 R + 0.7152 G + 0.0722 B), the
frame-to-frame differences of the candidate dC_t against the reference's dR_t:

- flicker: RMS over the image of dC_t - dR_t (= e_t - e_{t-1}, e the candidate's error), per
  frame; also after 4 x 4 averaging (block-scale changes, where per-pixel noise averages out);
- temporal high-frequency energy: the second difference in time h = X_{t+1} - 2 X_t + X_{t-1},
  sum h_C^2 / sum h_R^2 (ratio) and sum (h_C - h_R)^2 / sum h_R^2 (excess); motion at constant
  speed has little of it, boiling and flicker much;
- pops: the largest jump of the mean error between consecutive frames (global), and the
  largest mean of dC_t - dR_t over a tile of 64 x 64 px (a local pop, e.g. a patch change).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

LUMA = (0.2126, 0.7152, 0.0722)
POP_TILE = 64


# --- colour -------------------------------------------------------------------------------------


def srgb_to_lab(u8):
    """CIE L*a*b* (H, W, 3, float64) of 8-bit sRGB (H, W, 3) as skimage.color.rgb2lab (D65)."""
    x = u8.to(torch.float64) / 255.0
    x = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    m = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                      [0.019334, 0.119193, 0.950227]], dtype=torch.float64, device=x.device)
    xyz = x @ m.T / torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64, device=x.device)
    f = torch.where(xyz > 0.008856, torch.pow(xyz.clamp(min=0), 1 / 3), 7.787 * xyz + 16 / 116)
    lab_l = 116 * f[..., 1] - 16
    return torch.stack([lab_l, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ciede2000(lab1, lab2):
    """CIEDE2000 colour difference per pixel (kL = kC = kH = 1), as
    skimage.color.deltaE_ciede2000."""
    l1, a1, b1 = lab1.unbind(-1)
    l2, a2, b2 = lab2.unbind(-1)
    cbar = 0.5 * (torch.hypot(a1, b1) + torch.hypot(a2, b2))
    c7 = cbar**7
    scale = 1 + 0.5 * (1 - torch.sqrt(c7 / (c7 + 25.0**7)))
    two_pi = 2 * math.pi

    def polar(x, y):
        t = torch.atan2(y, x)
        return torch.hypot(x, y), torch.where(t < 0, t + two_pi, t)

    cc1, h1 = polar(a1 * scale, b1)
    cc2, h2 = polar(a2 * scale, b2)
    lbar = 0.5 * (l1 + l2)
    tmp = (lbar - 50) ** 2
    l_term = (l2 - l1) / (1 + 0.015 * tmp / torch.sqrt(20 + tmp))
    cbar2 = 0.5 * (cc1 + cc2)
    c_term = (cc2 - cc1) / (1 + 0.045 * cbar2)
    h_diff = h2 - h1
    h_sum = h1 + h2
    cc = cc1 * cc2
    dh = torch.where(h_diff > math.pi, h_diff - two_pi, h_diff)
    dh = torch.where(h_diff < -math.pi, dh + two_pi, dh)
    dh = torch.where(cc == 0, torch.zeros_like(dh), dh)
    dh_term = 2 * torch.sqrt(cc) * torch.sin(dh / 2)
    hbar = h_sum
    wrap = (cc != 0) & (h_diff.abs() > math.pi)
    hbar = torch.where(wrap & (h_sum < two_pi), hbar + two_pi, hbar)
    hbar = torch.where(wrap & (h_sum >= two_pi), hbar - two_pi, hbar)
    hbar = torch.where(cc == 0, hbar * 2, hbar) * 0.5
    t = (1 - 0.17 * torch.cos(hbar - math.radians(30)) + 0.24 * torch.cos(2 * hbar)
         + 0.32 * torch.cos(3 * hbar + math.radians(6))
         - 0.20 * torch.cos(4 * hbar - math.radians(63)))  # fmt: skip
    h_term = dh_term / (1 + 0.015 * cbar2 * t)
    c7 = cbar2**7
    rc = 2 * torch.sqrt(c7 / (c7 + 25.0**7))
    dtheta = math.radians(30) * torch.exp(-(((torch.rad2deg(hbar) - 275) / 25) ** 2))
    r_term = -torch.sin(2 * dtheta) * rc * c_term * h_term
    return torch.sqrt(torch.clamp(l_term**2 + c_term**2 + h_term**2 + r_term, min=0))


def psnr(u8_a, u8_b):
    mse = float(((u8_a.to(torch.float64) - u8_b.to(torch.float64)) ** 2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)


def quantiles(x, qs):
    """np.percentile's linear interpolation (qs in 0-100) of a tensor of any size."""
    v = torch.sort(x.reshape(-1).to(torch.float64)).values
    n = v.numel()
    if n == 0:
        return [float("nan")] * len(qs)
    out = []
    for q in qs:
        pos = q / 100 * (n - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        out.append(float(v[lo] + (v[hi] - v[lo]) * (pos - lo)))
    return out


def luma(u8_or_float):
    x = u8_or_float.to(torch.float32)
    w = torch.tensor(LUMA, dtype=torch.float32, device=x.device)
    return x @ w


def ground_hit(camera, when, device):
    """Pixels (H, W) whose ray meets the WGS84 ellipsoid, on `device` (as
    examples/render_orbit.py's ground mask): the clips' exposure is metered on them."""
    from orbital_worlds.frames import as_utc

    a, polar = 6378137.0, 6356752.314245
    position, rotation = camera.in_ecef(as_utc(when))
    f64 = torch.float64
    v = torch.arange(camera.height, dtype=f64, device=device)[:, None] + 0.5
    u = torch.arange(camera.width, dtype=f64, device=device)[None, :] + 0.5
    k = camera.K
    x = ((u - k[0, 2]) / k[0, 0]).expand(camera.height, camera.width)
    y = ((v - k[1, 2]) / k[1, 1]).expand(camera.height, camera.width)
    rays = torch.stack([x, y, torch.ones_like(x)], -1) @ torch.as_tensor(rotation.T, device=device)
    squash = torch.tensor([1.0, 1.0, a / polar], dtype=f64, device=device)
    o = torch.as_tensor(position, dtype=f64, device=device) * squash
    d = rays * squash
    a2 = (d * d).sum(-1)
    b = (d @ o) / a2
    disc = b * b - (o @ o - a * a) / a2
    return (disc > 0) & (b < 0)


# --- one frame ----------------------------------------------------------------------------------


def frame_metrics(ref_u8, cand_u8, ref_rad=None, cand_rad=None, white=None):
    """Metrics of one frame (a dict). `ref_u8`, `cand_u8`: (H, W, 3) uint8 tensors; the
    radiances (H, W, 3) float tensors and the white for the linear metrics (skipped without
    them)."""
    diff = (cand_u8.to(torch.int16) - ref_u8.to(torch.int16)).abs().amax(dim=-1).to(torch.float32)
    de = ciede2000(srgb_to_lab(ref_u8), srgb_to_lab(cand_u8)).to(torch.float32)
    q = quantiles(diff, [95, 99.9])
    dq = quantiles(de, [99])
    m = {"psnr": psnr(ref_u8, cand_u8), "abs_mean": float(diff.mean()), "abs_p95": q[0],
         "abs_p999": q[1], "abs_max": float(diff.max()), "de_mean": float(de.mean()),
         "de_p99": dq[0],
         "mean_code_bias": float((cand_u8.float() - ref_u8.float()).mean())}  # fmt: skip
    if ref_rad is not None and cand_rad is not None and white:
        rel = (luma(cand_rad) - luma(ref_rad)) / float(white)
        r = quantiles(rel.abs(), [50, 95, 99, 99.9])
        m.update({"rel_p50": r[0], "rel_p95": r[1], "rel_p99": r[2], "rel_p999": r[3],
                  "rel_bias": float(rel.to(torch.float64).mean())})  # fmt: skip
    return m


# --- clips --------------------------------------------------------------------------------------


class Temporal:
    """Temporal metrics of a clip fed frame by frame (`add`), see the module."""

    def __init__(self):
        self.r = []  # the last two reference lumas (codes, float32)
        self.c = []
        self.n_d = 0
        self.n_h = 0
        self.series = {"flicker_rms": [], "flicker_rms_pool4": [], "pop_tile": [],
                       "pop_global": [], "error_mean": []}  # fmt: skip
        self.sum_hr2 = self.sum_hc2 = self.sum_dh2 = 0.0

    def add(self, ref_u8, cand_u8):
        r, c = luma(ref_u8), luma(cand_u8)
        e = c - r
        self.series["error_mean"].append(float(e.abs().mean()))
        if self.r:
            d = e - (self.c[-1] - self.r[-1])
            self.series["flicker_rms"].append(float((d * d).mean().sqrt()))
            p4 = F.avg_pool2d(d[None, None], 4)
            self.series["flicker_rms_pool4"].append(float((p4 * p4).mean().sqrt()))
            tiles = F.avg_pool2d(d[None, None], POP_TILE, ceil_mode=True)
            self.series["pop_tile"].append(float(tiles.abs().max()))
            self.series["pop_global"].append(abs(self.series["error_mean"][-1]
                                                 - self.series["error_mean"][-2]))  # fmt: skip
            self.n_d += 1
        if len(self.r) == 2:
            hr = r - 2 * self.r[-1] + self.r[-2]
            hc = c - 2 * self.c[-1] + self.c[-2]
            self.sum_hr2 += float((hr * hr).to(torch.float64).sum())
            self.sum_hc2 += float((hc * hc).to(torch.float64).sum())
            self.sum_dh2 += float(((hc - hr) ** 2).to(torch.float64).sum())
            self.n_h += 1
        self.r = (self.r + [r])[-2:]
        self.c = (self.c + [c])[-2:]

    def result(self):
        s = self.series
        out = {}
        if self.n_d:
            fl, fl4 = np.array(s["flicker_rms"]), np.array(s["flicker_rms_pool4"])
            out.update({"flicker_rms_mean": float(fl.mean()), "flicker_rms_max": float(fl.max()),
                        "flicker_pool4_mean": float(fl4.mean()),
                        "flicker_pool4_max": float(fl4.max()),
                        "pop_tile_max": float(max(s["pop_tile"])),
                        "pop_tile_frame": int(np.argmax(s["pop_tile"])) + 1,
                        "pop_global_max": float(max(s["pop_global"])),
                        "pop_global_frame": int(np.argmax(s["pop_global"])) + 1})  # fmt: skip
        if self.n_h:
            out["hf_energy_ratio"] = self.sum_hc2 / max(self.sum_hr2, 1e-9)
            out["hf_excess"] = self.sum_dh2 / max(self.sum_hr2, 1e-9)
        return out


def aggregate(per_frame):
    """Metrics of a clip from its frames' `frame_metrics`: `<k>_mean` and `<k>_worst` (PSNR its
    least, the others their largest absolute value; infinite PSNRs, identical frames, left out
    of the mean)."""
    out = {}
    for k in per_frame[0]:
        vals = np.array([p[k] for p in per_frame], np.float64)
        vals = vals[np.isfinite(vals)] if k == "psnr" else vals
        out[f"{k}_mean"] = float(vals.mean()) if vals.size else float("inf")
        if k == "psnr":
            out[f"{k}_worst"] = float(vals.min()) if vals.size else float("inf")
        else:
            out[f"{k}_worst"] = float(np.abs(vals).max())
    return out
