"""Backward Monte Carlo of the radiance leaving the top of a spherical-shell atmosphere (the
profiles of orbital_worlds.Atmosphere's defaults), per unit solar irradiance: the generator of
tests/data/mc_toa.json, written apart from the renderer (it reads only the coefficients).

Geometry: a spherical Earth R0, the atmosphere's top at R0 + 100 km, a camera 420 km up looking
at the ground point (0, 0, R0) at a given view zenith and azimuth; the Sun at infinity.

Estimator: delta (Woodcock) tracking with a constant majorant, a collision estimator with
next-event estimation of the Sun (its optical depth by Gauss-Legendre quadrature, the Earth
blocking), a Lambertian ground traced with albedo 1 and the number of ground reflections k
recorded, so the radiance for any albedo A is sum_k A^k c_k. Contributions are told apart by
the first event seen from the camera (atmosphere: path radiance; ground: the ground's light
seen through the air).

The aerosol's phase function is the atmosphere's: its table (aerosol_phase "mie", the default:
per channel, read linearly in the angle as the renderer reads it; sampled by choosing a 0.25 deg
interval by its share of the scattering, then the cosine uniformly within it, the photon's
weight times the table over that piecewise-uniform density) or Henyey-Greenstein ("hg",
sampled exactly). `--aerosol-scale k`: the aerosol's coefficients times k (the renderer's
march(aerosol=k), the day's optical depth over the profile's).

    python validation/_mc_shell.py out.json n_batch photons_per_batch [vza,vza,...]
        [--aerosol-scale k]

16 M photons per view and channel (n_batch 16, 1 M a batch): ~30-60 min on one GPU
(MC_DEVICE=cpu and MC_THREADS: on the CPU).
"""

import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from orbital_worlds._core import EARTH_RADIUS as R0
from orbital_worlds.atmosphere import Atmosphere  # only to read the coefficients

dev = torch.device(os.environ.get("MC_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
if dev.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.4)
else:
    torch.set_num_threads(int(os.environ.get("MC_THREADS", "8")))
f64 = torch.float64


def phase_digest(table):
    """SHA-256 of a phase table (its float32 values), or None (Henyey-Greenstein)."""
    if table is None:
        return None
    return hashlib.sha256(table.detach().cpu().float().numpy().tobytes()).hexdigest()


def parameters(atm, scale=1.0):
    """The coefficients the Monte Carlo reads (the aerosol's times `scale`)."""
    return dict(
        ray=atm.rayleigh.double().tolist(), Hr=atm.h_rayleigh,
        ext=(atm.ext_rgb.double() * scale).tolist(), sca=(atm.sca_rgb.double() * scale).tolist(),
        Hm=atm.h_mie, bg=atm.bg_ratio, Hb=atm.h_bg, oz=atm.ozone.double().tolist(), g=atm.g,
        top=atm.top, phase=atm.aerosol_phase, phase_sha256=phase_digest(atm.phase_table),
        aerosol_scale=scale,
    )


SCALE = 1.0
if "--aerosol-scale" in sys.argv:
    _k = sys.argv.index("--aerosol-scale")
    SCALE = float(sys.argv[_k + 1])
    del sys.argv[_k : _k + 2]
A0 = Atmosphere()  # defaults: maritime aerosol
P = parameters(A0, SCALE)
TAB = None  # the aerosol's phase table (3, n), mean 1 over the sphere, theta 0 .. 180 deg
if A0.phase_table is not None:
    TAB = A0.phase_table.double().to(dev)
    NT = TAB.shape[1]
    STEP = A0.phase_step
    # each interval's share of the scattering: the integral of the table read linearly in the
    # angle, times sin(theta), 32 points per interval
    _t = torch.linspace(0, math.pi, 32 * (NT - 1) + 1, dtype=f64, device=dev)
    _x = _t / STEP
    _i = torch.clamp(torch.floor(_x).long(), 0, NT - 2)
    _f = (_x - _i)[None, :] * TAB[:, _i + 1] + (1 - (_x - _i))[None, :] * TAB[:, _i]
    _y = (_f * torch.sin(_t)[None, :]).reshape(3, -1)
    _y = 0.5 * (_y[:, 1:] + _y[:, :-1]) * (_t[1] - _t[0])  # trapezoids
    SHARE = _y.reshape(3, NT - 1, 32).sum(-1)
    SHARE = SHARE / SHARE.sum(1, keepdim=True)
    CDF = torch.cat([torch.zeros(3, 1, dtype=f64, device=dev), torch.cumsum(SHARE, 1)], 1)
    _theta = torch.arange(NT, dtype=f64, device=dev) * STEP
    COS = torch.cos(_theta)
    COS[-1] = -1.0
TOP = R0 + P["top"]
CAM_ALT = 420e3
KMAX = 6  # ground-reflection count 0..5 kept (A^6 <= 1e-5 for A <= 0.15)

# Gauss-Legendre nodes on [0, 1]
NQ = 64
_x, _w = np.polynomial.legendre.leggauss(NQ)
GLU = torch.tensor(0.5 * (_x + 1), dtype=f64, device=dev)
GLW = torch.tensor(0.5 * _w, dtype=f64, device=dev)


def coeffs(h, c):
    """(sigma_R, sigma_aer_sca, sigma_ext) at heights h for channel c (own implementation)."""
    h = torch.clamp(h, min=0.0)
    sr = P["ray"][c] * torch.exp(-h / P["Hr"])
    dens = torch.exp(-h / P["Hm"]) + P["bg"] * torch.exp(-h / P["Hb"])
    sa = P["sca"][c] * dens
    oz = P["oz"][c] * torch.clamp(1 - torch.abs(h - 25_000.0) / 15_000.0, min=0.0)
    return sr, sa, sr + P["ext"][c] * dens + oz


def majorant(c):
    return P["ray"][c] + P["ext"][c] * (1 + P["bg"]) + P["oz"][c] + 1e-12


def sun_trans(x, s, c, nq_map=3):
    """Transmittance (M,) from points x (M,3) to the Sun s (3,) up to the top; 0 if the Earth
    blocks the ray. Quadrature in u with d = L u^3 (crowded near the point)."""
    b = x @ s
    xx = (x * x).sum(1)
    blocked = (b < 0) & (b * b - (xx - R0 * R0) > 0)
    L = -b + torch.sqrt(torch.clamp(b * b - (xx - TOP * TOP), min=0.0))
    d = L[:, None] * GLU[None, :] ** nq_map
    jac = L[:, None] * nq_map * GLU[None, :] ** (nq_map - 1)
    r = torch.sqrt(xx[:, None] + 2 * d * b[:, None] + d * d)
    _, _, st = coeffs(r - R0, c)
    tau = (st * jac * GLW[None, :]).sum(1)
    return torch.where(blocked, 0.0, torch.exp(-tau))


def p_rayleigh(mu):
    return 3.0 / (16 * math.pi) * (1 + mu * mu)


def p_hg(mu, g):
    return (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g * mu) ** 1.5)


def p_aer(mu, c, g):
    """The aerosol's phase (per sr) of channel c: its table read linearly in the angle (or
    Henyey-Greenstein)."""
    if TAB is None:
        return p_hg(mu, g)
    x = torch.arccos(torch.clamp(mu, -1, 1)) / STEP
    i = torch.clamp(torch.floor(x).long(), 0, NT - 2)
    w = x - i
    return (TAB[c][i] * (1 - w) + TAB[c][i + 1] * w) / (4 * math.pi)


def sample_aer(xi, xj, c, g):
    """(mu, weight): a scattering cosine and the factor of the photon's weight. The table: an
    interval by its share (xi), the cosine uniform within it (xj), the weight the phase over
    that density. Henyey-Greenstein: exact, weight 1."""
    if TAB is None:
        return sample_hg(xi, g), torch.ones_like(xi)
    cdf = CDF[c]
    i = torch.clamp(torch.searchsorted(cdf, xi.contiguous()) - 1, 0, NT - 2)
    hi, lo = COS[i], COS[i + 1]
    mu = lo + xj * (hi - lo)
    density = SHARE[c][i] / (2 * math.pi * (hi - lo))  # per sr
    return mu, p_aer(mu, c, g) / density


def sample_rayleigh(xi):
    q = 4 - 8 * xi
    s = torch.sqrt(q * q / 4 + 1)
    a, b = -q / 2 + s, -q / 2 - s
    return torch.sign(a) * torch.abs(a) ** (1 / 3) + torch.sign(b) * torch.abs(b) ** (1 / 3)


def sample_hg(xi, g):
    t = (1 - g * g) / (1 - g + 2 * g * xi)
    return torch.clamp((1 + g * g - t * t) / (2 * g), -1, 1)


def rotate(d, mu, phi):
    """Direction at polar cosine mu, azimuth phi about unit d (M,3)."""
    ref = torch.zeros_like(d)
    use_x = torch.abs(d[:, 2]) > 0.9
    ref[:, 0] = use_x.to(f64)
    ref[:, 2] = (~use_x).to(f64)
    t = torch.linalg.cross(d, ref)
    t = t / torch.linalg.norm(t, dim=1, keepdim=True)
    u = torch.linalg.cross(d, t)
    sn = torch.sqrt(torch.clamp(1 - mu * mu, min=0.0))
    side = torch.cos(phi)[:, None] * t + torch.sin(phi)[:, None] * u
    out = mu[:, None] * d + sn[:, None] * side
    return out / torch.linalg.norm(out, dim=1, keepdim=True)


def geometry(vza_deg, vaz_deg=0.0):
    """Camera position and ray direction for view zenith/azimuth at the target (0,0,R0)."""
    tv, pv = math.radians(vza_deg), math.radians(vaz_deg)
    v = torch.tensor([math.sin(tv) * math.cos(pv), math.sin(tv) * math.sin(pv), math.cos(tv)],
                     dtype=f64, device=dev)
    p0 = torch.tensor([0.0, 0.0, R0], dtype=f64, device=dev)
    # |p0 + D v| = R0 + CAM_ALT
    b = p0 @ v
    D = -b + math.sqrt(b * b - (R0 * R0 - (R0 + CAM_ALT) ** 2))
    cam = p0 + D * v
    return cam, -v, D


def sun_dir(sza_deg, saz_deg):
    ts, ps = math.radians(sza_deg), math.radians(saz_deg)
    return torch.tensor([math.sin(ts) * math.cos(ps), math.sin(ts) * math.sin(ps), math.cos(ts)],
                        dtype=f64, device=dev)


def run_batch(cam, ray, suns, c, N, gen, max_iter=100000):
    """One batch of N camera paths. Returns per-photon tallies:
    acc (N, S, 2, KMAX): contributions by first-event type (0 atm, 1 ground) and k;
    ss (N, S): first event atmospheric, its NEE (single scattering);
    o2 (N, S): second event atmospheric after an atmospheric first, k = 0 (2nd order, black)."""
    S = suns.shape[0]
    mj = majorant(c)
    g = P["g"]
    acc = torch.zeros((N, S, 2, KMAX), dtype=torch.float32, device=dev)
    ss = torch.zeros((N, S), dtype=torch.float32, device=dev)
    o2 = torch.zeros((N, S), dtype=torch.float32, device=dev)
    # start at the top of the atmosphere along the ray
    b = cam @ ray
    t0 = -b - math.sqrt(b * b - (cam @ cam - TOP * TOP))
    x = (cam + (t0 + 1e-3) * ray).expand(N, 3).clone()
    d = ray.expand(N, 3).clone()
    w = torch.ones(N, dtype=f64, device=dev)
    idx = torch.arange(N, device=dev)
    nev = torch.zeros(N, dtype=torch.long, device=dev)  # real events so far
    ng = torch.zeros(N, dtype=torch.long, device=dev)  # ground reflections so far
    first = torch.zeros(N, dtype=torch.long, device=dev)  # type of the first event
    it = 0
    while len(idx) and it < max_iter:
        it += 1
        M = len(idx)
        rnd = torch.rand((M, 6), dtype=f64, device=dev, generator=gen)
        bb = (x * d).sum(1)
        xx = (x * x).sum(1)
        gdisc = bb * bb - (xx - R0 * R0)
        hit_g = (bb < 0) & (gdisc > 0)
        dg = torch.where(hit_g, -bb - torch.sqrt(torch.clamp(gdisc, min=0.0)), math.inf)
        dtop = -bb + torch.sqrt(torch.clamp(bb * bb - (xx - TOP * TOP), min=0.0))
        dt = -torch.log(rnd[:, 0]) / mj
        ground = dg <= torch.minimum(dt, dtop)
        escape = (~ground) & (dt >= dtop)
        coll = (~ground) & (~escape)
        alive = torch.ones(M, dtype=torch.bool, device=dev)
        alive &= ~escape
        # --- tentative collisions
        xn = x + torch.where(ground, dg, torch.where(coll, dt, 0.0))[:, None] * d
        hn = torch.sqrt((xn * xn).sum(1)) - R0
        sr, sa, st = coeffs(hn, c)
        real = coll & (rnd[:, 1] * mj < st)
        x = torch.where(coll[:, None], xn, x)
        # --- real atmospheric scattering
        ri = torch.nonzero(real).reshape(-1)
        if len(ri):
            ssc = sr[ri] + sa[ri]
            w[ri] = w[ri] * ssc / st[ri]
            xr, dr = x[ri], d[ri]
            for si in range(S):
                s = suns[si]
                mu = dr @ s
                ph = (sr[ri] * p_rayleigh(mu) + sa[ri] * p_aer(mu, c, g)) / ssc
                contrib = (w[ri] * ph * sun_trans(xr, s, c)).to(torch.float32)
                fi = torch.where(nev[ri] == 0, 0, first[ri])
                acc[idx[ri], si, fi, ng[ri]] += contrib
                is_ss = nev[ri] == 0
                ss[idx[ri], si] += torch.where(is_ss, contrib, 0.0)
                is_o2 = (nev[ri] == 1) & (fi == 0) & (ng[ri] == 0)
                o2[idx[ri], si] += torch.where(is_o2, contrib, 0.0)
            first[ri] = torch.where(nev[ri] == 0, 0, first[ri])
            nev[ri] += 1
            pick_r = rnd[ri, 2] * ssc < sr[ri]
            mu_aer, w_aer = sample_aer(rnd[ri, 3], rnd[ri, 5], c, g)
            mu_new = torch.where(pick_r, sample_rayleigh(rnd[ri, 3]), mu_aer)
            w[ri] = torch.where(pick_r, w[ri], w[ri] * w_aer)
            d[ri] = rotate(dr, mu_new, 2 * math.pi * rnd[ri, 4])
        # --- ground (Lambertian, traced with albedo 1)
        gi = torch.nonzero(ground).reshape(-1)
        if len(gi):
            xg = xn[gi]
            n = xg / torch.linalg.norm(xg, dim=1, keepdim=True)
            xg = n * (R0 + 0.01)
            x[gi] = xg
            kk = torch.clamp(ng[gi] + 1, max=KMAX - 1)
            fi = torch.where(nev[gi] == 0, 1, first[gi])
            for si in range(S):
                s = suns[si]
                mu0 = torch.clamp(n @ s, min=0.0)
                contrib = (w[gi] * mu0 / math.pi * sun_trans(xg, s, c)).to(torch.float32)
                acc[idx[gi], si, fi, kk] += contrib
            first[gi] = fi
            nev[gi] += 1
            ng[gi] += 1
            stop = ng[gi] >= KMAX - 1
            alive[gi[stop]] = False
            mu_new = torch.sqrt(rnd[gi, 3])
            d[gi] = rotate(n, mu_new, 2 * math.pi * rnd[gi, 4])
        # --- Russian roulette on low weights
        low = alive & (w < 0.05)
        if low.any():
            li = torch.nonzero(low).reshape(-1)
            keep = torch.rand(len(li), dtype=f64, device=dev, generator=gen) < 0.5
            w[li] = torch.where(keep, w[li] * 2, w[li])
            alive[li[~keep]] = False
        keep = torch.nonzero(alive).reshape(-1)
        idx, x, d, w, nev, ng, first = (idx[keep], x[keep], d[keep], w[keep], nev[keep],
                                        ng[keep], first[keep])
    return acc, ss, o2


ALBEDOS = [0.0, 0.05, 0.15]


def main():
    out_path = sys.argv[1]
    n_batch = int(sys.argv[2])
    N = int(sys.argv[3])
    vzas = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.0, 40.0, 65.0]
    suns_spec = [(sza, raz) for sza in (30.0, 60.0) for raz in (0.0, 90.0, 180.0)]
    phase = ("its tabulated Mie phase (orbital_worlds/aerosol_table.json: OPAC maritime clean)"
             if TAB is not None else f"HG g {P['g']}")  # fmt: skip
    what = ("Top-of-atmosphere radiance per unit solar irradiance (path plus ground) seen from "
            "420 km, by a backward Monte Carlo of the default Atmosphere (spherical shell, delta "
            "tracking, next-event estimation of the Sun, Rayleigh + the aerosol with "
            f"{phase}, ozone, a Lambertian ground of albedo A; {N * n_batch / 1e6:g} M photons "
            "per view and channel"
            + (f"; the aerosol's coefficients times {SCALE:g}" if SCALE != 1.0 else "")
            + "). Written independently of the package's renderer, from its default "
            "coefficients.")  # fmt: skip
    results = {"what": what, "params": P, "N_per_batch": N, "n_batch": n_batch, "runs": []}
    gen = torch.Generator(device=dev)
    for vza in vzas:
        cam, ray, D = geometry(vza, 0.0)
        # relative azimuth 0: Sun on the camera's side (backscatter); sun azimuth = view azimuth
        suns = torch.stack([sun_dir(sza, raz) for sza, raz in suns_spec])
        for c in range(3):
            gen.manual_seed(1234 + 17 * c + int(vza))
            # running sums of x and x^2 per quantity
            sums = {}
            t0 = time.time()
            for _ in range(n_batch):
                acc, ss, o2 = run_batch(cam, ray, suns, c, N, gen)
                acc = acc.double()
                q = {"ss": ss.double(), "o2": o2.double()}
                for A in ALBEDOS:
                    pw = torch.tensor([A ** k for k in range(KMAX)], dtype=f64, device=dev)
                    path = (acc[:, :, 0, :] * pw).sum(-1)
                    grd = (acc[:, :, 1, :] * pw).sum(-1)
                    q[f"path_A{A}"] = path
                    q[f"ground_A{A}"] = grd
                    q[f"total_A{A}"] = path + grd
                    # ground-leaving direct-beam term alone (k = 1 at the first event)
                    q[f"gdirect_A{A}"] = acc[:, :, 1, 1] * A
                for k, v in q.items():
                    s1, s2 = v.sum(0), (v * v).sum(0)
                    if k in sums:
                        sums[k][0] += s1
                        sums[k][1] += s2
                    else:
                        sums[k] = [s1, s2]
                del acc, ss, o2, q
            dt = time.time() - t0
            Ntot = N * n_batch
            for si, (sza, raz) in enumerate(suns_spec):
                rec = {"vza": vza, "sza": sza, "raz": raz, "channel": c}
                for k, (s1, s2) in sums.items():
                    m = (s1[si] / Ntot).item()
                    var = max((s2[si] / Ntot).item() - m * m, 0.0)
                    rec[k] = m
                    rec[k + "_err"] = math.sqrt(var / Ntot)
                results["runs"].append(rec)
            print(f"vza {vza} ch {c}: {Ntot} photons in {dt:.1f} s", flush=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
