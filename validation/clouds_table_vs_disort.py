"""The shipped cloud table (orbital_worlds/cloud_table.npz, read by orbital_worlds.cloud_optics)
against DISORT at geometries that are not nodes of it, and the earlier two-stream model at
the same points.

1. Mie again (orbital_worlds.data.cloud_table.channel_optics): the phase functions must be the
   table's (the table is what the builder makes).
2. DISORT, as the builder calls it, at 60 random (τ, Sun) pairs × 12 random views each × 3
   channels = 2160 points: log2 τ uniform in [-4, 9], the Sun's and the view's zenith angles
   uniform up to the table's floors (μ0 0.02, μ 0.05), the relative azimuth uniform in [0, π].
3. The table's radiance I = μ0 ρ at those points (cloud_optics.radiance), and the earlier model
   (the two-stream inversion and the march's closed form for the same τ).

Claim (docs/model.md, "Angular reflectance"): the table within a median of 0.7 %, a 95th
percentile of 4.4 % and a worst of 13 %; the earlier model a median of 28 %.

Steps 1-2 need the `table` extra (miepython, PythonicDISORT; ~10 min on 16 cores, cached in
validation/cache/), step 3 the renderer (torch). One environment with both runs it all;
otherwise run it once in each.

    python validation/clouds_table_vs_disort.py [--device cpu|cuda] [--workers N]
"""

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from _common import CACHE, report

SEED = 20261218
N_PAIRS, N_VIEWS = 60, 12
SOLVES = CACHE / "clouds_table_vs_disort.npz"


def _solve(args):
    from orbital_worlds.data import cloud_table

    return cloud_table._solve(args)[0]


def solve(workers):
    from orbital_worlds.data import cloud_table

    phase, chis = cloud_table.channel_optics(workers)
    rng = np.random.default_rng(SEED)
    log2tau = rng.uniform(-4, 9, N_PAIRS)
    theta0 = rng.uniform(0, math.acos(cloud_table.MU0_MIN), N_PAIRS)
    theta, phi, jobs = [], [], []
    for k in range(N_PAIRS):
        th = rng.uniform(0, math.acos(cloud_table.MU_MIN), N_VIEWS)
        ph = rng.uniform(0, math.pi, N_VIEWS)
        theta.append(th)
        phi.append(ph)
        for c in range(3):
            jobs.append((chis[c], float(2 ** log2tau[k]), float(math.cos(theta0[k])),
                         np.cos(th), ph))  # fmt: skip
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_solve, jobs))
    rho = np.empty((3, N_PAIRS, N_VIEWS))
    for k in range(N_PAIRS):
        for c in range(3):
            rho[c, k] = np.diag(out[3 * k + c])  # the (view, azimuth) pairs drawn together
    CACHE.mkdir(exist_ok=True)
    np.savez(SOLVES, rho=rho, log2tau=log2tau, theta0=theta0, theta=np.array(theta),
             phi=np.array(phi), phase=phase)  # fmt: skip


def compare(device):
    import torch

    from orbital_worlds.cloud_optics import CloudOptics

    z = np.load(SOLVES)
    optics = CloudOptics(device)
    rho = z["rho"]
    tau = np.repeat(2.0 ** z["log2tau"], N_VIEWS)
    th0 = np.repeat(z["theta0"], N_VIEWS)
    th, ph = z["theta"].reshape(-1), z["phi"].reshape(-1)
    mu0, mu = np.cos(th0), np.cos(th)
    cos_scat = -mu0 * mu + np.sin(th0) * np.sin(th) * np.cos(ph)

    def t(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    table = optics.radiance(t(tau), t(mu0), t(mu), t(cos_scat)).cpu().numpy().T  # (3, N)
    ref = rho.reshape(3, -1) * mu0[None]
    rel = np.abs(table / ref - 1)
    # the earlier model at the same τ: C μ0 ρm, C (1 - exp(-(2 - g) τ)) = r, r = x / (2 + x)
    g1 = 1 - np.array(optics.g)[:, None]
    r = g1 * tau / (2 + g1 * tau)
    cover = r / -np.expm1(-(1 + g1) * tau)
    mu0c, muv = np.maximum(mu0, 0.02)[None], np.clip(mu, 0.05, 1)[None]
    a = 1 / muv + g1 / mu0c
    old = cover * mu0 * (1 + g1 * muv / mu0c) / muv * -np.expm1(-tau * a) / a
    rel_old = np.abs(old / ref - 1)
    phase_diff = float(np.max(np.abs(z["phase"] / optics.phase.cpu().numpy() - 1)))
    return rel, rel_old, tau, phase_diff


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--device", default=None, help="cuda if there is one, else cpu")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = p.parse_args()
    t0 = time.time()
    if not SOLVES.exists():
        solve(a.workers)
        print(f"DISORT solved and cached in {SOLVES} ({time.time() - t0:.0f} s)")
    try:
        import torch
    except ImportError:
        print("torch is missing: run this again in the renderer's environment to compare")
        return 0
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rel, rel_old, tau, phase_diff = compare(device)
    numbers = {
        "points": int(rel.size),
        "table": {"median": float(np.median(rel)), "p95": float(np.percentile(rel, 95)),
                  "max": float(rel.max()),
                  "median_tau_ge_1": float(np.median(rel[:, tau >= 1])),
                  "median_tau_lt_1": float(np.median(rel[:, tau < 1]))},
        "earlier_model": {"median": float(np.median(rel_old)),
                          "median_tau_le_2": float(np.median(rel_old[:, tau <= 2]))},
    }  # fmt: skip
    checks = {"table: median": (numbers["table"]["median"], "<=", 0.0075),
              "table: 95th percentile": (numbers["table"]["p95"], "<=", 0.045),
              "table: worst": (numbers["table"]["max"], "<=", 0.135),
              "earlier model: median": (numbers["earlier_model"]["median"], ">=", 0.25),
              "Mie rebuilt = the table's phase (max rel.)": (phase_diff, "<=", 1e-5)}
    numbers["phase_rebuilt_vs_shipped_max_rel"] = phase_diff
    return report("clouds_table_vs_disort", "the cloud table against DISORT off its nodes: "
                  "median 0.7 %, p95 4.4 %, worst 13 %; the earlier model 28 %", checks,
                  numbers, time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
