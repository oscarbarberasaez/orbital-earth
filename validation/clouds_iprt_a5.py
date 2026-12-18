"""The cloud table's radiative transfer (DISORT, as orbital_earth.data.cloud_table calls it)
against MYSTIC in the IPRT intercomparison case A5.

Case A5 of the IPRT intercomparison, phase A (https://www.libradtran.org/iprt): one layer of
water droplets (Mie, effective radius 10 µm, 800 nm), optical depth 5, the Sun at 50°, a black
surface; the radiance reflected at the top in the principal plane, view angles 100-180°
(1° steps). The phase function's Legendre moments are IPRT's own file, so this checks the
solver and its settings (128 streams, δ-M with the Nakajima–Tanaka correction) apart from the
Mie code. MYSTIC is vector (polarised); I is compared.

Claim (docs/model.md, "Angular reflectance"): median 0.17 %, 95th percentile 0.53 %, worst
1.0 %. Needs `pip install orbital-earth[table]`; downloads ~90 kB; runs in seconds.

    python validation/clouds_iprt_a5.py
"""

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from _common import fetch, report

IPRT = "https://www.libradtran.org/iprt/lib/exe/fetch.php?media=intercomparisons:phase_a:"
NQUAD = 128  # orbital_earth.data.cloud_table.NQUAD


def read_mie(path):
    out, key = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            key = line.strip("# :").strip()
        elif key:
            out.setdefault(key, np.array(line.split(), float))
    return out


def main():
    from PythonicDISORT import pydisort

    t0 = time.time()
    mie = read_mie(fetch(IPRT + "watercloud.mie.dat", "iprt_a5_watercloud.mie.dat"))
    reference = fetch(IPRT + "a5:iprt_case_a5_pp_mystic.dat", "iprt_case_a5_pp_mystic.dat")
    leg = mie["Legendre polynomials P1"]
    chi = leg / (2 * np.arange(len(leg)) + 1)
    w0 = 0.999979  # the file's single scattering albedo
    rows = [line.split() for line in reference.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]  # fmt: skip
    # zout sza va phi I ...: the top of the layer (zout 1 km)
    ref = {(float(r[3]), float(r[4])): float(r[5]) for r in rows if float(r[0]) == 1.0}
    mu0 = math.cos(math.radians(50.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        *_, u = pydisort(np.array([5.0]), np.array([w0]), chi[None, :], mu0, 1.0, 0.0, NQUAD,
                         f_arr=chi[NQUAD], NT_cor=True, interpolate_mu=True)  # fmt: skip
    errors = []
    for va in range(100, 181):
        mu = -math.cos(math.radians(va))  # upward
        for phi in (0.0, 180.0):
            radiance = float(np.squeeze(u(mu, 0.0, math.radians(phi))))
            errors.append(abs(radiance / ref[(float(va), phi)] - 1))
    e = np.array(errors)
    worst = int(np.argmax(e))
    numbers = {"points": int(e.size), "median": float(np.median(e)),
               "p95": float(np.percentile(e, 95)), "max": float(e.max()),
               "worst_view_deg": 100 + worst // 2,
               "worst_phi_deg": 180.0 * (worst % 2)}  # fmt: skip
    checks = {"median relative error": (numbers["median"], "<=", 0.002),
              "95th percentile": (numbers["p95"], "<=", 0.006),
              "worst": (numbers["max"], "<=", 0.011)}  # fmt: skip
    return report("clouds_iprt_a5", "DISORT as the table uses it, against MYSTIC (IPRT A5): "
                  "median 0.17 %, p95 0.53 %, worst 1.0 %", checks, numbers, time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
