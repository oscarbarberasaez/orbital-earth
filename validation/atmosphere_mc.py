"""The clear-sky radiance at the top of the atmosphere against a backward Monte Carlo of the
same atmosphere.

The Monte Carlo (validation/_mc_shell.py; its results in tests/data/mc_toa.json, 16 M photons
per view and channel) sees the default `orbital_earth.Atmosphere` from 420 km: the Sun at 30°
and 60°, views at 0°, 40° and 65° in three relative azimuths (0°, 90°, 180°), a Lambertian
ground of albedo 0, 0.05 and 0.15. The renderer's side is what it draws for the ground point:
the march with its multiple-scattering table, plus the ground lit through the air.

Claim (docs/model.md, "Atmosphere"): the radiance errs by -2.9 to -3.5 % on average whatever
the albedo (3.0 to 3.8 % in absolute value), 18 % at worst (red, a view at 65° towards a Sun at
60°). Checked here: each albedo's mean error within [-3.55 %, -2.85 %] and its mean absolute
error within 3.85 % (the claim, rounded), the worst within 18.5 %, and the Monte Carlo's own
noise (its standard error) below 0.1 % of each radiance. (Until 2026-12-18 the docs said
-3.5 to -4.3 %, which no averaging of these runs gives; the code since commit 5e03429 gives
the numbers above.) Also that
the file's coefficients are still the package's defaults (else the reference is stale).
CPU, seconds.

    python validation/atmosphere_mc.py
    python validation/atmosphere_mc.py --regenerate   # the Monte Carlo again (GPU, ~1 h),
                                                      # then the same checks on its output
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from _common import CACHE, HERE, report

from orbital_earth import Atmosphere
from orbital_earth._core import EARTH_RADIUS as R0

STORED = HERE.parent / "tests" / "data" / "mc_toa.json"
ALBEDOS = (0.0, 0.05, 0.15)


def defaults(scale=1.0):
    """The Monte Carlo's parameters of the default atmosphere (_mc_shell.parameters): its
    coefficients (the aerosol's times `scale`), its phase function and its table's SHA-256."""
    a = Atmosphere()
    digest = None
    if a.phase_table is not None:
        digest = hashlib.sha256(a.phase_table.float().numpy().tobytes()).hexdigest()
    return dict(ray=a.rayleigh.double().tolist(), Hr=a.h_rayleigh,
                ext=(a.ext_rgb.double() * scale).tolist(),
                sca=(a.sca_rgb.double() * scale).tolist(), Hm=a.h_mie, bg=a.bg_ratio, Hb=a.h_bg,
                oz=a.ozone.double().tolist(), g=a.g, top=a.top, phase=a.aerosol_phase,
                phase_sha256=digest, aerosol_scale=scale)  # fmt: skip


def stale(params):
    """Largest relative difference between the file's coefficients and the defaults (1 where a
    setting is missing from the file or differs: the phase function, its table)."""
    now, worst = defaults(float(params.get("aerosol_scale", 1.0))), 0.0
    for k, b in now.items():
        if k not in params:
            worst = max(worst, 1.0)
            continue
        v = params[k]
        if isinstance(b, str) or b is None or isinstance(v, str) or v is None:
            worst = max(worst, 0.0 if v == b else 1.0)
            continue
        a, b = np.atleast_1d(np.asarray(v, float)), np.atleast_1d(np.asarray(b, float))
        worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30))))
    return worst


def renderer_errors(runs, scale=1.0):
    """Relative error of the renderer per albedo, over the runs (as the unit test computes);
    `scale`: the aerosol's (march(aerosol=scale))."""
    atm = Atmosphere({}, "cpu")
    aerosol = None if scale == 1.0 else torch.tensor([scale], dtype=torch.float32)
    f64 = torch.float64
    errors = {a: [] for a in ALBEDOS}
    for run in runs:
        tv, ts, pa = (math.radians(run[k]) for k in ("vza", "sza", "raz"))
        v = torch.tensor([math.sin(tv), 0.0, math.cos(tv)], dtype=f64)
        ground = torch.tensor([0.0, 0.0, R0], dtype=f64)
        b = float(ground @ v)
        dist = -b + math.sqrt(b * b - (R0 * R0 - (R0 + 420e3) ** 2))
        cam = ground + dist * v
        sun = torch.tensor([math.sin(ts) * math.cos(pa), math.sin(ts) * math.sin(pa),
                            math.cos(ts)], dtype=f64)  # fmt: skip
        lit = atm.light_transmittance(ground[None], sun)[0]
        for a in ALBEDOS:
            albedo = torch.full((1, 3), a)
            path, trans = atm.march(cam, -v[None], torch.tensor([dist], dtype=f64), sun, albedo,
                                    aerosol=aerosol)  # fmt: skip
            total = path[0] + a / math.pi * math.cos(ts) * lit * trans[0]
            errors[a].append(float(total[run["channel"]]) / run[f"total_A{a}"] - 1)
    return {a: np.array(e) for a, e in errors.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--regenerate", action="store_true",
                    help="run the Monte Carlo again (GPU) instead of reading the stored file")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--photons", type=int, default=1_000_000)
    ap.add_argument("--aerosol-scale", type=float, default=1.0,
                    help="the aerosol's optical depth times this (the day's map over the "
                    "profile's): the Monte Carlo's in the cache (made with --regenerate), the "
                    "renderer's errors reported without the claim's bounds")
    a = ap.parse_args()
    t0 = time.time()
    scale = a.aerosol_scale
    source = STORED if scale == 1.0 else CACHE / f"mc_toa_k{scale:g}.json"
    if a.regenerate:
        CACHE.mkdir(exist_ok=True)
        source = CACHE / ("mc_toa.json" if scale == 1.0 else f"mc_toa_k{scale:g}.json")
        subprocess.run([sys.executable, str(HERE / "_mc_shell.py"), str(source), str(a.batches),
                        str(a.photons), "--aerosol-scale", str(scale)], check=True)  # fmt: skip
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    runs = data["runs"]
    noise = max(r[f"total_A{al}_err"] / r[f"total_A{al}"] for r in runs for al in ALBEDOS)
    errors = renderer_errors(runs, scale)
    if scale != 1.0:  # the error of the profile's tables (sunlight, multiple scattering)
        numbers = {"source": str(source), "runs": len(runs), "aerosol_scale": scale,
                   "noise_max_rel": noise}  # fmt: skip
        for al, e in errors.items():
            numbers[f"albedo_{al}"] = {"mean": float(e.mean()), "mean_abs": float(
                np.abs(e).mean()), "worst": float(e[np.argmax(np.abs(e))])}  # fmt: skip
        checks = {"the file's coefficients = the defaults (max rel.)": (stale(data["params"]),
                                                                        "<=", 1e-6),
                  "Monte Carlo noise (max rel. std. error)": (noise, "<=", 3e-3)}  # fmt: skip
        return report(f"atmosphere_mc_k{scale:g}", "the renderer with the day's aerosol (the "
                      "profile times k) against a Monte Carlo of it: measured, no bound",
                      checks, numbers, time.time() - t0)  # fmt: skip
    checks = {"the file's coefficients = the defaults (max rel.)": (stale(data["params"]), "<=",
                                                                    1e-6),
              "Monte Carlo noise (max rel. std. error)": (noise, "<=", 1e-3)}  # fmt: skip
    numbers = {"source": str(source.relative_to(HERE.parent)) if source == STORED else
               str(source), "runs": len(runs)}  # fmt: skip
    worst = 0.0
    for al, e in errors.items():
        mean = float(e.mean())
        checks[f"albedo {al}: mean error >= -3.55 %"] = (mean, ">=", -0.0355)
        checks[f"albedo {al}: mean error <= -2.85 %"] = (mean, "<=", -0.0285)
        checks[f"albedo {al}: mean |error| <= 3.85 %"] = (float(np.abs(e).mean()), "<=", 0.0385)
        worst = max(worst, float(np.abs(e).max()))
        numbers[f"albedo_{al}"] = {"mean": mean, "mean_abs": float(np.abs(e).mean()),
                                   "worst": float(e[np.argmax(np.abs(e))])}  # fmt: skip
    checks["worst |error| over every run"] = (worst, "<=", 0.185)
    i = int(np.argmax(np.abs(errors[0.15])))
    numbers["worst_run_albedo_0.15"] = {k: runs[i][k] for k in ("vza", "sza", "raz", "channel")}
    return report("atmosphere_mc", "the top-of-atmosphere radiance within -2.9 to -3.5 % of a "
                  "Monte Carlo on average, 18 % at worst (docs/model.md)", checks, numbers,
                  time.time() - t0)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
