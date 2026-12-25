"""The clear-sky radiance at the top of the atmosphere against a backward Monte Carlo of the
same atmosphere.

The Monte Carlo (validation/_mc_shell.py; its results in tests/data/mc_toa.json, 24 M photons
per view and channel; the aerosol's phase the package's table, OPAC maritime clean) sees the
default `orbital_worlds.Atmosphere` from 420 km: the Sun at 30°
and 60°, views at 0°, 40° and 65° in three relative azimuths (0°, 90°, 180°), a Lambertian
ground of albedo 0, 0.05 and 0.15. The renderer's side is what it draws for the ground point:
the march with its multiple-scattering table, plus the ground lit through the air.

Claim (docs/model.md, "Atmosphere"): the radiance errs by -3.2 to -3.8 % on average whatever
the albedo (3.2 to 3.9 % in absolute value), 19 % at worst (red, a view at 65° with the Sun at
60° behind it, raz 180°). Checked here: each albedo's mean error within [-3.85 %, -3.15 %] and
its mean absolute error within 3.95 % (the claim, rounded), the worst within 19 %, and the
Monte Carlo's own noise (its standard error) below 0.1 % of each radiance. (With the
Henyey-Greenstein aerosol of g = 0.8 before 2026-12-18: -2.9 to -3.5 %, 18 % at worst.) Also
that the file's coefficients, the aerosol's phase among them, are still the package's defaults
(else the reference is stale). CPU, seconds.

With the day's aerosol, `--aerosol-scale k` (the profile times k, the renderer's tables of
sunlight and multiple scattering still the profile's): a Monte Carlo of that atmosphere (4 M
photons; tests/data/mc_toa_k0.25.json and mc_toa_k2.5.json, or --regenerate's in the cache)
against the renderer given the scale: each albedo's mean absolute error and the worst within
the measured values (MEASURED_K), noise below 0.3 %.

    python validation/atmosphere_mc.py
    python validation/atmosphere_mc.py --regenerate   # the Monte Carlo again (GPU, ~10 min
                                                      # at 24 M), then the same checks
    python validation/atmosphere_mc.py --aerosol-scale 0.25 [--regenerate --batches 4]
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

from orbital_worlds import Atmosphere
from orbital_worlds._core import EARTH_RADIUS as R0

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


# --aerosol-scale: the measured mean absolute error per albedo and the worst (rounded up; the
# Monte Carlo of 2026-12-18, 4 M photons per view and channel; k = 2.5's measured again on
# 2026-12-19 with the final atmosphere: Rayleigh of Bodhaine et al., the ozone of Serdyuchenko
# et al. weighted by the camera, which moved it by < 0.3 points)
MEASURED_K = {0.25: {0.0: 0.025, 0.05: 0.0125, 0.15: 0.0305, "worst": 0.06},
              2.5: {0.0: 0.106, 0.05: 0.0755, 0.15: 0.0575, "worst": 0.295}}  # fmt: skip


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
    source = STORED if scale == 1.0 else STORED.with_name(f"mc_toa_k{scale:g}.json")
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
        numbers = {"source": Path(source).relative_to(HERE.parent).as_posix(), "runs": len(runs),
                   "aerosol_scale": scale,
                   "noise_max_rel": noise}  # fmt: skip
        for al, e in errors.items():
            numbers[f"albedo_{al}"] = {"mean": float(e.mean()), "mean_abs": float(
                np.abs(e).mean()), "worst": float(e[np.argmax(np.abs(e))])}  # fmt: skip
        checks = {"the file's coefficients = the defaults (max rel.)": (stale(data["params"]),
                                                                        "<=", 1e-6),
                  "Monte Carlo noise (max rel. std. error)": (noise, "<=", 3e-3)}  # fmt: skip
        bound = MEASURED_K.get(scale)
        if bound is not None:
            for al, e in errors.items():
                checks[f"albedo {al}: mean |error| <= {bound[al]:.2%}"] = (
                    float(np.abs(e).mean()), "<=", bound[al])
            checks[f"worst |error| <= {bound['worst']:.1%}"] = (
                max(float(np.abs(e).max()) for e in errors.values()), "<=", bound["worst"])
        return report(f"atmosphere_mc_k{scale:g}", "the renderer with the day's aerosol (the "
                      "profile times k, its tables the profile's) against a Monte Carlo of it: "
                      "within the measured errors (docs/model.md)", checks, numbers,
                      time.time() - t0)  # fmt: skip
    checks = {"the file's coefficients = the defaults (max rel.)": (stale(data["params"]), "<=",
                                                                    1e-6),
              "Monte Carlo noise (max rel. std. error)": (noise, "<=", 1e-3)}  # fmt: skip
    numbers = {"source": str(source.relative_to(HERE.parent)) if source == STORED else
               str(source), "runs": len(runs)}  # fmt: skip
    worst = 0.0
    for al, e in errors.items():
        mean = float(e.mean())
        checks[f"albedo {al}: mean error >= -3.85 %"] = (mean, ">=", -0.0385)
        checks[f"albedo {al}: mean error <= -3.15 %"] = (mean, "<=", -0.0315)
        checks[f"albedo {al}: mean |error| <= 3.95 %"] = (float(np.abs(e).mean()), "<=", 0.0395)
        worst = max(worst, float(np.abs(e).max()))
        numbers[f"albedo_{al}"] = {"mean": mean, "mean_abs": float(np.abs(e).mean()),
                                   "worst": float(e[np.argmax(np.abs(e))])}  # fmt: skip
    checks["worst |error| over every run"] = (worst, "<=", 0.19)
    i = int(np.argmax(np.abs(errors[0.15])))
    numbers["worst_run_albedo_0.15"] = {k: runs[i][k] for k in ("vza", "sza", "raz", "channel")}
    return report("atmosphere_mc", "the top-of-atmosphere radiance within -3.2 to -3.8 % of a "
                  "Monte Carlo on average, 19 % at worst (docs/model.md)", checks, numbers,
                  time.time() - t0)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
