"""Builds the aerosol's phase function table (orbital_worlds/aerosol_table.json) that the
renderer's air scatters with (`Atmosphere`, aerosol_phase "mie").

The aerosol type "maritime clean" of OPAC (Hess et al. 1998, BAMS 79, 831-844) at 80 %
relative humidity: the external mixture of its components by their number densities (Table 4:
1500 water-soluble, 20 sea-salt accumulation-mode and 3.2e-3 sea-salt coarse-mode particles
per cm^3; sec. 5a: the mixture's coefficients are the components' per-particle ones times
their number densities, summed). The components' optical properties are the Mie ones that
OPAC stores per particle (sec. 4: extinction and scattering coefficients, asymmetry and the
volume phase function at 61 wavelengths and 112 scattering angles, 0-180 deg), read from the
files of OPAC 4.0 (the Zenodo package of its data, doi:10.5281/zenodo.7275005, public domain;
waso80, ssam80, sscm80 of its optdat folder).

Per camera channel (the bands of data.cloud_table: three wavelengths of each, ~620, 540 and
465 nm) the scattering-weighted phase function, interpolated linearly in wavelength between
OPAC's (0.05 um apart) and log-linearly in angle onto 0 .. 180 deg in 0.25 deg steps (OPAC's
own steps are 0.1 deg up to 2 deg, then 1 and 2 deg), normalised to a mean of 1 over the
sphere as the renderer reads it (linearly in the angle between the nodes); its asymmetry g by
the same integral; the single-scattering albedo and the extinction relative to the green
channel's (the Angstrom exponent between the red and the blue channels' middle
wavelengths). The same at 550 nm alone, against which the tests hold Table 3 of Hess et al.
(1998): g = 0.772 and omega = 0.997 for maritime clean at 80 %. Also OPAC's "continental
average" (Table 4: 7000 water-soluble, 0.4 insoluble and 8300 soot particles per cm^3; inso00
and soot00, which do not take up water), under the key "continental_average" (Table 3: g =
0.703, omega = 0.925 at 80 %), which the renderer mixes in by the day's share of continental
species (data.aerosol).

Numpy only (no Mie code: OPAC's own Mie results). Run as a script:
python orbital_worlds/data/aerosol_table.py [output.json] [--opac <opac_40b.zip>]
(downloads the 1 MB package unless given; a second).
"""

import contextlib
import hashlib
import io
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

OPAC_URL = "https://zenodo.org/api/records/7275005/files/opac_40b.zip/content"
OPAC_SHA256 = "561d95f60e7151861f0114f7e654b85fb763ed367263ba76255780fc735d110d"
# Hess et al. (1998), Table 4: maritime clean, particles per cm^3 (their sizes at 80 % in the
# files of that humidity)
MARITIME_CLEAN = {"waso": 1500.0, "ssam": 20.0, "sscm": 3.2e-3}
# continental average: 7000 water-soluble, 0.4 insoluble and 8300 soot particles per cm^3 (the
# insoluble and soot components do not take up water: OPAC's files of 0 %)
CONTINENTAL_AVERAGE = {"waso": 7000.0, "inso": 0.4, "soot": 8300.0}
FILES = {"waso": "waso80", "ssam": "ssam80", "sscm": "sscm80", "inso": "inso00",
         "soot": "soot00"}  # fmt: skip
HUMIDITY = 80
# the camera channels' bands (data.cloud_table.BANDS_UM)
BANDS_UM = ((0.590, 0.620, 0.650), (0.510, 0.540, 0.570), (0.440, 0.465, 0.490))
STEP_DEG = 0.25
OUTPUT = Path(__file__).resolve().parents[1] / "aerosol_table.json"


def fetch_opac(path=None):
    """The bytes of OPAC 4.0's package (opac_40b.zip): `path` if given, else downloaded from
    Zenodo; checked against its SHA-256."""
    if path is not None:
        data = Path(path).read_bytes()
    else:
        with urllib.request.urlopen(OPAC_URL, timeout=120) as r:
            data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != OPAC_SHA256:
        raise SystemExit(f"opac_40b.zip: sha256 {digest}, expected {OPAC_SHA256}")
    return data


def read_component(text):
    """One OPAC optdat file: wavelengths (um), extinction and scattering coefficients (1/km per
    particle/cm^3), asymmetry, the angles (deg) and the volume phase function (angles x
    wavelengths, 1/(km sr) per particle/cm^3)."""
    lines = text.splitlines()
    optical, i = [], 0
    while i < len(lines):
        parts = lines[i].split()
        if "sca.ang." in lines[i]:
            break
        if len(parts) == 10 and parts[0] == "#":
            with contextlib.suppress(ValueError):
                optical.append([float(x) for x in parts[1:]])
        i += 1
    optical = np.array(optical)
    rows = []
    for line in lines[i:]:
        parts = line.split()
        if parts and not line.lstrip().startswith("#") and len(parts) == len(optical) + 1:
            rows.append([float(x) for x in parts])
    rows = np.array(rows)
    return {"lam": optical[:, 0], "ext": optical[:, 1], "sca": optical[:, 2],
            "g": optical[:, 5], "theta": rows[:, 0], "p": rows[:, 1:]}  # fmt: skip


def mixture(components, densities):
    """The external mixture (Hess et al. 1998, sec. 5a): number-weighted sums of the
    per-particle coefficients and volume phase functions; g as the scattering-weighted mean."""
    ext = sca = gs = p = 0.0
    for name, n in densities.items():
        c = components[name]
        ext = ext + n * c["ext"]
        sca = sca + n * c["sca"]
        gs = gs + n * c["sca"] * c["g"]
        p = p + n * c["p"]
    first = components[next(iter(densities))]
    return {"lam": first["lam"], "theta": first["theta"], "ext": ext, "sca": sca,
            "g_opac": gs / sca, "p": p}  # fmt: skip


def theta_grid():
    return np.arange(0.0, 180.0 + 1e-9, STEP_DEG)


def resample(theta_src, values, theta=None):
    """Log-linear interpolation in angle onto the table's grid."""
    theta = theta_grid() if theta is None else theta
    return np.exp(np.interp(theta, theta_src, np.log(np.maximum(values, 1e-300))))


def _fine(phase, theta):
    """The phase function as the renderer reads it (linear in the angle between the nodes) on
    a grid 32 times finer: (angles in rad, values)."""
    t = np.radians(theta_grid() if theta is None else theta)
    fine = np.linspace(t[0], t[-1], 32 * (len(t) - 1) + 1)
    return fine, np.interp(fine, t, phase)


def sphere_mean(phase, theta=None):
    """The mean over the sphere of a phase function on the grid, read linearly in the angle
    between its nodes as the renderer does (atmosphere.Atmosphere.phase)."""
    t, p = _fine(phase, theta)
    return float(np.trapezoid(p * np.sin(t), t) / 2)


def asymmetry(phase, theta=None):
    t, p = _fine(phase, theta)
    w = p * np.sin(t)
    return float(np.trapezoid(w * np.cos(t), t) / np.trapezoid(w, t))


def band_optics(mix, wavelengths_um):
    """Extinction, scattering (1/km for the mixture) and the phase function (the table's grid,
    mean 1) of a band: the wavelengths' coefficients and volume phase functions summed (equal
    weights), the phase function's normalisation numerical."""
    lam = mix["lam"]
    ext = sum(float(np.interp(w, lam, mix["ext"])) for w in wavelengths_um)
    sca = sum(float(np.interp(w, lam, mix["sca"])) for w in wavelengths_um)
    volume = sum(np.array([np.interp(w, lam, row) for row in mix["p"]]) for w in wavelengths_um)
    phase = resample(mix["theta"], volume)
    opac_mean = sphere_mean(4 * math.pi * phase / sca)  # OPAC's own normalisation, ~1
    phase = phase / sphere_mean(phase)
    n = len(wavelengths_um)
    return {"ext": ext / n, "sca": sca / n, "phase": phase, "opac_mean": opac_mean}


def aerosol_type(components, densities):
    """The table's entries of one aerosol type (phase per channel, g, omega, extinction ratios,
    Angstrom exponent, the same at 550 nm)."""
    mix = mixture(components, densities)
    bands = [band_optics(mix, b) for b in BANDS_UM]
    at550 = band_optics(mix, (0.55,))
    mid = [b[1] for b in BANDS_UM]
    green = bands[1]["ext"]
    alpha = -math.log(bands[0]["ext"] / bands[2]["ext"]) / math.log(mid[0] / mid[2])
    lam = mix["lam"]

    def ext_at(w):
        return float(np.interp(w, lam, mix["ext"]))

    return {
        "number_densities_cm3": densities,
        "phase": [[round(float(x), 7) for x in b["phase"]] for b in bands],
        "g": [round(asymmetry(b["phase"]), 6) for b in bands],
        "ssa": [round(b["sca"] / b["ext"], 6) for b in bands],
        "extinction_ratio": [round(b["ext"] / green, 6) for b in bands],
        "angstrom": round(alpha, 6),
        "opac_normalisation": [round(b["opac_mean"], 6) for b in bands],
        "at_550nm": {
            "g": round(asymmetry(at550["phase"]), 6),
            "g_opac": round(float(np.interp(0.55, lam, mix["g_opac"])), 6),
            "ssa": round(at550["sca"] / at550["ext"], 6),
            # Hess et al. (1998) eq. 4k over 0.5-0.8 um, as their Table 3's alpha
            "angstrom_05_08": round(-math.log(ext_at(0.8) / ext_at(0.5)) / math.log(0.8 / 0.5),
                                    6),  # fmt: skip
            "phase": [round(float(x), 7) for x in at550["phase"]],
        },
    }


def build(out_path=OUTPUT, opac=None):
    data = fetch_opac(opac)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = {Path(n).name: n for n in z.namelist()}
        components = {c: read_component(z.read(names[f]).decode("utf-8"))
                      for c, f in FILES.items()}  # fmt: skip
    table = {
        "source": ("OPAC 4.0 (doi:10.5281/zenodo.7275005), maritime clean at 80 % relative "
                   "humidity (Hess et al. 1998, Table 4), built by "
                   "orbital_worlds/data/aerosol_table.py"),
        "opac_sha256": OPAC_SHA256,
        "type": "maritime clean",
        "relative_humidity": HUMIDITY,
        "bands_um": [list(b) for b in BANDS_UM],
        "theta_step_deg": STEP_DEG,
        **aerosol_type(components, MARITIME_CLEAN),
        # the second type, mixed in per pixel by the day's share of continental species
        "continental_average": {"type": "continental average",
                                **aerosol_type(components, CONTINENTAL_AVERAGE)},
    }
    Path(out_path).write_text(json.dumps(table, indent=None, separators=(",", ":")) + "\n",
                              encoding="utf-8")  # fmt: skip
    return table


if __name__ == "__main__":
    args = sys.argv[1:]
    opac_path = None
    if "--opac" in args:
        k = args.index("--opac")
        opac_path = args[k + 1]
        del args[k : k + 2]
    t = build(args[0] if args else OUTPUT, opac_path)
    print("g", t["g"], "ssa", t["ssa"], "ext", t["extinction_ratio"], "alpha", t["angstrom"])
    print("550 nm:", {k: v for k, v in t["at_550nm"].items() if k != "phase"})
    print("OPAC's normalisation:", t["opac_normalisation"])
    c = t["continental_average"]
    print("continental average: g", c["g"], "ssa", c["ssa"], "alpha", c["angstrom"])
    print("550 nm:", {k: v for k, v in c["at_550nm"].items() if k != "phase"})
