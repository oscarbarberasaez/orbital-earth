"""The ozone's absorption cross sections in the camera's three channels, from Serdyuchenko
et al. (2014, Atmos. Meas. Tech. 7, 625-636, doi:10.5194/amt-7-625-2014): the cross sections
the `Atmosphere` absorbs with (`ozone_absorption`, their optical depths over a 15 km tent).

The data: the University of Bremen's file of Serdyuchenko and Gorshelev's cross sections
(213-1100 nm on a grid of 0.01 nm, eleven temperatures from 293 K down to 193 K; a systematic
uncertainty of < 1.2-2.6 % by their Table 2, < 3 % by the file's header), its 293 K column (cm^2
per molecule).

Each channel's cross section is the mean over the channel's spectral response weighted by the
Sun's spectrum, the response being the camera's own (`radiometry`): the row of the XYZ to
linear sRGB matrix times the CIE 1931 functions (Wyman, Sloan and Shirley's fit), and the Sun a
blackbody of 5772 K, as `radiometry.sun_rgb` makes the Sun's colour:

    sigma_c = sum B(l) r_c(l) sigma(l) / sum B(l) r_c(l),   r_c = max(0, (M xbar)_c)

The sRGB rows have negative lobes (the matrix subtracts there); they are left out
(`max(0, .)`): weighted with them, the blue channel's cross section is negative (the red
channel's own lobe in the orange, where the Chappuis band peaks), an absorption no gas has.
Both sets are printed. For a small optical depth the channel's transmittance is
exp(-sigma_c N) to first order whatever the weights.

Run as a script (numpy only; the 12.5 MB file is downloaded unless given):

    python orbital_worlds/data/ozone.py [--data serdyuchenkogorshelev5digits.dat]

prints, with the default 300 DU column (Salawitch et al. 2019, Q3), each channel's cross
section and vertical optical depth.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://www.iup.uni-bremen.de/gruppen/molspec/downloads/serdyuchenkogorshelev5digits.dat"
SHA256 = "4dfbf021b746512c192df5f0d43c54cee6ea3b4365bb490bcf6ed347f0ce7092"
DOBSON = 2.6867e16  # molecules per cm^2 in one Dobson unit
COLUMN_DU = 300.0
RANGE_NM = (360.0, 830.0)  # the colour-matching functions' range (radiometry.sun_rgb)


def read(data=None):
    """Wavelengths (nm) and the 293 K cross sections (cm^2) of the file, within RANGE_NM."""
    if data is not None:
        raw = Path(data).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as r:
            raw = r.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"cross sections: sha256 {digest}, expected {SHA256}")
    rows = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 12:  # the data rows: the wavelength and eleven temperatures
            continue
        try:
            wavelength, sigma = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if RANGE_NM[0] <= wavelength <= RANGE_NM[1]:
            rows.append((wavelength, sigma))
    table = np.asarray(rows, np.float64)
    return table[:, 0], table[:, 1]


def responses(wavelength_nm, signed=False):
    """The camera's channel responses (3, N) at the wavelengths: the XYZ to linear sRGB
    matrix times the CIE 1931 functions, without their negative lobes unless `signed`."""
    from orbital_worlds.radiometry import XYZ_TO_SRGB, cie1931

    r = XYZ_TO_SRGB @ cie1931(wavelength_nm).T
    return r if signed else np.clip(r, 0.0, None)


def channel_means(wavelength_nm, sigma, signed=False, temperature_k=5772.0):
    """sigma's mean over each channel (3,), weighted by its response times the Sun's
    (blackbody) spectrum; the wavelengths evenly spaced."""
    from orbital_worlds.radiometry import planck

    weight = responses(wavelength_nm, signed) * planck(wavelength_nm, temperature_k)[None]
    return (weight * sigma[None]).sum(axis=1) / weight.sum(axis=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="the file serdyuchenkogorshelev5digits.dat")
    args = parser.parse_args(argv)
    wavelength, sigma = read(args.data)
    column = COLUMN_DU * DOBSON
    for label, signed in (("responses without their negative lobes (used)", False),
                          ("signed responses (not used)", True)):  # fmt: skip
        means = channel_means(wavelength, sigma, signed)
        print(label)
        for name, s in zip("RGB", means, strict=True):
            print(f"  {name}: sigma {s:.4e} cm2, tau (300 DU) {s * column:.5f}")
    bands = {"R": (580.0, 680.0), "G": (500.0, 580.0), "B": (420.0, 500.0)}
    print("plain means over bands (for comparison)")
    for name, (lo, hi) in bands.items():
        inside = (wavelength >= lo) & (wavelength <= hi)
        print(f"  {name} {lo:.0f}-{hi:.0f} nm: sigma {sigma[inside].mean():.4e} cm2")
    return 0


if __name__ == "__main__":
    if __package__ in (None, ""):  # run as a script from a checkout
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
