"""Camera model: the Sun's light in the camera's three channels (`k_rgb`).

The renderer works in units where a Lambertian surface of albedo a, lit by the Sun at normal
incidence from 1 AU and seen through no air, has radiance k_rgb * a in each channel; the solar
irradiance at 1 AU is then pi * k_rgb, and every radiance it returns is linear in k_rgb. On a
date the Sun is `frames.sun_irradiance(when)` times that, and the renderer lights with it.

The default camera has the linear sRGB (Rec. 709 primaries: ITU-R BT.709-6) channels of the CIE
1931 standard observer, and the Sun outside the atmosphere is a blackbody of 5772 K (its effective
temperature, the IAU 2015 nominal value: Prša et al. 2016; the colour of the measured
extraterrestrial spectrum differs from it by about 1 % per channel). `sun_rgb` integrates the
Planck spectrum against the colour-matching functions (the multi-lobe Gaussian fit of Wyman, Sloan
and Shirley 2013), converts XYZ to linear sRGB and normalises the luminance to 1. With the default
`scale` of 1, a white Lambertian panel square to the Sun has luminance 1.

The atmosphere's coefficients are per channel for effective wavelengths of ~620, 540 and
465 nm, close to those of these channels.

Matching another renderer (e.g. Isaac Sim): render a Lambertian panel of known albedo lit by
the same light at a known incidence and fit k_rgb = HdrColor / (albedo cos) per channel
(`fit_k_rgb`); then the Earth and the rendered object share the radiance scale. The daylight
white balance (`CameraModel.white_balance`) is the inverse of the Sun's colour normalised to
green, so that sunlit clouds stay neutral white.
"""

import math
from dataclasses import dataclass, field

import numpy as np

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZMANN = 1.380649e-23
SUN_TEMPERATURE_K = 5772.0
# the luma weights of ITU-R BT.709-6 (item 3.2, given there for non-linear signals); on linear
# RGB they are the Y row of the sRGB to XYZ matrix
LUMA = np.array([0.2126, 0.7152, 0.0722])
# XYZ to linear sRGB: Lindbloom's matrix for the D65 white (0.95047, 1, 1.08883)
XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])  # fmt: skip


def _lobe(wavelength, mean, sigma_low, sigma_high):
    sigma = np.where(wavelength < mean, sigma_low, sigma_high)
    return np.exp(-0.5 * ((wavelength - mean) / sigma) ** 2)


def cie1931(wavelength_nm):
    """CIE 1931 2-degree colour-matching functions (x, y, z) at wavelengths (nm), Wyman, Sloan
    and Shirley (2013) multi-lobe fit."""
    w = np.asarray(wavelength_nm, np.float64)
    x = (1.056 * _lobe(w, 599.8, 37.9, 31.0) + 0.362 * _lobe(w, 442.0, 16.0, 26.7)
         - 0.065 * _lobe(w, 501.1, 20.4, 26.2))  # fmt: skip
    y = 0.821 * _lobe(w, 568.8, 46.9, 40.5) + 0.286 * _lobe(w, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(w, 437.0, 11.8, 36.0) + 0.681 * _lobe(w, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=-1)


def planck(wavelength_nm, temperature_k):
    """Blackbody spectral radiance (W m^-2 sr^-1 m^-1) at wavelengths (nm)."""
    lam = np.asarray(wavelength_nm, np.float64) * 1e-9
    return 2 * H_PLANCK * C_LIGHT**2 / lam**5 / np.expm1(
        H_PLANCK * C_LIGHT / (lam * K_BOLTZMANN * temperature_k)
    )


def sun_rgb(temperature_k=SUN_TEMPERATURE_K):
    """Colour of a blackbody Sun in linear sRGB, normalised to luminance 1 (3,)."""
    w = np.arange(360.0, 830.0 + 0.5, 1.0)
    xyz = (planck(w, temperature_k)[:, None] * cie1931(w)).sum(axis=0)
    rgb = XYZ_TO_SRGB @ xyz
    return rgb / float(LUMA @ rgb)


def fit_k_rgb(radiance, albedo, cosine):
    """k_rgb (3,) from rendered radiances (N, 3) of Lambertian samples of albedo (N,) or (N, 3)
    lit at incidence cosines (N,): least squares of radiance = k albedo cos per channel."""
    radiance = np.asarray(radiance, np.float64).reshape(-1, 3)
    albedo = np.asarray(albedo, np.float64)
    if albedo.ndim == 1:
        albedo = albedo[:, None]
    x = (albedo * np.asarray(cosine, np.float64).reshape(-1, 1) * np.ones(3)).reshape(-1, 3)
    return (radiance * x).sum(axis=0) / (x * x).sum(axis=0)


@dataclass
class CameraModel:
    """The Sun in the camera's channels. `k_rgb`: explicit per-channel values (overrides the
    blackbody Sun); `scale`: the luminance of k_rgb otherwise. `white_balance`: "daylight"
    (the inverse of the Sun's colour, normalised to green: sunlit clouds white), "auto" (per
    image, as a camera's automatic white balance: `look.auto_balance`; closer to astronauts'
    photographs of hazy oblique views, but clouds are no longer exactly white) or explicit
    gains."""

    scale: float = 1.0
    sun_temperature_k: float = SUN_TEMPERATURE_K
    k_rgb: tuple | None = None
    white_balance: tuple | str = "daylight"
    _k: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if self.k_rgb is not None:
            k = np.asarray(self.k_rgb, np.float64)
        else:
            k = self.scale * sun_rgb(self.sun_temperature_k)
        self._k = tuple(float(x) for x in k)

    @property
    def k(self):
        """k_rgb (3 floats)."""
        return self._k

    @property
    def automatic(self):
        """Whether the white balance is set per image (`look.auto_balance`)."""
        return self.white_balance == "auto"

    @property
    def k_luminance(self):
        return float(LUMA @ np.asarray(self._k))

    @property
    def balance(self):
        """White balance gains (R, G, B); the daylight ones for "auto" (its per-image gains
        come from `look.auto_balance`)."""
        if isinstance(self.white_balance, str):
            if self.white_balance not in ("daylight", "auto"):
                raise ValueError(f"unknown white balance {self.white_balance!r}")
            k = self._k
            return (k[1] / k[0], 1.0, k[1] / k[2])
        return tuple(float(x) for x in self.white_balance)

    @property
    def solar_irradiance(self):
        """pi k_rgb: the solar irradiance in the renderer's units."""
        return tuple(math.pi * x for x in self._k)
