"""Mars's ground: Hapke's model (`moon.photometry.hapke`) with Vincendon 2013's mean parameters
(Planet. Space Sci. 76, 87) and the single scattering albedo that gives each place its radiance
factor at (30, 0, 30) deg (NumPy: the kernels' constants)."""

from functools import lru_cache

import numpy as np

from ..moon.photometry import hapke

# (his c is the share of the lobe backwards, 0.6: 0.2 in this form)
B, C, B0, H, ROUGHNESS = 0.12, 0.2, 1.0, 0.05, np.radians(17.0)
# the frost's factor at (30, 0, 30) deg: an albedo of 0.4 (Schmidt et al. 2010, the mean of the
# seasonal cap) with the ratios of the channels of the bright seasonal cap, its dust in the air
# taken away (James et al. 2005, Icarus 174, 596, fig. 2, their point 1, the mean of Ls 235 - 265)
FROST = np.array([0.37, 0.336, 0.316])
COS30 = 3**0.5 / 2


def factor(w, mu0=COS30, mu=1.0, g=np.pi / 6):
    """I/F of a single scattering albedo at some angles, by default (30, 0, 30) deg."""
    return hapke(mu0, mu, g, w, B, C, B0, H, ROUGHNESS)


@lru_cache(maxsize=1)
def gamma_fit():
    """(4,): the cubic in sqrt(I/F at (30, 0, 30)) that gives sqrt(1 - w)."""
    gamma = np.linspace(0.02, 0.97, 200)
    f = np.array([float(factor(1 - g * g)) for g in gamma])
    return np.polynomial.polynomial.polyfit(np.sqrt(f), gamma, 3, w=1 / np.sqrt(f + 0.02))


@lru_cache(maxsize=1)
def hemisphere():
    """The albedo of the ground under an even sky over its factor at (30, 0, 30) deg."""
    x, wx = np.polynomial.legendre.leggauss(12)
    x, wx = (x + 1) / 2, wx / 2
    psi = (np.arange(24) + 0.5) * np.pi / 24
    mu0, mu, p = np.meshgrid(x, x, psi, indexing="ij")
    cos = mu0 * mu + np.sqrt((1 - mu0**2) * (1 - mu**2)) * np.cos(p)
    w = 1 - np.polynomial.polynomial.polyval(np.sqrt(0.15), gamma_fit()) ** 2
    f = factor(w, mu0, mu, np.arccos(np.clip(cos, -1, 1)))
    # the light given back for the incidence (2 mu dmu, over the azimuth), averaged over the sky
    # (f is over the Sun's own irradiance: divided by mu0 and weighted by it)
    albedo = 4 * np.einsum("ijk,i,j,j->", f, wx, wx, x) / len(psi)
    return float(albedo / factor(w))
