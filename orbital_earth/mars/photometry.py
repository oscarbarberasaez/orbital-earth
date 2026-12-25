"""Mars's ground: Hapke's model (`moon.photometry.hapke`) with Vincendon 2013's mean parameters
(Planet. Space Sci. 76, 87) and the single scattering albedo that gives each place its radiance
factor at (30, 0, 30) deg (NumPy: the kernels' constants)."""

from functools import lru_cache

import numpy as np

from ..moon.photometry import hapke

# (his c is the share of the lobe backwards, 0.6: 0.2 in this form)
# (but for the opposition surge, B0 and H, 1 and 0.05 of his: they are what Hubble's visits from 0
# to 40 deg of phase ask for, docs/mars.md)
B, C, B0, H, ROUGHNESS = 0.12, 0.2, 2.0, 0.066, np.radians(17.0)
# the frost's factor at (30, 0, 30) deg, in the little light of its autumn and winter and in the
# spring's, and the day's mean insolation (over the mean Sun overhead) where one gives way to the
# other: what Hubble's visits from 1997 to 2007 ask for (docs/mars.md). In the spring it is that
# of an albedo of 0.4, Schmidt et al. 2010's mean of the seasonal cap
FROST = np.array([[0.16, 0.11, 0.09], [0.41, 0.31, 0.23]])
FROST_LIGHT = 0.10, 0.32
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
