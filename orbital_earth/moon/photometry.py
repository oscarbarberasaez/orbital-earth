"""The Moon's reflectance: Hapke's model with LROC's parameters (NumPy: the kernels' reference).

The maps (`WAC_EMP`) give the radiance factor I/F of every place seen at incidence 30, emission 0
and phase 30 deg; Hapke's bidirectional reflectance carries it to the angles of the view:

    I/F (i, e, g) = I/F_map  h(i, e, g) / h(30, 0, 30)

with h of `hapke` and the parameters of LROC's maps (WAC_HAPKEPARAMMAP): the medians over 70 N -
70 S of each band. How it compares with LROC's own normalised mosaics: docs/moon.md, Checks."""

import numpy as np

# band (nm): w, b, c, Bs0, hs (the medians of WAC_HAPKEPARAMMAP_7BAND)
BANDS = {415: (0.2341, 0.2372, 0.3282, 2.0251, 0.0630),
         566: (0.3378, 0.2332, 0.3696, 1.7156, 0.0599),
         643: (0.3955, 0.2279, 0.4242, 1.6595, 0.0505)}  # fmt: skip
ROUGHNESS = np.radians(23.657)  # fixed in those maps (and Bc0 = 0, filling factor K = 1)
# the camera's channels (~620, 540 and 465 nm: radiometry) between the bands: weights of (415,
# 566, 643)
CHANNELS = np.array([[0.0, 23 / 77, 54 / 77], [26 / 151, 125 / 151, 0.0],
                     [101 / 151, 50 / 151, 0.0]])  # fmt: skip


def channel_parameters():
    """(3, 5): w, b, c, Bs0 and hs in the camera's R, G and B."""
    return CHANNELS @ np.array([BANDS[b] for b in (415, 566, 643)])


def _h(x, w):
    """Ambartsumian-Chandrasekhar's H (Hapke 2002's approximation)."""
    g = np.sqrt(1 - w)
    r0 = (1 - g) / (1 + g)
    x = np.maximum(x, 1e-6)
    return 1 / (1 - w * x * (r0 + (1 - 2 * r0 * x) / 2 * np.log((1 + x) / x)))


def _rough(mu0, mu, g, theta):
    """Hapke 1984's macroscopic roughness: (mu0e, mue, S)."""
    chi = 1 / np.sqrt(1 + np.pi * np.tan(theta) ** 2)
    i, e = np.arccos(np.clip(mu0, 0, 1)), np.arccos(np.clip(mu, 0, 1))
    si, se = np.sin(i), np.sin(e)
    psi = np.arccos(np.clip((np.cos(g) - mu0 * mu) / np.maximum(si * se, 1e-6), -1, 1))
    f = np.exp(-2 * np.tan(np.minimum(psi, np.pi - 1e-4) / 2))
    cot = 1 / np.tan(theta)
    e1 = lambda x: np.exp(-2 / np.pi * cot / np.maximum(np.tan(x), 1e-6))  # noqa: E731
    e2 = lambda x: np.exp(-(cot**2) / np.pi / np.maximum(np.tan(x), 1e-6) ** 2)  # noqa: E731
    eta = lambda x: chi * (np.cos(x) + np.sin(x) * np.tan(theta) * e2(x) / (2 - e1(x)))  # noqa: E731
    s2, p = np.sin(psi / 2) ** 2, psi / np.pi
    tan = np.tan(theta)
    # i <= e
    d = 2 - e1(e) - p * e1(i)
    mu0a = chi * (mu0 + si * tan * (np.cos(psi) * e2(e) + s2 * e2(i)) / d)
    mua = chi * (mu + se * tan * (e2(e) - s2 * e2(i)) / d)
    sa = mua / eta(e) * mu0 / eta(i) * chi / (1 - f + f * chi * mu0 / eta(i))
    # i > e
    d = 2 - e1(i) - p * e1(e)
    mu0b = chi * (mu0 + si * tan * (e2(i) - s2 * e2(e)) / d)
    mub = chi * (mu + se * tan * (np.cos(psi) * e2(i) + s2 * e2(e)) / d)
    sb = mub / eta(e) * mu0 / eta(i) * chi / (1 - f + f * chi * mu / eta(e))
    near = i <= e
    return np.where(near, mu0a, mu0b), np.where(near, mua, mub), np.where(near, sa, sb)


def hapke(mu0, mu, g, w, b, c, bs0, hs, theta=ROUGHNESS):
    """The radiance factor I/F (pi times the bidirectional reflectance) at the cosines of the
    incidence and the emission and the phase angle `g` (rad)."""
    mu0, mu, g = (np.asarray(x, np.float64) for x in (mu0, mu, g))
    mu0e, mue, s = _rough(mu0, mu, g, theta)
    cg = np.cos(g)
    p = ((1 + c) / 2 * (1 - b * b) / (1 - 2 * b * cg + b * b) ** 1.5
         + (1 - c) / 2 * (1 - b * b) / (1 + 2 * b * cg + b * b) ** 1.5)  # fmt: skip
    shoe = 1 + bs0 / (1 + np.tan(np.minimum(g, np.pi - 1e-6) / 2) / hs)
    out = p * shoe + _h(mu0e, w) * _h(mue, w) - 1
    out = w / 4 * mu0e / np.maximum(mu0e + mue, 1e-6) * out * s
    return np.where((mu0 > 0) & (mu > 0), np.maximum(out, 0), 0)


def normal_factor(parameters=None):
    """h(30, 0, 30) of each channel (3,)."""
    parameters = channel_parameters() if parameters is None else parameters
    a = np.pi / 6
    return np.array([float(hapke(np.cos(a), 1.0, a, *q)) for q in parameters])
