"""The Earth's shadow at the Moon: the Sun's disc seen through the ring of air around the Earth.

Seen from the Moon the Earth hides the Sun, and what lights the umbra is the Sun's image bent by
the air. Radiance is kept along a ray, so the light at a point is the integral over the directions
that pass the Earth at a height h of

    I_sun(the direction bent back by delta(h))  T(h)

with T the transmittance of the whole line (the air of `orbital_worlds.atmosphere`: Rayleigh and
ozone), delta(h) = 2 x 0.57 deg x exp(-h / 8 km), and the share of the limb free of clouds at
that height. The refractive dimming needs no term of its own: it is the flattening of the image.
Below it, the light the air scatters into the umbra, `DIFFUSE`. NumPy alone: the engines use it for
the satellite's sun and the renderer for the ground's.

How it compares with a measured eclipse and with another model: docs/moon.md, Checks."""

import math
from functools import lru_cache

import numpy as np

EARTH_RADIUS = 6_371_000.0  # the mean one: the shadow's flattening (0.3 %) is not modelled
SUN_RADIUS = 6.957e8

RAYLEIGH, RAYLEIGH_H = np.array([7.45e-6, 13.08e-6, 24.15e-6]), 8000.0
OZONE = np.array([0.0316, 0.0234, 0.00238]) / 15_000  # a tent of 15 km around 25 km
BEND, BEND_H = 2 * math.radians(0.57), 8000.0
LIMB = np.array([0.53, 0.60, 0.69])  # the Sun's linear limb darkening
# the clouds and the aerosol along the limb: free of them at height h, 1 - exp(-(h / CLOUD_H)^3);
# CLOUD_H from the umbra of 2011-06-15 (Ugolnikov et al. 2011, fig. 2: docs/moon.md)
CLOUD_H = 6000.0
DIFFUSE = np.array([1.0e-7, 2.0e-7, 4.0e-7])  # of the Sun's light, in the umbra's middle


def _depth(h):
    """The optical depth (n, 3) of the whole line through the air with its lowest point at h."""
    s = np.linspace(0, 1, 160) ** 2 * 1.2e6  # m from that point
    r0 = EARTH_RADIUS + h[:, None]
    z = np.sqrt(r0**2 + s**2) - EARTH_RADIUS
    beta = (np.exp(-z / RAYLEIGH_H)[..., None] * RAYLEIGH
            + np.clip(1 - np.abs(z - 25e3) / 15e3, 0, None)[..., None] * OZONE)  # fmt: skip
    ds = np.diff(s)[:, None]
    return 2 * ((beta[:, 1:] + beta[:, :-1]) / 2 * ds).sum(1)


@lru_cache(maxsize=1)
def limb_air(n=400):
    """(heights m, transmittance (n, 3) with the clouds', bending rad) of the lines past the
    Earth."""
    h = (np.arange(n) + 0.5) / n * 100e3
    clear = 1 - np.exp(-((h / CLOUD_H) ** 3))
    return h, np.exp(-_depth(h)) * clear[:, None], BEND * np.exp(-h / BEND_H)


def _arc(a, theta, rho, nodes=48):
    """The integral over the azimuth of the limb-darkened disc of radius `rho` centred at `theta`
    on the ring of radius a (broadcast): (..., 3), 1 the disc's centre."""
    a, theta = np.broadcast_arrays(np.abs(a), theta)
    cos = (a**2 + theta**2 - rho**2) / np.maximum(2 * a * theta, 1e-15)
    half = np.arccos(np.clip(cos, -1, 1))
    phi = half[..., None] * (np.arange(nodes) + 0.5) / nodes
    d2 = a[..., None] ** 2 + theta[..., None] ** 2 - 2 * (a * theta)[..., None] * np.cos(phi)
    mu = np.sqrt(np.clip(1 - d2 / rho**2, 0, None))
    inside = d2 < rho**2
    light = np.where(inside[..., None], 1 - LIMB * (1 - mu[..., None]), 0)
    return light.mean(-2) * (2 * half)[..., None]


@lru_cache(maxsize=16)
def _profile(distance_km, rho_urad, n=160):
    """(angles (n,), light (n, 3)): `shadow` tabulated over the angle between the Earth's centre
    and the Sun's, from 0 to the edge of the penumbra."""
    distance, rho = distance_km * 1e3, rho_urad * 1e-6
    h, trans, bend = limb_air()
    alpha = (EARTH_RADIUS + h) / distance
    step = (h[1] - h[0]) / distance
    theta = np.linspace(0, alpha[-1] + rho, n)
    # (d_omega = alpha d_alpha d_phi; the source seen there is on the ring |alpha - bend|: bent
    # past the centre it is on the other side of the Earth, the same over the whole azimuth)
    source = np.abs(alpha - bend)
    out = np.zeros((n, 3))
    flux = math.pi * rho**2 * (1 - LIMB / 3)
    fine = np.linspace(alpha[-1] + step / 2, theta[-1] + rho, 600)
    middle, width = (fine[1:] + fine[:-1]) / 2, np.diff(fine)
    for i, t in enumerate(np.maximum(theta, 1e-9)):
        out[i] = (_arc(source, t, rho) * trans * (alpha * step)[:, None]).sum(0)
        out[i] += (_arc(middle, t, rho) * (middle * width)[:, None]).sum(0)
    light = out / flux
    return theta, np.clip(light + DIFFUSE * np.clip(1 - light, 0, 1), 0, 1)


def profile(distance, sun_distance):
    """The table for a point at `distance` (m) from the Earth's centre: see `_profile` (its
    distance and the Sun's radius rounded to 0.3 %: one table lasts an eclipse)."""
    return _profile(round(distance / 1e6) * 1000, round(1e6 * SUN_RADIUS / sun_distance / 10) * 10)


def edge(distance, sun_distance):
    """The angle between the Earth's centre and the Sun's (rad) beyond which there is no eclipse."""
    return (EARTH_RADIUS + 100e3) / distance + SUN_RADIUS / sun_distance


def shadow(point, earth, sun_vector):
    """The Sun's light (3,) at `point` (m) relative to its light without the Earth, whose centre
    is at `earth`; `sun_vector`: the Sun's centre. All in the same axes."""
    e, s = np.asarray(earth) - point, np.asarray(sun_vector) - point
    d, ds = float(np.linalg.norm(e)), float(np.linalg.norm(s))
    angle = math.atan2(float(np.linalg.norm(np.cross(e, s))), float(e @ s))
    if angle >= edge(d, ds):
        return np.ones(3)
    theta, light = profile(d, ds)
    return np.array([np.interp(angle, theta, light[:, c]) for c in range(3)])
