"""The land's bidirectional reflectance: MODIS's RossThick-LiSparse-R kernels, anchored to NBAR.

The land albedo of a product built with MODIS NBAR (`data.nbar`) is the reflectance seen from
the nadir with the Sun at its local solar noon. The light the land sends towards a view is that
albedo times F(geometry) / F(nadir, noon), with F = 1 + v K_vol + g K_geo the MODIS
semiempirical model divided by its isotropic weight (Lucht, Schaaf and Strahler 2000, eq. 37;
the MODIS ATBD v5.0, Strahler et al. 1999, eq. 37):

- K_vol: RossThick, [(pi/2 - xi) cos xi + sin xi] / (cos ts + cos tv) - pi/4 (Lucht eq. 38);
- K_geo: LiSparse-R with h/b = 2 and b/r = 1, the MODIS choice (Lucht eqs. 39-44, sec. IV.A),
  O - sec ts' - sec tv' + 1/2 (1 + cos xi') sec ts' sec tv'.

Angles: ts, tv the solar and view zenith angles; phi the relative azimuth, 0 when the Sun and the
sensor are on the same side (backscattering); xi the phase angle, the angle between the
directions to the Sun and to the sensor, cos xi = cos ts cos tv + sin ts sin tv cos phi (Lucht
eq. 43, with b/r = 1 the primed angles are the plain ones). So the kernels need only the three
cosines mu_s, mu_v and cos xi: tan ts tan tv cos phi = (cos xi - mu_s mu_v) / (mu_s mu_v).

Above 80 deg of either zenith angle the kernels are not evaluated: F keeps its value at 80 deg
for the same azimuth ("BRDF model results at angles larger than 80 deg should be viewed with
suspicion", Lucht et al. 2000, sec. IV.B).

The noon reference: the view at the nadir and the Sun at its local solar noon of the product's
day, cos ts0 = cos(lat - delta) for the declination delta (the definition of the NBAR of
collections 6 and 6.1, the MCD43 user's guide). The weights v = f_vol / f_iso and g = f_geo /
f_iso are global, the same in the three channels: fitted to GOES-18 and GOES-19 ABI and NOAA-20
VIIRS radiances over the western United States on 2026-09-22 (provisional, see docs/model.md).
"""

import math

import torch

COS_80 = math.cos(math.radians(80.0))


def kernels(mu_s, mu_v, cos_xi, cos_max=COS_80):
    """RossThick K_vol and LiSparse-R K_geo (h/b = 2, b/r = 1) at the cosines of the solar and
    view zenith angles mu_s, mu_v and of the phase angle cos_xi (tensors of one shape), the
    zenith angles held at 80 deg at most (`cos_max`: the cosine of that limit; the azimuth
    kept)."""
    mu_s = torch.clamp(mu_s, max=1.0)
    mu_v = torch.clamp(mu_v, max=1.0)
    sin_s = torch.sqrt(torch.clamp(1 - mu_s * mu_s, min=0.0))
    sin_v = torch.sqrt(torch.clamp(1 - mu_v * mu_v, min=0.0))
    across = sin_s * sin_v
    # cos phi from the phase angle (any value where a zenith angle is 0: it multiplies 0)
    cos_phi = torch.where(across > 1e-6, (cos_xi - mu_s * mu_v) / torch.clamp(across, min=1e-6),
                          torch.ones_like(across))  # fmt: skip
    cos_phi = torch.clamp(cos_phi, -1.0, 1.0)
    mu_s = torch.clamp(mu_s, min=cos_max)
    mu_v = torch.clamp(mu_v, min=cos_max)
    sin_s = torch.sqrt(torch.clamp(1 - mu_s * mu_s, min=0.0))
    sin_v = torch.sqrt(torch.clamp(1 - mu_v * mu_v, min=0.0))
    cos_xi = torch.clamp(mu_s * mu_v + sin_s * sin_v * cos_phi, -1.0, 1.0)
    xi = torch.arccos(cos_xi)
    k_vol = ((math.pi / 2 - xi) * cos_xi + torch.sin(xi)) / (mu_s + mu_v) - math.pi / 4
    tan_s, tan_v = sin_s / mu_s, sin_v / mu_v
    d2 = torch.clamp(tan_s * tan_s + tan_v * tan_v - 2 * tan_s * tan_v * cos_phi, min=0.0)
    sec = 1 / mu_s + 1 / mu_v
    tt = tan_s * tan_v
    cos_t = torch.clamp(2 * torch.sqrt(d2 + tt * tt * (1 - cos_phi * cos_phi)) / sec, -1.0, 1.0)
    t = torch.arccos(cos_t)
    overlap = (t - torch.sqrt(torch.clamp(1 - cos_t * cos_t, min=0.0)) * cos_t) * sec / math.pi
    k_geo = overlap - sec + 0.5 * (1 + cos_xi) / (mu_s * mu_v)
    return k_vol, k_geo


def shape(mu_s, mu_v, cos_xi, v, g):
    """F = 1 + v K_vol + g K_geo: the reflectance over its isotropic part."""
    k_vol, k_geo = kernels(mu_s, mu_v, cos_xi)
    return 1 + v * k_vol + g * k_geo


def factor(mu_s, mu_v, cos_xi, mu_noon, v, g):
    """F(geometry) / F(nadir, the Sun at noon of cosine mu_noon): the land's reflectance over
    its NBAR."""
    ones = torch.ones_like(mu_noon)
    return shape(mu_s, mu_v, cos_xi, v, g) / shape(mu_noon, ones, mu_noon, v, g)


def declination(day):
    """The Sun's declination (rad) at 12:00 UTC of `day` (ISO date; None: 0, an equinox)."""
    if not day:
        return 0.0
    from datetime import datetime, timezone

    import numpy as np

    from .frames import sun_direction

    when = datetime.fromisoformat(str(day)[:10]).replace(hour=12, tzinfo=timezone.utc)
    sun = np.asarray(sun_direction(when, "ecef"), dtype=np.float64)
    return float(math.asin(max(-1.0, min(1.0, sun[2] / np.linalg.norm(sun)))))
