"""Physical atmosphere of the Earth seen from space.

Radiances are in the renderer's units: a Lambertian surface of albedo a lit by the Sun at
normal incidence has radiance k_rgb * a, so the solar irradiance is pi * k_rgb (see
`radiometry`).

- Rayleigh scattering beta_R(h) = beta_R0 exp(-h / H_R) at the camera's three bands; aerosol
  scattering and extinction in a boundary layer (scale height 1.2 km) plus a free-tropospheric
  background (4 km). Its phase, single-scattering albedo and spectral slope by default those of
  OPAC's maritime clean aerosol at 80 % humidity (Hess et al. 1998, Mie theory; the tabulated
  phase per channel of aerosol_table.json, made by data/aerosol_table.py), or with
  `aerosol_phase` "hg" the model before: Henyey-Greenstein of asymmetry g (Henyey and
  Greenstein 1941), grey; "dust" absorbs in the blue (HG). Its optical depth: the profile's
  (0.127 at 550 nm), or the day's from a global product (GEOS-FP, data/aerosol.py) scaling the
  profile along each ray. Ozone (Chappuis band) absorption with a tent profile around 25 km.
- Single scattering of the Sun along each view ray (mid-point rule, `steps`), the transmittance
  to the Sun integrated numerically (`sun_steps`) with the samples crowded towards the point;
  all higher orders from the isotropic multiple-scattering transfer table of Hillaire (2020).
- The Earth hides the solar disc gradually (no hard terminator) and the ray to the Sun is bent
  by the refraction of the air it still crosses, so a low Sun lights the air under a reddened
  beam as at sunset.
- Surface and clouds are lit by the direct beam plus the light that the air scatters forward on
  the way (after Iqbal 1983, eqs. 7.4.14-7.4.15 and 7.6.10; the exponential form is ours:
  T = exp(-(tau_abs + tau_R / 2 + (1 - F) tau_sca,aer) / mu0)) and seen through the view
  transmittance.
- Sun glint on water (Cox and Munk 1954), the solar disc with limb darkening, and the relief
  shading of the land from a terrain model.
- On a product whose land albedo is MODIS NBAR (data.nbar), the land's bidirectional
  reflectance: MODIS's RossThick-LiSparse-R kernels anchored to the NBAR's geometry (the nadir,
  the Sun at local noon), see `brdf`. Elsewhere the land is Lambertian.

Not modelled: the angular distribution of the skylight on the surface (it arrives with the
Sun's cosine), polarisation and the spectral detail inside each colour channel.
"""

import functools
import json
import math
from pathlib import Path

import torch

from ._core import EARTH_RADIUS as R0
from ._core import (
    _compile_enabled,
    dot,
    fused,
    geodetic,
    graphed,
    grid_bilinear,
    patch_coords,
    patch_weight,
    times,
)

# Cox and Munk measured the wind 12.5 m (41 ft) above the sea; the winds given (GFS's, the
# default `wind_m_s`) are 10 m ones, taken to 12.5 m by a logarithmic profile: U(12.5 m) =
# U(10 m) ln(12.5 / z0) / ln(10 / z0), 1.03 for a roughness length z0 ~ 6 mm (1.02 for the
# open sea's ~0.1 mm)
COX_MUNK_WIND = 1.03

# aerosol presets (overridden by explicit settings). "dust": mineral dust over deserts, from
# the AERONET climatology of desert dust (Dubovik et al. 2002; Eck et al. 1999): optical depth
# ~0.35 at 550 nm (0.31 in a 2 km layer plus the background), Angstrom exponent ~0.3 (coarse
# particles), single-scattering albedo 0.95 / 0.94 / 0.92 at the red, green and blue channels
# (iron oxides absorb the blue) and asymmetry 0.68: the median of Dubovik et al. 2002's three
# dust sites (Bahrain, Solar Village, Cape Verde; Table 1, pp. 596-597) at 440 and 670 nm,
# interpolated linearly to 620 / 540 / 465 nm (until 2026-12-19: 0.97 / 0.95 / 0.91 and 0.73),
# with the Henyey-Greenstein phase of that asymmetry (pending: a tabulated phase of its own).
# "maritime" scatters with the Mie phase function of OPAC's maritime clean aerosol
# (aerosol_table.json, below)
AEROSOLS = {
    "maritime": {},
    "dust": {"mie_extinction": 1.55e-4, "mie_scattering": 0.95 * 1.55e-4, "mie_height_m": 2000.0,
             "mie_g": 0.68, "aerosol_angstrom": 0.3, "aerosol_ssa": [0.95, 0.94, 0.92],
             "aerosol_phase": "hg"},
}

# the aerosol's phase function per channel (built by data/aerosol_table.py from OPAC 4.0: the
# maritime clean type at 80 % relative humidity, Hess et al. 1998), with its asymmetry,
# single-scattering albedo and Angstrom exponent
AEROSOL_TABLE = Path(__file__).with_name("aerosol_table.json")


@functools.lru_cache(maxsize=1)
def aerosol_table():
    """The aerosol's tabulated optics (aerosol_table.json) as a dict."""
    return json.loads(AEROSOL_TABLE.read_text(encoding="utf-8"))


def slope_normal(up, axis, east_slope, north_slope):
    """Normal (N, 3) of terrain with slopes dz/dx (east) and dz/dy (north) at points of local
    vertical `up` (N, 3), `axis` the Earth's rotation axis in the same frame."""
    east = torch.linalg.cross(axis.expand_as(up), up)
    east = east / torch.clamp(torch.linalg.norm(east, dim=1, keepdim=True), min=1e-9)
    north = torch.linalg.cross(up, east)
    n = up - east_slope[:, None] * east - north_slope[:, None] * north
    return n / torch.linalg.norm(n, dim=1, keepdim=True)


@fused
def _relief_shadow(lat, lon, az_n, az_e, h0, tan_e, height, patch, soft):
    """The cast shadow (N,) of `Atmosphere.relief_factor`: the patch's height field along the
    Sun's azimuth (16 steps, 0.4 to 30 km) rising above the ray to the Sun, softened over
    `soft` m. One compiled call (eager, its 16 steps took ~150 launches)."""
    lit = torch.ones_like(h0)
    for k in range(16):
        d = 400.0 * 1.29**k  # m
        dlat = az_n * d / R0
        dlon = az_e * d / (R0 * torch.clamp(torch.cos(lat), min=1e-3))
        _, lp, lo = patch_coords(geodetic(lat + dlat), lon + dlon, patch)
        rise = grid_bilinear(height, lp, lo) - h0 - d * tan_e
        lit = torch.minimum(lit, torch.clamp(1 - rise / soft, 0, 1))
    return lit


class Atmosphere:
    """The atmosphere's physics and its settings (a dict of overrides of the defaults below)."""

    def __init__(self, config=None, device="cpu"):
        config = dict(config or {})
        preset = config.get("aerosol", "maritime")
        if preset not in AEROSOLS:
            raise ValueError(f"unknown aerosol {preset!r}: one of {sorted(AEROSOLS)}")
        config = {**AEROSOLS[preset], **config}
        device = torch.device(device)

        def vec(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        # Rayleigh at the camera's bands (~620, 540, 465 nm): the vertical optical depths of
        # Bodhaine et al. 1999 (Table 3, p. 1860: dry air with 360 ppm CO2, sea level,
        # 1013.25 mb, 45 deg) at those wavelengths, 0.0596, 0.1046, 0.1932, over a scale
        # height of 8 km
        self.rayleigh = vec(config.get("rayleigh_scattering", [7.45e-6, 13.08e-6, 24.15e-6]))
        self.h_rayleigh = float(config.get("rayleigh_height_m", 8000.0))
        # marine aerosol: optical depth ~0.08 at 550 nm in a 1.2 km layer
        self.mie_scattering = float(config.get("mie_scattering", 6.5e-5))
        self.mie_extinction = float(config.get("mie_extinction", 7.0e-5))
        self.h_mie = float(config.get("mie_height_m", 1200.0))
        # the phase function: "mie", the table of OPAC's maritime clean aerosol per channel
        # (aerosol_table.json; its g, single-scattering albedo and Angstrom exponent the
        # defaults of the settings below), or "hg", Henyey-Greenstein of asymmetry `mie_g`
        # (default 0.8, grey, scattering 6.5e-5 of the extinction 7e-5: the model before)
        self.aerosol_phase = str(config.get("aerosol_phase", "mie"))
        if self.aerosol_phase not in ("mie", "hg"):
            raise ValueError(f"aerosol_phase: 'mie' or 'hg', not {self.aerosol_phase!r}")
        table = aerosol_table() if self.aerosol_phase == "mie" else None
        self.phase_table = None
        self.phase_continental = None
        if table is not None:  # (3, n) per channel, mean 1 over the sphere, theta 0 .. 180 deg
            self.phase_table = vec(table["phase"])
            self.phase_step = math.radians(float(table["theta_step_deg"]))
            # OPAC's continental average, mixed into the phase per ray by the day's share of
            # continental species where the product has it (`aerosol_mix`, default True; its
            # g, albedo and Angstrom exponent are not mixed: those of the tables above)
            if bool(config.get("aerosol_mix", True)):
                self.phase_continental = vec(table["continental_average"]["phase"])
        # the asymmetry: the forward peak of the delta scaling (and the Henyey-Greenstein's)
        self.g = float(config.get("mie_g", 0.8 if table is None else table["g"][1]))
        # spectral aerosol: the extinction follows an Angstrom law across the channels'
        # effective wavelengths, tau ~ lambda^-alpha (the table's, 0.09; "hg": 0, grey), and
        # the scattering is the single-scattering albedo per channel times it (the table's,
        # 0.9975; "hg": the ratio of the green coefficients above in every channel). The
        # coefficients above are the green's
        bands = config.get("aerosol_wavelengths_nm", [620.0, 540.0, 465.0])
        wavelengths = [float(x) for x in bands]
        alpha = float(config.get("aerosol_angstrom", 0.0 if table is None else table["angstrom"]))
        self.aerosol_angstrom = alpha
        spectral = vec([(w / wavelengths[1]) ** -alpha for w in wavelengths])
        self.ext_rgb = self.mie_extinction * spectral
        ssa = config.get("aerosol_ssa", None if table is None else table["ssa"])
        self.sca_rgb = (self.mie_scattering * spectral if ssa is None
                        else vec([float(x) for x in ssa]) * self.ext_rgb)  # fmt: skip
        # free-tropospheric background aerosol above that layer: scattering coefficient at the
        # ground (1/m) and scale height (optical depth +0.04). Looking at a low Sun, its forward
        # scattering of the reddened sunlight is the orange band of the twilight limb
        self.bg_scattering = float(config.get("aerosol_background_scattering", 1e-5))
        self.h_bg = float(config.get("aerosol_background_height_m", 4000.0))
        self.bg_ratio = self.bg_scattering / self.mie_scattering if self.mie_scattering else 0.0
        # the profile's vertical optical depth at 550 nm (the green's by the Angstrom law): the
        # day's map of the global product (aerosol.npy, data.aerosol) scales each ray's
        # profile by its own over this one (`aerosol_map`: False keeps this one everywhere)
        tau_green = self.mie_extinction * (self.h_mie + self.bg_ratio * self.h_bg)
        self.tau550 = tau_green * (550.0 / wavelengths[1]) ** -alpha
        self.aerosol_map = bool(config.get("aerosol_map", True))
        # share of the aerosol scattering that goes on downwards (Iqbal's F_c, eq. 6.17.2; 0.84
        # is the constant of his Model C, eq. 7.6.10, p. 190), and the light on
        # the surface and the clouds: "total" (direct beam plus that forward-scattered light)
        # or "direct" (the beam alone)
        self.forward = float(config.get("aerosol_forward_fraction", 0.84))
        self.illumination = config.get("illumination", "total")
        # ozone: a 300 DU column (the global mean, Salawitch et al. 2019, Q3; tent profile,
        # integral = peak x 15 km) with the cross sections of Serdyuchenko et al. 2014 at 293 K
        # weighted by the channels' responses times the Sun's spectrum (data/ozone.py: 3.92,
        # 2.90, 0.295e-21 cm2): vertical optical depths 0.0316 / 0.0234 / 0.00238
        self.ozone = vec(config.get("ozone_absorption", [0.0316 / 15000, 0.0234 / 15000,
                                                         0.00238 / 15000]))  # fmt: skip
        self.top = float(config.get("top_m", 100_000.0))
        self.steps = int(config.get("steps", 32))
        self.sun_steps = int(config.get("sun_steps", 16))
        # angular radius of the Sun (rad): the Earth hides it gradually
        self.sun_radius = math.radians(float(config.get("sun_radius_deg", 0.267)))
        # the refraction at the horizon (the Astronomical Almanac adopts 34' = 0.567 deg; its
        # formula on p. B87 gives 34.1' at 1010 mbar and 10 C); a grazing ray is bent by twice
        # it x exp(-h_t / 8 km): an own choice, the exponential atmosphere of Melbourne et al.
        # 1994 (JPL Publ. 94-18, eqs. 7.24-7.28, 1.16 deg at h_t = 0)
        self.refraction = math.radians(float(config.get("horizon_refraction_deg", 0.57)))
        # the solar disc's linear limb darkening I(mu) / I(1) = 1 - u (1 - mu) per channel
        # (R, G, B): u = 3 (1 - F/I), which keeps the disc's flux, with the ratio F/I of the
        # disc's mean to its centre's intensity of Neckel and Labs 1994 (Table I, p. 98)
        # interpolated to 620, 540 and 465 nm
        self.limb_darkening = [float(x) for x in config.get("limb_darkening",
                                                             [0.53, 0.60, 0.69])]  # fmt: skip
        # multiple scattering (Hillaire 2020); the ground albedo of its second order is the
        # Earth's mean, clouds included, where the caller gives no local albedo (`march`)
        self.multiple = bool(config.get("multiple_scattering", True))
        self.ms_albedo = float(config.get("ms_ground_albedo", 0.15))
        # the aerosol's forward peak taken as unscattered (delta scaling: the higher orders
        # scatter sigma_s (1 - g) isotropically, and the light on its way to and from each
        # point is extinguished by sigma_t - g sigma_s), see `march`
        self.ms_delta = bool(config.get("ms_delta_scaling", True))
        # the sunlight's transmittance read from a table of height and Sun elevation (it
        # depends on nothing else) instead of integrated at every point, see `sun_transmittance`
        self.sun_lut = bool(config.get("sun_lut", True))
        self._air_graphs = {}
        self._sun_luts = {}
        self._compiled = {}
        # its elevations (rad, above a point's geometric horizon): below the lowest the Sun is
        # set even refracted (bent by at most twice the horizon refraction), the highest is
        # 90 deg plus the dip of the horizon at the top of the air
        self._lut_low = -(2 * self.refraction + self.sun_radius + math.radians(0.1))
        self._lut_high = math.pi / 2 + math.acos(R0 / (R0 + self.top)) + math.radians(0.5)
        self.device = device
        self.ms_lut = self.ms_lut_ground = None
        if self.multiple:
            self.ms_lut, self.ms_lut_ground = self.multiple_scattering_lut(device)
        # path reflectance removed from the ground texture (0 for a bottom-of-atmosphere
        # surface such as the products of this package)
        self.path = vec(config.get("path_reflectance", [0.0, 0.0, 0.0]))
        self.wind = float(config.get("wind_m_s", 7.0))  # surface wind of the glint
        self.water = config.get("water", {"max_red": 0.035, "blue_over_red": 1.2})
        # clouds are nearly grey: their colour is kept within +-cloud_tint of the luminance
        self.cloud_tint = float(config.get("cloud_tint", 0.05))
        # the clouds' reflectance: "table" (DISORT, Mie droplets: cloud_optics) or
        # "two_stream" (the march's closed form alone, no phase function: the model before)
        self.cloud_shading = str(config.get("cloud_shading", "table"))
        if self.cloud_shading not in ("table", "two_stream"):
            raise ValueError(f"cloud_shading: 'table' or 'two_stream', not {self.cloud_shading!r}")
        self.cloud_skylight = bool(config.get("cloud_skylight", True))
        self.sky = None  # skylight on the clouds per channel (set by the globe)
        # the own-luminance ramp of the patch's cloud coverage
        self.patch_cover = tuple(float(x) for x in config.get("patch_cover", (0.03, 0.08)))
        # cumulus smaller than the patch's texel (patch.subtexel_cumulus): off by default;
        # {"ell_m": noise cell (m), "r_c": the cumulus' own reflectance, "width": edge width in
        # noise units, "dome": the noise above the edge where a cumulus reaches its column's
        # full height (0: flat tops), "seed"}
        sub = config.get("subtexel_cumulus") or {}
        self.subtexel = None
        if float(sub.get("ell_m", 0.0)) > 0:
            self.subtexel = {"ell_m": float(sub["ell_m"]), "r_c": float(sub.get("r_c", 0.35)),
                             "width": float(sub.get("width", 0.08)),
                             "dome": float(sub.get("dome", 0.0)),
                             "seed": int(sub.get("seed", 7919))}  # fmt: skip
        # block of the local clear ocean used by `clean_ground`
        self.ground_block = int(config.get("ground_block", 32))
        self.patch_surface = bool(config.get("patch_surface", True))
        # the land's bidirectional reflectance (brdf): "auto" (on where the global product's
        # land albedo is MODIS NBAR, globe.json "nbar"), True or False (Lambertian); its
        # weights over the isotropic part, the same in the three channels (provisional, see
        # docs/model.md)
        brdf = config.get("surface_brdf", "auto")
        if brdf not in ("auto", True, False):
            raise ValueError(f"surface_brdf: 'auto', True or False, not {brdf!r}")
        self.surface_brdf = brdf
        self.brdf_v = float(config.get("brdf_volumetric", 0.62))
        self.brdf_g = float(config.get("brdf_geometric", 0.19))
        # its factor held at most at the largest it reached on the geometries it was fitted
        # on (2.9: GOES-18 at 22:20Z over western North America), and not applied to ice and
        # snow: where the product does not tell them apart, the share of the albedo's darkest
        # channel over a ramp (0.3 to 0.5: 97 % of Antarctica's land, 0.3 % of the land
        # within 55 deg of the equator, in globe-2026-09-22-v10)
        self.brdf_max = float(config.get("brdf_max", 3.0))
        self.ice_albedo = tuple(float(x) for x in config.get("ice_albedo", (0.3, 0.5)))
        # relief shading of the patch's land: the slope's own cosine to the Sun, with
        # `terrain_sky` of the flat ground's light kept as skylight
        self.terrain_shading = bool(config.get("terrain_shading", True))
        self.terrain_sky = float(config.get("terrain_sky", 0.2))
        # relief of the patch's cloud tops for the light of a low Sun (see relief_factor)
        self.relief_m = float(config.get("cloud_relief_m", 2000.0))
        self.low_top = float(config.get("patch_low_top_m", 2000.0))
        # the patches' clouds on the day's retrieved tops and thicknesses (tops.npy, thick.npy)
        self.real_tops = bool(config.get("real_tops", True))
        # the tiled clouds moved by the wind to the instant: by whole texels ("nearest") or
        # read bilinearly at the fractional shift ("bilinear", earlier: it blurred them)
        self.cloud_advection = str(config.get("cloud_advection", "nearest"))
        if self.cloud_advection not in ("nearest", "bilinear"):
            raise ValueError("cloud_advection: 'nearest' or 'bilinear', not "
                             f"{self.cloud_advection!r}")
        self.relief_diffuse = float(config.get("cloud_relief_diffuse", 0.3))
        # a face square to a Sun 3 deg high is ~20 x brighter than the flat layer
        self.relief_max = float(config.get("cloud_relief_max", 30.0))
        self.relief_soft = 150.0  # m of rise over which a cast shadow fades in
        # the cirrus as a two-dimensional fibrous veil at `cirrus_veil_height_m`
        self.cirrus = bool(config.get("cirrus_veil", True))
        self.veil_height = float(config.get("cirrus_veil_height_m", 10000.0))
        self.cirrus_g = float(config.get("cirrus_g", 0.75))  # ice asymmetry of the veil
        self.veil_wave_deg = float(config.get("cirrus_wave_deg", 22.0))
        self.veil_edge_tau = float(config.get("cirrus_edge_tau", 0.3))
        # thin cirrus around the retrieved high clouds, times this factor (0: none)
        self.cirrus_halo = float(config.get("cirrus_halo", 0.0))
        # relief of the bright decks from the day's retrieved cloud optical thickness (0: off)
        self.cot_texture = float(config.get("cloud_texture_cot", 1.0))
        self.veil_sheet = float(config.get("cirrus_sheet", 0.35))  # smooth share of the veil
        self.veil_aspect = float(config.get("cirrus_aspect", 10.0))
        self.veil_warp = float(config.get("cirrus_warp", 1.0))
        self.veil_max_tau = float(config.get("cirrus_veil_max_tau", 2.5))
        self.veil_smooth = float(config.get("cirrus_veil_smooth_texels", 10.0))

    # --- densities and optical depths --------------------------------------------------------

    @property
    def cloud_optics(self):
        """The clouds' reflectance table on the device (cloud_optics), or None (two-stream)."""
        if self.cloud_shading != "table":
            return None
        from .cloud_optics import cloud_optics

        return cloud_optics(self.device)

    def mie_density(self, h, scale=None):
        """Aerosol density (N,) at heights h (N,) relative to the boundary layer's at the ground:
        the 1.2 km layer plus the free-tropospheric background; times `scale` (N,) if given (the
        day's optical depth over the profile's, see `march`)."""
        h = torch.clamp(h, min=0.0)
        density = torch.exp(-h / self.h_mie) + self.bg_ratio * torch.exp(-h / self.h_bg)
        return density if scale is None else density * scale

    def extinction(self, h, scale=None):
        """Extinction coefficient (N, 3) at heights h (N,) (the aerosol's times `scale`)."""
        h = torch.clamp(h, min=0.0)
        rayleigh = torch.exp(-h / self.h_rayleigh)[:, None] * self.rayleigh
        mie = self.mie_density(h, scale)[:, None] * self.ext_rgb
        ozone = torch.clamp(1 - torch.abs(h - 25_000.0) / 15_000.0, min=0.0)[:, None] * self.ozone
        return rayleigh + mie + ozone

    def lost_light(self, h):
        """Coefficient (N, 3) of the sunlight lost on its way down at heights h (N,): absorption
        (ozone, aerosol) plus the scattering that does not go on downwards, (1 - 1/2) of the
        Rayleigh and (1 - F) of the aerosol."""
        h = torch.clamp(h, min=0.0)
        rayleigh = torch.exp(-h / self.h_rayleigh)[:, None] * self.rayleigh
        mie = self.mie_density(h)[:, None]
        ozone = torch.clamp(1 - torch.abs(h - 25_000.0) / 15_000.0, min=0.0)[:, None] * self.ozone
        absorbed = (self.ext_rgb - self.sca_rgb) * mie + ozone
        return absorbed + 0.5 * rayleigh + (1 - self.forward) * self.sca_rgb * mie

    def light_transmittance(self, points, sun):
        """Sunlight (N, 3) reaching points (N, 3, m) per unit of the solar irradiance on them:
        the direct beam plus the light that the air scatters forward on the way (Iqbal 1983;
        plane-parallel, so its share near the horizon is approximate). With "illumination":
        "direct", the direct beam only."""
        if self.illumination == "direct":
            return self.sun_transmittance(points, sun)
        return self.sun_transmittance(points, sun, self.lost_light)

    def sun_transmittance(self, points, sun, coefficient=None):
        """Transmittance (N, 3) from points (N, 3, m) to the Sun along the refracted ray
        (`sun_transmittance_exact`), for the attenuation `coefficient` (default: the
        extinction). The atmosphere being spherically symmetric, it depends only on the
        point's height and the Sun's elevation above the point's geometric horizon: with
        `sun_lut` (default) it is read (bilinear) from a table of both, computed exactly at its
        nodes once per coefficient: 256 heights (quadratic from the ground to the top) by 1024
        elevations from -1.5 to 101 deg (quadratic from the lowest, so ~0.0001 deg apart where
        the Sun sets; below the lowest it is set even refracted). Against the integral: 1e-5 on
        average, 2.3e-3 (0.7 %) at worst, where the Sun sets."""
        if not self.sun_lut:
            return self.sun_transmittance_exact(points, sun, coefficient)
        out = self._read_sun_table(self._sun_table_of(coefficient), points, sun)
        # above the air the table's geometry no longer holds (its heights end at the top)
        above = torch.nonzero((points * points).sum(dim=1) > (R0 + self.top) ** 2).reshape(-1)
        if len(above):
            out[above] = self.sun_transmittance_exact(points[above], sun, coefficient)
        return out

    def _sun_table_of(self, coefficient=None):
        coefficient = coefficient or self.extinction
        key = getattr(coefficient, "__func__", coefficient)  # a bound method's function
        lut = self._sun_luts.get(key)
        if lut is None:
            lut = self._sun_luts[key] = self._sun_table(coefficient)
        return lut

    def _read_sun_table(self, lut, points, sun):
        sun = sun.to(points.dtype)
        sun = sun / torch.linalg.norm(sun)
        r = torch.sqrt((points * points).sum(dim=1))
        cos_sun = ((points * sun).sum(dim=1) / r).to(torch.float32)
        return self._sun_table_at(lut, (r - R0).to(torch.float32), cos_sun)

    def _sun_table_at(self, lut, h, cos_sun):
        """The table of `sun_transmittance` read at heights h (N, m) and cosines of the Sun's
        zenith angle (N,), both float32 (the dip of the horizon from the height itself)."""
        h = torch.clamp(h, min=0.0)
        dip = torch.atan(torch.sqrt(h * (2 * R0 + h)) / R0)
        x = torch.arcsin(torch.clamp(cos_sun, -1, 1)) + dip
        u = torch.sqrt(torch.clamp((x - self._lut_low) / (self._lut_high - self._lut_low), 0, 1))
        v = torch.sqrt(torch.clamp(h / self.top, 0, 1))
        grid = torch.stack([2 * u - 1, 2 * v - 1], dim=-1).view(1, -1, 1, 2)
        out = torch.nn.functional.grid_sample(lut, grid, mode="bilinear", align_corners=True,
                                              padding_mode="border")[0, :, :, 0].T  # fmt: skip
        return torch.where((x < self._lut_low)[:, None], 0.0, out)

    def _sun_table(self, coefficient, n_h=256, n_u=1024):
        """The table (1, 3, n_h, n_u) of `sun_transmittance`: the exact transmittance at points
        of the heights and elevations of its nodes."""
        dev = self.device
        f64 = torch.float64
        h = self.top * (torch.arange(n_h, dtype=f64, device=dev) / (n_h - 1)) ** 2
        u = torch.arange(n_u, dtype=f64, device=dev) / (n_u - 1)
        x = self._lut_low + (self._lut_high - self._lut_low) * u * u
        r = R0 + h
        elevation = x[None, :] - torch.arccos(R0 / r)[:, None]  # (n_h, n_u)
        polar = math.pi / 2 - elevation  # the Sun along +z, the point at that polar angle
        points = torch.stack([torch.sin(polar), torch.zeros_like(polar), torch.cos(polar)],
                             dim=-1) * r[:, None, None]  # fmt: skip
        sun = torch.tensor([0.0, 0.0, 1.0], dtype=f64, device=dev)
        out = torch.empty((n_h, n_u, 3), dtype=torch.float32, device=dev)
        for i in range(0, n_h, 32):  # by blocks of heights (memory)
            out[i : i + 32] = self.sun_transmittance_exact(
                points[i : i + 32].reshape(-1, 3), sun, coefficient).reshape(-1, n_u, 3)
        return out.permute(2, 0, 1).contiguous()[None]

    def sun_transmittance_exact(self, points, sun, coefficient=None):
        """Transmittance (N, 3) from points (N, 3, m) to the Sun along the refracted ray. The
        samples are spaced quadratically from the point (the dense air of a grazing ray is near
        it) and the Earth hides the solar disc gradually: the visible fraction is a linear ramp
        of the Sun's elevation above the point's geometric horizon over its diameter.
        `coefficient`: the attenuation coefficient per height (default: the extinction)."""
        coefficient = coefficient or self.extinction
        sun = sun.to(points.dtype)
        sun = sun / torch.linalg.norm(sun)
        c = (points * points).sum(dim=1)
        r = torch.sqrt(c)
        sun = self.refracted_sun_direction(points, sun, r)
        b = (points * sun).sum(dim=1)
        elevation = torch.arcsin(torch.clamp(b / r, -1, 1))
        dip = torch.arccos(torch.clamp(R0 / r, max=1.0))
        visible = torch.clamp((elevation + dip + 0.0) / (2 * self.sun_radius) + 0.5, 0, 1)
        exit_ = -b + torch.sqrt(torch.clamp(b * b - (c - (R0 + self.top) ** 2), min=0.0))
        exit_ = torch.clamp(exit_, min=0.0)
        depth = torch.zeros((len(points), 3), dtype=torch.float32, device=points.device)
        n = self.sun_steps
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            d = (0.5 * (t0 + t1)) ** 2 * exit_
            q = points + d[:, None] * sun
            h = (torch.sqrt((q * q).sum(dim=1)) - R0).to(torch.float32)
            depth += coefficient(h) * ((t1 * t1 - t0 * t0) * exit_).to(torch.float32)[:, None]
        return visible.to(torch.float32)[:, None] * torch.exp(-depth)

    def refracted_sun_direction(self, points, sun, r, iterations=20):
        """Direction (N, 3) of the straight stand-in for the refracted ray from each point to
        the Sun: the Sun's direction raised towards the point's zenith by the bending the ray
        still undergoes on its way out. A ray of tangent height h_t is bent 2 x the horizon
        refraction x exp(-h_t / H), H = 8 km (as `sun_disc`); the part on a side grows with the
        height climbed from the tangent point dh as erf(sqrt(dh / H)), so from a point at
        height h the remaining bending is the horizon refraction x exp(-h_t / H) x (1 + erf) if
        the tangent point lies ahead and (1 - erf) if behind. The tangent height is that of the
        raised line: the bending delta solves delta = f(delta), found by bisection on [0, 2 x
        the horizon refraction] (f never exceeds it; a plain fixed-point iteration oscillates
        from points above ~13 km)."""
        up = points / r[:, None]
        across = sun[None, :] - (up @ sun)[:, None] * up
        across = across / torch.clamp(torch.linalg.norm(across, dim=1, keepdim=True), min=1e-12)
        e0 = torch.arcsin(torch.clamp(up @ sun, -1, 1))  # geometric elevation of the Sun
        h = (r - R0).to(torch.float32)
        scale = 8000.0

        def bending(delta):
            e = e0 + delta.to(e0.dtype)
            h_t = (r * torch.cos(e) - R0).to(torch.float32)
            ahead = (e < 0).to(torch.float32)  # a descending ray has its tangent point ahead
            part = torch.erf(torch.sqrt(torch.clamp(h - h_t, min=0.0) / scale))
            return (self.refraction * torch.exp(-torch.clamp(h_t, min=0.0) / scale)
                    * (1 + (2 * ahead - 1) * part))  # fmt: skip

        lo = torch.zeros_like(h)
        hi = torch.full_like(h, 2 * self.refraction)
        for _ in range(iterations):  # delta - f(delta) is <= 0 at 0 and >= 0 at the top
            mid = 0.5 * (lo + hi)
            above = mid > bending(mid)
            hi = torch.where(above, mid, hi)
            lo = torch.where(above, lo, mid)
        e = e0 + (0.5 * (lo + hi)).to(e0.dtype)
        return torch.cos(e)[:, None] * across + torch.sin(e)[:, None] * up

    def share_below(self, top, ceiling):
        """Fraction of the green scattering optical depth between the ground and `ceiling` (m)
        that lies below heights `top` (tensor, m): exponential profiles."""

        def column(z):
            r = self.rayleigh[1] * self.h_rayleigh * (1 - torch.exp(-z / self.h_rayleigh))
            m = self.mie_scattering * (
                self.h_mie * (1 - torch.exp(-z / self.h_mie))
                + self.bg_ratio * self.h_bg * (1 - torch.exp(-z / self.h_bg))
            )
            return r + m

        whole = column(torch.tensor(ceiling, dtype=torch.float32, device=top.device))
        whole = torch.clamp(whole, min=1e-30)  # no scattering at all: no share, not 0 / 0
        return torch.clamp(column(torch.clamp(top.float(), min=0.0)) / whole, 0, 1)

    def scattering(self, h, scale=None):
        """Scattering coefficient (N, 3), Rayleigh plus aerosol, at heights h (N,)."""
        h = torch.clamp(h, min=0.0)
        rayleigh = torch.exp(-h / self.h_rayleigh)[:, None] * self.rayleigh
        mie = self.mie_density(h, scale)[:, None] * self.sca_rgb
        return rayleigh + mie

    def ms_scattering(self, h, scale=None):
        """Scattering coefficient (N, 3) of the higher orders at heights h (N,): with
        `ms_delta_scaling`, the aerosol's reduced to sigma_s (1 - g), its forward peak left in the
        beam: the similarity relation of van de Hulst (1974, eqs. 14 and 16), f = g with an
        isotropic remainder, a case of the delta scaling of Joseph et al. (1976, eqs. 13-14;
        their delta-Eddington takes f = g^2). The isotropic table otherwise spreads into every
        direction the light an aerosol of g ~0.8 sends on within ~20 deg of its way. With the
        tabulated phase, g is the table's (its green channel's, 0.772)."""
        if not self.ms_delta:
            return self.scattering(h, scale)
        h = torch.clamp(h, min=0.0)
        rayleigh = torch.exp(-h / self.h_rayleigh)[:, None] * self.rayleigh
        return rayleigh + self.mie_density(h, scale)[:, None] * self.sca_rgb * (1 - self.g)

    def ms_extinction(self, h, scale=None):
        """Extinction coefficient (N, 3) of the higher orders: the forward peak removed (see
        `ms_scattering`)."""
        if not self.ms_delta:
            return self.extinction(h, scale)
        h = torch.clamp(h, min=0.0)
        return (self.extinction(h, scale)
                - self.mie_density(h, scale)[:, None] * self.sca_rgb * self.g)  # fmt: skip

    def multiple_scattering_lut(self, device, n_h=32, n_mu=32, n_dir=64, steps=24):
        """Psi_ms(h, mu_s) (n_h, n_mu, 3) of Hillaire (2020): the radiance per unit solar
        irradiance and per unit scattering coefficient that all orders above the first add,
        with an isotropic phase: the second order L2 (sunlight scattered once on the way to
        the point, or reflected by a Lambertian ground of albedo `ms_albedo`) times
        1 / (1 - f_ms), f_ms the fraction of isotropic light the surrounding air sends back.
        Heights from 0 to the top (quadratic grid), mu_s from -1 to 1. Returns that table and
        the ground's part of it per unit albedo (the table is linear in the albedo), with
        which `psi_ms` puts in a local albedo."""
        k = torch.arange(n_dir, dtype=torch.float64, device=device) + 0.5
        z = 1 - 2 * k / n_dir  # Fibonacci sphere
        phi = math.pi * (1 + 5**0.5) * k
        dirs = torch.stack([torch.sqrt(1 - z * z) * torch.cos(phi),
                            torch.sqrt(1 - z * z) * torch.sin(phi), z], dim=1)  # fmt: skip
        heights = self.top * (torch.arange(n_h, dtype=torch.float64, device=device)
                              / (n_h - 1)) ** 2  # fmt: skip
        mus = torch.linspace(-1, 1, n_mu, dtype=torch.float64, device=device)
        lut = torch.zeros((n_h, n_mu, 3), dtype=torch.float32, device=device)
        lut_ground = torch.zeros_like(lut)
        t = (torch.arange(steps, dtype=torch.float64, device=device) + 0.5) / steps
        for i, h in enumerate(heights.tolist()):
            x = torch.tensor([0.0, 0.0, R0 + h + 1.0], dtype=torch.float64, device=device)
            b = dirs @ x
            c = x @ x
            ground_disc = b * b - (c - R0**2)
            hits = (ground_disc > 0) & (b < 0)
            d_ground = -b - torch.sqrt(torch.clamp(ground_disc, min=0))
            d_top = -b + torch.sqrt(torch.clamp(b * b - (c - (R0 + self.top) ** 2), min=0))
            length = torch.where(hits, d_ground, d_top)
            pts = (x + (t[None, :, None] * length[:, None, None]) * dirs[:, None, :]).reshape(-1, 3)
            hp = (torch.linalg.norm(pts, dim=1) - R0).to(torch.float32)
            sig_t = self.ms_extinction(hp).reshape(n_dir, steps, 3)
            sig_s = self.ms_scattering(hp).reshape(n_dir, steps, 3)
            dsf = (length / steps).to(torch.float32)[:, None, None]
            tau = torch.cumsum(sig_t * dsf, dim=1) - 0.5 * sig_t * dsf  # to each midpoint
            trans_mid = torch.exp(-tau)
            trans_end = torch.exp(-(sig_t * dsf).sum(dim=1))
            f_ms = (trans_mid * sig_s * dsf).sum(dim=1).mean(dim=0)
            ground_pts = x + d_ground[:, None] * dirs
            normal = ground_pts / torch.linalg.norm(ground_pts, dim=1, keepdim=True)
            if self.sun_lut:  # every Sun cosine at once, from the table of the sunlight
                table = self._sun_table_of(self.ms_extinction)
                across = torch.sqrt(torch.clamp(1 - mus * mus, min=0.0))  # the Sun in x-z

                def sunlight(p, table=table, across=across):
                    r = torch.linalg.norm(p, dim=1)
                    cos = (p[None, :, 0] * across[:, None] + p[None, :, 2] * mus[:, None]) / r
                    h_p = (r - R0).to(torch.float32).expand(n_mu, -1).reshape(-1)
                    return self._sun_table_at(table, h_p, cos.to(torch.float32).reshape(-1))

                t_sun = sunlight(pts).reshape(n_mu, n_dir, steps, 3)
                single = (trans_mid * sig_s * t_sun * dsf).sum(dim=2) / (4 * math.pi)
                mu_g = torch.clamp(normal[None, :, 0] * across[:, None]
                                   + normal[None, :, 2] * mus[:, None], min=0).to(torch.float32)
                t_g = sunlight(ground_pts).reshape(n_mu, n_dir, 3)
                bounce = trans_end * t_g * (mu_g / math.pi)[..., None]  # per unit albedo
                bounce = torch.where(hits[None, :, None], bounce, 0.0)
                lut[i] = (single + self.ms_albedo * bounce).mean(dim=1) / (1 - f_ms)
                lut_ground[i] = bounce.mean(dim=1) / (1 - f_ms)
                continue
            for j, mu in enumerate(mus.tolist()):
                sun = torch.tensor([math.sqrt(max(0.0, 1 - mu * mu)), 0.0, mu],
                                   dtype=torch.float64, device=device)  # fmt: skip
                t_sun = self.sun_transmittance(pts, sun, self.ms_extinction).reshape(
                    n_dir, steps, 3)
                single = (trans_mid * sig_s * t_sun * dsf).sum(dim=1) / (4 * math.pi)
                mu_g = torch.clamp(normal @ sun, min=0).to(torch.float32)
                t_g = self.sun_transmittance(ground_pts, sun, self.ms_extinction)
                bounce = trans_end * t_g * (mu_g / math.pi)[:, None]  # per unit albedo
                bounce = torch.where(hits[:, None], bounce, 0.0)
                lut[i, j] = (single + self.ms_albedo * bounce).mean(dim=0) / (1 - f_ms)
                lut_ground[i, j] = bounce.mean(dim=0) / (1 - f_ms)
        return lut, lut_ground

    def psi_ms(self, h, mu, albedo=None):
        """Bilinear read of the multiple-scattering table at heights h (N,) and Sun cosines; with
        `albedo` (N, 3), the ground's part for that local albedo instead of `ms_albedo`."""
        value = self._read_lut(self.ms_lut, h, mu)
        if albedo is not None:
            value = value + (albedo - self.ms_albedo) * self._read_lut(self.ms_lut_ground, h, mu)
        return value

    def _read_lut(self, lut, h, mu):
        n_h, n_mu = lut.shape[:2]
        x = torch.sqrt(torch.clamp(h / self.top, 0, 1)) * (n_h - 1)
        y = (torch.clamp(mu, -1, 1) + 1) / 2 * (n_mu - 1)
        x0 = torch.clamp(torch.floor(x).long(), max=n_h - 2)
        y0 = torch.clamp(torch.floor(y).long(), max=n_mu - 2)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        return ((lut[x0, y0] * (1 - fx) + lut[x0 + 1, y0] * fx) * (1 - fy)
                + (lut[x0, y0 + 1] * (1 - fx) + lut[x0 + 1, y0 + 1] * fx) * fy)  # fmt: skip

    def phase(self, mu, continental=None):
        """The phase functions (per steradian) at scattering cosines mu (N,): Rayleigh's (N,)
        and the aerosol's (N, 3), the table's read linearly in the angle (or the
        Henyey-Greenstein's, the same in every channel); `continental` (N,): each ray's share of
        the continental average's phase (linearly between the two tables)."""
        rayleigh = 3.0 / (16.0 * math.pi) * (1 + mu * mu)
        if self.phase_table is None:
            g = self.g
            mie = (1 - g * g) / (4 * math.pi * torch.pow(1 + g * g - 2 * g * mu, 1.5))
            return rayleigh, mie[:, None].expand(-1, 3)
        n = self.phase_table.shape[1]
        x = torch.arccos(torch.clamp(mu, -1, 1)) / self.phase_step
        i0 = torch.clamp(torch.floor(x).long(), 0, n - 2)
        w = (x - i0)[:, None]
        table = self.phase_table.T  # (n, 3)
        mie = (table[i0] * (1 - w) + table[i0 + 1] * w) / (4 * math.pi)
        if continental is not None and self.phase_continental is not None:
            other = self.phase_continental.T
            cont = (other[i0] * (1 - w) + other[i0 + 1] * w) / (4 * math.pi)
            mie = mie + continental.to(mie.dtype)[:, None] * (cont - mie)
        return rayleigh, mie

    def march(self, origin, rays, end, sun, albedo=None, beam=False, aerosol=None):
        """In-scattered radiance per unit solar irradiance (N, 3) and transmittance (N, 3) from
        `origin` to the distance `end` (N,) along `rays` (N, 3, unit), inside the atmosphere.
        `albedo` (N, 3): the ground's albedo (clouds included) around where each ray goes, for
        the ground's part of the multiple scattering (else `ms_ground_albedo`).

        With `ms_delta_scaling` (default) the aerosol's forward peak counts as unscattered all along
        (van de Hulst's 1974 similarity relation: delta scaling with f = g and an isotropic
        remainder for the higher orders): the sunlight reaching each point and the light on its way
        from it to the camera are extinguished by sigma_t - g sigma_s of the aerosol, and the
        returned transmittance is that of an extended source (the ground, clouds, city lights) seen
        through the air, whose light the aerosol sends on within a few degrees (a blur of tens of
        metres from the boundary layer). Against a Monte Carlo of the same atmosphere (seen from 420
        km, Sun at 30 and 60 deg, views at 0-65 deg, ground albedo 0-0.15) the top-of-atmosphere
        radiance errs by -3.2 to -3.8 % on average, 19 % at worst (tests/data/mc_toa.json,
        validation/atmosphere_mc.py; without the delta scaling +16 % over a black ground and -1 %
        over 0.15, measured with the Henyey-Greenstein aerosol of before 2026-12-18). `beam`:
        also return the transmittance of a collimated beam (full extinction), for the solar
        disc. `aerosol` (N,): each ray's
        aerosol density times this (the day's optical depth where it goes over the profile's,
        `tau550`); the sunlight reaching each point and the multiple scattering's table keep
        the profile's (their error: docs/model.md). (N, 2): also each ray's share of continental
        aerosol, which mixes the phase (`phase`)."""
        continental = None
        if aerosol is not None and aerosol.dim() == 2:
            aerosol, continental = aerosol[:, 0], aerosol[:, 1]
        origin = origin.to(rays.dtype)
        sun = sun.to(rays.dtype) / torch.linalg.norm(sun)
        # along a ray x = o + d r: |x|^2 = |o|^2 + d (2 o.r + d) and x.s = o.s + d r.s, so the
        # steps need no vectors (elementwise sums, not float64 matrix products)
        b = (rays * origin).sum(dim=1)
        c = (origin * origin).sum()
        rs = (rays * sun).sum(dim=1)
        os_ = (origin * sun).sum()
        disc = b * b - (c - (R0 + self.top) ** 2)
        root = torch.sqrt(torch.clamp(disc, min=0.0))
        start = torch.clamp(-b - root, min=0.0)
        stop = torch.minimum(end, -b + root)
        inside = (disc > 0) & (stop > start)
        length = torch.where(inside, stop - start, 0.0)
        ds = (length / self.steps).to(torch.float32)
        trans = torch.ones((len(rays), 3), dtype=torch.float32, device=rays.device)
        straight = torch.ones_like(trans) if beam else None
        light = torch.zeros_like(trans)
        p_rayleigh, p_mie = self.phase(rs.to(torch.float32), continental)
        lut = self._sun_table_of(self.ms_extinction) if self.sun_lut else None
        if lut is not None:
            # the steps in float32, the height exact (see _table_step); compiled with the table
            fn = self._table_step
            if rays.is_cuda and _compile_enabled():
                if "table_step" not in self._compiled:
                    self._compiled["table_step"] = torch.compile(self._table_step, dynamic=True)
                fn = self._compiled["table_step"]
            f32 = torch.float32
            q = (c - R0 * R0).to(f32).reshape(1)
            b32, rs32, os32 = b.to(f32), rs.to(f32), os_.to(f32).reshape(1)
            start32 = start.to(f32)
            # replayed as a CUDA graph (its steps' launches in one), one per kind of call
            kind = (straight is not None, albedo is not None, aerosol is not None)
            loop = self._air_graphs.get(kind)
            if loop is None:
                rays_at = ([0, 1, 2, 3, 4, 5, 6, 7] + [8] * kind[0] + [9] * kind[1]
                           + [10] * kind[2])  # fmt: skip
                loop = self._air_graphs[kind] = graphed(self._air_loop, rays_at)
            out = loop(start32, ds, b32, rs32, p_rayleigh, p_mie, light, trans, straight, albedo,
                       aerosol, q, os32, lut, fn)  # fmt: skip
            return out if beam else out[:2]
        step_fn, table_fn = self._march_step, self._sun_table_at
        if rays.is_cuda and _compile_enabled():  # each step's ~60 operations in a few kernels
            if "step" not in self._compiled:
                self._compiled["step"] = torch.compile(self._march_step, dynamic=True)
                self._compiled["table"] = torch.compile(self._sun_table_at, dynamic=True)
            step_fn, table_fn = self._compiled["step"], self._compiled["table"]
        for i in range(self.steps):
            d = start + (i + 0.5) * ds.to(start.dtype)
            r = torch.sqrt(c + d * (2 * b + d))
            h = (r - R0).to(torch.float32)
            cos_sun = ((os_ + d * rs) / r).to(torch.float32)
            if lut is None:
                sunlight = self.sun_transmittance_exact(origin + d[:, None] * rays, sun,
                                                        self.ms_extinction)  # fmt: skip
            else:
                sunlight = table_fn(lut, h, cos_sun)
            light, trans, straight = step_fn(h, cos_sun, ds, sunlight, p_rayleigh, p_mie, light,
                                             trans, straight, albedo, aerosol)  # fmt: skip
        return (light, trans, straight) if beam else (light, trans)

    def _air_loop(self, start, ds, b, rs, p_rayleigh, p_mie, light, trans, straight, albedo,
                  aerosol, q, os_, lut, fn):  # fmt: skip
        """The `steps` of `march` (the table's path) with the step `fn`."""
        for i in range(self.steps):
            d = torch.add(start, ds, alpha=i + 0.5)
            light, trans, straight = fn(d, b, q, rs, os_, lut, ds, p_rayleigh, p_mie, light,
                                        trans, straight, albedo, aerosol)  # fmt: skip
        return (light, trans) if straight is None else (light, trans, straight)

    def _table_step(self, d, b, q, rs, os_, lut, ds, p_rayleigh, p_mie, light, trans, straight,
                    albedo, aerosol=None):  # fmt: skip
        """A step of `march` at distances d (N, float32) along rays with b = o.r, rs = r.s, q =
        |o|^2 - R0^2 and os = o.s, the sunlight from the table. The height is not |x| - R0 (two
        radii of 6.4e6 m: ~0.5 m of float32 rounding) but (|x|^2 - R0^2) / (|x| + R0), with
        |x|^2 - R0^2 = q + d (2 b + d): ~0.05 m."""
        above = q + d * (2 * b + d)
        r = torch.sqrt(above + R0 * R0)
        h = above / (r + R0)
        cos_sun = (os_ + d * rs) / r
        sunlight = self._sun_table_at(lut, h, cos_sun)
        return self._march_step(h, cos_sun, ds, sunlight, p_rayleigh, p_mie, light, trans,
                                straight, albedo, aerosol)  # fmt: skip

    def _march_step(self, h, cos_sun, ds, sunlight, p_rayleigh, p_mie, light, trans, straight,
                    albedo, aerosol=None):  # fmt: skip
        """One step of `march` at heights h (N,): the light, transmittance and beam
        transmittance (or None) after it. p_mie (N, 3): the aerosol's phase per channel."""
        sigma = self.ms_extinction(h, aerosol)  # the full extinction without the delta scaling
        step = torch.exp(-sigma * ds[:, None])
        if straight is not None:
            straight = straight * torch.exp(-self.extinction(h, aerosol) * ds[:, None])
        mid = trans * torch.sqrt(step)  # transmittance to the middle of the step
        scatter = (torch.exp(-torch.clamp(h, min=0) / self.h_rayleigh)[:, None]
                   * self.rayleigh * p_rayleigh[:, None]
                   + self.mie_density(h, aerosol)[:, None] * p_mie * self.sca_rgb)  # fmt: skip
        light = light + scatter * mid * sunlight * ds[:, None]
        if self.ms_lut is not None:  # all higher orders, isotropic
            light = light + (self.ms_scattering(h, aerosol) * self.psi_ms(h, cos_sun, albedo)
                             * mid * ds[:, None])  # fmt: skip
        return light, trans * step, straight

    def airglow(self, origin, rays, end, zenith, height=95_000.0, width=5_000.0, steps=16):
        """Radiance (N, 3) of the night airglow along rays up to `end` (N,): a layer of volume
        emission of Gaussian profile (mean `height`, standard deviation `width`) whose zenith
        radiance is `zenith` (3,); seen edge-on at the limb it is ~40 times brighter.

        A ray crosses the layer up to twice, before and after its point closest to the Earth's
        centre (the tangent point). Each crossing is integrated over the distance u from that
        point, where h = sqrt(r_t^2 + u^2) - R: only the u of the layer's +-4 sigma are sampled,
        so a grazing crossing (hundreds of km long, the Gaussian a few tens wide) is resolved.
        The near crossing is above nearly all the air; the far one is dimmed by the column of
        air through the tangent point (all of it for rays grazing the lower air)."""
        origin = origin.to(rays.dtype)
        # b = rays . origin out of the compiled function: inside, its 3-wide reduction makes
        # the compiler emit one reduction kernel carrying all the per-ray work (~15x slower)
        b = (rays * origin).sum(dim=1)
        if rays.is_cuda and _compile_enabled():  # ~200 operations in a few kernels
            if "airglow" not in self._compiled:
                self._compiled["airglow"] = torch.compile(self._airglow, dynamic=True)
            return self._compiled["airglow"](origin, b, end, zenith, height, width, steps)
        return self._airglow(origin, b, end, zenith, height, width, steps)

    def _airglow(self, origin, b, end, zenith, height, width, steps):
        f32 = torch.float32
        r_t2 = torch.clamp((origin * origin).sum() - b * b, min=0.0)
        r_t = torch.sqrt(r_t2)
        # float32 from here (float64 transcendentals are slow on most GPUs): heights from the
        # tangent point's, h = h_t + u^2 / (r + r_t), no difference of two radii
        h_t = (r_t - R0).to(f32)
        r_t32 = r_t.to(f32)
        s_t = (-b).to(f32)  # distance to the tangent point
        end = end.to(f32)

        def height_at(u):
            return h_t + u * u / (torch.sqrt(r_t32 * r_t32 + u * u) + r_t32)

        lo, hi = R0 + height - 4 * width, R0 + height + 4 * width
        u_lo = torch.sqrt(torch.clamp(lo * lo - r_t2, min=0.0)).to(f32)
        u_hi = torch.sqrt(torch.clamp(hi * hi - r_t2, min=0.0)).to(f32)
        du = (u_hi - u_lo) / steps
        near = torch.zeros_like(du)
        far = torch.zeros_like(du)
        for i in range(steps):
            u = u_lo + (i + 0.5) * du
            g = torch.exp(-0.5 * ((height_at(u) - height) / width) ** 2) * du
            near = near + torch.where((s_t - u > 0) & (s_t - u < end), g, 0.0)
            far = far + torch.where((s_t + u > 0) & (s_t + u < end), g, 0.0)
        # the air between the camera and the far crossing: the whole column through the
        # tangent point when it is ahead, sampled densely near that point
        u_top = torch.sqrt(torch.clamp((R0 + self.top) ** 2 - r_t2, min=0.0)).to(f32)
        tau = 0.0
        for i in range(steps):
            t = (i + 0.5) / steps
            u = u_top * t * t
            tau = tau + self.extinction(height_at(u)) * (2 * u_top * t / steps)[:, None]
        trans = torch.where((s_t > 0)[:, None], torch.exp(-2 * tau), 1.0)
        emission = 1.0 / (width * math.sqrt(2 * math.pi))  # per unit of zenith radiance
        total = (near[:, None] + far[:, None] * trans) * emission
        return total * zenith[None, :].to(f32)

    def skylight_on_clouds(self):
        """Downward diffuse irradiance per unit E_sun, ~ half the vertical scattering optical
        depth (per channel); added to the clouds after their sunlight, so the reddening of a low
        Sun does not tint it: shaded sides bluish grey, not brown."""
        tau_s = self.rayleigh * self.h_rayleigh + self.sca_rgb * (
            self.h_mie + self.bg_ratio * self.h_bg
        )
        return tuple(float(x) for x in 0.5 * tau_s)

    # --- light on the cloud relief ------------------------------------------------------------

    def relief_factor(self, points, sun, turn, patch, mu0, footprint=None):
        """Factor (N,) on the light of clouds entered at `points` (N, 3; Earth-fixed with
        `turn`): with the local normal n of the patch's height field and a cast-shadow test
        along the Sun's azimuth over it (16 steps, 0.4 to 30 km), (s (1 - k) max(n.sun, 0) +
        k mu0) / mu0, k = `cloud_relief_diffuse` (light diffused inside the cloud), clipped at
        `cloud_relief_max`. 1 on a flat field lit from above; at a low Sun the faces turned to
        it brighten and the far sides and the shadowed clouds darken. Outside the patch, 1. A
        stand-in for the lit sides and the shadows between clouds that the independent columns
        of the volume model cannot give."""
        height, east, north = patch.relief
        p = points.to(torch.float64)
        fixed = times(p, turn.T).to(torch.float32)
        s_fixed = (sun.to(torch.float64) @ turn.T).to(torch.float32)
        r = torch.linalg.norm(fixed, dim=1)
        up = fixed / r[:, None]
        lat = torch.arcsin(torch.clamp(up[:, 2], -1, 1))
        lon = torch.atan2(up[:, 1], up[:, 0])
        inside, lat_p, lon_p = patch_coords(geodetic(lat), lon, patch)
        e_vec = torch.stack([-torch.sin(lon), torch.cos(lon), torch.zeros_like(lon)], dim=1)
        n_vec = torch.cross(up, e_vec, dim=1)
        s_up = dot(up, s_fixed)
        s_e = dot(e_vec, s_fixed)
        s_n = dot(n_vec, s_fixed)
        gx = grid_bilinear(east, lat_p, lon_p)
        gy = grid_bilinear(north, lat_p, lon_p)
        cos_n = (-gx * s_e - gy * s_n + s_up) / torch.sqrt(1 + gx * gx + gy * gy)
        h0 = grid_bilinear(height, lat_p, lon_p)
        horiz = torch.sqrt(torch.clamp(s_e * s_e + s_n * s_n, min=1e-12))
        tan_e = s_up / horiz
        az_e, az_n = s_e / horiz, s_n / horiz
        lit = _relief_shadow(lat, lon, az_n, az_e, h0, tan_e, height, patch, self.relief_soft)
        k = self.relief_diffuse
        mu = torch.clamp(mu0, min=0.02)
        factor = (lit * (1 - k) * torch.clamp(cos_n, min=0) + k * mu) / mu
        factor = torch.clamp(factor, max=self.relief_max)
        w = patch_weight(inside & (s_up > -0.05), lat, lon, footprint, patch)
        return 1 + w * (factor - 1)

    # --- surface -------------------------------------------------------------------------------

    def correct(self, albedo):
        """Surface albedo (N, 3) with the path reflectance removed (dark-object subtraction),
        never below a tenth of the original."""
        return torch.maximum(albedo - self.path, 0.1 * albedo)

    def water_mask(self, albedo):
        """Water from the surface albedo (N, 3): dark and blue."""
        cfg = self.water
        return (albedo[:, 0] < cfg["max_red"]) & (
            albedo[:, 2] > cfg["blue_over_red"] * albedo[:, 0]
        )

    def shares(self, albedo):
        """The shares (N, 2) of open water and of ice and snow of surface albedos (N, 3)
        without a map of them: the water's mask (dark and blue, 0 or 1), and `ice_share` of
        the rest."""
        water = self.water_mask(albedo).to(torch.float32)
        return torch.stack([water, (1 - water) * self.ice_share(albedo)], dim=1)

    def ice_share(self, albedo):
        """The share (N,) of ice and snow of a surface albedo (N, 3) with no map of them: its
        darkest channel over the ramp `ice_albedo`."""
        lo, hi = self.ice_albedo
        return torch.clamp((albedo.amin(dim=1) - lo) / (hi - lo), 0.0, 1.0)

    def brdf_declination(self, globe):
        """The Sun's declination (rad) of the noon reference of the land's bidirectional
        reflectance on `globe` (its day's), or None where the land is Lambertian: with
        `surface_brdf` "auto", where the product's land albedo is not MODIS NBAR."""
        meta = getattr(globe, "meta", None) or {}
        on = bool(meta.get("nbar")) if self.surface_brdf == "auto" else self.surface_brdf
        if not on:
            return None
        from .brdf import declination

        return declination(getattr(globe, "day", None) or meta.get("day"))

    def surface(self, albedo, rays, ground, d_ground, origin, sun, k_rgb, turn, patch=None,
                wind=None, footprint=None, brdf=None, split=False, fractions=None):
        """Radiance (N, 3) of the ground at the bottom of the atmosphere, before the air in
        front of it: the global albedo (N, 3; 0 on the night side) with the path reflectance
        removed, replaced inside a patch by its own surface, shaded by the patch's relief,
        with the sun glint on the water, lit through the atmosphere (E_sun T_light). `wind`:
        a map of the surface wind speed (m/s; equirectangular, rows from the north, columns
        from 180 W) for the glint, else the uniform `wind_m_s`. `brdf`: the declination (rad)
        of the noon reference of the land's bidirectional reflectance (`brdf_declination`), or
        None (Lambertian): on the land (not the water, nor ice and snow: `ice_share`) the light
        times F / F(nadir, noon) of `brdf.factor`, at most `brdf_max`, with the ellipsoid's
        normal (the relief's shading apart). `split`: return
        the diffuse part and the sun glint apart (N, 3 each), for the caller to send the glint,
        a specular image of the Sun, through a cloud with the direct beam's transmittance
        instead of the diffuse light's (clouds.radiance). `fractions`: each point's shares
        (N, 2) of open water and of ice and snow (the product's fractions.png, by area), or None:
        then, and inside a patch without them, read from the albedo (`shares`). The glint is
        weighted by the open water's share, the land's BRDF by the rest's (not ice)."""
        point = origin + d_ground[:, None] * rays
        normal = point / torch.linalg.norm(point, dim=1, keepdim=True)
        cosine = torch.clamp(dot(normal, sun.to(point.dtype)), min=0.0).to(torch.float32)
        k = torch.tensor(k_rgb, dtype=torch.float32, device=rays.device)
        # no cut at the geometric terminator: the light T_light carries the visible share of
        # the refracted solar disc, which sets ~0.8 deg below the geometric horizon
        albedo = self.correct(albedo)
        inside = lat_p = lon_p = None
        share = None if fractions is None else fractions.to(torch.float32)
        patch_shares = patch is not None and bool(getattr(patch, "fractions", ()))
        if patch is not None and (patch.clear or patch.terrain is not None or patch_shares):
            fixed = times(point, turn.T).to(torch.float32)
            r = torch.linalg.norm(fixed, dim=1)
            lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / r, -1, 1)))
            lon = torch.atan2(fixed[:, 1], fixed[:, 0])
            inside, lat_p, lon_p = patch_coords(lat, lon, patch)
            inside = patch_weight(inside, lat, lon, footprint, patch)  # its share
        if patch is not None and patch.clear:
            clear = torch.stack([grid_bilinear(m, lat_p, lon_p) for m in patch.clear],
                                dim=1)  # fmt: skip
            if share is None and patch_shares:
                share = self.shares(albedo)  # the global layer's, from its albedo
            albedo = albedo + inside[:, None] * (clear - albedo)
        if patch_shares:
            if share is None:
                share = self.shares(albedo)
            mine = torch.stack([grid_bilinear(m, lat_p, lon_p) for m in patch.fractions], dim=1)
            share = share + inside[:, None] * (mine.to(torch.float32) - share)
        if share is None:
            share = self.shares(albedo)
        lit_cos = cosine
        if patch is not None and patch.terrain is not None:
            ge = grid_bilinear(patch.terrain[0], lat_p, lon_p)
            gn = grid_bilinear(patch.terrain[1], lat_p, lon_p)
            # turn[2]: the Earth's axis in this frame
            n = slope_normal(normal.to(torch.float32), turn[2].to(torch.float32), ge, gn)
            slope_cos = torch.clamp(dot(n, sun.to(torch.float32)), min=0.0)
            shaded = (1 - self.terrain_sky) * slope_cos + self.terrain_sky * cosine
            lit_cos = cosine + inside * (shaded - cosine)
        lit = k * albedo * lit_cos[:, None]
        open_water = share[:, 0]
        if brdf is not None:
            from .brdf import factor

            fixed = times(point, turn.T).to(torch.float32)
            lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / torch.linalg.norm(fixed, dim=1),
                                                    -1, 1)))  # fmt: skip
            view = -rays.to(torch.float32)
            f = factor(cosine, (normal.to(torch.float32) * view).sum(dim=1),
                       dot(view, sun.to(torch.float32)), torch.cos(lat - brdf), self.brdf_v,
                       self.brdf_g)  # fmt: skip
            f = torch.clamp(f, max=self.brdf_max)
            land = torch.clamp(1.0 - share[:, 0] - share[:, 1], 0.0, 1.0)
            lit = lit * (1 + land * (f - 1))[:, None]
        speed = None
        if wind is not None:
            fixed = times(point, turn.T).to(torch.float32)
            lat = geodetic(torch.arcsin(torch.clamp(fixed[:, 2] / torch.linalg.norm(fixed, dim=1),
                                                    -1, 1)))  # fmt: skip
            speed = grid_bilinear(wind, lat, torch.atan2(fixed[:, 1], fixed[:, 0]))
        glint = self.glint(rays.to(torch.float32), normal.to(torch.float32),
                           sun.to(torch.float32), speed)  # fmt: skip
        spec = torch.where(ground, glint * open_water, 0.0)[:, None] * math.pi * k
        # rays that miss the ground have no point there (dropped below): one on the ground
        on_ground = torch.where(ground[:, None], point, point / torch.linalg.norm(
            point, dim=1, keepdim=True) * R0)
        light = self.light_transmittance(on_ground, sun)
        lit = torch.where(ground[:, None], lit * light, 0.0)
        spec = torch.where(ground[:, None], spec * light, 0.0)
        return (lit, spec) if split else lit + spec

    def sun_disc(self, rays, sun, k_rgb, origin=None):
        """Radiance (N, 3) of the solar disc along rays (N, 3, unit), before the air: the solar
        irradiance pi k_rgb spread over the disc of angular radius `sun_radius_deg`, k_rgb / r^2
        on average, with a linear limb darkening per channel (`limb_darkening`: u = 0.53, 0.60,
        0.69 in R, G, B; Neckel and Labs 1994, Table I, give 0.53, 0.60, 0.69 at 620, 540 and
        465 nm keeping the disc's flux) and the edge smoothed over 4 % of the radius. With
        `origin`, a grazing ray comes from a direction bent towards the Earth by
        delta = 2 x the horizon refraction x exp(-h_tangent / 8 km) (~1.1 deg at the limb), so
        a Sun just below the geometric horizon still shows, flattened. The caller multiplies it
        by the view transmittance and leaves it out where the Earth hides it."""
        s = sun.to(rays.dtype) / torch.linalg.norm(sun)
        if origin is not None:
            t = -dot(rays, origin.to(rays.dtype))
            closest = origin.to(rays.dtype) + t[:, None] * rays
            r_c = torch.linalg.norm(closest, dim=1, keepdim=True)
            h_t = (r_c[:, 0] - R0).to(torch.float32)
            delta = (2 * self.refraction * torch.exp(-torch.clamp(h_t, min=0.0) / 8000.0)
                     * (t > 0).to(torch.float32))  # fmt: skip
            down = (closest / r_c).to(rays.dtype)
            d = delta.to(rays.dtype)[:, None]
            rays = torch.cos(d) * rays - torch.sin(d) * down
        angle = torch.arccos(torch.clamp(rays @ s, -1, 1)).to(torch.float32)
        r = self.sun_radius
        edge = torch.clamp((r - angle) / (0.04 * r) + 0.5, 0, 1)
        mu = torch.sqrt(torch.clamp(1 - (angle / r) ** 2, 0, 1))
        u = torch.tensor(self.limb_darkening, dtype=torch.float32, device=rays.device)
        limb = (1 - u[None, :] * (1 - mu[:, None])) / (1 - u[None, :] / 3)  # mean 1, the disc
        k = torch.tensor(k_rgb, dtype=torch.float32, device=rays.device)
        return (edge / (r * r))[:, None] * limb * k[None, :]

    def tangent_depth(self, r_t, steps=32):
        """Optical depth (N, 3) of the whole line through the air (both halves) of rays whose
        closest approach to the Earth's centre is r_t (N,), sampled densely near that point."""
        u_top = torch.sqrt(torch.clamp((R0 + self.top) ** 2 - r_t * r_t, min=0.0))
        tau = 0.0
        for i in range(steps):
            t = (i + 0.5) / steps
            u = u_top * t * t
            h = torch.sqrt(r_t * r_t + u * u) - R0
            tau = tau + self.extinction(h) * (2 * u_top * t / steps)[:, None]
        return 2 * tau

    def sunlight(self, point, sun, step=None, limb=None, cloud_top=6000.0):
        """Sunlight (3,) reaching a `point` (3, m) above the air, per channel, relative to the
        unobstructed Sun from the direction `sun` (3,): 1 in full sun, 0 in the Earth's umbra.

        The solar disc (radius `sun_radius`, linear limb darkening `limb`: a number or one per
        channel, by default `limb_darkening`'s) is integrated over the
        apparent directions of arrival at the point, on a grid of `step` rad (default: 1/60 of
        the radius). A direction whose straight line passes the Earth's centre at r_t ahead of
        the point carries the light of the true direction bent towards the Earth by delta = 2 x
        the horizon refraction x exp(-(r_t - R) / 8 km) (as `sun_disc`), dimmed by the optical
        depth of the whole line through the air (`tangent_depth`); below the surface it is
        blocked, and below `cloud_top` (m) too: the clouds along the limb (Robertson 2015, sec.
        3.7.1, takes them opaque below a mean top of ~5.9 km; 0 for a clear limb). Radiance is kept
        along a ray, so the flattened (refracted) disc also gives the refractive dimming. Penumbra,
        the reddening of the light grazing the air and the light refracted into the geometric umbra
        follow. Not modelled: the focusing across the limb (+delta cot of the Earth's angular
        radius, < 1 % in low orbit), the ray's tangent height taken as its impact parameter (its far
        tail inside the umbra ~1.5-2 x too bright), stratospheric aerosol. Points farther than where
        the refracted ring around the Earth outgrows the integration (~2.6e5 km on the shadow's
        axis) are refused."""
        dev = self.device
        o = torch.as_tensor(point, dtype=torch.float64, device=dev)
        s = torch.as_tensor(sun, dtype=torch.float64, device=dev)
        s = s / torch.linalg.norm(s)
        # beyond the air's limb or deep in the umbra (refraction bends by at most 2 x the
        # horizon refraction): exactly full sun or none, without the integral
        dist = float(torch.linalg.norm(o))
        separation = math.acos(max(-1.0, min(1.0, float(-(o @ s)) / dist)))
        air = math.asin(min(1.0, (R0 + self.top) / dist))
        solid = math.asin(min(1.0, R0 / dist))
        if dist <= R0 + self.top:
            raise ValueError("sunlight: the point must be above the air")
        if dist > R0 / math.sin(2 * self.refraction + self.sun_radius):
            raise ValueError("sunlight: the point is too far for the refracted ring (~2.6e5 km)")
        if separation > air + self.sun_radius:
            return torch.ones(3, dtype=torch.float32, device=dev)
        if separation < solid - 2 * self.refraction - self.sun_radius:
            return torch.zeros(3, dtype=torch.float32, device=dev)
        toward = -(o - (o @ s) * s)  # towards the Earth's centre, square to the Sun
        if float(torch.linalg.norm(toward)) < 1e-6 * float(torch.linalg.norm(o)):
            axis = torch.zeros(3, dtype=s.dtype, device=dev)
            axis[int(torch.argmin(torch.abs(s)))] = 1.0  # the axis least along the Sun
            toward = torch.linalg.cross(s, axis)
        e_r = toward / torch.linalg.norm(toward)
        e_l = torch.linalg.cross(s, e_r)
        r_s = self.sun_radius
        bend = 2 * self.refraction
        step = step or r_s / 60
        # cell centres half a step off the disc's centre (a grid aligned with the limb counts
        # its edge row twice)
        a_r = torch.arange(-r_s - bend - step, r_s + step, step, dtype=torch.float64,
                           device=dev) + 0.5 * step  # fmt: skip
        a_l = torch.arange(-r_s - step, r_s + step, step, dtype=torch.float64,
                           device=dev) + 0.5 * step  # fmt: skip
        ar, al = torch.meshgrid(a_r, a_l, indexing="ij")
        ar, al = ar.reshape(-1), al.reshape(-1)
        d = s[None, :] + ar[:, None] * e_r[None, :] + al[:, None] * e_l[None, :]
        d = d / torch.linalg.norm(d, dim=1, keepdim=True)
        b = d @ o
        ahead = b < 0  # the closest approach lies towards the Sun
        r_t = torch.sqrt(torch.clamp(o @ o - b * b, min=0.0))
        grazing = ahead & (r_t < R0 + self.top)
        blocked = ahead & (r_t < R0 + cloud_top)
        h_t = torch.where(grazing, r_t - R0, torch.full_like(r_t, 1e9)).to(torch.float32)
        delta = (bend * torch.exp(-torch.clamp(h_t, min=0.0) / 8000.0)).to(torch.float64)
        # the true direction: the apparent one turned towards the Earth by delta
        true_r, true_l = ar + delta, al
        rho = torch.sqrt(true_r * true_r + true_l * true_l) / r_s
        mu = torch.sqrt(torch.clamp(1 - rho * rho, min=0.0))
        u = torch.as_tensor(self.limb_darkening if limb is None else limb, dtype=torch.float64,
                            device=dev).expand(3)  # fmt: skip
        weight = torch.where(((rho < 1) & ~blocked)[:, None], 1 - u[None, :] * (1 - mu[:, None]),
                             0.0).to(torch.float32)  # fmt: skip
        trans = torch.ones((len(d), 3), dtype=torch.float32, device=dev)
        if bool(grazing.any()):
            trans[grazing] = torch.exp(-self.tangent_depth(r_t[grazing].to(torch.float32)))
        rho0 = torch.sqrt(ar * ar + al * al) / r_s  # the unobstructed disc, on the same grid
        mu0 = torch.sqrt(torch.clamp(1 - rho0 * rho0, min=0.0))
        free = torch.where((rho0 < 1)[:, None], 1 - u[None, :] * (1 - mu0[:, None]), 0.0)
        return (weight * trans).sum(dim=0) / free.sum(dim=0).to(torch.float32)

    def glint(self, rays, normal, sun, wind=None):
        """Glint reflectance factor (N,) such that the radiance is E_sun times it: the
        isotropic Cox and Munk (1954) slope distribution of mean square slope 0.003 + 0.00512 W
        for the wind speed W (m/s; `wind`, per point, else `wind_m_s`; at least 0.5 m/s, the
        calm sea's capillary waves) and the Schlick Fresnel reflectance of water. Cox and Munk
        measured W 12.5 m (41 ft) above the sea; the wind given here is a 10 m one (GFS's),
        times COX_MUNK_WIND (1.03)."""
        view = -rays
        half = view + sun
        half = half / torch.linalg.norm(half, dim=1, keepdim=True)
        cos_beta = torch.clamp((half * normal).sum(dim=1), 1e-3, 1.0)
        tan2 = (1 - cos_beta**2) / cos_beta**2
        w = self.wind if wind is None else torch.clamp(wind, min=0.5)
        s2 = 0.003 + 0.00512 * COX_MUNK_WIND * w
        slope = torch.exp(-tan2 / s2) / (math.pi * s2)
        cos_w = torch.clamp((half * sun).sum(dim=1), 0.0, 1.0)
        fresnel = 0.02 + 0.98 * (1 - cos_w) ** 5
        mu_v = torch.clamp((view * normal).sum(dim=1), 1e-3, 1.0)
        # no cut at mu_s = 0: past the geometric horizon the refracted Sun still shines, and
        # the caller's light transmittance (the visible share of its disc) takes it away
        return fresnel * slope / (4 * mu_v * cos_beta**4)
