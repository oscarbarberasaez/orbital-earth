"""A camera's optics and sensor on the GPU, for many environments at once: from the linear radiance
a renderer gives to the digital numbers (DN) its sensor would read, with no wait for the GPU in a
step. For training policies and testing vision in the loop; `look` makes the pictures to be seen.

    from orbital_worlds.sensor import Sensor, navcam

    sensor = Sensor(navcam(), num_envs=64, K=K, device="cuda", seed=7)
    frame = sensor.capture(radiance, omega_cam=omega, sun_dir=sun)   # (64, 3, H, W), linear
    signal = frame.image - frame.black_level_dn                      # (64, 1, H, W)
    usable = ~frame.saturated                                        # image < saturation_dn
    sensor.reset(done)                                               # a mask or indices

A frame, each stage with its switch in the profile:

1. radiance -> photoelectrons a second (`electron_rates`): the renderer's units are those of
   `radiometry` (a white Lambertian panel square to the Sun at 1 AU has radiance k_rgb). In a band
   that panel sends E / pi photons (s^-1 m^-2 sr^-1), E the Sun's photon irradiance there (the
   blackbody of `radiometry`); an f/N lens of transmittance T focused at infinity puts pi T L /
   (4 N^2) of them on the sensor, and a pixel of area A and quantum efficiency QE keeps A QE. The
   red, green and blue are taken as the bands `BANDS_NM`, which tile 400-700 nm: a monochrome sensor
   adds them up. No colour mosaic: an RGB sensor has three values a pixel.
2. `motion_blur`: the mean of the image over the exposure, centred on its instant, as the camera
   turns (`omega_cam`, exact: a homography a sample) and things move (`flow_px_s`, `rigid_flow`).
3. `psf`: a Gaussian of the lens' own blur and the diffraction's (`AIRY_SIGMA`), a halo if asked.
4. `stray_light`: the veil of a source out of the image: its irradiance on the lens times the
   point source transmittance `pst` at its angle from the optical axis, uniform over the sensor.
5. the exposure, `dark` current, `shot_noise`, PRNU and DSNU, the full well and `blooming`, the
   `read_noise` and the ADC (`quantise`).
6. automatic exposure for the next frame (`AutoExposure`), from what the sensor read.

Every random number is a hash of (seed, environment, episode, step, pixel): a frame does not depend
on the size of the batch or on what was drawn before, and an episode can be drawn again. The torch
and the Warp backends draw the same numbers and differ in their last digits."""

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F

from .frames import as_utc
from .radiometry import C_LIGHT, H_PLANCK, SUN_TEMPERATURE_K, CameraModel, planck

__all__ = ["AutoExposure", "Frame", "Sensor", "SensorProfile", "batch_of", "body_seen",
           "ideal", "navcam", "profile_of", "rigid_flow", "sun_seen"]  # fmt: skip

SUN_RADIUS = 6.957e8  # m (IAU 2015 nominal)
AU = 1.495978707e11  # m
BANDS_NM = ((580.0, 700.0), (500.0, 580.0), (400.0, 500.0))  # the renderer's R, G, B
# the Gaussian with the light and the peak of an f/N lens's Airy pattern has sigma AIRY_SIGMA
# wavelength N: for a flux 1 their peaks are 1 / (2 pi sigma^2) and pi / (4 (wavelength N)^2)
AIRY_SIGMA = math.sqrt(2) / math.pi
# shot noise: exact Poisson (the inverse of its distribution) up to this mean; above it the normal
# with the Poisson's skewness, rounded
POISSON_EXACT = 16.0
POISSON_TERMS = 48  # of the exact one, at most
POISSON_TAIL = 1e-8  # it ends where a term past the mean is under this (float32's sum does not)
STILL_PX = 0.05  # an environment whose image moves less than this has no motion blur
METER_BINS = 256  # of the metering's histogram, over METER_STOPS below the full scale
METER_STOPS = 16.0
BACKGROUND = 0.25  # the share of the image, its darkest, whose level is the background's
# the bodies' (R, G, B) for `body_seen`: the Lambert sphere with the irradiance of the renderers'
# own images around a camera (`environment`) (one date, the day side, 0.065 and 1 radius up)
BODY_REFLECTANCE = {"earth": (0.26, 0.28, 0.33), "moon": (0.099, 0.083, 0.069),
                    "mars": (0.33, 0.20, 0.12)}  # fmt: skip
BRIGHTEST = 1e6  # radiance: 20 times the Sun's disc; an infinite one is taken as this


@dataclass(frozen=True)
class AutoExposure:
    """The exposure's controller, a state per environment. After each frame the pixels that hold a
    signal are metered: their `percentile` is taken to `level` of the full scale. The step is `gain`
    of the error in stops, at most `max_up` or `max_down`. It rests while the error is under `start`
    stops, and once moving goes on to `stop`.

    Signal is what stands `contrast` times over the background, so that neither black space nor the
    Sun's veil over it counts: the background is the image's darkest quarter, or `floor_sigma` of
    the read noise if that is more. Where nothing stands out so (less than `min_lit` of the pixels)
    it is all that is over the noise; where that is nothing either, the exposure opens by `max_up`.

    An image with more than `burnt` of its signal saturated says nothing of how much: the exposure
    closes by `max_down`, and does not come back to where it burnt until the scene's brightness has
    changed by a stop (the blooming comes and goes with it: it would swing for ever).

    With a target's mask, `target_weight` is the target's share of the metering, whatever its size
    (1: the target alone): a bright limb does not put out a dim target."""

    exposure_min_s: float = 2e-5
    exposure_max_s: float = 0.1
    level: float = 0.5
    percentile: float = 0.9
    gain: float = 0.6
    max_up: float = 2.0
    max_down: float = 3.0
    start: float = 0.25
    stop: float = 0.08
    burnt: float = 0.1
    min_lit: float = 2e-4
    floor_sigma: float = 6.0
    contrast: float = 2.0
    target_weight: float = 0.9

    def __post_init__(self):
        if not 0 < self.exposure_min_s <= self.exposure_max_s:
            raise ValueError("AutoExposure: 0 < exposure_min_s <= exposure_max_s")
        if not (0 < self.gain <= 1 and 0 < self.level < 1 and 0 < self.percentile <= 1):
            raise ValueError("AutoExposure: gain, level and percentile in (0, 1]")
        if not 1 <= self.contrast < math.inf:
            raise ValueError("AutoExposure: contrast of 1 or more")
        if not self.exposure_max_s < math.inf:
            raise ValueError("AutoExposure: a finite exposure_max_s")
        for name in ("max_up", "max_down", "floor_sigma"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"AutoExposure: {name} of 0 or more")
        for name in ("burnt", "min_lit", "target_weight"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"AutoExposure: {name} from 0 to 1")
        if not 0 <= self.stop <= self.start:
            raise ValueError("AutoExposure: 0 <= stop <= start")


@dataclass(frozen=True)
class SensorProfile:
    """A lens and a sensor. `with_(...)` changes some of it: `profile.with_(psf=False)`."""

    name: str = "custom"
    mono: bool = True
    # the lens
    f_number: float = 5.6
    transmittance: float = 0.85
    psf_sigma_px: float = 0.5  # its own blur (the diffraction's is added)
    halo_sigma_px: float = 0.0  # a wider Gaussian of `halo_share` of the light (0: none)
    halo_share: float = 0.0
    pst: tuple = ((5.0, 1e-4), (20.0, 1e-5), (45.0, 1e-6), (90.0, 1e-8), (180.0, 1e-10))
    # the sensor
    pixel_um: float = 5.5
    qe: tuple = (0.45, 0.6, 0.5)  # in BANDS_NM's bands
    full_well_e: float = 12000.0
    dark_e_s: float = 100.0
    read_e: float = 10.0
    prnu: float = 0.01  # the pixels' gains' standard deviation, of the mean
    dsnu: float = 0.1  # their dark currents', of `dark_e_s`
    bits: int = 12
    black_level_dn: float = 64.0
    e_per_dn: float | None = None  # None: the full well at the ADC's last code
    exposure_s: float = 1e-3  # fixed, or where the automatic one starts
    auto_exposure: AutoExposure | None = None
    # the stages
    motion_blur: bool = True
    psf: bool = True
    stray_light: bool = True
    dark: bool = True
    shot_noise: bool = True
    read_noise: bool = True
    fixed_pattern: bool = True
    saturate: bool = True
    blooming: str = "none"  # "column" (a CCD's bleeding), "isotropic" or "none"
    quantise: bool = True
    # how finely
    blur_samples: int = 16  # instants over the exposure (about as many as the pixels of smear)
    blur_reach_px: int = 32  # how far out of its edge a moving thing's smear is sure to be drawn
    bloom_steps: int = 8  # "isotropic": how far the charge goes, px

    def __post_init__(self):
        if self.blooming not in ("none", "column", "isotropic"):
            raise ValueError(f"blooming: none, column or isotropic, not {self.blooming!r}")
        positive = ("f_number", "transmittance", "pixel_um", "full_well_e", "exposure_s", "bits",
                    "blur_samples", "blur_reach_px")  # fmt: skip
        for name in positive:
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name}: positive, not {getattr(self, name)!r}")
        for name in ("psf_sigma_px", "halo_sigma_px", "dark_e_s", "read_e", "prnu", "dsnu",
                     "bloom_steps"):  # fmt: skip
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name}: 0 or more, not {getattr(self, name)!r}")
        for name in ("bits", "blur_samples", "blur_reach_px", "bloom_steps"):
            if getattr(self, name) != int(getattr(self, name)):
                raise ValueError(f"{name}: whole, not {getattr(self, name)!r}")
            object.__setattr__(self, name, int(getattr(self, name)))  # a JSON's 8.0 is 8
        if not 0 <= self.halo_share <= 1:
            raise ValueError(f"halo_share: from 0 to 1, not {self.halo_share!r}")
        if self.e_per_dn is not None and not self.e_per_dn > 0:
            raise ValueError(f"e_per_dn: positive or None, not {self.e_per_dn!r}")
        if len(self.qe) != 3 or not all(q >= 0 for q in self.qe) or not sum(self.qe) > 0:
            raise ValueError("qe: one for each of BANDS_NM, 0 or more, and not all 0")
        if not 0 <= self.black_level_dn < 2**self.bits - 1:
            raise ValueError("black_level_dn: under the ADC's last code")
        if not self.saturation_dn > self.black_level_dn:
            raise ValueError("read_e, e_per_dn: the full well reads no more than the black level")
        angles = [a for a, _ in self.pst]
        if len(angles) < 2 or angles != sorted(set(angles)) or min(t for _, t in self.pst) <= 0:
            raise ValueError("pst: (angle in deg, transmittance > 0) pairs, the angles rising")

    def with_(self, **changes):
        return replace(self, **changes)

    @property
    def gain_e_dn(self):
        """Electrons per DN."""
        if self.e_per_dn is not None:
            return float(self.e_per_dn)
        return self.full_well_e / (2**self.bits - 1 - self.black_level_dn)

    @property
    def saturation_dn(self):
        """From this DN on a pixel is saturated: a full well reads no less, with 5 sigma of read
        noise to spare. Without the full well (`saturate`) it is the ADC's last code, and infinity
        without the ADC's limits (`quantise`) either."""
        last = 2**self.bits - 1 if self.quantise else math.inf
        if not self.saturate:
            return float(last)
        read = self.read_e if self.read_noise else 0.0
        full = self.black_level_dn + (self.full_well_e - 5 * read) / self.gain_e_dn
        # (whole DN with the ADC; without it, the single precision's to spare)
        return float(min(last, math.floor(full)) if self.quantise else full * (1 - 1e-6))


def ideal(**changes):
    """A sensor without noise, blur, veil, saturation or steps: DN linear in the radiance."""
    off = dict.fromkeys(("motion_blur", "psf", "stray_light", "dark", "shot_noise", "read_noise",
                         "fixed_pattern", "saturate", "quantise"), False)  # fmt: skip
    return SensorProfile(**{"name": "ideal", **off, "black_level_dn": 0.0, **changes})


def navcam(mono=True, **changes):
    """A navigation camera with automatic exposure. Its figures are round values of the order of a
    5.5 um global shutter CMOS's behind an f/5.6 lens with a baffle, not a product's: replace them
    with the data sheet's and the measured stray light of the camera to simulate."""
    base = {"name": "navcam" if mono else "navcam-rgb", "mono": mono, "exposure_s": 2e-4,
            "auto_exposure": AutoExposure(), "blooming": "isotropic"}  # fmt: skip
    return SensorProfile(**{**base, **changes})


def profile_of(name="navcam", **changes):
    """A profile from what a JSON can say: "navcam", "navcam-rgb" or "ideal", and changes to it
    (`auto_exposure`: None, or changes to its own)."""
    makers = {"navcam": navcam, "navcam-rgb": lambda: navcam(False), "ideal": ideal}
    if name not in makers:
        raise ValueError(f"sensor profile {name!r}: one of {', '.join(makers)}")
    profile = makers[name]()
    auto = changes.get("auto_exposure")
    if isinstance(auto, dict):
        base = profile.auto_exposure or AutoExposure()
        changes = {**changes, "auto_exposure": replace(base, **auto)}
    if "pst" in changes:
        changes = {**changes, "pst": tuple(tuple(pair) for pair in changes["pst"])}
    if "qe" in changes:
        changes = {**changes, "qe": tuple(changes["qe"])}
    return profile.with_(**changes)


def _around(renderer, camera, when):
    """(the camera's position (m) and rotation in the fixed frame of the body the `renderer` draws,
    the unit vector to the Sun there, the Sun's irradiance over 1 AU's, the body's module)."""
    module = type(renderer).__module__
    if ".moon." in module:
        from .moon import frames as body

        to_fixed, radius = body.eci_to_moon, body.MOON_RADIUS
    elif ".mars." in module:
        from .mars import frames as body

        to_fixed, radius = body.eci_to_mars, body.MARS_RADIUS
    else:
        from . import frames as body

        to_fixed, radius = body.eci_to_ecef, body.EARTH_RADIUS
    numbers = float(body.sun_irradiance(when)), radius
    position, rotation = camera.position, camera.rotation
    if camera.frame == "eci":  # (`Camera.in_ecef` is the Earth's)
        turn = to_fixed(as_utc(when))
        position, rotation = turn @ position, turn @ rotation
    return position, rotation, np.asarray(body.sun_direction(when)), *numbers


def sun_seen(renderer, camera, when):
    """(the direction to the Sun (3,) in the camera's optical axes, its light there (3,) relative to
    1 AU's), for `Sensor.capture`: over the Earth, the Moon or Mars, as the `renderer` is, in the
    body's shadow and at the date's distance. What the scene's own objects hide is not in it."""
    position, rotation, sun, irradiance, _ = _around(renderer, camera, when)
    module = type(renderer).__module__
    if ".moon." in module:
        from .moon.frames import earth_shadow, sunlight

        light = sunlight(position, when) * np.asarray(earth_shadow(position, when))
    elif ".mars." in module:
        from .mars.atmosphere import sunlight

        light = sunlight(position, when)
    else:
        light = renderer.sunlight(position, when)
    return rotation.T @ sun, np.broadcast_to(np.asarray(light, np.float64), 3) * irradiance


def body_seen(renderer, camera, when, reflectance=None, samples=1024):
    """(directions (N, 3) in the camera's optical axes, their light (N, 3) relative to the Sun's at
    1 AU), for `Sensor.capture`'s `earth_dir` and `earth_light`: the sunlit Earth, Moon or Mars, as
    the `renderer` is, that the camera has out of its image. It is an extended source, near its
    limb much closer to the axis than at its centre: `samples` directions of equal solid angle over
    its disc, those inside the image with no light (they are in it already).

    An estimate, without a render: a Lambert sphere of one `reflectance` (3,), by default the
    body's mean (`BODY_REFLECTANCE`), without its clouds, air or twilight: over the day side the
    veil is right within a factor of ~2, and far too low where only the air is lit
    (docs/sensor.md). What the scene's own objects hide is not in it."""
    position, rotation, sun, irradiance, radius = _around(renderer, camera, when)
    if reflectance is None:
        module = type(renderer).__module__
        body = "moon" if ".moon." in module else "mars" if ".mars." in module else "earth"
        reflectance = BODY_REFLECTANCE[body]
    away = float(np.linalg.norm(position))
    down = -position / away
    away = max(away, radius)
    edge = math.sqrt(1 - (radius / away) ** 2)  # the cosine of the disc's half angle
    # a spiral of equal areas over the cap of directions that meet the body
    i = np.arange(samples) + 0.5
    along = 1 - (1 - edge) * i / samples
    aside, turn = np.sqrt(1 - along**2), i * math.pi * (3 - math.sqrt(5))
    x = np.cross(down, np.eye(3)[np.argmin(np.abs(down))])
    x /= np.linalg.norm(x)
    rays = (along[:, None] * down + (aside * np.cos(turn))[:, None] * x
            + (aside * np.sin(turn))[:, None] * np.cross(down, x))  # fmt: skip
    reach = away * along - np.sqrt(np.maximum(radius**2 - (away * aside) ** 2, 0))
    normal = (reach[:, None] * rays - away * down) / radius
    cosine = np.maximum(normal @ sun, 0)
    # a panel of reflectance 1 facing the Sun has the radiance E / pi
    light = cosine * irradiance * 2 * (1 - edge) / samples
    rays = rays @ rotation
    ahead = rays[:, 2] > 1e-9
    u, v, w = camera.K @ np.where(ahead, rays.T, [[0], [0], [1]])
    inside = ahead & (u >= 0) & (u < camera.width * w) & (v >= 0) & (v < camera.height * w)
    return rays, np.where(inside, 0, light)[:, None] * np.broadcast_to(reflectance, 3)


@dataclass
class Frame:
    """What a capture gives, on the device. `image`: (B, C, H, W) float32 DN (whole numbers with
    `quantise`), the signal being `image - black_level_dn`; `saturated`: (B, C, H, W) bool, `image
    >= saturation_dn`; (B,) tensors: the `exposure_s` applied, the `saturated_share` of the pixels,
    the `lit_share` and the metered `level` (of the full scale; both None with a fixed exposure)."""

    image: torch.Tensor
    saturated: torch.Tensor
    exposure_s: torch.Tensor
    saturated_share: torch.Tensor
    black_level_dn: float
    saturation_dn: float
    e_per_dn: float
    lit_share: torch.Tensor | None = None
    level: torch.Tensor | None = None
    extra: dict = field(default_factory=dict)


# --- radiometry -------------------------------------------------------------------------------


def solar_photons(band_nm):
    """The Sun's photon irradiance (s^-1 m^-2) at 1 AU in a band."""
    lo, hi = band_nm
    w = np.linspace(lo, hi, 257)
    spectral = np.pi * (SUN_RADIUS / AU) ** 2 * planck(w, SUN_TEMPERATURE_K)  # W m^-2 m^-1
    y = spectral * w * 1e-9 / (H_PLANCK * C_LIGHT)
    return float(((y[1:] + y[:-1]) / 2).sum() * (w[1] - w[0]) * 1e-9)


def electron_rates(profile):
    """The photoelectrons a second (3,) that a white panel square to the Sun at 1 AU gives a pixel
    in each of BANDS_NM."""
    area = (profile.pixel_um * 1e-6) ** 2
    lens = math.pi * profile.transmittance / (4 * profile.f_number**2)
    photons = np.array([solar_photons(b) for b in BANDS_NM]) / math.pi
    return photons * lens * area * np.asarray(profile.qe, np.float64)


def batch_of(images):
    """The renderer's image (H, W, 3), a list of them or a stack (B, H, W, 3), as (B, 3, H, W)."""
    x = torch.stack(list(images)) if isinstance(images, list | tuple) else images
    if x.ndim == 3:
        x = x[None]
    return x.permute(0, 3, 1, 2).contiguous()


# --- random numbers ---------------------------------------------------------------------------

_SHOT, _READ, _PRNU, _DSNU = 1, 3, 5, 7  # each takes its number and the next


def _signed(x):
    x = int(x) & 0xFFFFFFFF
    return x - (1 << 32) if x >> 31 else x


def _mix(x):
    """look._hash32 of int32 tensors that hold uint32's bits (their products wrap)."""
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 0x7FEB352D
    x = x ^ ((x >> 15) & 0x1FFFF)
    x = x * _signed(0x846CA68B)
    return x ^ ((x >> 16) & 0xFFFF)


def _frame_key(env, episode, step):
    return _mix(_mix(env + episode) + step)


def _uniform(pixels, key, stream):
    """(B, C, H, W) uniform in (0, 1), 23 bits: `pixels` (C, H, W) hashed indices, `key` (B,)."""
    bits = _mix(pixels[None] ^ _mix(key + stream)[:, None, None, None])
    return (((bits >> 9) & 0x7FFFFF).to(torch.float32) + 0.5) / 8388608.0


def _normal(u, v):
    return torch.sqrt(-2.0 * torch.log(u)) * torch.cos(2.0 * math.pi * v)


def _poisson(mean, u, v):
    """Poisson of (B, C, H, W) means from two uniforms (see POISSON_EXACT)."""
    low = mean <= POISSON_EXACT
    z = _normal(u, v)
    high = torch.floor(mean + torch.sqrt(mean) * z + (z * z - 1.0) / 6.0 + 0.5).clamp_(min=0.0)
    m = torch.where(low, mean, 0.0)
    term = torch.exp(-m)
    total, count = term.clone(), torch.zeros_like(m)
    more = u > total
    for k in range(1, POISSON_TERMS + 1):
        count += more
        term = term * m / k
        total += term
        more = more & (u > total) & ((k < m) | (term > POISSON_TAIL))
    return torch.where(low, count, high)


def _collect_torch(rate, exposure, pixels, env, episode, step, p):
    """The electrons of each pixel before the full well (fast.sensor.collect's twin)."""
    t = exposure[:, None, None, None]
    signal = rate * t
    if p["prnu"] > 0:
        z = _normal(_uniform(pixels, env, _PRNU), _uniform(pixels, env, _PRNU + 1))
        signal = signal * (1.0 + p["prnu"] * z).clamp_(min=0.0)
    dark = p["dark"] * t
    if p["dsnu"] > 0:
        z = _normal(_uniform(pixels, env, _DSNU), _uniform(pixels, env, _DSNU + 1))
        dark = dark * (1.0 + p["dsnu"] * z).clamp_(min=0.0)
    signal = signal + dark
    if p["shot"]:
        key = _frame_key(env, episode, step)
        signal = _poisson(signal, _uniform(pixels, key, _SHOT), _uniform(pixels, key, _SHOT + 1))
    return signal


def _read_torch(charge, pixels, env, episode, step, p):
    """The DN of the electrons (fast.sensor.read's twin)."""
    if p["full"] > 0:
        charge = charge.clamp(max=p["full"])
    if p["read"] > 0:
        key = _frame_key(env, episode, step)
        charge = charge + p["read"] * _normal(_uniform(pixels, key, _READ),
                                              _uniform(pixels, key, _READ + 1))  # fmt: skip
    dn = charge / p["gain"] + p["black"]
    if p["last"] > 0:
        dn = torch.floor(dn + 0.5).clamp_(0.0, p["last"])
    return dn


# --- optics -----------------------------------------------------------------------------------


def _pixel_gaussian(sigma, radius):
    """A Gaussian's shares of the pixels -radius .. radius (its integral over each, sum 1)."""
    if sigma <= 0:
        return np.array([float(i == 0) for i in range(-radius, radius + 1)])
    edge = (np.arange(-radius, radius + 2) - 0.5) / (sigma * math.sqrt(2))
    k = np.diff([math.erf(e) for e in edge])
    return k / k.sum()


def _separable(x, kernels):
    """(B, C, H, W) convolved along both axes with a kernel a channel, `kernels` (C, 2 r + 1)."""
    c, r = x.shape[1], kernels.shape[1] // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kernels[:, None, None, :], groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), kernels[:, None, :, None], groups=c)


def rigid_flow(depth, K, omega=None, velocity=None, centre=None, mask=None):
    """The image motion (B, 2, H, W; px/s) of a rigid body's own movement, for `Sensor.capture`'s
    `flow_px_s`: from the `depth` (B, H, W; m along the optical axis) of what each pixel sees, the
    body's angular velocity `omega` (B, 3) about `centre` (B, 3) and its `velocity` (B, 3) relative
    to the camera, both seen from axes that do not turn, everything written in the camera's optical
    axes (x right, y down, z ahead). The camera's own turn is not in it (`omega_cam` adds it).
    `mask` (B, H, W): the body's pixels, the rest left still (their depth may be anything)."""
    b, h, w = depth.shape
    K = torch.as_tensor(K, dtype=torch.float32).to(depth.device, non_blocking=True)
    K = K.expand(b, 3, 3)
    ray = _pixels(h, w, depth.device) @ _inverse(K).transpose(1, 2)[:, None]
    # the point is ray depth, and its motion over its depth, omega x ray + (velocity - omega x
    # centre) / depth: as good at an infinite depth
    move, shift = torch.zeros_like(ray), torch.zeros((b, 3), device=depth.device)
    if velocity is not None:
        shift = shift + velocity
    if omega is not None:
        move = move + torch.linalg.cross(omega[:, None, None, :].expand_as(ray), ray, dim=-1)
        if centre is not None:
            shift = shift - torch.linalg.cross(omega, centre, dim=-1)
    move = move + shift[:, None, None, :] / depth.clamp(min=1e-6)[..., None]
    image = move - ray * move[..., 2:]  # (of the ray at z = 1: its third stays 0)
    flow = (image @ K.transpose(1, 2)[:, None])[..., :2]
    if mask is not None:
        flow = torch.where(mask[..., None] > 0.5, flow, 0.0)
    return torch.nan_to_num(flow.permute(0, 3, 1, 2), nan=0.0, posinf=0.0, neginf=0.0)


def _inverse(m):
    """The inverses of (B, 3, 3) matrices (torch.linalg.inv waits for the GPU)."""
    a, b, c = m.unbind(2)
    rows = torch.stack([torch.linalg.cross(b, c, dim=1), torch.linalg.cross(c, a, dim=1),
                        torch.linalg.cross(a, b, dim=1)], dim=1)  # fmt: skip
    return rows / (rows[:, 0] * a).sum(1)[:, None, None]


def _pixels(h, w, device):
    """(H, W, 3): the pixels' centres, homogeneous."""
    y = torch.arange(h, dtype=torch.float32, device=device) + 0.5
    x = torch.arange(w, dtype=torch.float32, device=device) + 0.5
    return torch.stack([x[None, :].expand(h, w), y[:, None].expand(h, w),
                        torch.ones((h, w), device=device)], dim=-1)  # fmt: skip


def _rotation(v):
    """The rotations (B, 3, 3) of the vectors `v` (B, 3; rad)."""
    angle2 = (v * v).sum(1)
    angle = torch.sqrt(angle2)
    small = angle < 1e-4
    safe = torch.where(small, 1.0, angle)
    a = torch.where(small, 1.0 - angle2 / 6.0, torch.sin(safe) / safe)[:, None, None]
    b = torch.where(small, 0.5, 2.0 * (torch.sin(safe / 2) / safe) ** 2)[:, None, None]
    zero = torch.zeros_like(angle)
    x, y, z = v.unbind(1)
    s = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=1).view(-1, 3, 3)
    return torch.eye(3, device=v.device) + a * s + b * (s @ s)


def _turns_torch(omega, exposure, instants, K, K_inv):
    """The homographies (B, n, 3, 3) from a pixel to where the image has what the camera, turning
    at `omega`, sees there at each of the `instants` (fast.sensor.turns' twin)."""
    angle = (instants[None, :] * exposure[:, None])[..., None] * omega[:, None]
    turns = _rotation(angle.view(-1, 3)).view(len(omega), len(instants), 3, 3)
    return K[:, None] @ turns @ K_inv[:, None]


def _fastest_near(flow, size):
    """The fastest motion within `size` px (at least) of each pixel, by tiles: a pixel beside a
    moving thing has to know that it passes over it."""
    b = len(flow)
    speed = (flow * flow).sum(1, keepdim=True)
    top, at = F.max_pool2d(speed, size, size, ceil_mode=True, return_indices=True)
    tiles = torch.gather(flow.flatten(2), 2, at.flatten(2).expand(b, 2, -1))
    tiles = tiles.view(b, 2, *top.shape[2:])
    top, at = F.max_pool2d(top, 3, 1, 1, return_indices=True)
    tiles = torch.gather(tiles.flatten(2), 2, at.flatten(2).expand(b, 2, -1))
    return tiles.view(b, 2, *top.shape[2:])


def _veil_torch(direction, light, rates, angles, logs):
    """The veil (B, C): `rates` times the light (B, C) and the point source transmittance, its
    logarithm `logs` linear between the `angles` (fast.sensor.veil's twin)."""
    aside = torch.linalg.vector_norm(direction[:, :2], dim=1)
    angle = torch.rad2deg(torch.atan2(aside, direction[:, 2]))
    i = torch.bucketize(angle, angles).clamp_(1, len(angles) - 1)
    f = ((angle - angles[i - 1]) / (angles[i] - angles[i - 1])).clamp_(0.0, 1.0)
    return torch.exp(logs[i - 1] + f * (logs[i] - logs[i - 1]))[:, None] * light * rates[None, :]


def _blur_torch(x, exposure, turns, flow, near, size, instants):
    """The mean of `x` over the exposure (fast.sensor.blur's twin): at each of the `instants`, the
    image as the camera's turn (`turns`, a homography an instant) and the things' `flow` show it,
    `near` their fastest one in each tile of `size` px."""
    b, _, h, w = x.shape
    pixels, total = _pixels(h, w, x.device), torch.zeros_like(x)
    ends = torch.tensor([w, h], dtype=torch.float32).to(x.device, non_blocking=True)
    if flow is not None:
        rows, cols = (torch.arange(n, device=x.device) // size for n in (h, w))
        near = near[:, :, rows][:, :, :, cols]

    def read(image, at, mode="bilinear"):
        return F.grid_sample(image, 2.0 * at / ends - 1.0, mode=mode, align_corners=False,
                             padding_mode="border")  # fmt: skip

    for i in range(len(instants)):
        at = pixels[None, ..., :2].expand(b, h, w, 2)
        if turns is not None:
            q = pixels.view(1, -1, 3) @ turns[:, i].transpose(1, 2)
            at = (q[..., :2] / q[..., 2:].clamp(min=1e-6)).view(b, h, w, 2)
        if flow is None:
            total += read(x, at)
            continue
        s = (instants[i] * exposure)[:, None, None, None]
        own = read(x, at - s * flow.permute(0, 2, 3, 1))
        # what passes over the pixel then, if what is there moves so
        from_ = at - s * near.permute(0, 2, 3, 1)
        there = read(flow, from_, "nearest")
        miss = torch.linalg.vector_norm((there - near) * s, dim=1, keepdim=True)
        moves = (there * there).sum(1, keepdim=True) > 0.25 * (near * near).sum(1, True)
        weight = (1.5 - miss).clamp_(0.0, 1.0) * moves
        total += own + weight * (read(x, from_) - own)
    return total / len(instants)


def _bleed_column(charge, full):
    """The charge over the full well down and up its column, half each way, into the pixels with
    room, as far as it takes; what gets to the edge is lost. The charge passing pixel i is r_i =
    max(r_(i-1) + e_i - room_i, 0), a sum less its running minimum."""
    over = (charge - full).clamp_(min=0.0)
    over = over.clamp(max=2.0 * full * charge.shape[2])  # (more than the column's room is lost)
    charge = charge.clamp(max=full)
    half = 0.5 * over
    for flip in (False, True):
        e, q = (half.flip(2), charge.flip(2)) if flip else (half, charge)
        total = torch.cumsum((e - (full - q)).double(), 2)
        passing = total - torch.cummin(total, 2).values.clamp_(max=0.0)
        before = F.pad(passing[:, :, :-1], (0, 0, 1, 0))
        q = (q + (before + e - passing).to(q.dtype)).clamp_(max=full)
        charge = q.flip(2) if flip else q
    return charge


def _bleed_around(charge, full, steps):
    """The charge over the full well to the four pixels around, a quarter each, `steps` times; what
    is still over then goes down the drain."""
    for _ in range(steps):
        over = (charge - full).clamp_(min=0.0)
        give = F.pad(0.25 * over, (1, 1, 1, 1))
        charge = (charge - over + give[:, :, :-2, 1:-1] + give[:, :, 2:, 1:-1]
                  + give[:, :, 1:-1, :-2] + give[:, :, 1:-1, 2:])  # fmt: skip
    return charge.clamp(max=full)


# --- the sensor -------------------------------------------------------------------------------


class Sensor:
    """`num_envs` cameras of one `profile`, on `device`, each with its exposure and its count of
    steps.

    `K`: the intrinsics (3 x 3, or one a camera), for `omega_cam`. `k_rgb`: the radiance's units
    (`EarthRenderer.camera_model.k`, or the engine's `k_rgb`). `first_env`: the number of the first
    environment, when they are shared out among several sensors: the noise is each one's own.
    `backend`: "warp" (the noise in two kernels), "torch", or "auto": Warp on CUDA where it is
    installed."""

    def __init__(self, profile, num_envs=1, K=None, *, device=None, k_rgb=None, seed=0,
                 first_env=0, backend="auto"):  # fmt: skip
        self.profile, self.num_envs, self.seed = profile, int(num_envs), int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._fast = _warp_kernels(backend, self.device)
        self.backend = "torch" if self._fast is None else "warp"
        k = np.asarray(CameraModel().k if k_rgb is None else k_rgb, np.float64)
        rates = electron_rates(profile)
        grey = float(CameraModel(k_rgb=tuple(k)).k_luminance)
        # electrons a second per unit of radiance: from 3 channels, and from 1 (a grey scene's)
        three = (rates / k)[None, :] if profile.mono else np.diag(rates / k)
        one = np.array([[rates.sum()]]) if profile.mono else rates[:, None]
        self.channels = len(three)
        self._from = {3: self._tensor(three), 1: self._tensor(one / grey)}
        self.sun_rates = self._tensor([rates.sum()] if profile.mono else rates)
        self._band_shares = self._tensor(rates / rates.sum())
        self._kernels = self._psf(rates)
        self._pst = self._tensor([a for a, _ in profile.pst]), self._tensor(
            [math.log(t) for _, t in profile.pst])  # fmt: skip
        self.K = self._focal = None
        if K is not None:
            matrix = np.asarray(K.cpu() if torch.is_tensor(K) else K, np.float64)
            if matrix.shape not in ((3, 3), (self.num_envs, 3, 3)):
                raise ValueError(f"K: (3, 3) or ({self.num_envs}, 3, 3), not {matrix.shape}")
            matrix = np.broadcast_to(matrix, (self.num_envs, 3, 3))
            self._focal = float(np.abs(matrix[:, [0, 1], [0, 1]]).max())
            self.K, self._K_inv = self._tensor(matrix), self._tensor(np.linalg.inv(matrix))
        on = lambda flag, value: float(value) if flag else 0.0  # noqa: E731
        self._numbers = {
            "dark": on(profile.dark, profile.dark_e_s), "shot": bool(profile.shot_noise),
            "prnu": on(profile.fixed_pattern, profile.prnu),
            "dsnu": on(profile.fixed_pattern and profile.dark, profile.dsnu),
            "full": on(profile.saturate, profile.full_well_e),
            "read": on(profile.read_noise, profile.read_e), "gain": profile.gain_e_dn,
            "black": float(profile.black_level_dn),
            "last": on(profile.quantise, 2**profile.bits - 1)}  # fmt: skip
        self._meter_numbers = self._metering()
        if self._fast is not None:
            self._struct = self._fast.numbers({
                **self._numbers, "shot": int(profile.shot_noise), "exact": POISSON_EXACT,
                "terms": POISSON_TERMS, "tail": POISSON_TAIL})  # fmt: skip
            self._meter_struct = self._fast.meter_numbers(self._meter_numbers)
        ids = torch.arange(first_env, first_env + self.num_envs, dtype=torch.int32,
                           device=self.device)  # fmt: skip
        low, high = (torch.full_like(ids, _signed(v)) for v in (self.seed, self.seed >> 32))
        self._env_key = _mix(_mix(_mix(low) ^ high) + ids)
        self._pixel_hash = {}
        n = profile.blur_samples  # the instants of the blur, from the middle of the exposure
        self._instants = self._tensor((np.arange(n) + 0.5) / n - 0.5)
        self.episode = torch.full_like(ids, -1)
        self.step = torch.zeros_like(ids)
        self.exposure_s = torch.empty(self.num_envs, device=self.device)
        self._moving = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # the automatic exposure's: where it last burnt, and what the scene gave then, (B, 3):
        # log2 of the mean signal (DN), of the exposure and of the brightest pixels' signal
        self._ceiling = torch.full((self.num_envs,), math.inf, device=self.device)
        self._anchor = torch.full((self.num_envs, 3), math.inf, device=self.device)
        self.reset()

    def _tensor(self, x):
        return torch.tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def _psf(self, rates):
        """[(share, its separable kernels (C, n))], the light's shares adding up to 1."""
        p = self.profile
        if not p.psf:
            return []
        waves = np.array([(a + b) / 2 for a, b in BANDS_NM]) * 1e-3  # um
        if p.mono:
            waves = np.array([float(rates @ waves) / rates.sum()])
        airy = AIRY_SIGMA * waves * p.f_number / p.pixel_um
        parts = [(1.0 - p.halo_share, np.hypot(p.psf_sigma_px, airy))]
        if p.halo_share > 0 and p.halo_sigma_px > 0:
            parts.append((p.halo_share, np.hypot(p.halo_sigma_px, airy)))
        else:
            parts[0] = (1.0, parts[0][1])
        return [(share, self._tensor([_pixel_gaussian(s, math.ceil(4 * sigma.max()))
                                      for s in sigma])) for share, sigma in parts]  # fmt: skip

    # --- the state ---------------------------------------------------------------------------

    def reset(self, envs=None, episode=None):
        """A new episode in the environments `envs` (a bool mask (B,), their indices, or None:
        all): the first exposure, step 0 and other random numbers; those of an episode drawn
        before with its number `episode` (`self.episode`)."""
        if envs is None:
            chosen = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            envs = torch.as_tensor(envs).to(self.device, non_blocking=True)
            if envs.numel() == 0:  # (an empty list has no type of its own)
                return
            if envs.dtype == torch.bool and envs.shape != (self.num_envs,):
                raise ValueError(f"reset: a mask ({self.num_envs},), not {tuple(envs.shape)}")
            chosen = envs
            if envs.dtype not in (torch.bool, torch.int32, torch.int64):
                raise ValueError(f"reset: a bool mask or int indices, not {envs.dtype}")
            if envs.dtype != torch.bool:
                chosen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                chosen = chosen.index_fill(0, envs.reshape(-1).long(), True)
        number = self.episode + 1 if episode is None else torch.as_tensor(
            episode, dtype=torch.int32).to(self.device, non_blocking=True)  # fmt: skip
        self.episode = torch.where(chosen, number, self.episode)
        self.step = torch.where(chosen, 0, self.step)
        first = self.profile.exposure_s
        if (auto := self.profile.auto_exposure) is not None:
            first = min(max(first, auto.exposure_min_s), auto.exposure_max_s)
        self.exposure_s = torch.where(chosen, first, self.exposure_s)
        self._moving = self._moving & ~chosen
        self._ceiling = torch.where(chosen, math.inf, self._ceiling)
        self._anchor = torch.where(chosen[:, None], math.inf, self._anchor)

    def state(self):
        """What the next frames depend on, to go on from here with `load_state`."""
        return {n: getattr(self, n).clone()
                for n in ("episode", "step", "exposure_s", "_moving", "_ceiling",
                          "_anchor")}  # fmt: skip

    def load_state(self, state):
        for name, value in state.items():
            setattr(self, name, value.to(self.device).clone())

    # --- a frame -----------------------------------------------------------------------------

    def capture(self, radiance, *, omega_cam=None, flow_px_s=None, sun_dir=None, sun_light=1.0,
                earth_dir=None, earth_light=None, target_mask=None, exposure_s=None):  # fmt: skip
        """A `Frame` of every environment.

        `radiance`: (B, 3, H, W) linear, in the units of `k_rgb` (`batch_of` for the renderer's
        images), or (B, 1, H, W): a scene as grey as a panel in the Sun, its luminance. A NaN is
        taken as black and an infinity as `BRIGHTEST`; a NaN in the rest as if it were not
        given, but for an `exposure_s` on the CPU, which raises `ValueError`. The directions are in
        the camera's optical axes, x right, y down, z ahead: a world vector v is
        `camera.rotation.T @ v`.

        `omega_cam`: (B, 3) rad/s, the camera's angular velocity. `flow_px_s`: (B, 2, H, W), the
        motion in the image that is not the camera's turn (`rigid_flow`). Either costs nothing
        when left out, or when it is given on the host and is too small to show; on the GPU its
        size is not known without waiting: those environments come out untouched, at the same cost.

        `sun_dir`: (B, 3), towards the Sun, for its veil, with `sun_light` what reaches the camera
        of its light at 1 AU: a number, (B,) or (B, 3) (`StageFrame.sunlight`: 0 in the Earth's
        shadow, or behind something). `earth_dir`, `earth_light`: the same of the bright body out
        of the image, its irradiance on the lens over the Sun's; or, as it is wide, of N parts of
        it: (B, N, 3), with (B, N) or (B, N, 3) (`body_seen`).

        `target_mask`: (B, H, W), the target's pixels, for the metering. `exposure_s`: this frame's
        exposure, a number or (B,), instead of the sensor's (the automatic one goes on from it)."""
        p = self.profile
        if radiance.ndim != 4 or radiance.shape[0] != self.num_envs or radiance.shape[1] not in (
                1, 3):  # fmt: skip
            raise ValueError(f"radiance: ({self.num_envs}, 3 or 1, H, W), not "
                             f"{tuple(radiance.shape)}")  # fmt: skip
        if exposure_s is None:
            exposure, longest = self.exposure_s, self._longest()
        else:
            exposure = torch.as_tensor(exposure_s, dtype=torch.float32)
            longest = math.inf  # (on the GPU it is not known without waiting)
            if exposure.device.type == "cpu":
                longest = float(exposure.max())
                if not (float(exposure.min()) > 0 and longest < math.inf):
                    raise ValueError("exposure_s: positive and finite")
            exposure = exposure.to(self.device, non_blocking=True).expand(self.num_envs)
            usable = (exposure > 0) & (exposure < math.inf)
            exposure = torch.where(usable, exposure, self.exposure_s)
        if earth_dir is not None and earth_light is None:
            raise ValueError("earth_dir needs earth_light")
        x = radiance.to(self.device, torch.float32, non_blocking=True)
        x = torch.nan_to_num(x, nan=0.0, posinf=BRIGHTEST, neginf=0.0)
        x = x.clamp_(0.0, BRIGHTEST)
        weights = self._from[x.shape[1]]
        if len(weights) == x.shape[1]:
            x = x * torch.diagonal(weights)[None, :, None, None]
        else:
            x = F.conv2d(x, weights[:, :, None, None])
        if p.motion_blur:
            x = self._blur(x, exposure, longest, omega_cam, flow_px_s)
        if self._kernels:
            x = sum(_separable(x, k) if s == 1.0 else s * _separable(x, k)
                    for s, k in self._kernels)  # fmt: skip
        if p.stray_light:
            for direction, light in ((sun_dir, sun_light), (earth_dir, earth_light)):
                if direction is not None:
                    x = x + self.veil(direction, light)[:, :, None, None]
        image = self._expose(x, exposure)
        limit = p.saturation_dn
        saturated = image >= limit
        frame = Frame(image, saturated, exposure.clone(),
                      saturated.to(torch.float32).mean((1, 2, 3)), float(p.black_level_dn), limit,
                      p.gain_e_dn)  # fmt: skip
        if p.auto_exposure is not None:
            frame.level, frame.lit_share = self._meter(image, exposure, target_mask)
        self.step = self.step + 1
        return frame

    def _longest(self):
        auto = self.profile.auto_exposure
        return self.profile.exposure_s if auto is None else auto.exposure_max_s

    def _motion(self, value, longest, scale):
        """A motion on the device; None where it is known on the host to be too small to show."""
        if value is None:
            return None
        value = torch.as_tensor(value, dtype=torch.float32)
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        if value.device.type == "cpu" and longest < math.inf:
            speed = float(torch.linalg.vector_norm(value, dim=1).max())
            if speed * scale * longest < STILL_PX:
                return None
        return value.to(self.device, non_blocking=True)

    def _blur(self, x, exposure, longest, omega, flow):
        """The mean of `x` over the exposure."""
        b, _, h, w = x.shape
        if omega is not None and self.K is None:
            raise ValueError("omega_cam needs the sensor's K")
        # (a ray's motion in the image: at most the turn times the focal length over cos^2 of its
        # angle to the axis; the corner's)
        reach = 1.0 if omega is None else self._focal * (1 + (h * h + w * w) / self._focal**2)
        omega = self._motion(omega, longest, reach)
        flow = self._motion(flow, longest, 1.0)
        if omega is None and flow is None:
            return x
        smear = torch.zeros(b, device=self.device)
        if omega is not None:
            smear = smear + torch.linalg.vector_norm(omega, dim=1) * reach
        if flow is not None:
            smear = smear + torch.linalg.vector_norm(flow, dim=1).amax((1, 2))
        n, size = self.profile.blur_samples, self.profile.blur_reach_px
        turns = near = None
        if omega is not None:
            turn = _turns_torch if self._fast is None else self._fast.turns
            turns = turn(omega, exposure, self._instants, self.K, self._K_inv)
        if flow is not None:
            near = _fastest_near(flow, size)
        if self._fast is not None:
            return self._fast.blur(x, exposure, smear, turns, flow, near, size, n, STILL_PX)
        blurred = _blur_torch(x, exposure, turns, flow, near, size, self._instants)
        return torch.where((smear * exposure < STILL_PX)[:, None, None, None], x, blurred)

    def veil(self, direction, light=1.0):
        """The stray light (B, C) in electrons a second a pixel, of a source of `light` times the
        Sun's irradiance at 1 AU towards `direction` (B, 3; optical axes); or
        of N sources, added up: (B, N, 3), with a light of (B, N) or (B, N, 3)."""
        d = torch.as_tensor(direction, dtype=torch.float32).to(self.device, non_blocking=True)
        light = torch.as_tensor(light, dtype=torch.float32).to(self.device, non_blocking=True)
        light = torch.nan_to_num(light, nan=0.0, posinf=BRIGHTEST, neginf=0.0)
        many = d.shape[1] if d.ndim == 3 else 0
        if many:
            d = d.expand(self.num_envs, many, 3).reshape(-1, 3)
            if light.ndim == 1:
                light = light[:, None]
            light = (light.expand(self.num_envs, many, 3).reshape(-1, 3) if light.ndim == 3
                     else light.expand(self.num_envs, many).reshape(-1))  # fmt: skip
        else:
            d = d.expand(self.num_envs, 3)
        if light.ndim < 2:
            light = light.expand(len(d))[:, None]
        elif self.channels == 1:
            light = (light * self._band_shares).sum(1, keepdim=True)
        # the panel's radiance k gives sun_rates; the veil's irradiance on the sensor, pst times
        # pi k, is that of a radiance 4 N^2 pst k / T (what the lens's glass took is in pst)
        lens = 4.0 * self.profile.f_number**2 / self.profile.transmittance
        light = light.expand(len(d), self.channels)
        veil = _veil_torch if self._fast is None else self._fast.veil
        out = veil(d, light, self.sun_rates * lens, *self._pst)
        out = torch.nan_to_num(out, nan=0.0)  # (a direction that is not one)
        return out.view(self.num_envs, many, self.channels).sum(1) if many else out

    def _expose(self, rate, exposure):
        """The DN of the electrons a second `rate`."""
        c, h, w = rate.shape[1:]
        numbers = self._numbers
        pixels = self._pixel_hash.get((c, h, w))
        if pixels is None:
            pixels = torch.arange(1, c * h * w + 1, dtype=torch.int32, device=self.device)
            pixels = self._pixel_hash[c, h, w] = _mix(pixels).view(c, h, w)
        fast, full = self._fast, numbers["full"]
        noise = (pixels, self._env_key, self.episode, self.step, self._struct if fast else numbers)
        charge = (fast.collect if fast else _collect_torch)(rate, exposure, *noise)
        if full > 0 and self.profile.blooming == "column":
            charge = _bleed_column(charge, full)
        elif full > 0 and self.profile.blooming == "isotropic":
            bleed = fast.bleed_around if fast else _bleed_around
            charge = bleed(charge, full, self.profile.bloom_steps)
        return (fast.read if fast else _read_torch)(charge, *noise)

    # --- the automatic exposure ----------------------------------------------------------------

    def _metering(self):
        """The numbers of the metering and the control; None with a fixed exposure."""
        p, auto = self.profile, self.profile.auto_exposure
        if auto is None:
            return None
        full = p.full_well_e / p.gain_e_dn
        if p.quantise:
            full = min(full, 2**p.bits - 1 - p.black_level_dn)
        read = p.read_e / p.gain_e_dn if p.read_noise else 0.0
        floor = max(auto.floor_sigma * read, 1.0 if p.quantise else 0.0) / full
        floor = max(floor, 2.0**-METER_STOPS)
        return {"full": full, "black": float(p.black_level_dn),
                "floor": floor, "limit": p.saturation_dn,
                "base": int((math.log2(floor) / METER_STOPS + 1.0) * METER_BINS),
                "above": round(math.log2(auto.contrast) * METER_BINS / METER_STOPS) + 1,
                "background": BACKGROUND, "bins": METER_BINS, "stops": METER_STOPS,
                "level": auto.level,
                "percentile": auto.percentile, "gain": auto.gain, "max_up": auto.max_up,
                "max_down": auto.max_down, "start": auto.start, "stop": auto.stop,
                "burnt": auto.burnt, "min_lit": auto.min_lit, "weight": auto.target_weight,
                "shortest": auto.exposure_min_s, "longest": auto.exposure_max_s}  # fmt: skip

    def _meter(self, image, exposure, mask):
        """The next exposure from this frame's DN: (the metered level, the share of it lit)."""
        if mask is not None:
            b, _, h, w = image.shape
            mask = torch.as_tensor(mask).to(self.device, non_blocking=True).reshape(b, h, w)
        meter, m = _meter_torch, self._meter_numbers
        if self._fast is not None:
            meter, m = self._fast.meter, self._meter_struct
        # the signal (DN) of the target's pixels and of the rest, added up
        signal = image.mean(1) - self.profile.black_level_dn
        own = torch.zeros_like(signal) if mask is None else torch.where(mask > 0.5, signal, 0.0)
        sums = torch.stack([(signal - own).sum((1, 2)), own.sum((1, 2))], dim=1)
        state = (self._moving, self._ceiling, self._anchor)
        self.exposure_s, *state, level, lit = meter(image, sums, exposure, mask, *state, m)
        self._moving, self._ceiling, self._anchor = state
        return level, lit


def _meter_torch(image, sums, exposure, mask, moving, ceiling, anchor, m):
    """(the next exposure, whether it moves, its ceiling and anchor, the level, the share lit):
    fast.sensor.meter's twin."""
    b, bins = len(image), m["bins"]
    x = image.amax(1).reshape(b, -1)  # (the channel nearest to saturation)
    signal = (x - m["black"]) / m["full"]
    lit, burnt = signal > m["floor"], x >= m["limit"]
    # the histogram of the signal in stops, in whole counts (their sum has no order)
    stops = torch.log2(signal.clamp(min=2.0 ** -m["stops"])) / m["stops"] + 1.0
    at = (stops * bins).clamp_(0, bins - 1).long()
    on = torch.zeros_like(lit) if mask is None else mask.reshape(b, -1) > 0.5

    def count(which):
        """Of the pixels `which`: the lit ones up to each bin, the burnt ones and all."""
        of = torch.zeros((b, bins), dtype=torch.int32, device=x.device)
        of.scatter_add_(1, at, (lit & which).to(torch.int32))
        return torch.cumsum(of, 1), (burnt & which).sum(1), which.sum(1)

    (rest, rest_burnt, rest_all), (own, own_burnt, own_all) = count(~on), count(on)
    # the background's bin, and from which bin on the rest of the image stands over it
    dark_ones = (rest_all - rest[:, -1])[:, None]
    ground = ((rest + dark_ones) >= m["background"] * rest_all[:, None]).to(torch.uint8).argmax(1)
    first = (ground.clamp(min=m["base"]) + m["above"]).clamp(max=bins - 1)
    share = torch.where(own_all > 0, m["weight"], 0.0)  # (no target in view: all of it)
    w0 = (1.0 - share) / rest_all.clamp(min=1)
    w1 = share / own_all.clamp(min=1)
    # what the brightest pixels, `min_lit` of them all, reach (log2)
    shares = w0[:, None] * rest + w1[:, None] * own
    top = ((shares[:, -1:] - shares) < m["min_lit"]).to(torch.uint8).argmax(1)
    top = ((top + 0.5) / bins - 1.0) * m["stops"]
    seen_top = shares[:, -1] >= m["min_lit"]
    under = torch.gather(rest, 1, (first - 1)[:, None])
    few = rest[:, -1:] - under < m["min_lit"] * rest_all[:, None]
    rest = (rest - torch.where(few, 0, under)).clamp(min=0)
    shares = w0[:, None] * rest + w1[:, None] * own
    over = w0 * rest_burnt + w1 * own_burnt
    total = shares[:, -1]
    reached = shares >= m["percentile"] * total[:, None] * (1 - 1e-6)
    level = torch.exp2(((reached.to(torch.uint8).argmax(1) + 0.5) / bins - 1.0) * m["stops"])
    dark = total < m["min_lit"]
    blown = (over > m["burnt"] * total) & ~dark
    error = torch.log2(m["level"] / level)
    size = error.abs()
    moving = dark | blown | (size > m["start"]) | (moving & (size > m["stop"]))
    step = (m["gain"] * error).clamp(-m["max_down"], m["max_up"])
    step = torch.where(dark, m["max_up"], torch.where(blown, -m["max_down"], step))
    step = torch.where(moving, step, 0.0)
    # not back to where it burnt while the scene is the same: its mean, weighted as the metering,
    # then goes, from the first frame that did not burn (`anchor`: that mean, its exposure and its
    # `top`), by something between nothing (all of it saturated) and the exposures' ratio, a stop to
    # spare, and its brightest pixels do not fall further than that either (a target too small for
    # the mean to tell); a frame more open is the next anchor
    mean = (w0 * sums[:, 0] + w1 * sums[:, 1]).clamp(min=0.1)
    seen, met = torch.log2(mean), torch.log2(exposure)
    more, longer = seen - anchor[:, 0], met - anchor[:, 1]
    known = anchor[:, 0] < math.inf
    same = (more > longer.clamp(max=0.0) - 1.0) & (more < longer.clamp(min=0.0) + 1.0)
    now_top = torch.where(seen_top, top, math.log2(m["floor"]))
    same = same & ~(now_top - anchor[:, 2] < longer.clamp(max=0.0) - 1.0)
    changed = dark | (known & ~same)
    burns = blown | (level > 2.0 ** (-m["stops"] / bins))
    keep = known & (longer < 0.1)
    now = torch.stack([seen, met, torch.where(seen_top, top, -math.inf)], dim=1)
    anchor = torch.where(keep[:, None], anchor, now)
    anchor = torch.where((burns | changed)[:, None], math.inf, anchor)
    ceiling = torch.where(changed, math.inf, ceiling)
    ceiling = torch.where(burns & ~dark, exposure * math.sqrt(0.5), ceiling)
    after = torch.minimum(exposure * torch.exp2(step), ceiling)
    after = after.clamp(m["shortest"], m["longest"])
    return after, moving, ceiling, anchor, torch.where(dark, 0.0, level), total


def _warp_kernels(backend, device):
    """orbital_worlds.fast.sensor, or None: PyTorch's operations."""
    if backend not in ("auto", "torch", "warp"):
        raise ValueError(f"backend: auto, torch or warp, not {backend!r}")
    if backend == "torch" or (backend == "auto" and device.type != "cuda"):
        return None
    import importlib.util

    if importlib.util.find_spec("warp") is None:
        if backend == "warp":
            raise ImportError('backend="warp" needs warp-lang: pip install orbital-worlds[fast]')
        return None
    from .fast import sensor

    return sensor
