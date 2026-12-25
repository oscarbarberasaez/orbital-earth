"""Camera look: linear radiance to 8-bit sRGB as a camera would show it, and its exposure.

- `camera_look`: after dividing by the white and the white balance, glare of the brightest
  parts (a bloom up to `GLARE_KNEE` times the white, a lens's veiling glare beyond: the solar
  disc; both split by luminance, so the glare keeps its source's colour), slight vignetting,
  the ACES filmic curve (Narkowicz 2016 fit) applied to the luminance with the chromaticity
  kept (`tone`), and a dither of the 8-bit codes. No toe by default (`TOE` = 0; the
  parameter remains): against an ISS photograph of the Nile (ISS075-E-150524) the toe made
  the shadows' log-log slope 2.5-2.9 where the camera's is ~0.9, and ACES per channel bent
  saturated colours toward white. The curve on the luminance, with every daytime exposure
  level 0.6 times the former (`MID_GREY` 0.30 -> 0.18, see `SUN_WHITE`), was accepted side by
  side with the photograph (docs/model.md, Camera look).
- `meter`: the white of one image from its content. "average": the median luminance of the lit
  background goes to `MID_GREY` before the curve, letting the brightest clouds clip, as in
  astronaut photographs; with almost no lit background (the Earth out of the field), the
  target's highlights go to `TARGET_LEVEL`; "highlights": the 99.9th percentile is the white.
  A wide band of saturated colour above the white (the orange layer of a twilight limb) raises
  the white so that it stays at `COLOUR_LEVEL`.
- `earth_white`: the metering, never darker than `METER_CAP` times the sunlit-Earth exposure
  `sun_white` (a white proportional to the Sun's cosine at the ground seen), so that a sunlit
  overcast stays white; under a Sun within a few degrees of the horizon the metering alone.
  At night (the Sun below the horizon of the ground seen) never brighter than the city lights'
  `NIGHT_WHITE`, nor than the target's highlights at `TARGET_LEVEL`: a target in eclipse, lit
  only by the night Earth, is not burnt to white.
- `AutoExposure`: the metered white followed in log2 (EV) with a first-order lag and a rate
  limit, for sequences rendered live; `plan_exposure`: the whites of a whole sequence
  planned from every frame's metering (no lag), for sequences rendered offline.

The constants were fitted on the geometries of International Space Station photographs
(desert, sea, overcast and twilight scenes); they are provisional.

Radiances are in the renderer's units (see `radiometry`): the exposure constants scale with
the luminance of `k_rgb` (`k_luminance`), the white balance is the camera model's.
"""

import math

import cv2
import numpy as np

from .radiometry import CameraModel

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
# the lit background's median before the curve. 0.30 under the former curve (a toe of 0.70 and
# ACES per channel), 0.18 = 0.30 x 0.6 with the curve on the luminance and no toe: the mid-tones
# 0.6 times as bright, as fitted to ISS075-E-150524 (docs/model.md, Camera look)
MID_GREY = 0.18
TOE = 0.0  # no toe by default; a toe t > 0 is x' = x^2 / (x + t) (1 + t) (the former 0.70)
# daylight white balance of the default camera model (the inverse of the Sun's colour in the
# camera channels, normalised to green): clouds stay neutral white
WHITE_BALANCE = CameraModel().balance  # (0.879, 1, 1.070)
# the white of the sunlit-Earth exposure per unit Sun cosine, per unit luminance of k_rgb: the
# former curve's 0.755379696891971 over 0.6. Every level that sets a lit scene's exposure is
# the former one times 0.6 (MID_GREY, TARGET_LEVEL, COLOUR_LEVEL, COLOUR_FLOOR, SEQUENCE_LEVEL;
# SUN_WHITE over 0.6), so that every rule of the automatic exposure (metered, capped, the
# target's, the twilight's, a sequence's) exposes a day 0.6 times as bright as before and its
# rules meet where they met. The glare's threshold (the white, GLARE_KNEE) is unchanged; the
# night's whites (NIGHT_WHITE, SEQUENCE_NIGHT_WHITE) were measured again on a night photograph
SUN_WHITE = 0.755379696891971 / 0.6
MIN_SUN_COSINE = 0.15  # below it (dawn, dusk) the exposure stops following the light
METER_CAP = 1.45  # the metering may close the exposure no further than this times sun_white
CAP_COSINE = (0.10, 0.18)  # the cap fades in between these Sun cosines (~6-10 deg)
# glare: up to GLARE_KNEE times the white a soft bloom; the excess (the solar disc, up to ~1e6
# times the white) spread as a lens's veiling glare in wings of these sigmas (px) and weights.
# Both are split by luminance (`glare_parts`): the part of a pixel above the white and above
# the knee keep its colour, as a lens's glare (a linear spread of the image) does
GLARE_KNEE = 10.0
GLARE_WINGS = ((2.0, 1e-4), (6.0, 5e-5), (20.0, 3e-5), (60.0, 1.5e-5), (180.0, 5e-6))
# twilight: when at least COLOUR_AREA of the background is above COLOUR_FLOOR times the white
# with one channel over COLOUR_RATIO times another, its 99.5th percentile goes to COLOUR_LEVEL
# (the former 1.0 and 1.3 times 0.6, see SUN_WHITE)
COLOUR_RATIO = 4.0
COLOUR_AREA = 0.01
COLOUR_FLOOR = 0.6
COLOUR_LEVEL = 0.78
# the target's highlights before the curve when there is no background (0.8 x 0.6)
TARGET_LEVEL = 0.48
# the night's white per unit luminance of k_rgb, as a night photograph from orbit exposes for
# the cities: fitted on ISS070-E-75895 (north-western Europe, 2024-01-19 21:55Z, a Moon 69 %
# lit 44-46 deg up) rendered in its geometry, so that the brightest 1 % of the clear ground's
# 8 x 8 px blocks (the cities) have the photograph's display luminance; the moonlit ground is
# then 1.2 EV brighter than in the photograph (docs/model.md, Night). 3.9 times the former
# 9e-7 (the city lights' saturated radiance, render.NIGHT_LIGHTS_RADIANCE), which under the
# curve without a toe raised the moonlit ground 4.1 EV above the photograph's. A target in the
# image raises it further, to its highlights at TARGET_LEVEL (earth_white)
NIGHT_WHITE = 3.5e-6
MIN_LIT_FRACTION = 0.05
MIN_TARGET_PX = 20


def aces(x):
    """ACES filmic curve (Narkowicz 2016 fit)."""
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def tone(x):
    """The display's linear values of an exposed image x (H, W, 3): the ACES curve applied to
    the luminance Y = x . LUMA with the chromaticity kept, x aces(Y) / Y, clipped to [0, 1].
    Per channel the curve bent a saturated colour toward white (the channel that leads is
    compressed most) and a colour's hue with its brightness."""
    y = (np.asarray(x, np.float32) @ LUMA)[..., None]
    return np.clip(x * (aces(y) / np.maximum(y, 1e-9)), 0, 1)


def glare_parts(x):
    """The glare's sources of an exposed image x (H, W, 3, the white at 1): the part above
    the white (`bright`, the pixel's colour scaled by its luminance's excess over 1 over its
    luminance) split at GLARE_KNEE of that excess into the bloom's (`normal`) and the
    wings' (`extra`). A split per channel turned the glare of a coloured source into
    another colour (a channel clipped at the knee, another not)."""
    lum = x @ LUMA
    over = np.maximum(lum - 1.0, 0.0)
    bright = x * (over / np.maximum(lum, 1e-30))[..., None]
    normal = bright * np.minimum(1.0, GLARE_KNEE / np.maximum(over, 1e-30))[..., None]
    return normal, bright - normal


def _hash32(i):
    """A 32-bit integer hash (Wellons's lowbias32) of uint32 values."""
    i = np.asarray(i, np.uint32)
    i = i ^ (i >> np.uint32(16))
    i = i * np.uint32(0x7FEB352D)
    i = i ^ (i >> np.uint32(15))
    i = i * np.uint32(0x846CA68B)
    return i ^ (i >> np.uint32(16))


def dither(h, w):
    """A fixed triangular dither (H, W, float32 in (-1, 1)) of the 8-bit codes, one value a
    pixel (the same in every channel): the sum of two uniform values of a hash of the pixel's
    index, less 1. A smooth gradient quantised to 8 bits drew steps (rings around a solar
    disc's glare, bands across a twilight sky): with the dither the codes' local mean follows
    the gradient. The same in every frame and in the three implementations."""
    i = np.arange(h * w, dtype=np.uint32).reshape(h, w) * np.uint32(2)
    u = (_hash32(i).astype(np.float64) + _hash32(i + np.uint32(1)).astype(np.float64))
    return (u / 2.0**32 - 1.0).astype(np.float32)


def quantise(srgb, d):
    """8-bit codes of sRGB values (H, W, 3) in [0, 1] with the dither d (H, W): +-1 code,
    faded within a code of 0 and 255 (black and white stay exact)."""
    v = np.clip(srgb, 0, 1) * 255.0
    amp = np.clip(np.minimum(v, 255.0 - v), 0.0, 1.0)
    return np.clip(np.floor(v + 0.5 + amp * d[..., None]), 0, 255).astype(np.uint8)


def _blur(x, sigma):
    """Gaussian blur with the kernel out to 7 sigma (OpenCV's default stops at 4 sigma, and the
    edge of that square separable kernel around a solar disc stays above the white)."""
    k = 2 * math.ceil(7 * sigma) + 1
    return cv2.GaussianBlur(x, (k, k), sigma)


# a camera in manual mode (the standard output sensitivity S = 10 / Hm of CIPA DC-004:2020,
# sec. 3.2 and 5.5, which follows ISO 12232:2019, ch. 7): the sensor exposure of a scene
# luminance L is H = q L t / N^2, q = 0.65 = tau pi / 4 with a lens transmittance tau = 0.828
# (CIPA DC-004 sec. 5.5(4) and its Explanation 4), and an exposure of 10 / S lux s renders as
# 18 % grey
ISO_Q = 0.65
SOS_GREY = 0.18
# the luminance of a white Lambertian panel square to the Sun outside the air, at 1 AU: the
# solar illuminance ~133 000 lx / pi (an own round value: Allen 1973, sec. 80, gives 127 000 lx
# but his disc luminance ~134 600 lx; the TSIS-1 spectrum, Coddington et al. 2021, weighted by
# the CIE V(lambda) gives 134 600 lx, our calculation)
SUN_PANEL_CD_M2 = 133_000.0 / math.pi


def luminance_cd_m2(radiance, k_luminance=1.0):
    """Luminance (cd m^-2) of a radiance in the renderer's units (luminance k_luminance for a
    white Lambertian panel square to the Sun)."""
    rgb = np.asarray(radiance, np.float32)
    return (rgb @ LUMA) / k_luminance * SUN_PANEL_CD_M2


def exposure_white(exposure_time, f_number, iso, k_luminance=1.0):
    """The white (renderer units, 1 before the camera curve) of a camera in manual mode with
    the exposure time (s), f-number and ISO: the luminance that renders as 18 % grey is
    10 N^2 / (q S t) cd m^-2 (standard output sensitivity: CIPA DC-004, after ISO 12232), the
    white 1 / 0.18 of it. Nothing is fitted: the render is exposed as that camera would be."""
    grey_cd_m2 = 10.0 * f_number**2 / (ISO_Q * iso * exposure_time)
    return grey_cd_m2 / SOS_GREY / SUN_PANEL_CD_M2 * k_luminance


# camera responses: the photo's linear luminance Y = 0.18 (E / E18)^gamma (softly clipped at
# 1) of the exposure E = L t S / N^2 (cd m^-2 s). "iso": the standard output sensitivity of
# CIPA DC-004, after ISO 12232 (E18 = 10 / q, linear). "iss-catalogue-jpeg-20260922": fitted
# (least squares, Y < 0.85) on 19 ISS photographs of 2026-09-22 (Nikon Z 9, 50 mm, 1/640 s,
# f/14-22, ISO 500-640, shutter priority; the 640 px JPEGs of NASA's catalogue, processing
# unknown) against this renderer (examples/validate_iss.py): E 7-53 measured, three scenes. It
# folds the camera's JPEG and any error of the absolute radiance together (RAW files would
# separate them); provisional
RESPONSES = {"iso": (10.0 / ISO_Q, 1.0), "iss-catalogue-jpeg-20260922": (9.35, 1.06)}


def photo_response(exposure, response="iso"):
    """Linear photo luminance (0-1) of the exposure E = L t S / N^2 by a camera response."""
    e18, gamma = RESPONSES[response]
    y = SOS_GREY * np.power(np.maximum(np.asarray(exposure, np.float32), 0) / e18, gamma)
    return y / np.power(1 + y**8, 1 / 8)  # a soft clip at 1


def photo_look(radiance, exposure_time, f_number, iso, k_luminance=1.0, response="iso",
               balance=WHITE_BALANCE):  # fmt: skip
    """8-bit sRGB (H, W, 3) of a linear radiance as a camera in manual mode with the exposure
    time (s), f-number and ISO would record it: the exposure E = L t S / N^2 of each pixel's
    luminance through a camera response (`RESPONSES`), the colour kept, the white balance.
    Nothing is fitted to the image: the same settings give the same brightness for any scene."""
    if (t := _torch(radiance)) is not None:
        return t.photo_look(radiance, exposure_time, f_number, iso, k_luminance, response,
                            balance)  # fmt: skip
    rgb = np.asarray(radiance, np.float32)
    lum = rgb @ LUMA
    exposure = lum / k_luminance * SUN_PANEL_CD_M2 * exposure_time * iso / f_number**2
    y = photo_response(exposure, response)
    gains = np.asarray(balance, np.float32)
    # the white balance changes the colour, not the luminance the exposure set
    chroma = rgb * gains / np.maximum((rgb * gains) @ LUMA, 1e-20)[..., None]
    out = chroma * y[..., None]
    out = np.clip(out, 0, 1)
    srgb = np.where(out <= 0.0031308, 12.92 * out, 1.055 * np.power(out, 1 / 2.4) - 0.055)
    return (srgb * 255 + 0.5).astype(np.uint8)


def _torch(x):
    """The PyTorch implementation when `x` is a tensor (the image stays on its device)."""
    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(x):
        from . import _look_torch

        return _look_torch
    return None


def camera_look(radiance, white, exposure=1.0, toe=TOE, balance=WHITE_BALANCE, blur=0.0):
    """Linear radiance (H, W, 3) -> 8-bit sRGB (H, W, 3) with glare, vignetting and the ACES
    curve on the luminance (`tone`); a toe first if `toe` > 0 (none by default). `blur`:
    Gaussian sigma (px) of the optics, applied before the curve. A tensor is processed on its
    device (and a uint8 tensor returned)."""
    if (t := _torch(radiance)) is not None:
        return t.camera_look(radiance, white, exposure, toe, balance, blur)
    x = np.asarray(radiance, np.float32) / white * exposure * np.asarray(balance, np.float32)
    if blur > 0:
        x = cv2.GaussianBlur(np.ascontiguousarray(x, np.float32), (0, 0), blur)
    if toe:
        x = x * x / (x + toe) * (1 + toe)
    normal, extra = glare_parts(x)
    glare = 0.6 * _blur(normal, 6) + 0.4 * _blur(normal, 30)
    x = x + 0.25 * glare
    if extra.max() > 0:  # the solar disc: a lens's veiling glare in wings ~ 1 / r^2
        h, w = extra.shape[:2]
        small = cv2.resize(extra, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
        for sigma, weight in GLARE_WINGS:
            if sigma < 10:
                x = x + weight * _blur(extra, sigma)
            else:  # wide wings on a quarter-size image
                wide = cv2.resize(_blur(small, sigma / 4), (w, h), interpolation=cv2.INTER_LINEAR)
                x = x + weight * wide
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    x = x * (1 - 0.18 * r2)[..., None]
    y = tone(x)
    srgb = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)
    return quantise(srgb, dither(h, w))


def auto_balance(radiance, alpha=None, percentile=30.0):
    """White balance gains (R, G, B), green 1, of a camera's automatic white balance: the
    median colour of the background (`alpha` > 0.5 is the target) brighter than its
    `percentile` of luminance (the lit Earth, not space or the night) becomes neutral (a
    grey-world estimate). None if nothing is lit."""
    if (t := _torch(radiance)) is not None:
        return t.auto_balance(radiance, alpha, percentile)
    rgb = np.asarray(radiance, np.float32).reshape(-1, 3)
    if alpha is not None:
        rgb = rgb[np.asarray(alpha).reshape(-1) <= 0.5]
    luminance = rgb @ LUMA
    threshold = float(np.percentile(luminance, percentile))
    lit = rgb[(luminance >= threshold) & (luminance > 1e-12)]
    if len(lit) == 0:
        return None
    m = np.median(lit, axis=0)
    if np.any(m <= 0):
        return None
    return (float(m[1] / m[0]), 1.0, float(m[1] / m[2]))


def sun_white(sun_cosine, k_luminance=1.0):
    """White of the sunlit-Earth exposure for the Sun's cosine at the ground seen (1: no Earth,
    the target in full sun) and the luminance of k_rgb."""
    return SUN_WHITE * k_luminance * max(float(sun_cosine), MIN_SUN_COSINE)


def earth_white(radiance, sun_cosine, alpha=None, mode="average", k_luminance=1.0,
                balance=WHITE_BALANCE):  # fmt: skip
    """White of an image of the Earth: the metering, never darker than METER_CAP times the
    sunlit-Earth exposure, which is that exposure when there is nothing to meter on; and never
    brighter than the night's (NIGHT_WHITE): a night scene, even moonlit, is exposed for its
    city lights, not opened up until it looks like day.

    At night (`sun_cosine` <= 0) with a target (`alpha`), never brighter than the target's
    99th percentile at TARGET_LEVEL either: a target in eclipse is lit only by the night Earth
    (its city lights, the Moon on it), far dimmer than the moonlit background the metering
    counts as lit, and would be burnt to white at the night's exposure. The camera exposes for
    the target, as for a target over space; the night Earth behind it goes darker. A sunlit
    Earth is never changed by it."""
    white = max(_earth_white(radiance, sun_cosine, alpha, mode, k_luminance, balance),
                NIGHT_WHITE * k_luminance)  # fmt: skip
    if alpha is not None and float(sun_cosine) <= 0:
        white = max(white, target_peak(radiance, alpha) / TARGET_LEVEL)
    return white


def target_peak(radiance, alpha):
    """The 99th percentile of the target's luminance (`alpha` > 0.5); 0 if the target covers
    fewer than MIN_TARGET_PX pixels."""
    if (t := _torch(radiance)) is not None:
        return t.target_peak(radiance, alpha)
    luminance = np.asarray(radiance, np.float32).reshape(-1, 3) @ LUMA
    target = luminance[np.asarray(alpha).reshape(-1) > 0.5]
    return float(np.percentile(target, 99)) if target.size >= MIN_TARGET_PX else 0.0


def _earth_white(radiance, sun_cosine, alpha, mode, k_luminance, balance):
    metered = meter(radiance, alpha, mode, balance)
    exposure = sun_white(sun_cosine, k_luminance)
    if metered is None:
        return exposure
    # not under a Sun within a few degrees of the horizon: such a scene is mostly the air's
    # light, which does not fall with the Sun's cosine
    x = min(max((float(sun_cosine) - CAP_COSINE[0]) / (CAP_COSINE[1] - CAP_COSINE[0]), 0.0), 1.0)
    weight = x * x * (3 - 2 * x)
    if weight <= 0:
        return metered
    return min(metered, METER_CAP * exposure / weight)


def meter(radiance, alpha=None, mode="average", balance=WHITE_BALANCE):
    """White of one image (None if there is nothing to meter on); `alpha` > 0.5 is the target.

    "average": the median of the lit background (brighter than 1 % of the target's highlights,
    or of the brightest background without a target) at mid-grey if it covers at least 5 % of
    the background; otherwise the target's 99th percentile at TARGET_LEVEL (a thin glow of the
    limb must not open the exposure by several stops and burn the target)."""
    if (t := _torch(radiance)) is not None:
        return t.meter(radiance, alpha, mode, balance)
    radiance = np.asarray(radiance, np.float32)
    luminance = radiance.reshape(-1, 3) @ LUMA
    target = np.empty(0, np.float32)
    mask = None
    if alpha is not None:
        mask = np.asarray(alpha).reshape(-1) > 0.5
        target, luminance = luminance[mask], luminance[~mask]
    if mode == "highlights":
        luminance = luminance[luminance > 0]
        return float(np.percentile(luminance, 99.9)) if luminance.size else None
    peak = float(np.percentile(target, 99)) if target.size >= MIN_TARGET_PX else 0.0
    # the background's 99.5th percentile, not its maximum: the solar disc is thousands of
    # times brighter than the rest
    reference = peak if peak > 0 else (float(np.percentile(luminance, 99.5))
                                       if luminance.size else 0.0)  # fmt: skip
    if reference <= 0:
        return None
    lit = luminance[luminance > 1e-2 * reference]
    if lit.size >= MIN_LIT_FRACTION * luminance.size:
        white = float(np.median(lit) / MID_GREY)
        rgb = radiance.reshape(-1, 3) if mask is None else radiance.reshape(-1, 3)[~mask]
        return _spare_colour(rgb, white, balance)
    return peak / TARGET_LEVEL if peak > 0 else None  # almost only space


def _spare_colour(rgb, white, balance=WHITE_BALANCE):
    """The white raised so that a wide band of saturated colour above it stays at COLOUR_LEVEL:
    per channel, the curve turns an overexposed orange into a yellowish white, while
    overexposed clouds and glints stay white."""
    x = rgb * (np.asarray(balance, np.float32) / white)
    high = x.max(axis=1)
    # light sources (above GLARE_KNEE: a reddened solar disc) are not scene colour
    coloured = ((high > COLOUR_FLOOR) & (high < GLARE_KNEE)
                & (high > COLOUR_RATIO * x.min(axis=1)))  # fmt: skip
    if coloured.mean() < COLOUR_AREA:
        return white
    return white * max(1.0, float(np.percentile(high[coloured], 99.5)) / COLOUR_LEVEL)


# a sequence's night: moonlit clouds below the white, cities seen; 1.15 EV darker than a still's
# (the former 2e-6 against 9e-7, the ratio kept when NIGHT_WHITE was fitted again)
SEQUENCE_NIGHT_WHITE = 7.8e-6
SEQUENCE_DUSK = 1.3  # a sequence's twilight follows only part of its darkening (plan_exposure)


def sequence_meter(radiance, white, percentile=97.0, level=1.2):
    """The white of a sequence's frame: `white` (the image's automatic one, e.g. metered on the
    ground alone) raised so that the `percentile` of the luminance stays below `level` times
    it (2.0 x 0.6, see SUN_WHITE). Across a dusk the lit part of a high-contrast view then keeps
    the exposure until it shrinks below (100 - percentile) % of the image, and a dawn's sunlit
    band takes it over only once it is that large: both continuous, the median alone burns or
    blackens them."""
    if (t := _torch(radiance)) is not None:
        lum = radiance.reshape(-1, 3).float() @ t._luma(radiance.device)
        high = t._quantile(lum, percentile / 100.0) if lum.numel() else 0.0
    else:
        lum = np.asarray(radiance, np.float32).reshape(-1, 3) @ LUMA
        high = float(np.percentile(lum, percentile)) if lum.size else 0.0
    if white is None:
        return high / level if high > 0 else None
    return max(float(white), high / level)


def plan_exposure(metered, sigma=2.0, night_white=SEQUENCE_NIGHT_WHITE, dusk=SEQUENCE_DUSK):
    """Whites (a list) for a whole sequence from each frame's metered white (`meter` or
    `earth_white`; None where there was nothing to meter): planned over the sequence, not
    followed frame after frame, so there is no lag to leave a dusk black or a dawn burnt.

    Each white is first held above `night_white` (a moonlit night then shows darker than the
    day, as the eye expects of a sequence, with the city lights still seen; a still is exposed
    for the lights instead, see `NIGHT_WHITE`), then the log2 whites are smoothed by a centred
    Gaussian of `sigma` frames (no delay; it removes the metering's flicker, the scene's own
    changes, a dusk of ~30 frames at a 93x time-lapse of a low orbit, are followed), the gaps
    filled from their neighbours.

    `dusk` (>= 1): between the sequence's day (the 95th percentile of its whites, log2) and
    its night (`night_white`), the exposure follows only part of the darkening, the whites'
    log2 drop t (0 at day, 1 at night) rendered as t^dusk: a twilight shows darker than the
    day, as the eye sees it (followed in full, a dusk 6 EV darker than the day looked like
    noon in blue), while the day and the night keep their exposures: continuous, no jump.
    1: followed in full."""
    ev = np.array([np.nan if m is None else math.log2(max(float(m), night_white))
                   for m in metered])  # fmt: skip
    if np.all(np.isnan(ev)):
        return [None] * len(ev)
    idx = np.arange(len(ev))
    ok = ~np.isnan(ev)
    ev = np.interp(idx, idx[ok], ev[ok])
    if sigma > 0:
        r = int(math.ceil(4 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        padded = np.pad(ev, r, mode="edge")
        ev = np.convolve(padded, k / k.sum(), mode="valid")
    if dusk != 1.0:
        day, night = float(np.percentile(ev, 95)), math.log2(night_white)
        if day > night:
            t = np.clip((day - ev) / (day - night), 0.0, 1.0)
            ev = np.where(ev < day, day - (day - night) * t**dusk, ev)
    return [float(2.0**e) for e in ev]


# a sequence exposed live, frame after frame (sequence_white, follow_exposure)
SEQUENCE_OPEN = 1.0  # by day the exposure opens at most this many EV beyond the sunlit Earth's
SEQUENCE_LEVEL = 1.2  # the brightest parts (of the ground, of the Earth and its air) below this
SEQUENCE_HIGHLIGHT = 99.5  # times the white: the ground's 97th percentile, and this one of both
SEQUENCE_TARGET_SHARE = 0.25  # a target covering this share of the Earth seen sets the exposure
SEQUENCE_LAG_STEPS = 6.0  # the exposure's time constant is never shorter than these steps
SEQUENCE_LAG_STEPS_UP = 2.0  # (when the white rises: a brightening scene is followed faster)


def _percentiles(x, qs):
    """Percentiles (0-100, np.percentile's interpolation) of a 1-D array or tensor."""
    if _torch(x) is not None:  # one sort, the order statistics read with one wait
        s = x.reshape(-1).float().sort().values
        n = s.numel()
        pos = [q / 100.0 * (n - 1) for q in qs]
        at = [i for p in pos for i in (math.floor(p), min(math.floor(p) + 1, n - 1))]
        v = np.array(s[at].tolist(), np.float32).reshape(-1, 2)
        frac = [np.float32(p - math.floor(p)) for p in pos]
        return [float(a + (b - a) * f) for (a, b), f in zip(v, frac, strict=True)]
    return [float(v) for v in np.percentile(np.asarray(x, np.float32), qs)]


def _size(x):
    return 0 if x is None else int(x.numel() if _torch(x) is not None else np.size(x))


def _joined(a, b):
    if _size(b) == 0:
        return a
    if _torch(a) is not None:
        import torch

        return torch.cat([a.reshape(-1), b.reshape(-1).to(a.device)])
    return np.concatenate([np.ravel(a), np.ravel(b)])


def sequence_white(ground, cosine, target=None, k_luminance=1.0, air=None,
                   open_ev=SEQUENCE_OPEN, night_white=SEQUENCE_NIGHT_WHITE, dusk=SEQUENCE_DUSK,
                   level=SEQUENCE_LEVEL, highlight=SEQUENCE_HIGHLIGHT, target_level=TARGET_LEVEL,
                   target_share=SEQUENCE_TARGET_SHARE):  # fmt: skip
    """The white of one frame of a sequence exposed live, frame after frame (the server's
    closed loop: the next frames are not known, so it cannot be planned as `plan_exposure`
    does), from the luminance of its ground (`ground`, 1-D: the pixels whose ray meets the
    Earth, the target's left out), the mean Sun cosine over that ground (`cosine`, the night
    side's as 0), the luminance of the air seen beyond the ground (`air`: the pixels whose ray
    passes through the atmosphere without meeting the Earth, the limb's glow: a dawn's or a
    dusk's arc) and the target's (`target`, or None). Every rule is continuous in the image,
    so that a dawn or a dusk goes through without a jump (`earth_white` switches between
    rules there), and none brings the exposure back the way it came through a twilight:

    - the ground's median at MID_GREY, raised so that its brightest 3 % stay below `level`
      times the white (`sequence_meter`);
    - by day kept between `open_ev` EV below the sunlit-Earth exposure (`sun_white` of
      `cosine`) and METER_CAP times above it, both bounds fading out under a Sun cosine of
      CAP_COSINE (as `earth_white`'s cap): the exposure follows the light, the Sun's height
      over the ground seen, while the content (sea or clouds, the framing) moves it only
      within that band;
    - held above `night_white` and, below the lowest exposure of the day (that band's at a
      Sun cosine of MIN_SUN_COSINE), drawn toward it with `plan_exposure`'s `dusk` curve:
      the twilight shows darker than the day, the night is a sequence's night;
    - raised so that the brightest parts of the Earth and its air (their `highlight`
      percentile) stay below `level` times the white, but never above the top of the day's
      band at the lowest Sun (METER_CAP times `sun_white` at MIN_SUN_COSINE), a bound that
      falls to the bottom of the band (`open_ev` EV under it) as the band fades in: before a
      dawn the arc of the air lit beyond the limb, already as bright as the day while the
      ground below is night, closes the exposure step by step as it brightens (the night
      ground fades out, the arc is not burnt) and the dawn's ground then brightens into it;
      a dusk is the same backwards. By day the band's bottom is above that bound: the day is
      the band's alone;
    - where the band has not faded in (the night, the twilight), a target brighter than that
      exposure (its 99th percentile over `target_level`) closes it by its share of the Earth
      seen: by `n_target / (n_target + n_earth) / target_share` of the way (all of it at
      `target_share` or more, and with no Earth seen), as a camera's average metering counts
      it by its area. A small target (a satellite a few per cent of the image) moves it
      little when the Sun reaches it at an orbital dawn (it burns rather than the Earth going
      dark), a close one is exposed for. By day the band alone sets it, as before.

    None if there is neither ground nor air nor a target (at least MIN_TARGET_PX pixels)."""
    ev = None
    n_ground, n_air, n_target = _size(ground), _size(air), _size(target)
    night = math.log2(night_white * k_luminance)
    day = math.log2(sun_white(MIN_SUN_COSINE, k_luminance)) - float(open_ev)
    x = min(max((float(cosine) - CAP_COSINE[0]) / (CAP_COSINE[1] - CAP_COSINE[0]), 0.0), 1.0)
    weight = x * x * (3 - 2 * x) if n_ground >= MIN_TARGET_PX else 0.0
    if n_ground >= MIN_TARGET_PX:
        median, high = _percentiles(ground, (50.0, 97.0))
        white = max(median / MID_GREY, high / level)
        exposure = sun_white(cosine, k_luminance)
        if weight > 0:
            white = min(white, METER_CAP * exposure / weight)
            white = max(white, exposure * weight * 2.0 ** -float(open_ev))
        ev = max(math.log2(white), night)
        if day > night and ev < day and dusk != 1.0:
            ev = day - (day - night) * ((day - ev) / (day - night)) ** dusk
    n_earth = (n_ground if n_ground >= MIN_TARGET_PX else 0) + n_air
    if n_earth >= MIN_TARGET_PX:
        earth = ground if n_ground >= MIN_TARGET_PX else None
        earth = air if earth is None else _joined(earth, air)
        (bright,) = _percentiles(earth, (float(highlight),))
        if bright > 0:
            cap = math.log2(METER_CAP * sun_white(MIN_SUN_COSINE, k_luminance)) - weight * (
                math.log2(METER_CAP) + float(open_ev))  # fmt: skip
            arc = max(min(math.log2(bright / level), cap), night)
            ev = arc if ev is None else max(ev, arc)
    else:
        n_earth = 0
    if n_target >= MIN_TARGET_PX:
        (peak,) = _percentiles(target, (99.0,))
        if peak > 0:
            bound = math.log2(peak / target_level)
            if ev is None:
                ev = bound
            elif bound > ev:
                share = n_target / (n_target + n_earth) / float(target_share)
                ev += min(share, 1.0) * (1.0 - weight) * (bound - ev)
    return None if ev is None else 2.0**ev


def follow_exposure(ev, target_ev, dt, lag=0.3, lag_steps=SEQUENCE_LAG_STEPS,
                    lag_steps_up=SEQUENCE_LAG_STEPS_UP):  # fmt: skip
    """One step of a sequence's exposure in log2 (EV): `ev` drawn toward `target_ev` over
    `dt` seconds by a first-order lag whose time constant is `lag` seconds (a camera's, at
    real speed) but never shorter than `lag_steps` steps of `dt` (`lag_steps_up` when the
    white rises: a brightening scene is followed faster, so it is not burnt meanwhile). In a
    time-lapse, whose steps are seconds apart, the exposure then still moves smoothly from
    frame to frame instead of following each frame's content; 0 steps: `lag` alone."""
    if ev is None or dt <= 0:
        return target_ev
    steps = lag_steps_up if target_ev > ev else lag_steps
    tau = max(float(lag), float(steps) * dt)
    if tau <= 0:
        return target_ev
    return ev + (1 - math.exp(-dt / tau)) * (target_ev - ev)


class AutoExposure:
    """Automatic exposure of a sequence: per image, the metered white followed in log2 (EV)
    with a first-order lag of time constant `tau_s` and a rate limit of `max_ev_per_s`; images
    with nothing to meter on keep the current exposure; the first one sets it directly."""

    def __init__(self, tau_s=0.7, max_ev_per_s=2.0, mode="average", balance=WHITE_BALANCE):
        self.tau_s = float(tau_s)
        self.max_ev = float(max_ev_per_s)
        self.mode = mode
        self.balance = balance
        self.ev = None  # log2 of the white

    def update(self, radiance, dt_s, alpha=None):
        """White for this image after following its metering for `dt_s` seconds."""
        metered = meter(radiance, alpha, self.mode, self.balance)
        return self.step(None if metered is None else math.log2(metered), dt_s)

    def step(self, target_ev, dt_s):
        if target_ev is None:
            return None if self.ev is None else 2.0**self.ev
        if self.ev is None:
            self.ev = target_ev
        else:
            change = (target_ev - self.ev) * (1 - math.exp(-max(dt_s, 0.0) / self.tau_s))
            limit = self.max_ev * max(dt_s, 0.0)
            self.ev += max(-limit, min(limit, change))
        return 2.0**self.ev
