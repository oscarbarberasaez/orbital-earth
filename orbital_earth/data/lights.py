"""City lights for the night side, from the NASA Black Marble 2016 composite (VIIRS day/night
band, GIBS layer `VIIRS_Black_Marble`, level 5, ~2 km).

The GIBS layer is a visualisation: city lights in warm white over a stylised bluish Earth. Its
value v is the linear red less 0.6 x the blue (zero on the bluish ground, ice and desert
included), in [0, 1]. Against the radiance the day/night band measured on a moonless night
(GIBS `VIIRS_SNPP_DayNightBand_At_Sensor_Radiance`, `calibrate`; an own measurement, no
published value), the visualisation saturates early: its saturated pixels (12 % of the lit
ones; city centres and suburbs alike) measure ~12 nW cm-2 sr-1 (their median 8, upper quartile
17, a tenth above the layer's 38 nW cap).
Below saturation the radiance rises as v^0.5 to v^0.85 depending on the background removed (at
~2 km the spill of nearby lights raises the faint pixels): taken as 8 v^0.85. The lights
written are that radiance relative to the saturated value, on the Black Marble's own grid
(512 px a 9 deg tile, 20480 x 10240, calibrated pixel by pixel as measured; not reduced to the
surface's grid, 3/4 of it, by averaging the tiles' codes; the renderer reads them with a cubic
B-spline, `_core.prefiltered`); `render.NIGHT_LIGHTS_RADIANCE` is the saturated value in the
renderer's units. City
centres brighter than ~12 nW are not recovered: the visualisation lost them. It draws the
brightest white (R = B = 255), which red less blue would read as dimmer than the saturated
pixels: those are taken as saturated (they measure a median of 28 nW, 9.9 with the saturated
ones; the saturated set alone, 8).
"""

from pathlib import Path

import cv2
import numpy as np

from .gibs import NIGHT_LIGHTS, NIGHT_LIGHTS_DATE, NIGHT_LIGHTS_LEVEL, tiles
from .patch import srgb_decode, srgb_encode

BLUE_WEIGHT = 0.6
# radiance (nW cm-2 sr-1) of the visualisation's value v: GAIN v^EXPONENT below saturation,
# SATURATED above (`calibrate`, 2026-09-13, Europe and the United States)
GAIN, EXPONENT, SATURATED, SATURATION_V = 8.0, 0.85, 12.0, 0.98
FULL_RED = 254  # a pixel of full red: a saturated (or brighter, drawn white) city


def radiance_of(v):
    """Radiance (nW cm-2 sr-1) of Black Marble values v (`lights_value`)."""
    v = np.asarray(v, np.float32)
    return np.where(v >= SATURATION_V, SATURATED, GAIN * np.power(np.clip(v, 0, 1), EXPONENT))


def lights_value(rgb):
    """The lights' value v in [0, 1] of Black Marble pixels (uint8 RGB): linear red less 0.6 x
    blue, 1 at a saturated city (R, B = 255, 242). The brightest centres are drawn white (R, B =
    255, 255), where red less blue falls to 0.85: any pixel of full red is taken as saturated
    (on 2026-09-13 the day/night band measured those white pixels at a median of 28 nW cm-2
    sr-1, brighter than the saturated ones, `calibrate`)."""
    rgb = np.asarray(rgb, np.float32)
    lin = srgb_decode(rgb / 255)
    white = srgb_decode(np.array([255, 242], np.float32) / 255)
    light = (lin[..., 0] - BLUE_WEIGHT * lin[..., 2]) / (white[0] - BLUE_WEIGHT * white[1])
    light = np.where(rgb[..., 0] >= FULL_RED, 1.0, light)
    return np.clip(light, 0, 1).astype(np.float32)


def lights_grid(folder, height=None, width=None):
    """Lights (height, width, float32 in [0, 1]: radiance relative to a saturated city) on a
    global equirectangular grid from the Black Marble tiles in `folder`: by default the tiles'
    own grid (512 px a tile), else reduced by area to (height, width)."""
    todo, span = tiles([-90.0, 90.0, -180.0, 179.999], NIGHT_LIGHTS_LEVEL)
    rows = sorted({r for r, _ in todo})
    cols = sorted({c for _, c in todo})
    size = 512 if height is None else max(16, round(512 * height / (len(rows) * 512)))
    image = _assemble_png(folder, rows, cols, size)
    # the stylised Earth under the lights is bluish (blue ~2 x red even on ice and desert),
    # the lights warm white: red less 0.6 x blue is zero on the first and keeps the second
    light = (radiance_of(lights_value(image)) / SATURATED).astype(np.float32)
    if height is None or light.shape[:2] == (height, width):
        return light
    return cv2.resize(light, (width, height), interpolation=cv2.INTER_AREA)


def _assemble_png(folder, rows, cols, size):
    """The PNG tiles row_col.png of `folder` as one RGB image, each at `size` pixels."""
    image = np.zeros((len(rows) * size, len(cols) * size, 3), np.uint8)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            path = Path(folder) / f"{r}_{c}.png"
            if not path.exists():
                continue
            tile = cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]
            if tile.shape[0] != size:
                tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA)
            image[i * size : (i + 1) * size, j * size : (j + 1) * size] = tile
    return image


def write_lights(light, path):
    """The lights as an 8-bit sRGB-encoded grey PNG."""
    encoded = (srgb_encode(light) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), encoded)


def folder(root):
    """The Black Marble tiles under a data root's GIBS folder."""
    return Path(root) / "gibs" / NIGHT_LIGHTS / NIGHT_LIGHTS_DATE / str(NIGHT_LIGHTS_LEVEL)


__all__ = ["add_lights", "calibrate", "folder", "lights_grid", "lights_value", "radiance_of",
           "write_lights"]


def calibrate(bm_folder, dnb_folder, colormap_xml, boxes, level=5):
    """The Black Marble's value against the day/night band's radiance (nW cm-2 sr-1) of one
    moonless night over `boxes`, on the same GIBS grid: per bin of v, the radiance's median and
    upper quartile (the quartile: clouds only dim the lights) and the share above the layer's
    cap (38 nW); the background (v ~ 0: airglow, noise); the fit of the upper quartile less
    the background, GAIN v^EXPONENT, below saturation; and the saturated pixels' radiance."""
    from .cloudprops import decode

    vs, ls = [], []
    for box in boxes:
        dnb, _ = decode(dnb_folder, colormap_xml, box, level=level)
        todo, span = tiles(box, level)
        rows = sorted({r for r, _ in todo})
        first = int(np.floor((box[2] + 180) / span))
        cols_total = round(360 / span)
        cols = [c % cols_total for c in range(first, int(np.floor((box[3] + 180) / span)) + 1)]
        v = lights_value(_assemble_png(bm_folder, rows, cols, 512))
        ok = np.isfinite(dnb)
        vs.append(v[ok])
        ls.append(dnb[ok])
    v, radiance = np.concatenate(vs), np.concatenate(ls)
    cap = 38.2
    dark = radiance[v < 0.001] if np.count_nonzero(v < 0.001) >= 50 else radiance[v < 0.006]
    background = float(np.percentile(dark, 75))
    edges = np.geomspace(0.006, SATURATION_V, 16)
    table = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        inside = (v >= a) & (v < b)
        x = radiance[inside]
        if x.size >= 50:
            # the upper quartile of the radiance against that of v: a rising law maps quantile
            # to quantile
            row = (np.percentile(v[inside], 75), np.median(x), np.percentile(x, 75),
                   (x >= cap).mean())
            table.append((*(float(y) for y in row), int(x.size)))
    t = np.array(table)
    excess = t[:, 2] - background
    use = excess > 0
    exponent, log_gain = np.polyfit(np.log(t[use, 0]), np.log(excess[use]), 1)
    saturated = radiance[v >= SATURATION_V]
    return {"background": background, "gain": float(np.exp(log_gain)),
            "exponent": float(exponent), "table": table,
            "saturated": {"median": float(np.median(saturated)),
                          "upper_quartile": float(np.percentile(saturated, 75)),
                          "share_above_cap": float((saturated >= cap).mean()),
                          "pixels": int(saturated.size)}}  # fmt: skip


def add_lights(globe_dir, data_root):
    """Write lights.png into a global product (on the Black Marble's own grid, `lights_grid`)
    from the Black Marble tiles under `data_root`; False when they are not there."""
    tiles_dir = folder(Path(data_root).expanduser())
    if not tiles_dir.exists():
        return False
    write_lights(lights_grid(tiles_dir), Path(globe_dir) / "lights.png")
    return True
