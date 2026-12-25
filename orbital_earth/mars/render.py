"""Mars seen by a camera: `moon.render.MoonRenderer` over a product of Mars, with its air."""

import math

import cv2
import numpy as np
import torch
import warp as wp

from .. import look
from ..frames import as_utc
from ..moon.render import MoonRenderer, hapke_struct, stream_of
from . import atmosphere, optics, photometry
from . import kernels as k
from .frames import (
    AU,
    MARS_RADIUS,
    STRETCH,
    SUN_RADIUS,
    eci_to_mars,
    sun_direction,
    sun_irradiance,
)

EVERY, MOST = 0.008, 16  # rad between the rays of the glow's grid, and pixels at most
ACROSS = 60  # and that many of them, at least, over the planet's radius as it is seen
EVERY_AROUND = 2  # pixels, in an environment
SQUASH = np.array([1.0, 1.0, STRETCH])

MEAN_FACTOR = 0.11  # Mars's mean radiance factor in green, its air's light with it
LOWEST_COSINE = 0.03


def mars_white(cosine, k_luminance=1.0):
    """The white that puts the mean Mars at mid grey under a Sun of that cosine."""
    c = max(float(cosine), LOWEST_COSINE)
    return MEAN_FACTOR * (c / 0.866) ** 0.8 * k_luminance / look.MID_GREY


def _stretched(d):
    d = np.asarray(d, np.float64) * SQUASH
    return d / np.linalg.norm(d)


class MarsRenderer(MoonRenderer):
    """`moon.render.MoonRenderer`'s interface over Mars's product. The kernels work where the
    ellipsoid is a sphere: every place and direction is stretched along the axis on its way in."""

    body = "mars"
    kernels = k
    to_fixed = staticmethod(eci_to_mars)
    to_sun = staticmethod(lambda when: _stretched(sun_direction(when)))
    mean_white = staticmethod(mars_white)
    air_top = 60e3
    _glow = None  # the memory of `kernels.Glow`

    def _scene(self):
        s = super()._scene()
        q = [0.8, photometry.B, photometry.C, photometry.B0, photometry.H, 1.0]
        s.hapke = hapke_struct([q] * 3)
        s.tan_theta = math.tan(photometry.ROUGHNESS)
        s.k_earth, s.eclipse_step, s.sky_side = wp.vec3(0.0), 0.0, 0
        self.air = self._tables()
        return s

    def _array(self, x, dtype=float):
        return wp.array(np.ascontiguousarray(np.float32(x)), dtype=dtype,
                        device=self.atlas.wp_device)  # fmt: skip

    def _field(self, x):
        t, ices = k.Field(), np.log(x["ices"] * (1 - optics.ice()) + optics.THIN)
        t.tops, t.dusts, t.ices, t.heights, t.levels, t.suns = (self._array(a) for a in (
            x["tops"], np.log(x["dusts"]), ices, x["heights"], optics.LEVELS, optics.SUNS))
        t.away, t.round = optics.AWAY_SUN, optics.ROUND
        source = np.ascontiguousarray(x["source"].reshape(*x["source"].shape[:3], -1, 3))
        t.source = wp.array(source, dtype=wp.vec3h, device=self.atlas.wp_device)
        t.ground, t.back = (self._array(x[n], wp.vec3) for n in ("ground", "back"))
        t.flux = self._array(np.log(np.maximum(x["flux"], optics.FLOOR)), wp.vec3)
        t.deep = self._array(x["deep"], wp.vec3)
        t.deeps = wp.vec3(*optics.DEEPS)
        return t

    def _tables(self):
        a = k.Air()
        column, density, thin = optics.profiles()
        a.column, a.density = self._array(column), self._array(density)
        a.thin, a.finer = self._array(thin), self._array(optics.finer(), wp.vec4)
        a.top0, a.top1 = float(optics.TOPS[0]), float(optics.TOPS[1] - optics.TOPS[0])
        a.low, a.rise = float(optics.HEIGHTS[0]), float(optics.HEIGHTS[1] - optics.HEIGHTS[0])
        a.towards = self._array(np.log(optics.sunlit_columns() + 1e-12), wp.vec2)
        a.many = self._field(optics.field(self.globe.folder, str(self.atlas.wp_device)))
        a.phase = self._array(optics.phases(), wp.vec4)
        f, keep = optics.scaled()
        a.widened, a.widest = self._array(optics.widened(), wp.vec4), optics.WIDEST
        cloud = optics.ice()
        a.peak = wp.vec4(*(optics.OMEGA * f / keep), cloud / (1 - cloud))
        a.single = wp.vec3(*(optics.OMEGA / keep))
        a.storm, calm = wp.vec3(*(optics.STORM / optics.OMEGA)), optics.STORM_DEPTHS
        a.calm, a.rough = calm[0], 1 / math.log(calm[1] / calm[0])
        a.layer = self._array(optics.layer())
        a.extinct = wp.vec3(*(optics.EXTINCTION * keep))
        a.rayleigh, a.scale = wp.vec3(*optics.RAYLEIGH), optics.SCALE_HEIGHT
        a.fit = wp.vec4(*photometry.gamma_fit())
        a.hemisphere = photometry.hemisphere()
        a.bend = optics.BEND
        return a

    def _light(self, when, sun, night, disc):
        when = as_utc(when)
        if len(self._dates) > 8:
            self._dates.clear()
        if when not in self._dates:
            self._dates[when] = (sun_direction(when), sun_irradiance(when))
        to_sun, f = self._dates[when]
        s = self.scene
        s.sun = wp.vec3(*_stretched(to_sun if sun is None else sun))
        s.k_sun = wp.vec3(*(np.array(self.camera_model.k) * f))
        s.sun_radius = math.asin(SUN_RADIUS / AU * math.sqrt(f))
        s.disc = (AU / SUN_RADIUS) ** 2 / f if disc else 0.0
        self._weather(when)
        return s

    def _weather(self, when):
        """The air of the date: new maps every hour (they change by the sol)."""
        hour = when.replace(minute=0, second=0, microsecond=0)
        if getattr(self, "_hour", None) != hour:
            self._hour = hour
            a = self.air
            a.dust = self._array(atmosphere.dust_map(self.globe.dust, hour, self.globe.folder))
            a.tops = self._array(atmosphere.dust_tops(hour))
            a.ice = self._array(atmosphere.ice_map(self.globe.folder, hour) * (1 - optics.ice()))
            a.ice_at = self._array(np.stack(atmosphere.ice_heights(hour), 1), wp.vec2)
            cover = atmosphere.frost_map(self.globe.folder, hour)
            factor = atmosphere.frost_factor(hour, len(cover))[:, None]
            frost = np.concatenate([factor * cover[..., None], cover[..., None]], 2)
            a.frost = self._array(frost, wp.vec4)
            around = self.globe.around
            wide = cv2.resize(frost, around.shape[1::-1], interpolation=cv2.INTER_AREA)
            around = around * (1 - wide[..., 3:]) + wide[..., :3]
            a.albedo = self._array(np.clip(around * a.hemisphere, 0, 0.9), wp.vec3)

    def _heavens(self, s, when, origin, planes):
        pass

    def _pose(self, camera, when):
        origin, rotation = super()._pose(camera, when)
        return origin * SQUASH, SQUASH[:, None] * rotation

    def _air(self, s, view, rays, height):
        around = rays.ndim == 3
        every = EVERY_AROUND
        if not around:
            pixel = np.linalg.norm(rays[:, 0]) / np.linalg.norm(rays @ [view.width / 2, 0, 1])
            seen = math.asin(min(1.0, MARS_RADIUS / np.linalg.norm(view.origin)))
            every = int(np.clip(round(min(EVERY, seen / ACROSS) / pixel), 1, MOST))
        cols, rows = (math.ceil(n / every) + 1 for n in (view.width, height))
        d = np.zeros((0, 3))
        if around:
            i = np.minimum(np.arange(rows) * every, height - 1)
            d = rays[i][:, np.minimum(np.arange(cols) * every, view.width - 1)]
        glow, device = k.Glow(), self.atlas.wp_device
        glow.rows, glow.cols, glow.every, glow.corners = rows, cols, float(every), 8
        n = 2 * k.RUNGS * rows * cols
        if self._glow is None or self._glow.shape[0] < 14 * n:
            self._glow = torch.empty(14 * n, device=self.device)
        light, air, wide, dust = self._glow[: 14 * n].split([4 * n, 4 * n, 4 * n, 2 * n])
        glow.light, glow.air, glow.wide = (
            wp.from_torch(x.view(-1, 4), dtype=wp.vec4) for x in (light, air, wide))
        glow.dust = wp.from_torch(dust.view(-1, 2), dtype=wp.vec2)
        wp.launch(k.glow_k, dim=rows * cols, inputs=[
            s, self.air, view, glow, self._array(d.reshape(-1, 3), wp.vec3),
        ], device=device, stream=stream_of(self.device))  # fmt: skip
        return self.air, glow

    def _sunshine(self, when):
        return sun_irradiance(when)

    def _dimmed(self, origin, when):
        return 1.0
