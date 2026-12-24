"""Mars seen by a camera: `moon.render.MoonRenderer` over a product of Mars, with its air."""

import math

import numpy as np
import warp as wp

from .. import look
from ..frames import as_utc
from ..moon.render import MoonRenderer, stream_of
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

    def _scene(self):
        s = super()._scene()
        s.b, s.c = wp.vec3(photometry.B), wp.vec3(photometry.C)
        s.bs, s.hs = wp.vec3(photometry.B0), wp.vec3(photometry.H)
        s.w, s.norm = wp.vec3(0.8), wp.vec3(1.0)
        s.tan_theta = math.tan(photometry.ROUGHNESS)
        s.k_earth, s.eclipse_step, s.sky_side = wp.vec3(0.0), 0.0, 0
        self.air = self._tables()
        return s

    def _array(self, x, dtype=float):
        return wp.array(np.ascontiguousarray(np.float32(x)), dtype=dtype,
                        device=self.atlas.wp_device)  # fmt: skip

    def _tables(self):
        a = k.Air()
        column, density = optics.profiles()
        a.column, a.density = self._array(column), self._array(density)
        a.top0, a.top1 = float(optics.TOPS[0]), float(optics.TOPS[1] - optics.TOPS[0])
        a.low, a.rise = float(optics.HEIGHTS[0]), float(optics.HEIGHTS[1] - optics.HEIGHTS[0])
        a.towards = self._array(np.log(optics.sunlit_columns() + 1e-12), wp.vec2)
        source, flux, ground, back = optics.field(self.globe.folder)
        a.taus, a.suns = self._array(optics.TAUS), self._array(optics.SUNS)
        n = source.shape
        a.source = self._array(source.reshape(*n[:3], n[3] * n[4], 3), wp.vec3)
        a.orders = n[4]
        a.flux, a.ground = self._array(flux, wp.vec3), self._array(ground, wp.vec3)
        a.back = self._array(back, wp.vec3)
        a.phase = self._array(optics.phase()[1], wp.vec3)
        _, keep = optics.scaled()
        a.single = wp.vec3(*(optics.OMEGA / keep))
        a.extinct = wp.vec3(*(optics.EXTINCTION * keep))
        a.rayleigh, a.scale = wp.vec3(*optics.RAYLEIGH), optics.SCALE_HEIGHT
        a.ice_at, a.ice_deep = atmosphere.ICE_AT, atmosphere.ICE_DEEP
        a.fit = wp.vec4(*photometry.gamma_fit())
        a.hemisphere = photometry.hemisphere()
        a.bend = optics.BEND
        a.albedo = self._array(np.clip(self.globe.around * a.hemisphere, 0, 0.9), wp.vec3)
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
            a.dust = self._array(atmosphere.dust_map(self.globe.dust, hour))
            a.tops = self._array(atmosphere.dust_tops(hour))
            a.ice = self._array(atmosphere.ice_map(hour))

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
        if around:
            i = np.minimum(np.arange(rows) * every, height - 1)
            d = rays[i][:, np.minimum(np.arange(cols) * every, view.width - 1)]
        else:
            u, v = np.meshgrid(np.arange(cols) * float(every), np.arange(rows) * float(every))
            d = np.stack([u, v, np.ones_like(u)], -1) @ rays.T
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
        glow, device = k.Glow(), self.atlas.wp_device
        glow.rows, glow.cols, glow.every = rows, cols, float(every)
        glow.light, glow.air = (wp.empty(2 * k.RUNGS * rows * cols, dtype=wp.vec4, device=device)
                                for _ in range(2))  # fmt: skip
        wp.launch(k.glow_k, dim=(2, k.RUNGS, rows * cols), inputs=[
            s, self.air, view.origin, view.below, self._array(d.reshape(-1, 3), wp.vec3),
            glow.light, glow.air,
        ], device=device, stream=stream_of(self.device))  # fmt: skip
        return self.air, glow

    def _sunshine(self, when):
        return sun_irradiance(when)

    def _dimmed(self, origin, when):
        return 1.0
