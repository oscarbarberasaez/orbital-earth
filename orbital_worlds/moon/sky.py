"""The Earth in the Moon's sky: its disc with the day's clouds, air and night side, drawn by
`orbital_worlds.render.EarthRenderer` from where the Moon is, and the ring of refracted sunlight
around it when it covers the Sun.

It is drawn once a minute of the scene's time (the Earth turns 0.25 deg, a pixel of this image) into
one square image a little wider than the Earth, with its halvings; the Moon's kernel reads it at the
size of the camera's pixel. It depends on that minute alone, not on the camera, and is made only
for a view that holds the Earth. Without a product of the Earth (`globe` None) the disc is a
grey-blue Lambert sphere in its phase, of the right size, place and brightness."""

import math
from datetime import timedelta

import numpy as np
import torch
import warp as wp

from ..frames import EARTH_RADIUS, Camera, as_utc
from . import eclipse
from .frames import _sun_vector, earth_albedo, moon_position, sun_irradiance

SIDE = 1024  # texels: ~41 microradians at the mean distance
HALF_RADII = 1.25  # half its side, in the Earth's radii
PERIOD = 60.0  # s of the scene's time a disc lasts


def _axes(direction):
    """(right, down, towards) of the image: a camera at the Moon that looks at the Earth."""
    z = direction / np.linalg.norm(direction)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


class EarthDisc:
    def __init__(self, globe, device, camera_model):
        self.device, self.camera_model = device, camera_model
        self.renderer = None
        if globe is not None:
            from ..render import EarthRenderer

            self.renderer = EarthRenderer(globe, device=str(device), camera_model=camera_model)
            self._without_sun(self.renderer)
        self.key, self.data = None, None

    @staticmethod
    def _without_sun(r):
        """(the Sun's disc is the Moon's kernel's, and its refracted ring `_ring`'s)"""
        if r._fast is not None:
            lights = r._fast._lights_of
            r._fast._lights_of = lambda when, sun, night, moon, disc: lights(
                when, sun, night, moon, False)  # fmt: skip
        else:
            passes = r._passes
            r._passes = lambda camera, when, view, night, moon, sun_disc: passes(
                camera, when, view, night, moon, False)  # fmt: skip

    def at(self, when):
        """(the image and its halvings one after another, (N,) wp.vec4: radiance and the share the
        Earth hides; their axes, columns in ECI; half the side's tangent) for `when`."""
        when = as_utc(when)
        middle = timedelta(seconds=(when.timestamp() // PERIOD + 0.5) * PERIOD - when.timestamp())
        when = when + middle
        if self.key != when:
            self.data, self.key = self._make(when), when
        return self.data

    def _make(self, when):
        moon, distance = moon_position(when)
        half = HALF_RADII * EARTH_RADIUS / distance
        axes = _axes(-moon)
        f = SIDE / 2 / half
        K = np.array([[f, 0, SIDE / 2], [0, f, SIDE / 2], [0, 0, 1]])
        x = (torch.arange(SIDE, device=self.device, dtype=torch.float32) + 0.5) / f - half
        x, y = x[None, :], x[:, None]
        # the ellipse of the solid Earth, by the share of each texel it covers
        rho = torch.sqrt(x * x + y * y)
        solid = eclipse.EARTH_RADIUS / distance
        covered = ((solid - rho) * f + 0.5).clamp(0, 1)
        sun = _sun_vector(when)
        if self.renderer is not None:
            camera = Camera(moon * distance, axes, K, SIDE, SIDE, "eci")
            light = self.renderer.render(camera, when, 2, as_tensor=True).to(torch.float32)
        else:
            light = self._lambert(x, y, solid, axes.T @ (sun / np.linalg.norm(sun)), covered, when)
        light = light + self._ring(x, y, distance, sun, axes, when)
        image = torch.cat([light, covered[..., None]], -1)
        levels = [image]
        while levels[-1].shape[0] > 4:
            levels.append(torch.nn.functional.avg_pool2d(levels[-1].permute(2, 0, 1)[None], 2)[0]
                          .permute(1, 2, 0))  # fmt: skip
        flat = torch.cat([v.reshape(-1, 4) for v in levels]).contiguous()
        if flat.is_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        return wp.from_torch(flat, dtype=wp.vec4), axes, half

    def _k(self, when):
        return torch.tensor(np.float32(np.array(self.camera_model.k) * sun_irradiance(when)),
                            device=self.device)  # fmt: skip

    def _lambert(self, x, y, solid, to_sun, covered, when):
        u, v = x / solid, y / solid
        w = -torch.sqrt((1 - u * u - v * v).clamp(min=0))  # (z is away from the Moon)
        cosine = (u * to_sun[0] + v * to_sun[1] + w * to_sun[2]).clamp(min=0) * covered
        albedo = torch.tensor(np.float32(1.5 * earth_albedo()), device=self.device)
        return cosine[..., None] * albedo * self._k(when)

    def _ring(self, x, y, distance, sun, axes, when):
        """The Sun seen through the Earth's air: each texel's mean over 16 heights."""
        d = axes.T @ sun
        sx, sy = d[0] / d[2], d[1] / d[2]
        radius = eclipse.SUN_RADIUS / float(np.linalg.norm(sun))
        if d[2] < 0 or math.hypot(sx, sy) > eclipse.edge(distance, float(np.linalg.norm(sun))):
            return 0.0
        h, trans, bend = eclipse.limb_air()
        out = torch.zeros((SIDE, SIDE, 3), device=self.device)
        rho = torch.sqrt(x * x + y * y).clamp(min=1e-9)
        texel = 2 * HALF_RADII * EARTH_RADIUS / distance / SIDE
        far = eclipse.EARTH_RADIUS + 1e5 + texel * distance
        near = torch.nonzero(((rho - eclipse.EARTH_RADIUS / distance) > -texel)
                             & (rho * distance < far))  # fmt: skip
        r = rho[near[:, 0], near[:, 1]][:, None]
        c, s = x[0, near[:, 1]][:, None] / r, y[near[:, 0], 0][:, None] / r
        a = r + (torch.arange(16, device=self.device) - 7.5) / 16 * texel
        i = ((a * distance - eclipse.EARTH_RADIUS) / float(h[1] - h[0])).floor().long()
        inside = (i >= 0) & (i < len(h))
        i = i.clamp(0, len(h) - 1)
        tensor = lambda v: torch.tensor(np.float32(v), device=self.device)  # noqa: E731
        q = a - tensor(bend)[i]
        d2 = ((q * c - sx) ** 2 + (q * s - sy) ** 2) / radius**2
        mu = torch.sqrt((1 - d2).clamp(min=0))[..., None]
        limb = tensor(eclipse.LIMB)
        disc = torch.where((d2 < 1)[..., None], (1 - limb * (1 - mu)) / (1 - limb / 3), 0)
        light = (disc * tensor(trans)[i] * inside[..., None]).mean(1)
        out[near[:, 0], near[:, 1]] = light * self._k(when) / radius**2
        return out
