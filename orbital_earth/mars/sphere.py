"""The light scattered more than once in Mars's air, over the sphere: its dust and a layer of cloud
together (NVIDIA Warp and PyTorch: `solve`).

The transfer equation by its orders: the source function of the dust and of the ice, at each
height, height of the Sun and direction, is what the last one's light sends there along straight
rays through the spherical air, with the scaled phase functions (`optics.scaled`, `optics.ice`).
The directions of the source are about the Sun's (`AWAY`, `ROUND`): there it is sharp."""

import math
from functools import cache

import numpy as np
import torch
import warp as wp

from . import optics

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

STEPS = 48  # of a ray
TURNS = 4 * optics.STREAMS  # the azimuths of the quadrature, all round
HIGH = 90e3  # m, the top of the air here
FINE, COARSE = 250.0, 1000.0  # m, between the heights of the densities and of the sunlit columns
COSINES = 241
_FINE, _COARSE = wp.constant(float(FINE)), wp.constant(float(COARSE))


@wp.struct
class Space:
    height: wp.array(dtype=float)  # m, of the levels
    level: wp.array(dtype=float)  # by height: the fractional level
    density: wp.array(dtype=wp.vec2)  # 1/m: the dust's and the ice's, for a depth of 1
    towards: wp.array2d(dtype=wp.vec2)  # (heights, cosines): their columns to the Sun, as logs
    suns: wp.array(dtype=float)
    sun_at: wp.array(dtype=float)  # the fractional index in `suns`, by the cosine
    nodes: wp.array(dtype=float)  # the quadrature's vertical cosines
    dust: wp.vec3  # the scaled depths
    ice: float
    thin: wp.array(dtype=float)  # by height: what of the dust is its haze (`optics.haze`)
    single: wp.vec3  # what the dust scatters over `Solver`'s, a storm's being darker
    radius: float
    high: float
    away: int
    round: int


@wp.func
def _lin(a: wp.array(dtype=float), x: float) -> float:
    y = wp.clamp(x, 0.0, float(a.shape[0]) - 1.001)
    i = int(y)
    return wp.lerp(a[i], a[i + 1], y - float(i))


@wp.func
def _lin3(a: wp.array(dtype=wp.vec3), x: float) -> wp.vec3:
    y = wp.clamp(x, 0.0, float(a.shape[0]) - 1.001)
    i = int(y)
    return wp.lerp(a[i], a[i + 1], y - float(i))


@wp.func
def _lin4(a: wp.array(dtype=wp.vec4), x: float) -> wp.vec4:
    y = wp.clamp(x, 0.0, float(a.shape[0]) - 1.001)
    i = int(y)
    return wp.lerp(a[i], a[i + 1], y - float(i))


@wp.func
def _columns(s: Space, z: float, mu: float) -> wp.vec2:
    c = wp.where(mu < 0.0, -wp.pow(wp.max(-mu, 0.0), 0.4), wp.pow(wp.max(mu, 0.0), 0.4))
    n = s.towards.shape[1]
    x = wp.clamp((c + 1.0) * 0.5 * float(n - 1), 0.0, float(n) - 1.001)
    y = wp.clamp(z / _COARSE, 0.0, float(s.towards.shape[0]) - 1.001)
    a, b = int(y), int(x)
    q = wp.lerp(wp.lerp(s.towards[a, b], s.towards[a, b + 1], x - float(b)),
                wp.lerp(s.towards[a + 1, b], s.towards[a + 1, b + 1], x - float(b)),
                y - float(a))  # fmt: skip
    return wp.vec2(wp.exp(q[0]), wp.exp(q[1]))


@wp.kernel
def rays_k(s: Space, source: wp.array4d(dtype=wp.vec3), phase: wp.array(dtype=wp.vec4),
           fine: wp.array(dtype=wp.vec3), mode: int, light: wp.array4d(dtype=wp.vec3)):  # fmt: skip
    """The light that comes to each (Sun, level) from each direction of the quadrature. `mode` 0:
    of `source` (Sun, level, direction, dust or ice); 1: of the sunbeam scattered once; 2: of a
    ground of radiance 1."""
    j, i, k, m = wp.tid()
    h = s.height[i]
    r = s.radius + h
    mu_s, mu = s.suns[j], s.nodes[k]
    phi = wp.pi * float(m) / float(light.shape[3] - 1)
    nu = wp.clamp(mu * mu_s + wp.sqrt((1.0 - mu * mu) * wp.max(1.0 - mu_s * mu_s, 0.0))
                  * wp.cos(phi), -1.0, 1.0)  # fmt: skip
    # to the ground or to the top of the air
    wide = s.radius * s.radius - r * r * (1.0 - mu * mu)
    ground = mu < 0.0 and wide >= 0.0
    far = s.radius + s.high
    long = wp.max(-r * mu + wp.where(ground, -wp.sqrt(wp.max(wide, 0.0)),
                                     wp.sqrt(wp.max(far * far - r * r * (1.0 - mu * mu), 0.0))),
                  0.0)  # fmt: skip
    left, out = wp.vec3(1.0), wp.vec3(0.0)
    at_beam = wp.acos(nu) / wp.pi * float(phase.shape[0] - 1)
    beam, haze = _lin4(phase, at_beam), _lin3(fine, at_beam)
    ahead = wp.clamp(wp.pow(wp.acos(nu) / wp.pi, 2.0 / 3.0) * float(s.away - 1), 0.0,
                     float(s.away) - 1.001)  # fmt: skip
    q0 = int(ahead)
    fq = ahead - float(q0)
    aside = wp.sqrt(wp.max(1.0 - nu * nu, 0.0))
    for q in range(STEPS):
        u = (float(q) + 0.5) / float(STEPS)
        t = long * u * u
        dt = 2.0 * long * u / float(STEPS)
        # (the height by the difference of the squares: these are floats)
        up = h * (2.0 * s.radius + h) + t * (t + 2.0 * r * mu)
        r1 = wp.sqrt(s.radius * s.radius + wp.max(up, 0.0))
        z = wp.max(up, 0.0) / (r1 + s.radius)
        y = wp.clamp(z / _FINE, 0.0, float(s.density.shape[0]) - 1.001)
        here = wp.lerp(s.density[int(y)], s.density[int(y) + 1], y - wp.floor(y))
        if here[0] + here[1] <= 1.0e-12:
            continue
        s1 = wp.clamp((r * mu_s + t * nu) / r1, -1.0, 1.0)
        dust, ice = wp.vec3(0.0), wp.vec3(0.0)
        if mode == 0:
            v1 = wp.clamp((r * mu + t) / r1, -1.0, 1.0)
            turn = (v1 - s1 * nu) / wp.max(aside * wp.sqrt(1.0 - s1 * s1), 1.0e-6)
            p = wp.clamp(wp.acos(wp.clamp(turn, -1.0, 1.0)) / wp.pi * float(s.round - 1), 0.0,
                         float(s.round) - 1.001)  # fmt: skip
            l = _lin(s.level, z / _FINE)  # noqa: E741
            x = wp.clamp(_lin(s.sun_at, (s1 + 1.0) * 0.5 * float(s.sun_at.shape[0] - 1)), 0.0,
                         float(s.suns.shape[0]) - 1.001)  # fmt: skip
            l0, x0, p0 = wp.min(int(l), s.height.shape[0] - 2), int(x), int(p)
            for n in range(16):
                n0, n1, n2, n3 = n & 1, (n >> 1) & 1, (n >> 2) & 1, n >> 3
                w = (wp.where(n0 == 1, l - float(l0), 1.0 - l + float(l0))
                     * wp.where(n1 == 1, x - float(x0), 1.0 - x + float(x0))
                     * wp.where(n2 == 1, fq, 1.0 - fq)
                     * wp.where(n3 == 1, p - float(p0), 1.0 - p + float(p0)))  # fmt: skip
                at = (q0 + n2) * s.round + p0 + n3
                dust += w * source[x0 + n1, l0 + n0, at, 0]
                ice += w * source[x0 + n1, l0 + n0, at, 1]
        elif mode == 1 and (s1 >= 0.0 or r1 * wp.sqrt(1.0 - s1 * s1) > s.radius):
            column, thin = _columns(s, z, s1), _lin(s.thin, z / _FINE)
            for c in range(3):
                e = wp.exp(-column[0] * s.dust[c] - column[1] * s.ice)
                dust[c] = (beam[c] * s.single[c] * (1.0 - thin) + haze[c] * thin) * e
                ice[c] = beam[3] * e
        for c in range(3):
            a = here[0] * s.dust[c]
            b = here[1] * s.ice
            pass_ = wp.exp(-(a + b) * dt)
            out[c] += left[c] * (a * dust[c] + b * ice[c]) / wp.max(a + b, 1.0e-20) * (1.0 - pass_)
            left[c] *= pass_
    if mode == 2:
        out = wp.vec3(0.0)
        if ground:
            out = left
    light[j, i, k, m] = out


def _nodes():
    node, weight = optics._gauss()
    return np.concatenate([node, -node]), np.concatenate([weight, weight])


def _directions(suns):
    """(suns, AWAY x ROUND, 3): the source's directions; the Sun's is (sqrt(1 - s^2), 0, s)."""
    away, around = optics.away_axis(), np.linspace(0, np.pi, optics.ROUND)
    a, b = (x.ravel()[None] for x in np.meshgrid(away, around, indexing="ij"))
    s, flat = suns[:, None], np.sqrt(np.maximum(1 - suns**2, 0))[:, None]
    # (`around` from the vertical's side of the Sun: its axis there is (-s, 0, flat))
    x = flat * np.cos(a) - s * np.sin(a) * np.cos(b)
    z = s * np.cos(a) + flat * np.sin(a) * np.cos(b)
    return np.stack([x, np.broadcast_to(np.sin(a) * np.sin(b), x.shape), z], -1)


class Solver:
    """What every solution shares: the phase functions and the quadrature."""

    def __init__(self, device="cpu"):
        self.device = wp.get_device(device)
        self.torch = wp.device_to_torch(self.device)
        f, keep = optics.scaled()
        chi = (optics.moments()[: optics.MOMENTS] - f) / (1 - f)
        ice = optics.ice()
        cloud = (optics.ice_moments()[: optics.MOMENTS] - ice) / (1 - ice)
        # (the haze takes no light; it dims as the dust it is counted with, 4 % off at most)
        haze = optics.fine_moments()
        haze = (haze[: optics.MOMENTS] - haze[optics.MOMENTS]) / (1 - haze[optics.MOMENTS])
        chi = np.concatenate([chi * optics.OMEGA * (1 - f) / keep, cloud[:, None], haze], 1)
        self.peak, self.ice = f, 1 - ice
        degree = (2 * np.arange(optics.MOMENTS) + 1)[:, None] * chi
        x = np.linspace(-1, 1, 20001)
        # (the dust's 3, the ice's, the haze's 3; cosines)
        table = np.polynomial.legendre.legval(x, degree)
        self.mu, w = _nodes()
        half = TURNS // 2 + 1
        turn = np.linspace(0, 2 * np.pi, TURNS, endpoint=False)
        flat = np.sqrt(1 - self.mu**2)[:, None]
        come = np.stack([flat * np.cos(turn), flat * np.sin(turn),
                         np.broadcast_to(self.mu[:, None], (len(self.mu), TURNS))], -1)  # fmt: skip
        # J = omega / (4 pi) int P I, over half the directions (the light is the same on both sides
        # of the Sun's plane): (Suns, the light's directions, the source's) for each of `table`
        self.kernels = {}
        for name, suns in (("sun", optics.SUNS), ("ground", np.array([-1.0, 1.0]))):
            c = np.einsum("svx,kmx->skmv", _directions(suns), come).clip(-1, 1)
            p = np.stack([np.interp(c, x, t) for t in table], -1)
            p[:, :, 1 : half - 1] += p[:, :, : half - 1 : -1]
            p = p[:, :, :half] * (w[:, None, None, None] / (2 * TURNS))
            p = np.float32(p.reshape(len(suns), len(self.mu) * half, -1, len(table)))
            self.kernels[name] = torch.as_tensor(p, device=self.torch).permute(3, 0, 1, 2)
        ends = np.cos(np.linspace(0, np.pi, 1441))
        phase = np.stack([np.interp(ends, x, t) for t in table], -1) / 4
        self.phase = wp.array(np.float32(phase[:, :4]), dtype=wp.vec4, device=self.device)
        self.fine = wp.array(np.float32(phase[:, 4:]), dtype=wp.vec3, device=self.device)
        twice = np.where((np.arange(half) == 0) | (np.arange(half) == half - 1), 1.0, 2.0) / TURNS
        down = 2 * (w * np.abs(self.mu))[:, None] * twice  # (an irradiance's, over pi)
        down[optics.STREAMS :] = 0  # (what comes from over it)
        self.down = torch.as_tensor(np.float32(down.ravel()), device=self.torch)
        self.shape = (len(self.mu), half)

    def _space(self, suns, top, dust, ice, at, deep):
        z, each, thin, towards = _layers(top, at, deep)
        f = lambda x: wp.array(np.float32(x), dtype=float, device=self.device)  # noqa: E731
        s, levels = Space(), optics.LEVELS
        s.height, s.level = f(levels), f(np.interp(z, levels, np.arange(len(levels))))
        s.density = wp.array(np.float32(np.stack(each, 1)), dtype=wp.vec2, device=self.device)
        s.towards = wp.array(np.float32(towards), dtype=wp.vec2, device=self.device)
        s.suns, s.nodes = f(suns), f(self.mu)
        s.sun_at = f(np.interp(np.linspace(-1, 1, 4001), suns, np.arange(len(suns))))
        # (the dust of a storm takes more light: its scaling is its own)
        omega = optics.omega(dust)
        keep = 1 - omega * self.peak
        self.single = omega / optics.OMEGA * optics.scaled()[1] / keep
        thin = thin * optics.hazed(dust)
        s.single, s.thin = wp.vec3(*self.single), f(thin)
        self.thin = torch.as_tensor(np.float32(np.interp(levels, z, thin)),
                                    device=self.torch)[:, None]  # fmt: skip
        s.dust, s.ice = wp.vec3(*(keep * optics.EXTINCTION * dust)), float(self.ice * ice)
        s.radius, s.high = float(optics.MARS_RADIUS), HIGH
        s.away, s.round = optics.AWAY_SUN, optics.ROUND
        return s

    def _light(self, name, first, s, close):
        """(the source of what is scattered more than once, all the light that comes)."""
        n = (s.suns.shape[0], len(optics.LEVELS))
        kernel = self.kernels[name]
        light = torch.empty((*n, *self.shape, 3), device=self.torch)
        source = torch.zeros((*n, kernel.shape[-1], 2, 3), device=self.torch)

        def rays(mode):
            wp.launch(rays_k, dim=light.shape[:4], device=self.device,
                      inputs=[s, wp.from_torch(source, dtype=wp.vec3), self.phase, self.fine,
                              mode, wp.from_torch(light, dtype=wp.vec3)])  # fmt: skip
            wp.synchronize_device(self.device)
            return light.reshape(*n, -1, 3)

        def turned(i):
            i = i.permute(3, 0, 1, 2)
            dust = [i[c] @ kernel[c] * float(self.single[c]) * (1 - self.thin)
                    + i[c] @ kernel[4 + c] * self.thin
                    for c in range(3)]  # fmt: skip
            ice = [i[c] @ kernel[3] for c in range(3)]
            return torch.stack([torch.stack(dust, -1), torch.stack(ice, -1)], -2)

        def next_order(j):
            source.copy_(j)
            return start + turned(rays(0))

        once = rays(first).clone()
        start = turned(once)
        j = _fixed(next_order, start, close)
        source.copy_(j)
        return j, once + rays(0)

    def solve(self, top, dust, ice=0.0, at=20e3, deep=6e3, close=1e-4, alone=False):
        """For the dust's top and depth over the ground, and the depth of a cloud `at` a height
        and of a deviation (m), of a Sun whose irradiance is pi:

        - source (LEVELS, SUNS, AWAY_SUN x ROUND, 2, 3): the source function in the dust and in the
          ice, over the scaled extinction, without the light the ground gives back;
        - ground (LEVELS, AWAY_SUN, 2, 3): the same for a ground of radiance 1, by the angle from
          the vertical;
        - flux (SUNS, 3): the scattered irradiance on the ground, over pi (the direct one of the
          scaled beam not in it), and back (3): what a ground of radiance 1 gets back.

        `alone`: the source, and nothing else."""
        given = (top, dust, ice, at, deep)
        j, light = self._light("sun", 1, self._space(optics.SUNS, *given), close)
        source = j.transpose(0, 1).cpu().numpy()
        if alone:
            return source
        g, lit = self._light("ground", 2, self._space(np.array([-1.0, 1.0]), *given), close)
        fall = lambda i: torch.einsum("sdc,d->sc", i[:, 0], self.down).cpu().numpy()  # noqa: E731
        # (with the Sun overhead, its angles are from the vertical)
        up = g[1].reshape(len(optics.LEVELS), optics.AWAY_SUN, optics.ROUND, 2, 3).mean(2)
        return source, up.cpu().numpy(), fall(light), fall(lit)[1]


def _of_top(table, top, z):
    x = np.interp(top, optics.TOPS, np.arange(len(optics.TOPS)))
    i = min(int(x), len(optics.TOPS) - 2)
    a, b = (np.interp(z, optics.HEIGHTS, table[k]) for k in (i, i + 1))
    return a + (x - i) * (b - a)


@cache
def _layers(top, at, deep):
    """(the heights, the dust's and the clouds' densities there for a depth of 1, what of the
    dust is its haze, `_towards`)."""
    z = np.arange(0, HIGH + 1, FINE)
    column, density, share = optics.profiles()
    layer = np.exp(-0.5 * ((z - at) / deep) ** 2) / (math.sqrt(2 * math.pi) * deep)
    each = _of_top(density, top, z) / _of_top(column, top, 0.0), layer
    return z, each, _of_top(share, top, z), _towards(z, each)


def _towards(z, densities):
    """(heights, cosines, 2): the logs of the columns from a point to the Sun."""
    x = np.linspace(-1, 1, COSINES)
    mu = np.sign(x) * np.abs(x) ** 2.5
    r = optics.MARS_RADIUS + np.arange(0, HIGH + 1, COARSE)[:, None]
    end = -r * mu + np.sqrt(np.maximum((optics.MARS_RADIUS + HIGH) ** 2 - r**2 * (1 - mu**2), 0))
    near = np.clip(-r * mu, 0, end)  # the distance to the ray's lowest point
    u = np.linspace(0, 1, 121)[:, None, None]
    out = np.zeros((*end.shape, 2))
    for t in (near * (1 - (1 - u) ** 2), near + (end - near) * u**2):
        height = np.maximum(np.sqrt(r**2 + t**2 + 2 * r * t * mu) - optics.MARS_RADIUS, 0)
        for k, d in enumerate(densities):
            here = np.interp(height, z, d)
            out[..., k] += ((here[1:] + here[:-1]) / 2 * np.diff(t, axis=0)).sum(0)
    return np.log(out + 1e-12)


def _fixed(step, x, close, most=60, keep=5):
    """The fixed point of `step`, by Anderson's mixing, each Sun of its own brightness."""
    xs, fs = [], []
    size = 1 / x.abs().flatten(1).amax(1).clamp_min(1e-12).view(-1, *[1] * (x.dim() - 1))
    for _ in range(most):
        y = step(x)
        f = y - x
        if (f.abs() * size).max() < close * (y.abs() * size).max():
            return y
        xs, fs = [*xs, x][-keep:], [*fs, f][-keep:]
        x = y
        if len(fs) > 1:
            d = torch.stack([((fs[-1] - q) * size).ravel() for q in fs[:-1]], 1)
            normal, right = (d.T @ d).cpu().numpy(), (d.T @ (f * size).ravel()).cpu().numpy()
            g = np.linalg.lstsq(np.float64(normal), np.float64(right), rcond=1e-10)[0]
            for a, p, q in zip(g, xs, fs, strict=False):
                x = x - float(a) * (y - p - q)
    return x
