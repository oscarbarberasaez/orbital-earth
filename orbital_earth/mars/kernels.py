"""Mars's kernels (NVIDIA Warp): the Moon's (the blocks, the ray to the relief, its shadow) with
an air. What the air gives to a view is made first on a coarse grid of its rays (`glow_k`: at each
height of a ray, on its way down and up, the light its dust and its CO2 send to the camera), and
every ray integrates it over its own path, to its own ground (`through`).

The positions are of the space where the ellipsoid is a sphere (frames.STRETCH)."""

import warp as wp

from ..moon import kernels as moon
from ..moon.kernels import PI, Scene, View

wp.set_module_options({"enable_backward": False})

RUNGS = 36  # the heights of the glow
_N = wp.constant(int(RUNGS))
GLOW_LOW, GLOW_HIGH = -8.0e3, 97.0e3  # m, the first and the last
_LOW = wp.constant(float(GLOW_LOW))
_HIGH = wp.constant(float(GLOW_HIGH))
_RUNG = wp.constant(float((GLOW_HIGH - GLOW_LOW) / (RUNGS - 1)))


@wp.struct
class Air:
    column: wp.array2d(dtype=float)  # (tops, heights): optics.profiles
    density: wp.array2d(dtype=float)
    top0: float  # m, the first of the tops, and between them
    top1: float
    low: float  # m, the first of the heights, and between them
    rise: float
    towards: wp.array3d(dtype=wp.vec2)  # (tops, heights / 2, cosines): optics.sunlit_columns
    taus: wp.array(dtype=float)  # the axes of the scattered light: optics.field
    suns: wp.array(dtype=float)
    source: wp.array4d(dtype=wp.vec3)  # (taus, levels, suns, views x orders)
    flux: wp.array2d(dtype=wp.vec3)  # (taus, suns)
    ground: wp.array3d(dtype=wp.vec3)  # (taus, levels, views)
    back: wp.array(dtype=wp.vec3)  # (taus)
    orders: int
    phase: wp.array(dtype=wp.vec3)  # of the angle, even from 0 to 180 deg
    single: wp.vec3  # omega / (1 - omega f) of the dust
    extinct: wp.vec3  # its extinction in the channels, scaled, over the map's
    rayleigh: wp.vec3  # the CO2's vertical depth
    scale: float  # m, its scale height
    dust: wp.array2d(dtype=float)  # (lat, lon): the depth at the areoid's pressure
    tops: wp.array(dtype=float)  # m, by latitude: the top of the dust
    ice: wp.array2d(dtype=float)  # (lat, lon): the depth of the water ice's haze
    ice_at: float  # m, its height and its half depth
    ice_deep: float
    albedo: wp.array2d(dtype=wp.vec3)  # (lat, lon): the ground's, for the light it gives back
    fit: wp.vec4  # the ground's gamma from its factor (`photometry.gamma_fit`)
    hemisphere: float  # the ground's albedo over its factor
    bend: float  # rad: the refraction of a ray that grazes the ground


@wp.struct
class Glow:
    # (2, RUNGS, rows, cols), over the CO2's density: the light sent but the sunbeam's own, and the
    # dust; the ice, the dust's depth over the areoid and its top
    light: wp.array(dtype=wp.vec4)
    air: wp.array(dtype=wp.vec4)
    rows: int
    cols: int
    every: float  # pixels between its rays


@wp.func
def _wrap(a: wp.array2d(dtype=float), lat: float, lon: float) -> float:
    """A map of the whole Mars (its texels' centres from 90 N, 0 E), bilinear."""
    h, w = a.shape[0], a.shape[1]
    y = wp.clamp((0.5 - lat / PI) * float(h) - 0.5, 0.0, float(h) - 1.001)
    x = lon / (2.0 * PI) * float(w) - 0.5
    if x < 0.0:
        x += float(w)
    i, j = int(y), int(x)
    fy, fx = y - float(i), x - float(j)
    j0, j1 = j % w, (j + 1) % w
    return (a[i, j0] * (1.0 - fx) + a[i, j1] * fx) * (1.0 - fy) + (
        a[i + 1, j0] * (1.0 - fx) + a[i + 1, j1] * fx) * fy  # fmt: skip


@wp.func
def _wrap3(a: wp.array2d(dtype=wp.vec3), lat: float, lon: float) -> wp.vec3:
    h, w = a.shape[0], a.shape[1]
    y = wp.clamp((0.5 - lat / PI) * float(h) - 0.5, 0.0, float(h) - 1.001)
    x = lon / (2.0 * PI) * float(w) - 0.5
    if x < 0.0:
        x += float(w)
    i, j = int(y), int(x)
    fy, fx = y - float(i), x - float(j)
    j0, j1 = j % w, (j + 1) % w
    return (a[i, j0] * (1.0 - fx) + a[i, j1] * fx) * (1.0 - fy) + (
        a[i + 1, j0] * (1.0 - fx) + a[i + 1, j1] * fx) * fy  # fmt: skip


@wp.func
def _at(axis: wp.array(dtype=float), x: float) -> float:
    """The fractional index of `x` in an increasing axis."""
    n = axis.shape[0]
    if x <= axis[0]:
        return 0.0
    if x >= axis[n - 1]:
        return float(n) - 1.001
    lo, hi = int(0), int(n - 1)
    while hi - lo > 1:
        m = (lo + hi) // 2
        if axis[m] <= x:
            lo = m
        else:
            hi = m
    return float(lo) + (x - axis[lo]) / (axis[lo + 1] - axis[lo])


@wp.func
def _top(a: Air, lat: float) -> float:
    """The fractional index of the dust's top at a latitude."""
    x = wp.clamp((lat / PI + 0.5) * float(a.tops.shape[0] - 1), 0.0,
                 float(a.tops.shape[0]) - 1.001)  # fmt: skip
    i = int(x)
    top = wp.lerp(a.tops[i], a.tops[i + 1], x - float(i))
    return wp.clamp((top - a.top0) / a.top1, 0.0, float(a.column.shape[0]) - 1.001)


@wp.func
def _profile(t: wp.array2d(dtype=float), a: Air, top: float, z: float) -> float:
    i = int(top)
    x = wp.clamp((z - a.low) / a.rise, 0.0, float(t.shape[1]) - 1.001)
    j = int(x)
    fi, fj = top - float(i), x - float(j)
    return (t[i, j] * (1.0 - fj) + t[i, j + 1] * fj) * (1.0 - fi) + (
        t[i + 1, j] * (1.0 - fj) + t[i + 1, j + 1] * fj) * fi  # fmt: skip


@wp.func
def _lit(s: Scene, z: float, mu: float) -> float:
    """The share of the Sun's disc over the planet's edge, `z` over it, its cosine `mu`."""
    if mu >= 0.0:
        return 1.0
    r = s.radius + z
    x = (r * wp.sqrt(1.0 - mu * mu) - s.radius) / (-r * mu * s.sun_radius)
    return wp.smoothstep(-1.0, 1.0, x)


@wp.func
def sun_through(s: Scene, a: Air, top: float, tau: float, z: float, mu: float) -> wp.vec3:
    """The Sun's light that reaches a height through the air."""
    seen = _lit(s, z, mu)
    if seen <= 0.0:
        return wp.vec3(0.0)
    i = int(top)
    y = wp.clamp((z - a.low) / (2.0 * a.rise), 0.0, float(a.towards.shape[1]) - 1.001)
    n = a.towards.shape[2]
    c = wp.pow(wp.abs(mu), 0.4)
    if mu < 0.0:
        c = -c
    x = wp.clamp((c + 1.0) * 0.5 * float(n - 1), 0.0, float(n) - 1.001)
    j, k = int(y), int(x)
    fi, fj, fk = top - float(i), y - float(j), x - float(k)
    q = wp.vec2(0.0)
    # (of the logarithms: the columns grow exponentially)
    for u in range(2):
        for v in range(2):
            w = wp.where(u == 1, fj, 1.0 - fj) * wp.where(v == 1, fk, 1.0 - fk)
            e = wp.lerp(a.towards[i, j + u, k + v], a.towards[i + 1, j + u, k + v], fi)
            q += e * w
    depth = a.extinct * (tau * wp.exp(q[0])) + a.rayleigh * wp.exp(q[1])
    return wp.vec3(wp.exp(-depth[0]), wp.exp(-depth[1]), wp.exp(-depth[2])) * seen


@wp.func
def scattered(a: Air, tau: float, share: float, mu_s: float, mu_v: float, cphi: float) -> wp.vec3:
    """The source of the light scattered more than once (optics.field), for a Sun of 1."""
    it, js = _at(a.taus, tau), _at(a.suns, mu_s)
    n, m = a.source.shape[1], a.source.shape[3] // a.orders
    il = wp.clamp(wp.sqrt(share) * float(n - 1), 0.0, float(n) - 1.001)
    iv = wp.clamp((wp.asin(wp.clamp(mu_v, -1.0, 1.0)) / PI + 0.5) * float(m - 1), 0.0,
                  float(m) - 1.001)  # fmt: skip
    t0, l0, s0, v0 = int(it), int(il), int(js), int(iv)
    ft, fl, fs, fv = it - float(t0), il - float(l0), js - float(s0), iv - float(v0)
    out = wp.vec3(0.0)
    for i in range(16):
        b0, b1, b2, b3 = i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1
        w = (wp.where(b0 == 1, ft, 1.0 - ft) * wp.where(b1 == 1, fl, 1.0 - fl)
             * wp.where(b2 == 1, fs, 1.0 - fs) * wp.where(b3 == 1, fv, 1.0 - fv))  # fmt: skip
        first = (v0 + b3) * a.orders
        # sum of J_m cos(m phi), by Chebyshev's recurrence
        before, here = float(1.0), float(cphi)
        q = a.source[t0 + b0, l0 + b1, s0 + b2, first]
        for k in range(1, a.orders):
            q += a.source[t0 + b0, l0 + b1, s0 + b2, first + k] * here
            after = 2.0 * cphi * here - before
            before = here
            here = after
        out += q * w
    # (thinner than the first of the table: twice scattered, as the depth)
    return wp.max(out, wp.vec3(0.0)) * wp.min(tau / a.taus[0], 1.0)


@wp.func
def ground_flux(a: Air, tau: float, mu_s: float):
    """(the scattered irradiance on the ground, the share the air gives back of what it sends):
    over pi, for a Sun of 1."""
    it, js = _at(a.taus, tau), _at(a.suns, mu_s)
    i, j = int(it), int(js)
    fi, fj = it - float(i), js - float(j)
    thin = wp.min(tau / a.taus[0], 1.0)
    e = wp.lerp(wp.lerp(a.flux[i, j], a.flux[i, j + 1], fj),
                wp.lerp(a.flux[i + 1, j], a.flux[i + 1, j + 1], fj), fi)  # fmt: skip
    if mu_s <= a.suns[0]:
        e = wp.vec3(0.0)
    return e * thin, wp.lerp(a.back[i], a.back[i + 1], fi) * thin


@wp.func
def _phase(a: Air, c: float) -> wp.vec3:
    x = wp.acos(wp.clamp(c, -1.0, 1.0)) / PI * float(a.phase.shape[0] - 1)
    i = wp.min(int(x), a.phase.shape[0] - 2)
    return wp.lerp(a.phase[i], a.phase[i + 1], x - float(i))


@wp.func
def sent(s: Scene, a: Air, p: wp.vec3, z: float, d: wp.vec3):
    """What `Glow` keeps of the air at `p` (its height `z`), a metre of it against the ray `d`."""
    up = wp.normalize(p)
    lat, lon = moon.latitude(up), moon.longitude(up)
    top = _top(a, lat)
    tau = _wrap(a.dust, lat, lon)
    floor = moon.ground(s, up * s.radius, s.radius, s.levels - 1)
    z = wp.max(z, floor)
    whole = _profile(a.column, a, top, floor)
    share = _profile(a.column, a, top, z) / whole
    air = wp.exp(-z / a.scale) / a.scale
    dust = tau * _profile(a.density, a, top, z)
    x = (z - a.ice_at) / a.ice_deep
    ice = _wrap(a.ice, lat, lon) * wp.exp(-0.5 * x * x) / (2.5066 * a.ice_deep)
    mu_s, mu_d = wp.dot(up, s.sun), wp.dot(up, d)
    c = wp.dot(d, s.sun)
    rest = wp.vec4(ice / air, tau, top, 0.0)
    if mu_s < -0.32:
        return wp.vec4(0.0, 0.0, 0.0, dust / air), rest
    # the light goes along -d and the Sun's along -sun
    flat = wp.sqrt(wp.max((1.0 - mu_s * mu_s) * (1.0 - mu_d * mu_d), 1.0e-9))
    cphi = wp.clamp((c - mu_s * mu_d) / flat, -1.0, 1.0)
    depth = tau * whole
    many = scattered(a, depth, share, mu_s, -mu_d, cphi)
    # the ground's light: what it gets, given back
    sky, back = ground_flux(a, depth, mu_s)
    albedo = _wrap3(a.albedo, lat, lon)
    got = sky + sun_through(s, a, top, tau, floor, mu_s) * wp.max(mu_s, 0.0)
    gives = wp.vec3()
    for k in range(3):
        gives[k] = albedo[k] * got[k] / (1.0 - albedo[k] * back[k])
    n, m = a.ground.shape[1], a.ground.shape[2]
    it = _at(a.taus, depth)
    il = wp.clamp(wp.sqrt(share) * float(n - 1), 0.0, float(n) - 1.001)
    iv = wp.clamp((wp.asin(wp.clamp(-mu_d, -1.0, 1.0)) / PI + 0.5) * float(m - 1), 0.0,
                  float(m) - 1.001)  # fmt: skip
    t0, l0, v0 = int(it), int(il), int(iv)
    from_ground = wp.vec3(0.0)
    for i in range(4):
        b0, b1 = i & 1, i >> 1
        w = (wp.where(b0 == 1, it - float(t0), 1.0 - it + float(t0))
             * wp.where(b1 == 1, il - float(l0), 1.0 - il + float(l0)))  # fmt: skip
        from_ground += w * wp.lerp(a.ground[t0 + b0, l0 + b1, v0],
                                   a.ground[t0 + b0, l0 + b1, v0 + 1], iv - float(v0))
    from_ground = wp.cw_mul(gives, from_ground)
    # (over a sphere the light around a point high over it comes from less than the plane's: the
    # factor is a fit to a Monte Carlo of the sphere, docs/mars.md)
    curve = 1.0 - wp.min((z / 9.0e4) * (z / 9.0e4), 0.8)
    many *= curve
    from_ground *= curve
    # (the ice has the ambient of the dust's light around it; the CO2, the mean of the sky's, by the
    # dust that is over it, and of the ground's: half a turn each)
    around = many + from_ground
    out = wp.vec3()
    for k in range(3):
        out[k] = s.k_sun[k] * (
            dust / air * a.extinct[k] * (many[k] + from_ground[k])
            + ice / air * around[k]
            + a.rayleigh[k] * 0.5 * (share * sky[k] + gives[k])
        )  # fmt: skip
    return wp.vec4(out[0], out[1], out[2], dust / air), rest


@wp.kernel
def glow_k(s: Scene, a: Air, origin: wp.vec3, below: float, rays: wp.array(dtype=wp.vec3),
           light: wp.array(dtype=wp.vec4), air: wp.array(dtype=wp.vec4)):  # fmt: skip
    """`sent` on the heights of a coarse grid of rays: (2, RUNGS, rays), down and up."""
    side, rung, i = wp.tid()
    d = rays[i]
    z = _LOW + _RUNG * float(rung)
    b = wp.dot(origin, d)
    # (r^2 = |origin|^2 + 2 b t + t^2, from the square over the sphere's to keep the metres)
    q = b * b - below + z * (2.0 * s.radius + z)
    if q > 0.0:
        t = wp.where(side == 0, -b - wp.sqrt(q), -b + wp.sqrt(q))
        p = origin + d * t
    else:
        p = origin - d * b  # (over the lowest point of a ray that does not go so low)
    at = (side * _N + rung) * rays.shape[0] + i
    glow, rest = sent(s, a, p, z, d)
    light[at] = glow
    air[at] = rest


@wp.func
def _glow(x: wp.array(dtype=wp.vec4), g: Glow, at: int, fu: float, fv: float,
          fz: float) -> wp.vec4:  # fmt: skip
    """The corners about a place of the grid, from the first's index and the place among them."""
    n = g.rows * g.cols
    return wp.lerp(
        (x[at] * (1.0 - fu) + x[at + 1] * fu) * (1.0 - fv)
        + (x[at + g.cols] * (1.0 - fu) + x[at + g.cols + 1] * fu) * fv,
        (x[at + n] * (1.0 - fu) + x[at + n + 1] * fu) * (1.0 - fv)
        + (x[at + n + g.cols] * (1.0 - fu) + x[at + n + g.cols + 1] * fu) * fv,
        fz)  # fmt: skip


@wp.func
def through(s: Scene, a: Air, g: Glow, o: wp.vec3, below: float, d: wp.vec3, end: float,
            u: float, v: float):  # fmt: skip
    """(the air's light over a ray to `end` (-1: past the planet), what it leaves of the light
    behind). `u`, `v`: the ray's place in the glow's grid."""
    gu = wp.clamp(u, 0.0, float(g.cols) - 1.001)
    gv = wp.clamp(v, 0.0, float(g.rows) - 1.001)
    row, col = int(gv), int(gu)
    fv, fu = gv - float(row), gu - float(col)
    b = wp.dot(o, d)
    c = below - _HIGH * (2.0 * s.radius + _HIGH)
    wide = b * b - c
    light, left = wp.vec3(0.0), wp.vec3(1.0)
    if wide <= 0.0 or (c > 0.0 and b >= 0.0):
        return light, left
    half = wp.sqrt(wide)
    first = wp.max(-b - half, 0.0)
    last = -b + half
    if end >= 0.0:
        last = wp.min(last, end)
    lowest = wp.clamp(-b, first, last)
    # the sunbeam's light, scattered once: the Sun's height changes between two rays of the grid as
    # a square root about their lowest points, so that it goes by the pixel and not in the grid
    c_sun = wp.dot(d, s.sun)
    dusty = wp.cw_mul(wp.cw_mul(a.extinct, a.single), _phase(a, c_sun)) * 0.25
    # the haze of ice takes no light and spreads it evenly but forward (a Henyey-Greenstein of 0.6
    # with a tenth back)
    h = 1.36 - 1.2 * c_sun
    icy = 0.25 * (0.9 * 0.64 / (h * wp.sqrt(h)) + 0.1)
    airy = a.rayleigh * (0.1875 * (1.0 + c_sun * c_sun))
    n = 10
    low = b * b - below  # (minus the square of the closest pass over the sphere's)
    for side in range(2):
        start = wp.where(side == 0, first, lowest)
        long = wp.where(side == 0, lowest - first, last - lowest)
        if long <= 0.0:
            continue
        for i in range(n):
            # shorter steps towards the low end
            x0, x1 = float(i) / float(n), float(i + 1) / float(n)
            xm = 0.5 * (x0 + x1)
            if side == 0:
                y = 1.0 - (1.0 - xm) * (1.0 - xm)
                dt = long * ((1.0 - x0) * (1.0 - x0) - (1.0 - x1) * (1.0 - x1))
            else:
                y = xm * xm
                dt = long * (x1 * x1 - x0 * x0)
            t = start + long * y + b  # from the lowest point
            over = t * t - low  # r^2 - R^2
            z = over / (s.radius + wp.sqrt(s.radius * s.radius + over))
            x = wp.clamp((z - _LOW) / _RUNG, 0.0, float(_N) - 1.001)
            at = (side * _N + int(x)) * g.rows * g.cols + row * g.cols + col
            e = _glow(g.light, g, at, fu, fv, x - float(int(x)))
            q = _glow(g.air, g, at, fu, fv, x - float(int(x)))  # (ice, depth, top)
            mu_s = wp.dot(o + d * (start + long * y), s.sun) / (s.radius + z)
            beam = wp.cw_mul(s.k_sun, sun_through(s, a, q[2], q[1], z, mu_s))
            air = wp.exp(-z / a.scale) / a.scale * dt
            for k in range(3):
                depth = air * (e[3] * a.extinct[k] + q[0] + a.rayleigh[k])
                pass_ = wp.exp(-depth)
                more = e[k] + (e[3] * dusty[k] + q[0] * icy + airy[k]) * beam[k]
                light[k] += left[k] * more * air * (1.0 - pass_) / wp.max(depth, 1.0e-9)
                left[k] *= pass_
    return light, left


@wp.func
def gamma_of(a: Air, f: float) -> float:
    """The ground's sqrt(1 - w) from its factor at (30, 0, 30) deg."""
    x = wp.sqrt(f)
    return wp.clamp(a.fit[0] + x * (a.fit[1] + x * (a.fit[2] + x * a.fit[3])), 0.02, 0.99)


@wp.func
def ground_light(s: Scene, a: Air, o: wp.vec3, d: wp.vec3, t: float, pixel: float) -> wp.vec3:
    p = o + d * t
    up = wp.normalize(p)
    lat, lon = moon.latitude(up), moon.longitude(p)
    fine = moon.level_of(s, t * pixel)
    lev = int(fine)
    q = moon.sample(s, lat, lon, lev)
    if lev + 1 < s.levels:
        q = wp.lerp(q, moon.sample(s, lat, lon, lev + 1), fine - float(lev))
    east = wp.normalize(wp.vec3(-up[1], up[0] + 1.0e-9, 0.0))
    north = wp.cross(up, east)
    n = wp.normalize(up - east * q[1] - north * q[2])
    mu = wp.max(-wp.dot(n, d), 0.02)
    factor = moon.tint(s, lat, lon) * q[3]
    mu_s = wp.dot(up, s.sun)
    if mu_s < a.suns[0]:
        return wp.vec3(0.0)
    top = _top(a, lat)
    tau = _wrap(a.dust, lat, lon)
    depth = tau * _profile(a.column, a, top, q[0])
    got, back = ground_flux(a, depth, mu_s)
    beam = sun_through(s, a, top, tau, q[0], mu_s)
    whole = got + beam * wp.max(mu_s, 0.0)
    around = _wrap3(a.albedo, lat, lon)
    sky = 0.5 * (1.0 + wp.dot(n, up))
    out = wp.vec3()
    for k in range(3):
        # the sky's light: the Sun's scattered, and the ground's given back by the air
        e = got[k] + back[k] * around[k] * whole[k] / (1.0 - around[k] * back[k])
        # (and the ground's around it on a slope)
        e = e * sky + (1.0 - sky) * around[k] * whole[k]
        out[k] = wp.min(factor[k] * a.hemisphere, 0.95) * e
    mu0 = wp.dot(n, s.sun)
    if mu0 > 0.0 and beam[0] > 1.0e-5:
        seen = moon.sunlit(s, up * (s.radius + q[0] + 0.5), lev, s.sun, s.sun_radius)
        if seen > 0.0:
            w = wp.vec3()
            for k in range(3):
                g = gamma_of(a, factor[k])
                w[k] = 1.0 - g * g
            # (over its value at 30 deg by the fit's own: the factor is kept)
            out += wp.cw_mul(moon.hapke_of(s, w, mu0, mu, -wp.dot(d, s.sun)), beam) * seen
    return wp.cw_mul(out, s.k_sun)


@wp.func
def radiance(s: Scene, a: Air, g: Glow, o: wp.vec3, below: float, d: wp.vec3, pixel: float,
             u: float, v: float) -> wp.vec3:  # fmt: skip
    t = moon.reach(s, o, below, d, pixel)
    light, left = through(s, a, g, o, below, d, t, u, v)
    if t >= 0.0:
        return light + wp.cw_mul(ground_light(s, a, o, d, t, pixel), left)
    if s.disc > 0.0 and wp.dot(d, s.sun) > 0.99:
        # the Sun, its rays bent towards the planet by the air they cross
        b = wp.dot(o, d)
        if b < 0.0:
            over = below - b * b
            z = over / (s.radius + wp.sqrt(s.radius * s.radius + over))
            if z < _HIGH:
                down = -wp.normalize(o - d * b)
                d = wp.normalize(d + down * (a.bend * wp.exp(-z / a.scale)))
        return light + wp.cw_mul(moon.heavens(s, o, d, pixel), left)
    return light


@wp.kernel
def view_k(s: Scene, a: Air, g: Glow, view: View, pick: wp.array(dtype=wp.uint8), mode: int,
           out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """moon.kernels.view_k."""
    i = wp.tid()
    if mode == 1 and pick[i] != wp.uint8(0):
        out[i] = wp.vec3(0.0)
        return
    if mode == 2 and pick[i] == wp.uint8(0):
        return
    col = float(i % view.width)
    row = float(i // view.width)
    n = float(view.ss)
    total = wp.vec3(0.0)
    for j in range(view.ss):
        for k in range(view.ss):
            u = col + (float(k) + 0.5) / n
            v = row + (float(j) + 0.5) / n
            d = wp.normalize(view.rays * wp.vec3(u, v, 1.0))
            total += radiance(s, a, g, view.origin, view.below, d, view.pixel, u / g.every,
                              v / g.every)  # fmt: skip
    out[i] = total / (n * n)


@wp.kernel
def rays_k(s: Scene, a: Air, g: Glow, view: View, rays: wp.array(dtype=wp.vec3),
           out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """An image of the rays given, the glow's grid over it."""
    i = wp.tid()
    u = float(i % view.width) / g.every
    v = float(i // view.width) / g.every
    out[i] = radiance(s, a, g, view.origin, view.below, rays[i], view.pixel, u, v)
