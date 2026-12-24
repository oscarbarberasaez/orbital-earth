"""Mars's kernels (NVIDIA Warp): the Moon's (the blocks, the ray to the relief, its shadow) with
an air. What the air gives to a view is made first on a coarse grid of its rays (`glow_k`: at each
height of a ray, on its way down and up, the light its dust and its CO2 send to the camera), and
every ray integrates it over its own path, to its own ground (`through`).

The positions are of the space where the ellipsoid is a sphere (frames.STRETCH)."""

import warp as wp

from ..moon import kernels as moon
from ..moon.kernels import PI, Scene, View

# (its loops as loops: unrolled, it takes a minute to compile and is not faster)
wp.set_module_options({"enable_backward": False, "max_unroll": 1})

RUNGS = 36  # the heights of the glow
_N = wp.constant(int(RUNGS))
GLOW_LOW, GLOW_HIGH = -8.0e3, 97.0e3  # m, the first and the last
_LOW = wp.constant(float(GLOW_LOW))
_HIGH = wp.constant(float(GLOW_HIGH))
_RUNG = wp.constant(float((GLOW_HIGH - GLOW_LOW) / (RUNGS - 1)))


@wp.struct
class Field:  # the light scattered in a layer: optics.solve
    source: wp.array4d(dtype=wp.vec3)  # (taus, levels, suns, views x orders)
    flux: wp.array2d(dtype=wp.vec3)  # (taus, suns)
    ground: wp.array3d(dtype=wp.vec3)  # (taus, levels, views)
    back: wp.array(dtype=wp.vec3)  # (taus)
    up: wp.array2d(dtype=wp.vec3)  # (taus, suns)
    out: wp.array(dtype=wp.vec3)  # (taus)


@wp.struct
class Air:
    column: wp.array2d(dtype=float)  # (tops, heights): optics.profiles
    density: wp.array2d(dtype=float)
    top0: float  # m, the first of the tops, and between them
    top1: float
    low: float  # m, the first of the heights, and between them
    rise: float
    towards: wp.array3d(dtype=wp.vec2)  # (tops, heights / 2, cosines): optics.sunlit_columns
    taus: wp.array(dtype=float)  # the axes of the scattered light, and it
    suns: wp.array(dtype=float)
    dusts: Field
    clouds: Field
    orders: int
    phase: wp.array(dtype=wp.vec4)  # of the angle, even from 0 to 180 deg: the dust, the ice
    spread: wp.array(dtype=wp.vec4)  # the same for light that the clouds have turned before
    single: wp.vec3  # omega / (1 - omega f) of the dust
    extinct: wp.vec3  # its extinction in the channels, scaled, over the map's
    rayleigh: wp.vec3  # the CO2's vertical depth
    scale: float  # m, its scale height
    dust: wp.array2d(dtype=float)  # (lat, lon): the depth at the areoid's pressure
    tops: wp.array(dtype=float)  # m, by latitude: the top of the dust
    ice: wp.array2d(dtype=float)  # (lat, lon): the clouds of water ice, their depth, scaled
    ice_at: wp.array(dtype=wp.vec2)  # m, by latitude: their height and its deviation
    ice_soft: float  # the share of their depth that dims the beam for what is under them
    frost: wp.array2d(dtype=float)  # (lat, lon): the share of the ground under frost
    frosty: wp.vec3  # its factor
    albedo: wp.array2d(dtype=wp.vec3)  # (lat, lon): the ground's, for the light it gives back
    fit: wp.vec4  # the ground's gamma from its factor (`photometry.gamma_fit`)
    hemisphere: float  # the ground's albedo over its factor
    bend: float  # rad: the refraction of a ray that grazes the ground


@wp.struct
class Glow:
    # (2, RUNGS, rows, cols), over the CO2's density: the light sent but the sunbeam's own, and the
    # dust; the ice, the dust's depth over the areoid, its top, and the ice towards the Sun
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
def cloud(a: wp.array2d(dtype=float), p: wp.vec3) -> float:
    """The map of the clouds under a place, by quadratic splines: its texels, of 7 km, are not
    seen from an orbit."""
    h, w = a.shape[0], a.shape[1]
    up = wp.normalize(p)
    y = wp.clamp((0.5 - moon.latitude(up) / PI) * float(h) - 0.5, 0.0, float(h) - 1.0)
    x = moon.longitude(up) / (2.0 * PI) * float(w) - 0.5
    i, j = int(wp.floor(y + 0.5)), int(wp.floor(x + 0.5))
    fy, fx = y - float(i), x - float(j)
    out = float(0.0)
    for m in range(-1, 2):
        wy = wp.where(m == 0, 0.75 - fy * fy, 0.5 * (0.5 + float(m) * fy) * (0.5 + float(m) * fy))
        k = wp.clamp(i + m, 0, h - 1)
        for n in range(-1, 2):
            wx = wp.where(n == 0, 0.75 - fx * fx,
                          0.5 * (0.5 + float(n) * fx) * (0.5 + float(n) * fx))  # fmt: skip
            out += wy * wx * a[k, (j + n + w) % w]
    return out


@wp.func
def cloud_height(a: Air, lat: float, floor: float) -> wp.vec2:
    x = wp.clamp((lat / PI + 0.5) * float(a.ice_at.shape[0] - 1), 0.0,
                 float(a.ice_at.shape[0]) - 1.001)  # fmt: skip
    i = int(x)
    q = wp.lerp(a.ice_at[i], a.ice_at[i + 1], x - float(i))
    # (over the volcanoes the clouds are over their tops)
    return wp.vec2(wp.max(q[0], floor + 1.3 * q[1]), q[1])


@wp.func
def over(at: wp.vec2, z: float) -> float:
    """The share of a layer (its height and its deviation) that is over a height."""
    return 1.0 / (1.0 + wp.exp(1.702 * (z - at[0]) / at[1]))


@wp.func
def _graze(u: float, mu: float, thin: float) -> float:
    """The cosine that gives the depth of what is left of a layer to a ray that rises with the
    cosine `mu`, over a sphere: its middle is `u` deviations higher, and the deviation is `thin` of
    the radius. (A fit to the integral, within a tenth or so: docs/mars.md)"""
    bent = 0.45 + 1.1 * wp.log(1.0 + wp.exp(wp.min((u - 0.6) / 0.55, 40.0)))
    return wp.sqrt(mu * mu + thin * bent)


@wp.func
def clouds_to_sun(s: Scene, a: Air, p: wp.vec3, z: float, mu: float, at: wp.vec2) -> wp.vec4:
    """(the depth, scaled, of the clouds where a ray from `p` to the Sun leaves them, the cosine it
    does it with, the depth of all it crosses, the part of it that is not the first two's). Under
    them they are those of another place: their shadow's. With the Sun under the horizon the ray
    goes first down to its lowest point, and it can cross them twice."""
    r, far = s.radius + z, s.radius + at[0]
    thin = at[1] / s.radius
    u = (at[0] - z) / at[1]
    # (the cosine at their middle; the difference of the squares, by its factors)
    cos = wp.sqrt(wp.max(
        mu * mu + (1.0 - mu * mu) * (at[0] - z) * (r + far) / (far * far), 0.0))  # fmt: skip
    ahead = wp.where(mu >= 0.0 and u <= 0.0, 0.0, far * cos - r * mu)
    tau = cloud(a.ice, p + s.sun * ahead)
    share = over(at, z)
    if mu >= 0.0:
        c = _graze(u, mu, thin)
        return wp.vec4(tau, c, tau * share / c, 0.0)
    near = cloud(a.ice, p + s.sun * wp.max(-far * cos - r * mu, 0.0))
    low = z - 0.5 * r * mu * mu
    c = _graze((at[0] - low) / at[1], 0.0, thin)
    half = over(at, low) / c
    whole = tau * half + near * wp.max(half - share / _graze(u, mu, thin), 0.0)
    return wp.vec4(tau, c, whole, wp.max(whole - tau * share / c, 0.0))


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
def scattered(
    a: Air, f: Field, tau: float, share: float, mu_s: float, mu_v: float, cphi: float
) -> wp.vec3:
    """The source of the light scattered more than once (optics.field), for a Sun of 1."""
    it, js = _at(a.taus, tau), _at(a.suns, mu_s)
    n, m = f.source.shape[1], f.source.shape[3] // a.orders
    il = wp.clamp(wp.sqrt(wp.max(share, 0.0)) * float(n - 1), 0.0, float(n) - 1.001)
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
        q = f.source[t0 + b0, l0 + b1, s0 + b2, first]
        for k in range(1, a.orders):
            q += f.source[t0 + b0, l0 + b1, s0 + b2, first + k] * here
            after = 2.0 * cphi * here - before
            before = here
            here = after
        out += q * w
    # (thinner than the first of the table: twice scattered, as the depth)
    return wp.max(out, wp.vec3(0.0)) * wp.min(tau / a.taus[0], 1.0)


@wp.func
def ground_flux(a: Air, f: Field, tau: float, mu_s: float):
    """(the scattered irradiance under a layer, the share it gives back of an even light from
    there, the one it lets out, the scattered light that leaves its top): over pi, a Sun of 1."""
    it, js = _at(a.taus, tau), _at(a.suns, mu_s)
    i, j = int(it), int(js)
    fi, fj = it - float(i), js - float(j)
    thin = wp.min(tau / a.taus[0], 1.0)
    e = wp.lerp(wp.lerp(f.flux[i, j], f.flux[i, j + 1], fj),
                wp.lerp(f.flux[i + 1, j], f.flux[i + 1, j + 1], fj), fi)  # fmt: skip
    up = wp.lerp(wp.lerp(f.up[i, j], f.up[i, j + 1], fj),
                 wp.lerp(f.up[i + 1, j], f.up[i + 1, j + 1], fj), fi)  # fmt: skip
    if mu_s <= a.suns[0]:
        e = wp.vec3(0.0)
        up = wp.vec3(0.0)
    out = wp.lerp(wp.vec3(1.0), wp.lerp(f.out[i], f.out[i + 1], fi), thin)
    return e * thin, wp.lerp(f.back[i], f.back[i + 1], fi) * thin, out, up * thin


@wp.func
def even_light(a: Air, f: Field, depth: float, share: float, mu_v: float) -> wp.vec3:
    """The source, at `share` of the dust's column from its top, of the light an even ground of
    radiance 1 sends into it (optics.field)."""
    n, m = f.ground.shape[1], f.ground.shape[2]
    it = _at(a.taus, depth)
    il = wp.clamp(wp.sqrt(wp.max(share, 0.0)) * float(n - 1), 0.0, float(n) - 1.001)
    iv = wp.clamp((wp.asin(wp.clamp(mu_v, -1.0, 1.0)) / PI + 0.5) * float(m - 1), 0.0,
                  float(m) - 1.001)  # fmt: skip
    t0, l0, v0 = int(it), int(il), int(iv)
    out = wp.vec3(0.0)
    for i in range(4):
        b0, b1 = i & 1, i >> 1
        w = (wp.where(b0 == 1, it - float(t0), 1.0 - it + float(t0))
             * wp.where(b1 == 1, il - float(l0), 1.0 - il + float(l0)))  # fmt: skip
        out += w * wp.lerp(f.ground[t0 + b0, l0 + b1, v0], f.ground[t0 + b0, l0 + b1, v0 + 1],
                           iv - float(v0))  # fmt: skip
    return out


@wp.func
def _phase(p: wp.array(dtype=wp.vec4), c: float) -> wp.vec4:
    x = wp.acos(wp.clamp(c, -1.0, 1.0)) / PI * float(p.shape[0] - 1)
    i = wp.min(int(x), p.shape[0] - 2)
    return wp.lerp(p[i], p[i + 1], x - float(i))


@wp.func
def sent(s: Scene, a: Air, p: wp.vec3, z: float, d: wp.vec3):
    """What `Glow` keeps of the air at `p` (its height `z`), a metre of it against the ray `d`: but
    for the clouds' own light, apart, that is not dimmed yet by what is before it."""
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
    mu_s, mu_d = wp.dot(up, s.sun), wp.dot(up, d)
    at = cloud_height(a, lat, floor)
    x = (z - at[0]) / at[1]
    here = cloud(a.ice, up)
    ice = here * wp.exp(-0.5 * x * x) / (2.5066 * at[1])
    sunny = clouds_to_sun(s, a, p, z, mu_s, at)
    above = over(at, z)
    slant = sunny[2]
    # (what the clouds of other places take: with the Sun under the horizon)
    past = wp.exp(-a.ice_soft * sunny[3])
    c = wp.dot(d, s.sun)
    rest = wp.vec4(ice / air, tau, top, slant)
    if mu_s < -0.32:
        return wp.vec4(0.0, 0.0, 0.0, dust / air), wp.vec3(0.0), rest
    # the light goes along -d and the Sun's along -sun
    flat = wp.sqrt(wp.max((1.0 - mu_s * mu_s) * (1.0 - mu_d * mu_d), 1.0e-9))
    cphi = wp.clamp((c - mu_s * mu_d) / flat, -1.0, 1.0)
    depth = tau * whole
    # under the clouds: the beam they leave, and what they spread, as an even light
    icy, lid, _open, _up = ground_flux(a, a.clouds, sunny[0], sunny[1])
    # (the cloud's whole light but what is left to the beam)
    left = wp.exp(-a.ice_soft * sunny[0] / sunny[1])
    icy -= wp.vec3(sunny[1] * (left - wp.exp(-sunny[0] / sunny[1])))
    spread = wp.cw_mul(sun_through(s, a, top, tau, at[0], mu_s), wp.max(icy, wp.vec3(0.0)))
    spread *= past
    many = (scattered(a, a.dusts, depth, share, mu_s, -mu_d, cphi) * (1.0 + above * (left - 1.0))
            + wp.cw_mul(even_light(a, a.dusts, depth, 1.0 - share, mu_d), spread) * above)
    # the ground's light: what it gets, given back
    sky, back, out_g, up_g = ground_flux(a, a.dusts, depth, mu_s)
    albedo = _wrap3(a.albedo, lat, lon)
    got = (sky + sun_through(s, a, top, tau, floor, mu_s) * wp.max(mu_s, 0.0)) * left
    got += wp.cw_mul(out_g, spread)
    # (and the clouds give back a share of what comes to them from under)
    gives = wp.vec3()
    for k in range(3):
        # (the light that comes to them: the ground's and the dust's)
        up_g[k] = up_g[k] * left + back[k] * spread[k]
        gives[k] = (albedo[k] * (got[k] + lid[k] * up_g[k])
                    / (1.0 - albedo[k] * wp.min(back[k] + lid[k] * out_g[k] * out_g[k], 1.0)))
        up_g[k] += gives[k] * out_g[k]
    from_ground = wp.cw_mul(gives, even_light(a, a.dusts, depth, share, -mu_d))
    # (over a sphere the light around a point high over it comes from less than the plane's: the
    # factor is a fit to a Monte Carlo of the sphere, docs/mars.md)
    curve = 1.0 - wp.min((z / 9.0e4) * (z / 9.0e4), 0.8)
    many *= curve
    from_ground *= curve
    # the clouds: the Sun's light scattered in them more than once, and what comes from under them
    around = wp.vec3(0.0)
    if here > 1.0e-4:
        around = (wp.cw_mul(scattered(a, a.clouds, sunny[0], above, sunny[1], -mu_d, cphi),
                            sun_through(s, a, top, tau, z, mu_s) * past)
                  + wp.cw_mul(even_light(a, a.clouds, here, above, -mu_d), up_g) * curve)
        # (`through` lets the light from under them pass as the beam: that share is not theirs. A
        # ray that does not go down to the ground has less of it behind)
        if mu_d < 0.0:
            seen = wp.min(-mu_d / wp.sqrt(2.0 * wp.max(z - floor, 1.0) / s.radius), 1.0)
            around -= up_g * ((1.0 - a.ice_soft) * curve * seen
                              * wp.exp(-a.ice_soft * here * (1.0 - above) / wp.max(-mu_d, 0.06)))
        around = wp.cw_mul(wp.max(around, wp.vec3(0.0)), s.k_sun) * (ice / air)
    from_ground *= 1.0 - (1.0 - above) * lid[0]
    # (the CO2 has the mean of the sky's, by the dust that is over it, and of the ground's: half a
    # turn each)
    out = wp.vec3()
    for k in range(3):
        out[k] = s.k_sun[k] * (
            dust / air * a.extinct[k] * (many[k] + from_ground[k])
            + a.rayleigh[k] * 0.5 * (share * sky[k] + gives[k])
        )  # fmt: skip
    return wp.vec4(out[0], out[1], out[2], dust / air), around, rest


@wp.kernel
def glow_k(s: Scene, a: Air, view: View, g: Glow, given: wp.array(dtype=wp.vec3)):
    """`sent` on the heights of a coarse grid of rays: (2, RUNGS, rays), down and up. The clouds'
    own is dimmed by their whole depth before it, that `through` takes but a part of."""
    i = wp.tid()
    rays, origin, below = g.rows * g.cols, view.origin, view.below
    d = wp.vec3(0.0)
    if given.shape[0] > 0:  # (an environment's)
        d = given[i]
    else:
        d = wp.normalize(
            view.rays * wp.vec3(float(i % g.cols) * g.every, float(i // g.cols) * g.every, 1.0))
    b = wp.dot(origin, d)
    depth, last, before = float(0.0), float(0.0), float(0.0)
    for k in range(2 * _N):
        side = k // _N
        rung = wp.where(side == 0, _N - 1 - k, k - _N)
        z = _LOW + _RUNG * float(rung)
        # (r^2 = |origin|^2 + 2 b t + t^2, from the square over the sphere's to keep the metres; and
        # the lowest point of a ray that does not go so low)
        half = wp.sqrt(wp.max(b * b - below + z * (2.0 * s.radius + z), 0.0))
        t = wp.where(side == 0, -b - half, -b + half)
        glow, clouds, rest = sent(s, a, origin + d * t, z, d)
        ice = rest[0] * wp.exp(-z / a.scale) / a.scale
        if k > 0:
            depth += 0.5 * (ice + before) * (t - last)
        last, before = t, ice
        clouds *= wp.exp(-(1.0 - a.ice_soft) * depth)
        at = (side * _N + rung) * rays + i
        g.light[at] = glow + wp.vec4(clouds[0], clouds[1], clouds[2], 0.0)
        g.air[at] = rest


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
    veil = float(1.0)  # what the clouds take of their own light over that of `left`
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
    each = wp.cw_mul(a.extinct, a.single) * 0.25
    own, past = _phase(a.phase, c_sun), _phase(a.spread, c_sun)
    dusty = wp.cw_mul(each, wp.vec3(own[0], own[1], own[2]))
    hazy = wp.cw_mul(each, wp.vec3(past[0], past[1], past[2]))
    icy = 0.25 * own[3]  # (the ice takes no light)
    airy = a.rayleigh * (0.1875 * (1.0 + c_sun * c_sun))
    n = 10
    low = b * b - below  # (minus the square of the closest pass over the sphere's)
    for side in range(2):
        long = wp.where(side == 0, lowest - first, last - lowest)
        if long <= 0.0:
            continue
        # shorter steps towards the low end, the more the steeper the ray gets there
        even = 0.8 * long / (long + 2.0 * wp.abs(lowest + b))
        for i in range(n):
            # (x: from the low end)
            x = (wp.where(side == 0, float(n - 1 - i), float(i)) + 0.5) / float(n)
            y = x * (even + (1.0 - even) * x)
            dt = long * (even + 2.0 * (1.0 - even) * x) / float(n)
            far = wp.where(side == 0, lowest - long * y, lowest + long * y)
            t = far + b  # from the lowest point
            over = t * t - low  # r^2 - R^2
            z = over / (s.radius + wp.sqrt(s.radius * s.radius + over))
            x = wp.clamp((z - _LOW) / _RUNG, 0.0, float(_N) - 1.001)
            at = (side * _N + int(x)) * g.rows * g.cols + row * g.cols + col
            e = _glow(g.light, g, at, fu, fv, x - float(int(x)))
            q = _glow(g.air, g, at, fu, fv, x - float(int(x)))  # (ice, depth, top, slant)
            mu_s = wp.dot(o + d * far, s.sun) / (s.radius + z)
            beam = wp.cw_mul(s.k_sun, sun_through(s, a, q[2], q[1], z, mu_s))
            shade, soft = wp.exp(-q[3]), wp.exp(-q[3] * a.ice_soft)
            air = wp.exp(-z / a.scale) / a.scale * dt
            # (half of the step's own is before its middle)
            half_veil = wp.exp(-0.5 * (1.0 - a.ice_soft) * air * q[0])
            shade *= veil * half_veil
            veil *= half_veil * half_veil
            for k in range(3):
                depth = air * (e[3] * a.extinct[k] + q[0] * a.ice_soft + a.rayleigh[k])
                pass_ = wp.exp(-depth)
                # (the dust's peak ahead is for the light that no cloud has turned)
                more = e[k] + beam[k] * (
                    e[3] * (dusty[k] * shade + hazy[k] * (soft - shade))
                    + airy[k] * soft + q[0] * icy * shade)  # fmt: skip
                light[k] += left[k] * more * air * (1.0 - pass_) / wp.max(depth, 1.0e-9)
                left[k] *= pass_
    return light, left


@wp.func
def gamma_of(a: Air, f: float) -> float:
    """The ground's sqrt(1 - w) from its factor at (30, 0, 30) deg."""
    x = wp.sqrt(f)
    return wp.clamp(a.fit[0] + x * (a.fit[1] + x * (a.fit[2] + x * a.fit[3])), 0.02, 0.99)


@wp.func
def ground_light(s: Scene, a: Air, o: wp.vec3, d: wp.vec3, t: float, pixel: float,
                 seen: float) -> wp.vec3:  # fmt: skip
    """The light of the ground a ray meets at `t`; `seen`: the share of the Sun over the relief."""
    p = o + d * t
    up, lat, lon, q, n, _lev = moon.met(s, o, d, t, pixel)
    mu = wp.max(-wp.dot(n, d), 0.02)
    # (the frost is even: the ground's own marks are under it)
    cover = _wrap(a.frost, lat, lon)
    factor = moon.tint(s, lat, lon) * (q[3] * (1.0 - cover)) + a.frosty * cover
    mu_s = wp.dot(up, s.sun)
    if mu_s < a.suns[0]:
        return wp.vec3(0.0)
    top = _top(a, lat)
    tau = _wrap(a.dust, lat, lon)
    depth = tau * _profile(a.column, a, top, q[0])
    got, back, out_g, up_g = ground_flux(a, a.dusts, depth, mu_s)
    beam = sun_through(s, a, top, tau, q[0], mu_s)
    # the clouds' shadow: the beam they leave, and what they spread
    at = cloud_height(a, lat, q[0])
    sunny = clouds_to_sun(s, a, p, q[0], mu_s, at)
    icy, lid, _open, _up = ground_flux(a, a.clouds, sunny[0], sunny[1])
    # (the cloud's whole light but what is left to the beam)
    left = wp.exp(-a.ice_soft * sunny[0] / sunny[1])
    icy -= wp.vec3(sunny[1] * (left - wp.exp(-sunny[0] / sunny[1])))
    spread = wp.cw_mul(sun_through(s, a, top, tau, at[0], mu_s), wp.max(icy, wp.vec3(0.0)))
    beam = beam * left
    got = got * left + wp.cw_mul(out_g, spread) + wp.cw_mul(
        up_g * left + wp.cw_mul(back, spread), lid)  # fmt: skip
    whole = got + beam * wp.max(mu_s, 0.0)
    around = _wrap3(a.albedo, lat, lon)
    sky = 0.5 * (1.0 + wp.dot(n, up))
    out = wp.vec3()
    for k in range(3):
        # the sky's light: the Sun's scattered, and the ground's given back by the air
        up_down = wp.min(back[k] + lid[k] * out_g[k] * out_g[k], 1.0)
        e = got[k] + up_down * around[k] * whole[k] / (1.0 - around[k] * up_down)
        # (and the ground's around it on a slope)
        e = e * sky + (1.0 - sky) * around[k] * whole[k]
        out[k] = wp.min(factor[k] * a.hemisphere, 0.95) * e
    if seen > 0.0:
        dirt = s.hapke
        for k in range(3):
            g = gamma_of(a, factor[k])
            dirt.w[k] = 1.0 - g * g
        # (over its value at 30 deg by the fit's own: the factor is kept)
        refl = moon.hapke_of(s, dirt, wp.dot(n, s.sun), mu, -wp.dot(d, s.sun))
        out += wp.cw_mul(refl, beam) * seen
    return wp.cw_mul(out, s.k_sun)


@wp.func
def behind(s: Scene, a: Air, o: wp.vec3, below: float, d: wp.vec3, pixel: float) -> wp.vec3:
    """What a ray that misses the planet sees behind the air: the Sun."""
    if s.disc > 0.0 and wp.dot(d, s.sun) > 0.99:
        # the Sun, its rays bent towards the planet by the air they cross
        b = wp.dot(o, d)
        if b < 0.0:
            over = below - b * b
            z = over / (s.radius + wp.sqrt(s.radius * s.radius + over))
            if z < _HIGH:
                down = -wp.normalize(o - d * b)
                d = wp.normalize(d + down * (a.bend * wp.exp(-z / a.scale)))
        return moon.heavens(s, o, d, pixel)
    return wp.vec3(0.0)


@wp.func
def radiance(s: Scene, a: Air, g: Glow, o: wp.vec3, below: float, d: wp.vec3, pixel: float,
             u: float, v: float) -> wp.vec3:  # fmt: skip
    t = moon.reach(s, o, below, d, pixel)
    light, left = through(s, a, g, o, below, d, t, u, v)
    if t >= 0.0:
        seen = moon.seen_from(s, o, d, t, pixel)[0]
        return light + wp.cw_mul(ground_light(s, a, o, d, t, pixel, seen), left)
    return light + wp.cw_mul(behind(s, a, o, below, d, pixel), left)


@wp.kernel
def view_k(s: Scene, a: Air, g: Glow, view: View, pick: wp.array(dtype=wp.uint8), mode: int,
           first: int, met: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """moon.kernels.view_k. The air changes little in a pixel: it is integrated once over the mean
    of the rays that meet the ground and once over that of those that do not."""
    at = wp.tid()
    i = moon.pixel_of(first + at, view.width, view.height)
    if mode == 1 and pick[i] != wp.uint8(0):
        out[i] = wp.vec3(0.0)
        return
    if mode == 2 and pick[i] == wp.uint8(0):
        return
    col = float(i % view.width)
    row = float(i // view.width)
    n = float(view.ss)
    ground, sky = wp.vec3(0.0), wp.vec3(0.0)
    to_ground, to_sky = wp.vec3(0.0), wp.vec3(0.0)  # the sums of (u, v, the distance)
    hits, misses = float(0.0), float(0.0)
    for j in range(view.ss):
        for k in range(view.ss):
            u = col + (float(k) + 0.5) / n
            v = row + (float(j) + 0.5) / n
            d = wp.normalize(view.rays * wp.vec3(u, v, 1.0))
            hit = met[(at * view.ss + j) * view.ss + k]
            t = hit[0]
            if t >= 0.0:
                ground += ground_light(s, a, view.origin, d, t, view.pixel, hit[1])
                to_ground += wp.vec3(u, v, t)
                hits += 1.0
            else:
                sky += behind(s, a, view.origin, view.below, d, view.pixel)
                to_sky += wp.vec3(u, v, -1.0)
                misses += 1.0
    total = wp.vec3(0.0)
    for side in range(2):
        rays = wp.where(side == 0, hits, misses)
        if rays > 0.0:
            mean = wp.where(side == 0, to_ground, to_sky) / rays
            d = wp.normalize(view.rays * wp.vec3(mean[0], mean[1], 1.0))
            light, left = through(s, a, g, view.origin, view.below, d, mean[2],
                                  mean[0] / g.every, mean[1] / g.every)  # fmt: skip
            total += light * rays + wp.cw_mul(wp.where(side == 0, ground, sky), left)
    out[i] = total / (n * n)


@wp.kernel
def rays_k(s: Scene, a: Air, g: Glow, view: View, rays: wp.array(dtype=wp.vec3),
           out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """An image of the rays given, the glow's grid over it."""
    i = wp.tid()
    u = float(i % view.width) / g.every
    v = float(i // view.width) / g.every
    out[i] = radiance(s, a, g, view.origin, view.below, rays[i], view.pixel, u, v)
