"""Mars's kernels (NVIDIA Warp): the Moon's (the blocks, the ray to the relief, its shadow) with
an air. What the air gives to a view is made first on a coarse grid of its rays (`glow_k`: at each
height of a ray, on its way down and up, the light its dust and its CO2 send to the camera), and
every ray integrates it over its own path, to its own ground (`through`).

The positions are of the space where the ellipsoid is a sphere (frames.STRETCH)."""

import warp as wp

from ..moon import kernels as moon
from ..moon.kernels import PI, Scene, View
from . import optics

# (its loops as loops: unrolled, it takes a minute to compile and is not faster)
wp.set_module_options({"enable_backward": False, "max_unroll": 1})

RUNGS = 36  # the heights of the glow
_N = wp.constant(int(RUNGS))
GLOW_LOW, GLOW_HIGH = -8.0e3, 97.0e3  # m, the first and the last
_LOW = wp.constant(float(GLOW_LOW))
_HIGH = wp.constant(float(GLOW_HIGH))
_RUNG = wp.constant(float((GLOW_HIGH - GLOW_LOW) / (RUNGS - 1)))
THIN = wp.constant(float(optics.THIN))
DARK = wp.constant(-27.6)  # the logarithm of no light
LAYER_LOW = wp.constant(float(optics.LAYER_LOW))
LAYER_STEP = wp.constant(float(optics.LAYER_STEP))


@wp.struct
class Field:  # the light scattered more than once: optics.field, its axes and its tables
    tops: wp.array(dtype=float)
    dusts: wp.array(dtype=float)  # (as logarithms)
    ices: wp.array(dtype=float)  # (and these, `THIN` more)
    heights: wp.array(dtype=float)
    levels: wp.array(dtype=float)
    suns: wp.array(dtype=float)
    away: int
    round: int
    # (slots, levels, suns, (away x round) x (dust, ice)), as logarithms
    source: wp.array4d(dtype=wp.vec3h)
    ground: wp.array4d(dtype=wp.vec3)  # (slots, levels, away, (dust, ice))
    flux: wp.array2d(dtype=wp.vec3)  # (slots, suns)
    back: wp.array(dtype=wp.vec3)  # (slots)
    # (slots, levels, suns, 2 x 2): what the source is more for the first and the last of the
    # clouds' deviations, in all directions and towards the Sun; and the three
    deep: wp.array4d(dtype=wp.vec3)
    deeps: wp.vec3


@wp.struct
class Air:
    column: wp.array2d(dtype=float)  # (tops, heights): optics.profiles
    density: wp.array2d(dtype=float)
    thin: wp.array2d(dtype=float)  # what of it is the haze's
    finer: wp.array(dtype=wp.vec4)  # `optics.finer`: its light over the dust's, of the angle
    top0: float  # m, the first of the tops, and between them
    top1: float
    low: float  # m, the first of the heights, and between them
    rise: float
    towards: wp.array3d(dtype=wp.vec2)  # (tops, heights / 2, cosines): optics.sunlit_columns
    many: Field
    phase: wp.array(dtype=wp.vec4)  # of the angle, even from 0 to 180 deg: the dust, the ice
    widened: wp.array2d(dtype=wp.vec4)  # (widths, away): optics.widened, and its last width
    widest: float
    peak: wp.vec4  # the depth of the turns in the forward peak over the scaled one: dust, ice
    single: wp.vec3  # omega / (1 - omega f) of the dust
    extinct: wp.vec3  # its extinction in the channels, scaled, over the map's
    storm: wp.vec3  # what a storm's adds to `single`, over it, and by its depth (`optics.omega`)
    calm: float
    rough: float
    rayleigh: wp.vec3  # the CO2's vertical depth
    scale: float  # m, its scale height
    dust: wp.array2d(dtype=float)  # (lat, lon): the depth at the areoid's pressure
    tops: wp.array(dtype=float)  # m, by latitude: the top of the dust
    ice: wp.array2d(dtype=float)  # (lat, lon): the clouds of water ice, their depth, scaled
    layer: wp.array2d(dtype=float)  # optics.layer
    ice_at: wp.array(dtype=wp.vec2)  # m, by latitude: their height and its deviation
    frost: wp.array2d(dtype=wp.vec4)  # (lat, lon): the share under frost, and its factor by it
    albedo: wp.array2d(dtype=wp.vec3)  # (lat, lon): the ground's, for the light it gives back
    fit: wp.vec4  # the ground's gamma from its factor (`photometry.gamma_fit`)
    hemisphere: float  # the ground's albedo over its factor
    bend: float  # rad: the refraction of a ray that grazes the ground


@wp.struct
class Glow:
    # (2, RUNGS, rows, cols): the light sent but the sunbeam's own (as a logarithm: it falls as an
    # exponential), and the dust, over the CO2's density; the clouds' depth there and where
    # the Sun's rays come in, their height and its deviation; the dust's depth over the areoid and
    # its top
    light: wp.array(dtype=wp.vec4)
    air: wp.array(dtype=wp.vec4)
    dust: wp.array(dtype=wp.vec2)
    wide: wp.array(dtype=wp.vec4)  # `Air.widened`'s for the ray and the Sun's
    rows: int
    cols: int
    every: float  # pixels between its rays
    corners: int  # 8, about a place: not a constant, so that no compiler unrolls their loop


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
def _wrap4(a: wp.array2d(dtype=wp.vec4), lat: float, lon: float) -> wp.vec4:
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
def over(a: Air, u: float, mu: float, thin: float) -> float:
    """What a ray that rises with the cosine `mu` crosses of a layer of depth 1, whose middle is `u`
    deviations over its start (optics.layer): `thin`, the deviation over the radius."""
    flat = wp.sqrt(mu * mu + thin)
    x = wp.clamp(mu / (mu + wp.sqrt(thin)), 0.0, 0.9999) * float(a.layer.shape[1] - 1)
    y = wp.clamp((u - LAYER_LOW) / LAYER_STEP, 0.0, float(a.layer.shape[0]) - 1.001)
    i, j = int(y), int(x)
    return wp.exp(wp.lerp(wp.lerp(a.layer[i, j], a.layer[i, j + 1], x - float(j)),
                          wp.lerp(a.layer[i + 1, j], a.layer[i + 1, j + 1], x - float(j)),
                          y - float(i))) / flat  # fmt: skip


@wp.func
def crossed(a: Air, radius: float, z: float, mu: float, at: wp.vec2, near: float,
            far: float) -> float:  # fmt: skip
    """The depth of the clouds (about `at`, a height and a deviation) that a ray to the Sun crosses
    from the height `z`: of those it leaves them by, `far`, and, with the Sun under the horizon and
    the ray first down to its lowest point, of those it meets before, `near`."""
    thin = at[1] / radius
    share = over(a, (at[0] - z) / at[1], wp.abs(mu), thin)
    if mu >= 0.0:
        return far * share
    low = z - 0.5 * (radius + z) * mu * mu
    half = over(a, (at[0] - low) / at[1], 0.0, thin)
    return far * half + near * wp.max(half - share, 0.0)


@wp.func
def cloud_to_sun(s: Scene, a: Air, p: wp.vec3, z: float, mu: float, at: wp.vec2) -> float:
    """The depth, scaled, of the clouds where a ray from `p` to the Sun leaves them: under them it
    is of another place, their shadow's."""
    r, far = s.radius + z, s.radius + at[0]
    # (the cosine at their middle; the difference of the squares, by its factors)
    cos = wp.sqrt(wp.max(
        mu * mu + (1.0 - mu * mu) * (at[0] - z) * (r + far) / (far * far), 0.0))  # fmt: skip
    ahead = wp.where(mu >= 0.0 and at[0] <= z, 0.0, far * cos - r * mu)
    return cloud(a.ice, p + s.sun * ahead)


@wp.func
def layer_at(at: wp.vec2, z: float) -> float:
    """The density (1/m) of a layer of depth 1."""
    x = (z - at[0]) / at[1]
    return wp.exp(-0.5 * x * x) / (2.5066 * at[1])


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
def sun_depth(a: Air, top: float, tau: float, z: float, mu: float) -> wp.vec3:
    """The depth, scaled, of the air towards the Sun."""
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
    return a.extinct * (tau * wp.exp(q[0])) + a.rayleigh * wp.exp(q[1])


@wp.func
def sun_through(s: Scene, a: Air, top: float, tau: float, z: float, mu: float) -> wp.vec3:
    """The Sun's light that reaches a height through the air."""
    seen = _lit(s, z, mu)
    if seen <= 0.0:
        return wp.vec3(0.0)
    depth = sun_depth(a, top, tau, z, mu)
    return wp.vec3(wp.exp(-depth[0]), wp.exp(-depth[1]), wp.exp(-depth[2])) * seen


Slots = wp.types.vector(length=5, dtype=wp.int32)
Shares = wp.types.vector(length=5, dtype=wp.float32)


@wp.func
def slots(f: Field, top: float, dust: float, ice: float, height: float):
    """(the solutions about a column of air, their shares, their clouds' height (0: none), what is
    left of a light that the first of `dusts` gives too much of): its dust's top (m over the ground)
    and depth, its cloud's depth, scaled, and its height. By the simplex: 5 and not 16."""
    x = wp.vec4(_at(f.tops, top), _at(f.dusts, wp.log(wp.max(dust, 1.0e-4))),
                _at(f.ices, wp.log(ice + THIN)), _at(f.heights, height))  # fmt: skip
    at = wp.vec4i(int(x[0]), int(x[1]), int(x[2]), int(x[3]))
    for k in range(4):
        x[k] -= float(at[k])
    nh, ni, nd = f.heights.shape[0], f.ices.shape[0], f.dusts.shape[0]
    out, share, clouds = Slots(), Shares(), Shares()
    before = float(1.0)
    for n in range(5):
        # the next axis to step on: the one with the most left
        k = int(0)
        for j in range(1, 4):
            if x[j] > x[k]:
                k = j
        now = wp.where(n < 4, wp.max(x[k], 0.0), 0.0)
        cloud_ = wp.where(at[2] == 0, 0, 1 + (at[2] - 1) * nh + at[3])
        out[n] = (at[0] * nd + at[1]) * (1 + (ni - 1) * nh) + cloud_
        share[n] = before - now
        clouds[n] = wp.where(at[2] == 0, 0.0, f.heights[at[3]])
        before = now
        if now > 0.0:  # (else what is left has no share, and may not be in the tables)
            at[k] += 1
        x[k] = -1.0
    return out, share, clouds, wp.min(dust / wp.exp(f.dusts[0]), 1.0)


@wp.func
def moved(z: float, height: float, other: float) -> float:
    """The height that is to a cloud at `other` (0: none) as `z` is to one at `height`."""
    return wp.where(other > 0.0, z + (other - height) * wp.min(z / height, 1.0), z)


@wp.func
def _thicker(f: Field, deep: float) -> wp.vec2:
    """The shares of the two of `Field.deep` for a cloud's deviation: a parabola by its logarithm
    through the three."""
    a, c = wp.log(f.deeps[0] / f.deeps[1]), wp.log(f.deeps[2] / f.deeps[1])
    x = wp.clamp(wp.log(deep / f.deeps[1]), a, c)
    return wp.vec2(x * (x - c) / (a * (a - c)), x * (x - a) / (c * (c - a)))


@wp.func
def stretched(f: Field, z: float, at: float, deep: float) -> float:
    """`optics.stretched`."""
    x, k = z - at, f.deeps[1] / deep
    y, low = -x / at, wp.min(k, 1.9)
    return wp.where(x > 0.0, at + x + (k - 1.0) * wp.min(x, 3.0 * deep),
                    at * (1.0 - y * (low + (1.0 - low) * y)))  # fmt: skip


@wp.func
def scattered(f: Field, slot: Slots, share: Shares, clouds: Shares, cloud: wp.vec2,
              z: float, mu_s: float, mu_v: float, nu: float):  # fmt: skip
    """The source, in the dust and in the ice, of the light scattered more than once, `z` over the
    ground, for a Sun of 1: the cloud's height and deviation, the cosines of the Sun's zenith
    angle, the ray's and the one between them."""
    js = _at(f.suns, mu_s)
    away = wp.acos(wp.clamp(nu, -1.0, 1.0)) / PI
    x = wp.clamp(wp.pow(away, 2.0 / 3.0) * float(f.away - 1), 0.0, float(f.away) - 1.001)
    flat = wp.sqrt(wp.max((1.0 - mu_s * mu_s) * (1.0 - nu * nu), 1.0e-9))
    y = wp.clamp(wp.acos(wp.clamp((mu_v - mu_s * nu) / flat, -1.0, 1.0)) / PI * float(f.round - 1),
                 0.0, float(f.round) - 1.001)  # fmt: skip
    s0, x0, y0 = int(js), int(x), int(y)
    fs, fx, fy = js - float(s0), x - float(x0), y - float(y0)
    dust, ice = wp.vec3(0.0), wp.vec3(0.0)
    thick, ahead = _thicker(f, cloud[1]), wp.pow(0.5 * (1.0 + nu), 6.0)  # (optics.ahead)
    each = wp.vec4(thick[0], thick[0] * ahead, thick[1], thick[1] * ahead)
    for n in range(5):
        if share[n] <= 0.0:
            continue
        high = moved(z, cloud[0], clouds[n])
        if clouds[n] > 0.0:
            l = _at(f.levels, high)  # noqa: E741
            l0 = int(l)
            fl = l - float(l0)
            more = wp.vec3(0.0)
            for i in range(16):
                a, b, c = i & 1, (i >> 1) & 1, i >> 2
                w = each[c] * wp.where(a == 1, fl, 1.0 - fl) * wp.where(b == 1, fs, 1.0 - fs)
                more += w * f.deep[slot[n], l0 + a, s0 + b, c]
            dust += share[n] * more
            ice += share[n] * more
            high = stretched(f, high, clouds[n], cloud[1])
        l = _at(f.levels, high)  # noqa: E741
        l0 = int(l)
        fl = l - float(l0)
        for i in range(16):
            a, b, c, d = i & 1, (i >> 1) & 1, (i >> 2) & 1, i >> 3
            w = (share[n] * wp.where(a == 1, fl, 1.0 - fl) * wp.where(b == 1, fs, 1.0 - fs)
                 * wp.where(c == 1, fx, 1.0 - fx) * wp.where(d == 1, fy, 1.0 - fy))  # fmt: skip
            at = 2 * ((x0 + c) * f.round + y0 + d)
            dust += w * wp.vec3(f.source[slot[n], l0 + a, s0 + b, at])
            ice += w * wp.vec3(f.source[slot[n], l0 + a, s0 + b, at + 1])
    return (wp.vec3(wp.exp(dust[0]), wp.exp(dust[1]), wp.exp(dust[2])),
            wp.vec3(wp.exp(ice[0]), wp.exp(ice[1]), wp.exp(ice[2])))  # fmt: skip


@wp.func
def even_light(f: Field, slot: Slots, share: Shares, clouds: Shares, height: float,
               z: float, mu_v: float):  # fmt: skip
    """The same for the light of an even ground of radiance 1."""
    x = wp.clamp(wp.pow(wp.acos(wp.clamp(mu_v, -1.0, 1.0)) / PI, 2.0 / 3.0) * float(f.away - 1),
                 0.0, float(f.away) - 1.001)  # fmt: skip
    x0 = int(x)
    fx = x - float(x0)
    dust, ice = wp.vec3(0.0), wp.vec3(0.0)
    for n in range(5):
        l = _at(f.levels, moved(z, height, clouds[n]))  # noqa: E741
        l0 = int(l)
        fl = l - float(l0)
        for i in range(4):
            a, b = i & 1, i >> 1
            w = share[n] * wp.where(a == 1, fl, 1.0 - fl) * wp.where(b == 1, fx, 1.0 - fx)
            dust += w * f.ground[slot[n], l0 + a, x0 + b, 0]
            ice += w * f.ground[slot[n], l0 + a, x0 + b, 1]
    return dust, ice


@wp.func
def ground_flux(f: Field, slot: Slots, share: Shares, deep: float, mu_s: float):
    """(the scattered irradiance on the ground, the share it gets back of an even light from it):
    over pi, a Sun of 1; `deep`, the cloud's deviation."""
    thick = _thicker(f, deep)
    js = _at(f.suns, mu_s)
    s0 = int(js)
    e, back = wp.vec3(0.0), wp.vec3(0.0)
    for n in range(5):
        for i in range(2):
            e += (share[n] * wp.where(i == 1, js - float(s0), 1.0 - js + float(s0))) * (
                f.flux[slot[n], s0 + i] + thick[0] * f.deep[slot[n], 0, s0 + i, 0]
                + thick[1] * f.deep[slot[n], 0, s0 + i, 2])  # fmt: skip
        back += share[n] * f.back[slot[n]]
    return wp.vec3(wp.exp(e[0]), wp.exp(e[1]), wp.exp(e[2])), back


@wp.func
def _phase(p: wp.array(dtype=wp.vec4), c: float) -> wp.vec4:
    x = wp.acos(wp.clamp(c, -1.0, 1.0)) / PI * float(p.shape[0] - 1)
    i = wp.min(int(x), p.shape[0] - 2)
    return wp.lerp(p[i], p[i + 1], x - float(i))


@wp.func
def broader(a: Air, depth: wp.vec4, c: float) -> wp.vec4:
    """`Air.widened` for the depths of a ray and of the Sun's to it, and their cosine."""
    y = wp.clamp(wp.sqrt(wp.acos(wp.clamp(c, -1.0, 1.0)) / PI) * float(a.widened.shape[1] - 1),
                 0.0, float(a.widened.shape[1]) - 1.001)  # fmt: skip
    j = int(y)
    out = wp.vec4()
    for k in range(4):
        x = wp.clamp(wp.sqrt(depth[k] * a.peak[k] / a.widest) * float(a.widened.shape[0] - 1), 0.0,
                     float(a.widened.shape[0]) - 1.001)  # fmt: skip
        i = int(x)
        p = wp.lerp(a.widened[i, j], a.widened[i, j + 1], y - float(j))
        q = wp.lerp(a.widened[i + 1, j], a.widened[i + 1, j + 1], y - float(j))
        out[k] = wp.lerp(p[k], q[k], x - float(i))
    return out


@wp.func
def sent(s: Scene, a: Air, p: wp.vec3, z: float, d: wp.vec3):
    """What `Glow` keeps of the air at `p` (its height `z`), a metre of it against the ray `d`:
    `light`, `air` and `dust`."""
    up = wp.normalize(p)
    lat, lon = moon.latitude(up), moon.longitude(up)
    top = _top(a, lat)
    tau = _wrap(a.dust, lat, lon)
    floor = moon.ground(s, up * s.radius, s.radius, s.levels - 1)
    z = wp.max(z, floor)
    whole = tau * _profile(a.column, a, top, floor)
    air = wp.exp(-z / a.scale) / a.scale
    dust = tau * _profile(a.density, a, top, z)
    mu_s, mu_d, c = wp.dot(up, s.sun), wp.dot(up, d), wp.dot(d, s.sun)
    at = cloud_height(a, lat, floor)
    here = cloud(a.ice, up)
    ice = here * layer_at(at, z)
    sunny = cloud_to_sun(s, a, p, z, mu_s, at)
    clouds, column = wp.vec4(here, sunny, at[0], at[1]), wp.vec2(tau, top)
    if mu_s < -0.32:
        return wp.vec4(DARK, DARK, DARK, dust / air), clouds, column
    # (the cloud that counts: over it, the one under the place; under it, the one before the Sun)
    veil = wp.lerp(here, sunny, over(a, (at[0] - z) / at[1], 1.0, 0.0))
    high = at[0] - floor
    slot, share, others, thin = slots(a.many, a.top0 + top * a.top1 - floor, whole, veil, high)
    sky, back = ground_flux(a.many, slot, share, at[1], mu_s)
    of_dust, of_ice = scattered(a.many, slot, share, others, wp.vec2(high, at[1]), z - floor,
                                mu_s, mu_d, c)  # fmt: skip
    lit_dust, lit_ice = even_light(a.many, slot, share, others, high, z - floor, mu_d)
    # the ground's light: what it gets, given back
    albedo = _wrap3(a.albedo, lat, lon)
    mu_g = wp.max(mu_s, 0.0)
    down = cloud_to_sun(s, a, up * (s.radius + floor), floor, mu_g, at)
    down = crossed(a, s.radius, floor, mu_g, at, down, down)
    got = sky + sun_through(s, a, top, tau, floor, mu_s) * (mu_g * wp.exp(-down))
    out = wp.vec3()
    for k in range(3):
        gives = albedo[k] * got[k] / (1.0 - albedo[k] * back[k])
        # (the CO2 has the mean of the sky's, by the dust that is over it, and of the ground's:
        # half a turn each)
        out[k] = wp.log(1.0e-12 + s.k_sun[k] * (
            dust / air * a.extinct[k] * (of_dust[k] * thin + gives * lit_dust[k])
            + ice / air * (of_ice[k] + gives * lit_ice[k])
            + a.rayleigh[k] * 0.5 * (sky[k] * _profile(a.column, a, top, z) * tau / whole + gives)
        ))  # fmt: skip
    return wp.vec4(out[0], out[1], out[2], dust / air), clouds, column


@wp.kernel
def glow_k(s: Scene, a: Air, view: View, g: Glow, given: wp.array(dtype=wp.vec3)):
    """`sent` on the heights of a coarse grid of rays: (2, RUNGS, rays), down and up."""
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
    dusty, grain = float(0.0), float(0.0)
    for k in range(2 * _N):
        side = k // _N
        rung = wp.where(side == 0, _N - 1 - k, k - _N)
        z = _LOW + _RUNG * float(rung)
        # (r^2 = |origin|^2 + 2 b t + t^2, from the square over the sphere's to keep the metres; and
        # the lowest point of a ray that does not go so low)
        half = wp.sqrt(wp.max(b * b - below + z * (2.0 * s.radius + z), 0.0))
        t = wp.where(side == 0, -b - half, -b + half)
        p = origin + d * t
        glow, clouds, column = sent(s, a, p, z, d)
        about = wp.vec2(clouds[2], clouds[3])
        air = wp.exp(-z / a.scale) / a.scale
        ice, dust = clouds[0] * layer_at(about, z), glow[3] * air
        if k > 0:
            depth += 0.5 * (ice + before) * (t - last)
            dusty += 0.5 * (dust + grain) * (t - last)
        last, before, grain = t, ice, dust
        at = (side * _N + rung) * rays + i
        g.light[at] = glow
        g.air[at] = clouds
        g.dust[at] = column
        mu_s = wp.dot(p, s.sun) / wp.length(p)
        way = a.extinct * dusty + sun_depth(a, column[1], column[0], z, mu_s)
        icy = depth + crossed(a, s.radius, z, mu_s, about, clouds[0], clouds[1])
        g.wide[at] = broader(a, wp.vec4(way[0], way[1], way[2], icy),
                             wp.dot(d, s.sun))  # fmt: skip
        # (the light scattered once: less by the dust of a storm, and the haze's its own)
        more = wp.clamp(wp.log(wp.max(column[0], 1.0e-6) / a.calm) * a.rough, 0.0, 1.2)
        thin, own = _profile(a.thin, a, column[1], z), _phase(a.finer, wp.dot(d, s.sun))
        thin *= wp.min(a.calm / wp.max(column[0], 1.0e-6), 1.0)  # (`optics.hazed`)
        for c in range(3):
            g.wide[at][c] = (g.wide[at][c] * (1.0 + a.storm[c] * more) * (1.0 - thin)
                             + own[c] * thin)  # fmt: skip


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
    apart = b * b - c
    light, left = wp.vec3(0.0), wp.vec3(1.0)
    if apart <= 0.0 or (c > 0.0 and b >= 0.0):
        return light, left
    half = wp.sqrt(apart)
    first = wp.max(-b - half, 0.0)
    last = -b + half
    if end >= 0.0:
        last = wp.min(last, end)
    lowest = wp.clamp(-b, first, last)
    # the sunbeam's light, scattered once: the Sun's height changes between two rays of the grid as
    # a square root about their lowest points, so that it goes by the pixel and not in the grid
    c_sun = wp.dot(d, s.sun)
    each = wp.cw_mul(a.extinct, a.single) * 0.25
    own = _phase(a.phase, c_sun)
    dusty = wp.cw_mul(each, wp.vec3(own[0], own[1], own[2]))
    icy = 0.25 * own[3]  # (the ice takes no light)
    airy = a.rayleigh * (0.1875 * (1.0 + c_sun * c_sun))
    n = 14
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
            fz = x - float(int(x))
            # the four from the corners about the place, one corner after another: read each on its
            # own, or with the loop unrolled, the kernel goes over 128 registers and is 45 % slower
            e, q, wide, column = wp.vec4(0.0), wp.vec4(0.0), wp.vec4(0.0), wp.vec2(0.0)
            for corner in range(g.corners):
                cu, cv, cz = corner & 1, (corner >> 1) & 1, corner >> 2
                w = (wp.where(cu == 1, fu, 1.0 - fu) * wp.where(cv == 1, fv, 1.0 - fv)
                     * wp.where(cz == 1, fz, 1.0 - fz))  # fmt: skip
                m = at + cu + (cv + cz * g.rows) * g.cols
                e += g.light[m] * w
                q += g.air[m] * w
                wide += g.wide[m] * w
                column += g.dust[m] * w
            mu_s = wp.dot(o + d * far, s.sun) / (s.radius + z)
            beam = wp.cw_mul(s.k_sun, sun_through(s, a, column[1], column[0], z, mu_s))
            clouds = wp.vec2(q[2], q[3])
            beam *= wp.exp(-crossed(a, s.radius, z, mu_s, clouds, q[0], q[1]))
            air = wp.exp(-z / a.scale) / a.scale * dt
            ice = q[0] * layer_at(clouds, z) * dt / air
            for k in range(3):
                depth = air * (e[3] * a.extinct[k] + ice + a.rayleigh[k])
                pass_ = wp.exp(-depth)
                more = wp.where(e[k] > DARK + 0.1, wp.exp(e[k]), 0.0) + beam[k] * (
                    e[3] * dusty[k] * wide[k] + airy[k] + ice * icy * wide[3])  # fmt: skip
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
    frost = _wrap4(a.frost, lat, lon)
    factor = moon.tint(s, lat, lon) * (q[3] * (1.0 - frost[3])) + wp.vec3(
        frost[0], frost[1], frost[2])  # fmt: skip
    mu_s = wp.dot(up, s.sun)
    if mu_s < a.many.suns[0]:
        return wp.vec3(0.0)
    top = _top(a, lat)
    tau = _wrap(a.dust, lat, lon)
    at = cloud_height(a, lat, q[0])
    sunny = cloud_to_sun(s, a, p, q[0], mu_s, at)
    slot, share, _others, _thin = slots(a.many, a.top0 + top * a.top1 - q[0],
                               tau * _profile(a.column, a, top, q[0]), sunny, at[0] - q[0])
    got, back = ground_flux(a.many, slot, share, at[1], mu_s)
    veil = crossed(a, s.radius, q[0], mu_s, at, sunny, sunny)
    beam = sun_through(s, a, top, tau, q[0], mu_s) * wp.exp(-veil)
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
