"""The Moon's kernels (NVIDIA Warp): a ray to the relief, its shadow and its light. A ray's
samples come from the blocks the renderer has put in the atlas (`render.Atlas`); a block that is
not there is read from the next level that is."""

import warp as wp

from .product import BORDER, SIDE, TILE

wp.init()
wp.set_module_options({"enable_backward": False})

SUN_RADIUS = 6.957e8  # m
_T = wp.constant(float(TILE))
_B = wp.constant(float(BORDER))
_S = wp.constant(int(SIDE))
PI = wp.constant(3.14159265)
EARTH_RADIUS = wp.constant(0.0166)  # rad, seen from the Moon


@wp.struct
class Hapke:  # the model's parameters in the three channels, and h(30, 0, 30)
    w: wp.vec3
    b: wp.vec3
    c: wp.vec3
    bs: wp.vec3
    hs: wp.vec3
    normal: wp.vec3


@wp.struct
class Scene:
    atlas: wp.array(dtype=wp.vec4us)  # (slots x SIDE x SIDE): height, east and north slope, albedo
    page: wp.array(dtype=wp.int32)  # each block's slot, or -1
    rows: wp.array(dtype=wp.int32)  # per level: its rows
    row0: wp.array(dtype=wp.int32)  # per level: where its rows start in the two below
    around: wp.array(dtype=wp.int32)  # per row: its blocks
    first: wp.array(dtype=wp.int32)  # per row: its first block
    colour: wp.array2d(dtype=wp.vec3)
    radius: float  # m, the maps' sphere
    step: float  # m, the heights'
    levels: int
    texel: float  # m, level 0's
    top: float  # m, the highest ground
    bottom: float
    sun: wp.vec3
    earth: wp.vec3
    k_sun: wp.vec3  # the Sun's light on the date, 0 without it
    k_earth: wp.vec3
    sun_radius: float  # rad
    disc: float  # the disc's radiance over k_sun (0: not drawn)
    limb: wp.vec3  # its limb darkening
    eclipse: wp.array(dtype=wp.vec3)  # the Earth's shadow by the angle from its centre to the Sun's
    eclipse_step: float  # rad between its entries; 0: no eclipse
    sky: wp.array(dtype=wp.vec4)  # sky.EarthDisc's image and its halvings
    sky_side: int  # 0: the Earth is not in the view
    sky_half: float
    sky_x: wp.vec3
    sky_y: wp.vec3
    earth_at: wp.vec3  # the Earth's centre
    hapke: Hapke  # of the sea
    more: Hapke  # what the highlands add to it
    bend: wp.vec3  # h(30, 0, 30) half way over the line between them, 4 times
    sea: float  # the factor at 643 nm of the sea, and 1 / (the highlands' over it)
    rise: float
    tan_theta: float
    shadow_steps: int
    shadow_growth: float
    shadow_fine: float
    shadow_slope: float
    ray_slope: float


@wp.struct
class View:
    origin: wp.vec3
    below: float  # |origin|^2 - radius^2 (made in float64)
    rays: wp.mat33  # (u, v, 1) of a pixel -> its ray
    width: int
    height: int
    ss: int
    pixel: float  # rad, what a sample must resolve


@wp.func
def latitude(p: wp.vec3) -> float:
    """Not the arcsine: near the poles, in single precision, it moves in steps of metres."""
    return wp.atan2(p[2], wp.sqrt(p[0] * p[0] + p[1] * p[1]))


@wp.func
def texel_at(s: Scene, lat: float, lon: float, level: int):
    """(the atlas index of the first of the four texels, the two weights)."""
    lev = int(level)
    slot = int(-1)
    u = float(0.0)
    v = float(0.0)
    while lev < s.levels:
        rows = s.rows[lev]
        y = (0.5 - lat / PI) * float(rows)
        row = wp.clamp(int(y), 0, rows - 1)
        n = s.around[s.row0[lev] + row]
        x = (lon / (2.0 * PI)) * float(n)
        col = wp.clamp(int(x), 0, n - 1)
        slot = s.page[s.first[s.row0[lev] + row] + col]
        if slot >= 0:
            u = (x - float(col)) * _T + _B - 0.5
            v = (y - float(row)) * _T + _B - 0.5
            break
        lev += 1
    iu = wp.clamp(int(u), 0, _S - 2)
    iv = wp.clamp(int(v), 0, _S - 2)
    return wp.max(slot, 0) * _S * _S + iv * _S + iu, u - float(iu), v - float(iv)


@wp.func
def _v4(a: wp.vec4us):
    return wp.vec4(float(a[0]), float(a[1]), float(a[2]), float(a[3]))


@wp.func
def sample(s: Scene, lat: float, lon: float, level: int):
    """(elevation m, east slope, north slope, 643 nm factor)."""
    i, fu, fv = texel_at(s, lat, lon, level)
    q = (_v4(s.atlas[i]) * (1.0 - fu) + _v4(s.atlas[i + 1]) * fu) * (1.0 - fv) + (
        _v4(s.atlas[i + _S]) * (1.0 - fu) + _v4(s.atlas[i + _S + 1]) * fu
    ) * fv
    return wp.vec4((q[0] - 32768.0) * s.step, (q[1] - 32768.0) / 8192.0, (q[2] - 32768.0) / 8192.0,
                   q[3] / 65535.0)  # fmt: skip


@wp.func
def ground(s: Scene, p: wp.vec3, r: float, level: int) -> float:
    i, fu, fv = texel_at(s, latitude(p), longitude(p), level)
    a = float(s.atlas[i][0]) * (1.0 - fu) + float(s.atlas[i + 1][0]) * fu
    b = float(s.atlas[i + _S][0]) * (1.0 - fu) + float(s.atlas[i + _S + 1][0]) * fu
    return (a * (1.0 - fv) + b * fv - 32768.0) * s.step


@wp.func
def longitude(p: wp.vec3) -> float:
    lon = wp.atan2(p[1], p[0])
    if lon < 0.0:
        lon += 2.0 * PI
    return lon


@wp.func
def level_of(s: Scene, size: float) -> float:
    """The (fractional) level whose texel is `size` m."""
    return wp.clamp(wp.log2(wp.max(size, 1.0) / s.texel), 0.0, float(s.levels - 1))


@wp.func
def reach(s: Scene, o: wp.vec3, below: float, d: wp.vec3, pixel: float) -> float:
    """The distance to the relief along a ray, or -1."""
    b = wp.dot(o, d)
    c = below - 2.0 * s.radius * s.top - s.top * s.top  # over the highest ground's sphere
    q = b * b - c
    if q <= 0.0 or (c > 0.0 and b >= 0.0):
        return -1.0
    end = -b + wp.sqrt(q)
    t = float(wp.max(-b - wp.sqrt(q), 0.0))
    before = float(t)
    gap = float(1.0)
    for _i in range(160):
        p = o + d * t
        r = wp.length(p)
        size = wp.max(t * pixel, s.texel)
        h = ground(s, p, r, int(level_of(s, size) + 0.5))
        g = r - s.radius - h
        if g <= 0.0:
            # between the last sample over the ground and this one under it
            lo = float(before)
            hi = float(t)
            glo = float(gap)
            ghi = float(g)
            for _j in range(3):
                m = lo + (hi - lo) * wp.clamp(glo / (glo - ghi), 0.05, 0.95)
                pm = o + d * m
                rm = wp.length(pm)
                gm = rm - s.radius - ground(s, pm, rm, int(level_of(s, size) + 0.5))
                if gm > 0.0:
                    lo = m
                    glo = gm
                else:
                    hi = m
                    ghi = gm
            return lo + (hi - lo) * wp.clamp(glo / (glo - ghi), 0.0, 1.0)
        before = t
        gap = g
        down = -wp.dot(p, d) / r
        flat = wp.sqrt(wp.max(1.0 - down * down, 0.0))
        t += wp.max(g / wp.max(s.ray_slope * flat + down, 0.05), 0.5 * size)
        if t > end:
            return -1.0
    return t


@wp.func
def sunlit(s: Scene, p: wp.vec3, level: int, light: wp.vec3, radius: float) -> float:
    """The share of the disc of a light (the Sun, the Earth) over the relief at `p`: the least
    angle between the ray to its centre and the ground under it, against the disc's radius."""
    size = s.texel * wp.pow(2.0, float(level))
    # the altitudes along the ray from the ground's at `p`: the difference of two radii in single
    # precision, 0.1 m, is half the Sun's disc at the first step
    r0 = wp.length(p)
    h0 = ground(s, p, r0, level)
    climb = 2.0 * wp.dot(p, light)
    t = float(0.7 * size)
    least = float(1.0)
    t0, a0, t1, a1 = float(0.0), float(0.0), float(0.0), float(0.0)  # the two samples before
    for i in range(s.shadow_steps):
        q = p + light * t
        r = wp.length(q)
        alt = h0 + t * (climb + t) / (r + r0)
        if alt > s.top:
            break
        g = alt - ground(s, q, r, wp.max(level, int(level_of(s, t / 16.0))))
        a = g / t
        least = wp.min(least, a)
        if i > 1 and a1 <= a0 and a1 <= a and a0 + a > 2.0 * a1:
            # a crest between samples: the bottom of the parabola through the three
            before, after = (a1 - a0) / (t1 - t0), (a - a1) / (t - t1)
            slope = (before * (t - t1) + after * (t1 - t0)) / (t - t0)
            least = wp.min(least, a1 - 0.25 * slope * slope * (t - t0) / (after - before))
        if least < -radius:
            return 0.0
        t0, a0, t1, a1 = t1, a1, t, a
        # short steps where the ray grazes the ground, which is what decides the penumbra
        growth = wp.clamp(2.0 * (a + radius), s.shadow_fine, s.shadow_growth)
        t += wp.max(wp.max(g / s.shadow_slope, t * growth), 0.7 * size)
    x = wp.clamp(least / radius, -1.0, 1.0)
    return 0.5 + (x * wp.sqrt(1.0 - x * x) + wp.asin(x)) / PI


@wp.func
def _amb(x: float, w: float, r0: float) -> float:
    y = wp.max(x, 1.0e-6)
    return 1.0 / (1.0 - w * y * (r0 + 0.5 * (1.0 - 2.0 * r0 * y) * wp.log((1.0 + y) / y)))


@wp.func
def soil(s: Scene, factor: float) -> Hapke:
    """The parameters of a ground by its factor at 643 nm (photometry.mix_of)."""
    x = wp.clamp((factor - s.sea) * s.rise, -0.2, 1.2)
    q = Hapke()
    q.w = s.hapke.w + s.more.w * x
    q.b = s.hapke.b + s.more.b * x
    q.c = s.hapke.c + s.more.c * x
    q.bs = s.hapke.bs + s.more.bs * x
    q.hs = s.hapke.hs + s.more.hs * x
    q.normal = s.hapke.normal + s.more.normal * x + s.bend * (x * (1.0 - x))
    return q


@wp.func
def hapke(s: Scene, q: Hapke, mu0: float, mu: float, cg: float) -> wp.vec3:
    """photometry.hapke in the three channels over its value at (30, 0, 30) deg."""
    return wp.cw_div(hapke_of(s, q, mu0, mu, cg), q.normal)


@wp.func
def hapke_of(s: Scene, q: Hapke, mu0: float, mu: float, cg: float) -> wp.vec3:
    """photometry.hapke in the three channels."""
    if mu0 <= 0.0 or mu <= 0.0:
        return wp.vec3(0.0)
    si = wp.sqrt(wp.max(1.0 - mu0 * mu0, 0.0))
    se = wp.sqrt(wp.max(1.0 - mu * mu, 0.0))
    cpsi = wp.clamp((cg - mu0 * mu) / wp.max(si * se, 1.0e-6), -1.0, 1.0)
    tt = s.tan_theta
    cot = 1.0 / tt
    chi = 1.0 / wp.sqrt(1.0 + PI * tt * tt)
    psi = wp.acos(cpsi)
    f = wp.exp(-2.0 * wp.tan(0.5 * wp.min(psi, PI - 1.0e-3)))
    s2 = 0.5 * (1.0 - cpsi)
    ci = mu0 / wp.max(si, 1.0e-6)  # cot i, cot e
    ce = mu / wp.max(se, 1.0e-6)
    e1i = wp.exp(-2.0 / PI * cot * ci)
    e1e = wp.exp(-2.0 / PI * cot * ce)
    e2i = wp.exp(-cot * cot / PI * ci * ci)
    e2e = wp.exp(-cot * cot / PI * ce * ce)
    etai = chi * (mu0 + si * tt * e2i / (2.0 - e1i))
    etae = chi * (mu + se * tt * e2e / (2.0 - e1e))
    if mu0 >= mu:  # i <= e
        den = 2.0 - e1e - psi / PI * e1i
        x = chi * (mu0 + si * tt * (cpsi * e2e + s2 * e2i) / den)
        y = chi * (mu + se * tt * (e2e - s2 * e2i) / den)
        shade = 1.0 - f + f * chi * mu0 / etai
    else:
        den = 2.0 - e1i - psi / PI * e1e
        x = chi * (mu0 + si * tt * (e2i - s2 * e2e) / den)
        y = chi * (mu + se * tt * (cpsi * e2i + s2 * e2e) / den)
        shade = 1.0 - f + f * chi * mu / etae
    rough = y / etae * mu0 / etai * chi / shade * x / wp.max(x + y, 1.0e-6)
    tg = wp.sqrt(wp.max(1.0 - cg, 0.0) / wp.max(1.0 + cg, 1.0e-6))  # tan(g / 2)
    out = wp.vec3()
    for k in range(3):
        w = q.w[k]
        b = q.b[k]
        gamma = wp.sqrt(1.0 - w)
        r0 = (1.0 - gamma) / (1.0 + gamma)
        back = 1.0 - 2.0 * b * cg + b * b
        fore = 1.0 + 2.0 * b * cg + b * b
        phase = 0.5 * (1.0 - b * b) * ((1.0 + q.c[k]) / (back * wp.sqrt(back))
                                       + (1.0 - q.c[k]) / (fore * wp.sqrt(fore)))  # fmt: skip
        shoe = 1.0 + q.bs[k] / (1.0 + tg / q.hs[k])
        out[k] = wp.max(w * 0.25 * rough * (phase * shoe + _amb(x, w, r0) * _amb(y, w, r0) - 1.0),
                        0.0)  # fmt: skip
    return out


@wp.func
def tint(s: Scene, lat: float, lon: float) -> wp.vec3:
    h = s.colour.shape[0]
    w = s.colour.shape[1]
    y = wp.clamp((0.5 - lat / PI) * float(h) - 0.5, 0.0, float(h) - 1.001)
    x = lon / (2.0 * PI) * float(w) - 0.5
    if x < 0.0:
        x += float(w)
    i = int(y)
    j = int(x)
    fy = y - float(i)
    fx = x - float(j)
    j0 = j % w
    j1 = (j + 1) % w
    return (s.colour[i, j0] * (1.0 - fx) + s.colour[i, j1] * fx) * (1.0 - fy) + (
        s.colour[i + 1, j0] * (1.0 - fx) + s.colour[i + 1, j1] * fx
    ) * fy


@wp.func
def left_by_earth(s: Scene, p: wp.vec3) -> wp.vec3:
    """The Sun's light in the Earth's shadow (eclipse.shadow)."""
    x = wp.length(wp.cross(wp.normalize(s.earth_at - p), s.sun)) / s.eclipse_step
    i = wp.min(int(x), s.eclipse.shape[0] - 2)
    return wp.lerp(s.eclipse[i], s.eclipse[i + 1], wp.min(x - float(i), 1.0))


@wp.func
def disc_texel(s: Scene, x: float, y: float, level: int) -> wp.vec4:
    """The Earth's image at (x, y) in 0 .. 1, bilinear in one of its halvings."""
    first = int(0)
    n = int(s.sky_side)
    for _i in range(level):
        first += n * n
        n = n // 2
    u = wp.clamp(x * float(n) - 0.5, 0.0, float(n) - 1.001)
    v = wp.clamp(y * float(n) - 0.5, 0.0, float(n) - 1.001)
    k = first + int(v) * n + int(u)
    fu, fv = u - float(int(u)), v - float(int(v))
    return (s.sky[k] * (1.0 - fu) + s.sky[k + 1] * fu) * (1.0 - fv) + (
        s.sky[k + n] * (1.0 - fu) + s.sky[k + n + 1] * fu) * fv  # fmt: skip


@wp.func
def heavens(s: Scene, o: wp.vec3, d: wp.vec3, pixel: float) -> wp.vec3:
    """What a ray that misses the Moon sees: the Earth and, behind it, the Sun's disc."""
    out = wp.vec3(0.0)
    hidden = float(0.0)
    if s.sky_side > 0:
        z = wp.normalize(s.earth_at - o)
        c = wp.dot(d, z)
        if c > 0.9:
            # (the image's axes are those seen from the Moon's centre: 0.3 deg from the camera's)
            ex = wp.normalize(s.sky_x - z * wp.dot(s.sky_x, z))
            ey = wp.cross(z, ex)
            x = 0.5 + 0.5 * wp.dot(d, ex) / c / s.sky_half
            y = 0.5 + 0.5 * wp.dot(d, ey) / c / s.sky_half
            if x > 0.0 and x < 1.0 and y > 0.0 and y < 1.0:
                fine = wp.clamp(wp.log2(pixel * float(s.sky_side) / (2.0 * s.sky_half)), 0.0, 7.0)
                lev = int(fine)
                q = wp.lerp(disc_texel(s, x, y, lev), disc_texel(s, x, y, lev + 1),
                            fine - float(lev))  # fmt: skip
                out = wp.vec3(q[0], q[1], q[2])
                hidden = q[3]
    if s.disc > 0.0 and hidden < 1.0 and wp.dot(d, s.sun) > 0.0:
        a = wp.length(wp.cross(d, s.sun)) / s.sun_radius
        if a < 1.0:
            dark = s.limb * (1.0 - wp.sqrt(1.0 - a * a))
            for k in range(3):
                out[k] += s.k_sun[k] * s.disc * (1.0 - dark[k]) / (1.0 - s.limb[k] / 3.0) * (
                    1.0 - hidden)  # fmt: skip
    return out


@wp.func
def ray_of(view: View, i: int, k: int) -> wp.vec3:
    """The ray `k` of the pixel `i`."""
    n = float(view.ss)
    u = float(i % view.width) + (float(k % view.ss) + 0.5) / n
    v = float(i // view.width) + (float(k // view.ss) + 0.5) / n
    return wp.normalize(view.rays * wp.vec3(u, v, 1.0))


@wp.func
def met(s: Scene, o: wp.vec3, d: wp.vec3, t: float, pixel: float):
    """The ground a ray meets at `t`: (the vertical, its latitude, its longitude, `sample`'s, the
    normal, the level read)."""
    p = o + d * t
    up = wp.normalize(p)
    lat, lon = latitude(up), longitude(p)
    fine = level_of(s, t * pixel)
    lev = int(fine)
    q = sample(s, lat, lon, lev)
    if lev + 1 < s.levels:
        q = wp.lerp(q, sample(s, lat, lon, lev + 1), fine - float(lev))
    east = wp.normalize(wp.vec3(-up[1], up[0] + 1.0e-9, 0.0))
    north = wp.cross(up, east)
    return up, lat, lon, q, wp.normalize(up - east * q[1] - north * q[2]), lev


@wp.func
def seen_from(s: Scene, o: wp.vec3, d: wp.vec3, t: float, pixel: float) -> wp.vec2:
    """The shares of the Sun and of the Earth that the relief leaves to the ground met at `t`. The
    Earth's by night alone: by day its light is 1e-4 of the Sun's."""
    up, _lat, _lon, q, n, lev = met(s, o, d, t, pixel)
    p = up * (s.radius + q[0] + 0.5)
    out = wp.vec2(0.0, 1.0)
    high = wp.dot(up, s.sun)
    # (the highest ground there is sees no Sun lower than this)
    if s.k_sun[1] > 0.0 and high > -0.2 and wp.dot(n, s.sun) > 0.0:
        out[0] = sunlit(s, p, lev, s.sun, s.sun_radius)
    if s.k_earth[1] > 0.0 and high < 0.0 and wp.dot(up, s.earth) > 0.0 and wp.dot(n, s.earth) > 0.0:
        out[1] = sunlit(s, p, lev, s.earth, EARTH_RADIUS)
    return out


@wp.func
def lit(s: Scene, o: wp.vec3, d: wp.vec3, t: float, pixel: float, seen: wp.vec2) -> wp.vec3:
    """The light of the ground a ray meets at `t`, from `seen_from`'s."""
    up, lat, lon, q, n, _lev = met(s, o, d, t, pixel)
    # (a facet interpolated across a ridge can face away from the ray that met it)
    mu = wp.max(-wp.dot(n, d), 0.02)
    f643 = tint(s, lat, lon) * q[3]
    dirt = soil(s, q[3])
    out = wp.vec3(0.0)
    if seen[0] > 0.0:
        refl = hapke(s, dirt, wp.dot(n, s.sun), mu, -wp.dot(d, s.sun))
        out = wp.cw_mul(wp.cw_mul(f643, refl), s.k_sun) * seen[0]
        if s.eclipse_step > 0.0:
            out = wp.cw_mul(out, left_by_earth(s, o + d * t))
    mu1 = wp.dot(n, s.earth)
    if s.k_earth[1] > 0.0 and mu1 > 0.0 and wp.dot(up, s.earth) > 0.0 and seen[1] > 0.0:
        refl = hapke(s, dirt, mu1, mu, -wp.dot(d, s.earth))
        out += wp.cw_mul(wp.cw_mul(f643, refl), s.k_earth) * seen[1]
    return out


@wp.func
def radiance(s: Scene, o: wp.vec3, below: float, d: wp.vec3, pixel: float) -> wp.vec3:
    t = reach(s, o, below, d, pixel)
    if t < 0.0:
        return heavens(s, o, d, pixel)
    return lit(s, o, d, t, pixel, seen_from(s, o, d, t, pixel))


@wp.func
def pixel_of(tid: int, width: int, height: int) -> int:
    """The pixel of a thread: tiles of 8 x 4, so that the 32 threads a GPU runs together have rays
    that do about the same; what is left of the sides, row by row."""
    band = tid // (4 * width)
    if 4 * band + 4 > height:
        return tid
    k = tid - 4 * width * band
    tiles = width // 8
    if k < 32 * tiles:
        return (4 * band + (k % 32) // 8) * width + 8 * (k // 32) + k % 8
    k -= 32 * tiles
    rest = width - 8 * tiles
    return (4 * band + k // rest) * width + 8 * tiles + k % rest


@wp.kernel
def hits_k(s: Scene, view: View, pick: wp.array(dtype=wp.uint8), mode: int, first: int,
           hits: wp.array(dtype=wp.vec3)):  # fmt: skip
    """What each ray of a view meets: (its distance, or -1; `seen_from`'s two). Apart from the light
    because of the registers: the card runs the more pixels at once the fewer a kernel takes, and
    these two loops, the longest, take few. `mode`, `first`: `view_k`'s."""
    at = wp.tid()
    i = pixel_of(first + at, view.width, view.height)
    if mode != 0 and (pick[i] != wp.uint8(0)) == (mode == 1):
        return
    n = view.ss
    for k in range(n * n):
        d = ray_of(view, i, k)
        t = reach(s, view.origin, view.below, d, view.pixel)
        seen = wp.vec2(0.0)
        if t >= 0.0:
            seen = seen_from(s, view.origin, d, t, view.pixel)
        hits[at * n * n + k] = wp.vec3(t, seen[0], seen[1])


@wp.kernel
def view_k(s: Scene, view: View, pick: wp.array(dtype=wp.uint8), mode: int, first: int,
           hits: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):  # fmt: skip
    """A pixel of a view, from the `first` of `pixel_of` on. mode 0: all; 1: 0 where `pick`; 2: only
    where `pick`."""
    at = wp.tid()
    i = pixel_of(first + at, view.width, view.height)
    if mode == 1 and pick[i] != wp.uint8(0):
        out[i] = wp.vec3(0.0)
        return
    if mode == 2 and pick[i] == wp.uint8(0):
        return
    n = view.ss * view.ss
    total = wp.vec3(0.0)
    for k in range(n):
        d = ray_of(view, i, k)
        hit = hits[at * n + k]
        if hit[0] < 0.0:
            total += heavens(s, view.origin, d, view.pixel)
        else:
            total += lit(s, view.origin, d, hit[0], view.pixel, wp.vec2(hit[1], hit[2]))
    out[i] = total / float(n)


@wp.kernel
def rays_k(s: Scene, view: View, rays: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = radiance(s, view.origin, view.below, rays[i], view.pixel)


@wp.kernel
def latitude_k(points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = latitude(points[i])


@wp.kernel
def shadow_k(s: Scene, points: wp.array(dtype=wp.vec3), level: int, out: wp.array(dtype=float)):
    """`sunlit` at points of the ground (their directions): the checks'."""
    i = wp.tid()
    up = points[i]
    q = sample(s, latitude(up), longitude(up), level)
    out[i] = sunlit(s, up * (s.radius + q[0] + 0.5), level, s.sun, s.sun_radius)


@wp.kernel
def hapke_k(s: Scene, factors: wp.array(dtype=float), angles: wp.array(dtype=wp.vec3),
            out: wp.array(dtype=wp.vec3)):  # fmt: skip
    i = wp.tid()
    out[i] = hapke(s, soil(s, factors[i]), angles[i][0], angles[i][1], angles[i][2])


@wp.kernel
def pack_k(height: wp.array3d(dtype=wp.int16), albedo: wp.array3d(dtype=wp.uint8),
           slots: wp.array(dtype=wp.int32), pitch: wp.array(dtype=wp.vec4),
           codes: wp.array(dtype=float), radius: float, step: float,
           atlas: wp.array(dtype=wp.vec4us)):  # fmt: skip
    """Blocks into their slots, with their slopes. `pitch`: a block's (texel's height in rad, its
    width in rad of longitude, the latitude of its first row, -)."""
    n, i, j = wp.tid()
    i0 = wp.max(i - 1, 0)
    i1 = wp.min(i + 1, _S - 1)
    j0 = wp.max(j - 1, 0)
    j1 = wp.min(j + 1, _S - 1)
    g = pitch[n]
    # (40 m at least: beside the pole a texel is narrower than the heights' step can slope)
    across = wp.max(radius * g[1] * wp.abs(wp.cos(g[2] - float(i) * g[0])), 40.0)
    se = step * float(int(height[n, i, j1]) - int(height[n, i, j0])) / (across * float(j1 - j0))
    along = radius * g[0]
    sn = step * float(int(height[n, i0, j]) - int(height[n, i1, j])) / (along * float(i1 - i0))
    atlas[slots[n] * _S * _S + i * _S + j] = wp.vec4us(
        wp.uint16(int(height[n, i, j]) + 32768),
        wp.uint16(int(wp.clamp(se, -3.99, 3.99) * 8192.0 + 32768.5)),
        wp.uint16(int(wp.clamp(sn, -3.99, 3.99) * 8192.0 + 32768.5)),
        wp.uint16(int(codes[int(albedo[n, i, j])] * 65535.0 + 0.5)),
    )
