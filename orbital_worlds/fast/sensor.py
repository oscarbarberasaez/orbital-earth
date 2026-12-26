"""The stages of orbital_worlds.sensor that take tens of passes over the images in PyTorch, each in
a Warp kernel or two: _veil_torch, _turns_torch, _blur_torch, _collect_torch, _bleed_around,
_read_torch and _meter_torch. The same arithmetic and the same random numbers, by the same hashes;
and a pixel that nothing moves over is not blurred."""

import torch
import warp as wp

from .launch import Launcher
from .look import _hash32, _stream
from .renderer import _warp

_launch = {}  # a Launcher for each device: a recorded launch belongs to one


@wp.struct
class Numbers:
    """sensor.Sensor._numbers."""

    dark: float
    prnu: float
    dsnu: float
    full: float
    read: float
    gain: float
    black: float
    last: float
    shot: int
    exact: float
    terms: int
    tail: float


@wp.func
def _key(env: int, episode: int, step: int) -> int:
    """A frame's key: sensor.Sensor._frame_key."""
    k = _hash32(wp.uint32(env) + wp.uint32(episode))
    return int(_hash32(k + wp.uint32(step)))


@wp.func
def _uniform(pixel: int, key: int, stream: int) -> float:
    bits = _hash32(wp.uint32(pixel) ^ _hash32(wp.uint32(key) + wp.uint32(stream)))
    return (float(bits >> wp.uint32(9)) + 0.5) / 8388608.0


@wp.func
def _normal(pixel: int, key: int, stream: int) -> float:
    u = _uniform(pixel, key, stream)
    v = _uniform(pixel, key, stream + 1)
    return wp.sqrt(-2.0 * wp.log(u)) * wp.cos(2.0 * 3.141592653589793 * v)


@wp.func
def _poisson(mean: float, pixel: int, key: int, stream: int, p: Numbers) -> float:
    if mean > p.exact:
        z = _normal(pixel, key, stream)
        return wp.max(wp.floor(mean + wp.sqrt(mean) * z + (z * z - 1.0) / 6.0 + 0.5), 0.0)
    u = _uniform(pixel, key, stream)
    term = float(wp.exp(-mean))
    total = float(term)
    count = float(0.0)  # (what a loop changes is declared so)
    for k in range(1, p.terms + 1):
        if u <= total:
            break
        count = float(k)
        term = term * mean / float(k)
        total = total + term
        if float(k) >= mean and term <= p.tail:
            break
    return count


@wp.kernel
def _collect_k(rate: wp.array4d(dtype=wp.float32), exposure: wp.array(dtype=wp.float32),
               pixels: wp.array3d(dtype=wp.int32), env: wp.array(dtype=wp.int32),
               episode: wp.array(dtype=wp.int32), step: wp.array(dtype=wp.int32), p: Numbers,
               out: wp.array4d(dtype=wp.float32)):  # fmt: skip
    b, c, y, x = wp.tid()
    t, pixel = exposure[b], pixels[c, y, x]
    signal = rate[b, c, y, x] * t
    if p.prnu > 0.0:
        signal = signal * wp.max(1.0 + p.prnu * _normal(pixel, env[b], 5), 0.0)
    dark = p.dark * t
    if p.dsnu > 0.0:
        dark = dark * wp.max(1.0 + p.dsnu * _normal(pixel, env[b], 7), 0.0)
    signal = signal + dark
    if p.shot != 0:
        signal = _poisson(signal, pixel, _key(env[b], episode[b], step[b]), 1, p)
    out[b, c, y, x] = signal


@wp.kernel
def _read_k(charge: wp.array4d(dtype=wp.float32), pixels: wp.array3d(dtype=wp.int32),
            env: wp.array(dtype=wp.int32), episode: wp.array(dtype=wp.int32),
            step: wp.array(dtype=wp.int32), p: Numbers,
            out: wp.array4d(dtype=wp.float32)):  # fmt: skip
    b, c, y, x = wp.tid()
    e = charge[b, c, y, x]
    if p.full > 0.0:
        e = wp.min(e, p.full)
    if p.read > 0.0:
        e = e + p.read * _normal(pixels[c, y, x], _key(env[b], episode[b], step[b]), 3)
    dn = e / p.gain + p.black
    if p.last > 0.0:
        dn = wp.clamp(wp.floor(dn + 0.5), 0.0, p.last)
    out[b, c, y, x] = dn


@wp.kernel
def _bleed_k(charge: wp.array4d(dtype=wp.float32), full: float,
             out: wp.array4d(dtype=wp.float32)):  # fmt: skip
    """One step of sensor._bleed_around."""
    b, c, y, x = wp.tid()
    e = wp.min(charge[b, c, y, x], full)
    if y > 0:
        e = e + 0.25 * wp.max(charge[b, c, y - 1, x] - full, 0.0)
    if y < charge.shape[2] - 1:
        e = e + 0.25 * wp.max(charge[b, c, y + 1, x] - full, 0.0)
    if x > 0:
        e = e + 0.25 * wp.max(charge[b, c, y, x - 1] - full, 0.0)
    if x < charge.shape[3] - 1:
        e = e + 0.25 * wp.max(charge[b, c, y, x + 1] - full, 0.0)
    out[b, c, y, x] = e


@wp.func
def _bilinear(image: wp.array4d(dtype=wp.float32), b: int, c: int, at: wp.vec2) -> float:
    """The image at a point (pixel centres at + 0.5), its edge going on outside."""
    h, w = image.shape[2], image.shape[3]
    px = wp.clamp(at[0], 0.5, float(w) - 0.5) - 0.5
    py = wp.clamp(at[1], 0.5, float(h) - 0.5) - 0.5
    x0, y0 = int(px), int(py)
    x1, y1 = wp.min(x0 + 1, w - 1), wp.min(y0 + 1, h - 1)
    fx, fy = px - float(x0), py - float(y0)
    top = image[b, c, y0, x0] * (1.0 - fx) + image[b, c, y0, x1] * fx
    low = image[b, c, y1, x0] * (1.0 - fx) + image[b, c, y1, x1] * fx
    return top * (1.0 - fy) + low * fy


@wp.kernel
def _blur_k(image: wp.array4d(dtype=wp.float32), smear: wp.array(dtype=wp.float32), still: float,
            turned: int, turns: wp.array2d(dtype=wp.mat33), moved: int,
            exposure: wp.array(dtype=wp.float32), flow: wp.array4d(dtype=wp.float32),
            near: wp.array4d(dtype=wp.float32), size: int, samples: int,
            out: wp.array4d(dtype=wp.float32)):  # fmt: skip
    """sensor._blur_torch."""
    b, c, y, x = wp.tid()
    v = wp.vec2(0.0, 0.0)
    if moved != 0:
        v = wp.vec2(near[b, 0, y // size, x // size], near[b, 1, y // size, x // size])
    speed2 = wp.dot(v, v)
    if smear[b] * exposure[b] < still or (turned == 0 and speed2 == 0.0):
        out[b, c, y, x] = image[b, c, y, x]
        return
    total = float(0.0)  # (what a loop changes is declared so)
    for i in range(samples):
        s = ((float(i) + 0.5) / float(samples) - 0.5) * exposure[b]
        at = wp.vec2(float(x) + 0.5, float(y) + 0.5)
        if turned != 0:
            q = turns[b, i] * wp.vec3(at[0], at[1], 1.0)
            z = wp.max(q[2], 1.0e-6)
            at = wp.vec2(q[0] / z, q[1] / z)
        if moved == 0 or speed2 == 0.0:
            total = total + _bilinear(image, b, c, at)
            continue
        own = wp.vec2(flow[b, 0, y, x], flow[b, 1, y, x])
        value = _bilinear(image, b, c, at - s * own)
        over = at - s * v
        ix = int(wp.clamp(wp.floor(over[0]), 0.0, float(image.shape[3] - 1)))
        iy = int(wp.clamp(wp.floor(over[1]), 0.0, float(image.shape[2] - 1)))
        there = wp.vec2(flow[b, 0, iy, ix], flow[b, 1, iy, ix])
        if wp.dot(there, there) > 0.25 * speed2:
            weight = wp.clamp(1.5 - wp.length((there - v) * s), 0.0, 1.0)
            value = value + weight * (_bilinear(image, b, c, over) - value)
        total = total + value
    out[b, c, y, x] = total / float(samples)


@wp.kernel
def _turn_k(omega: wp.array(dtype=wp.vec3), exposure: wp.array(dtype=wp.float32),
            instants: wp.array(dtype=wp.float32), K: wp.array(dtype=wp.mat33),
            K_inv: wp.array(dtype=wp.mat33), out: wp.array2d(dtype=wp.mat33)):  # fmt: skip
    """sensor._turns_torch."""
    b, i = wp.tid()
    v = omega[b] * (instants[i] * exposure[b])
    angle = wp.length(v)
    p = 1.0 - angle * angle / 6.0
    q = 0.5
    if angle >= 1.0e-4:
        p = wp.sin(angle) / angle
        half = wp.sin(0.5 * angle) / angle
        q = 2.0 * half * half
    s = wp.skew(v)
    out[b, i] = K[b] * (wp.identity(n=3, dtype=wp.float32) + p * s + q * (s * s)) * K_inv[b]


@wp.kernel
def _veil_k(direction: wp.array(dtype=wp.vec3), light: wp.array2d(dtype=wp.float32),
            rates: wp.array(dtype=wp.float32), angles: wp.array(dtype=wp.float32),
            logs: wp.array(dtype=wp.float32), out: wp.array2d(dtype=wp.float32)):  # fmt: skip
    """sensor._veil_torch."""
    b, c = wp.tid()
    d = direction[b]
    angle = wp.degrees(wp.atan2(wp.sqrt(d[0] * d[0] + d[1] * d[1]), d[2]))
    i = int(1)
    while i < angles.shape[0] - 1 and angles[i] < angle:
        i = i + 1
    f = wp.clamp((angle - angles[i - 1]) / (angles[i] - angles[i - 1]), 0.0, 1.0)
    out[b, c] = wp.exp(logs[i - 1] + f * (logs[i] - logs[i - 1])) * light[b, c] * rates[c]


@wp.struct
class Meter:
    """sensor.Sensor._meter_numbers."""

    full: float
    black: float
    floor: float
    limit: float
    base: int
    above: int
    background: float
    bins: int
    stops: float
    level: float
    percentile: float
    gain: float
    max_up: float
    max_down: float
    start: float
    stop: float
    burnt: float
    min_lit: float
    weight: float
    shortest: float
    longest: float


@wp.kernel
def _count_k(image: wp.array4d(dtype=wp.float32), masked: int,
             mask: wp.array3d(dtype=wp.float32), m: Meter,
             counts: wp.array3d(dtype=wp.int32)):  # fmt: skip
    """Of the target's pixels (group 1) and the rest (0): the lit ones by bin, then the burnt ones
    and, of the target's, all (black space adds to no counter: all of it would to the same one)."""
    b, y, x = wp.tid()
    dn = image[b, 0, y, x]
    for c in range(1, image.shape[1]):
        dn = wp.max(dn, image[b, c, y, x])
    group = 0
    if masked != 0 and mask[b, y, x] > 0.5:
        group = 1
    signal = (dn - m.black) / m.full
    if signal > m.floor:
        stops = wp.log2(wp.max(signal, wp.pow(2.0, -m.stops))) / m.stops + 1.0
        at = int(wp.clamp(stops * float(m.bins), 0.0, float(m.bins - 1)))
        wp.atomic_add(counts, b, group, at, 1)
    if dn >= m.limit:
        wp.atomic_add(counts, b, group, m.bins, 1)
    if group == 1:
        wp.atomic_add(counts, b, 1, m.bins + 1, 1)


@wp.kernel
def _control_k(counts: wp.array3d(dtype=wp.int32), pixels: int,
               sums: wp.array2d(dtype=wp.float32), exposure: wp.array(dtype=wp.float32), m: Meter,
               moving: wp.array(dtype=wp.int32), ceiling: wp.array(dtype=wp.float32),
               anchor: wp.array2d(dtype=wp.float32), after: wp.array(dtype=wp.float32),
               level_of: wp.array(dtype=wp.float32),
               lit_of: wp.array(dtype=wp.float32)):  # fmt: skip
    """The rest of sensor._meter_torch: the state in place, and what comes of it."""
    b = wp.tid()
    share, own = 0.0, counts[b, 1, m.bins + 1]
    rest = pixels - own
    if own > 0:
        share = m.weight
    w0 = (1.0 - share) / float(wp.max(rest, 1))
    w1 = share / float(wp.max(own, 1))
    n0 = int(0)
    n1 = int(0)
    top = wp.log2(m.floor)
    top_seen = int(0)
    for k in range(m.bins):  # (from the brightest)
        i = m.bins - 1 - k
        n0 = n0 + counts[b, 0, i]
        n1 = n1 + counts[b, 1, i]
        if top_seen == 0 and w0 * float(n0) + w1 * float(n1) >= m.min_lit:
            top = ((float(i) + 0.5) / float(m.bins) - 1.0) * m.stops
            top_seen = 1
    # the background's bin, and from which bin on the rest of the image stands over it
    ground = int(0)
    n = rest - n0
    for i in range(m.bins):
        n = n + counts[b, 0, i]
        ground = i
        if float(n) >= m.background * float(rest):
            break
    first = wp.min(wp.max(ground, m.base) + m.above, m.bins - 1)
    over_it = int(0)
    for i in range(first, m.bins):
        over_it = over_it + counts[b, 0, i]
    if float(over_it) < m.min_lit * float(rest):
        first = 0
    else:
        n0 = over_it + 0
    total = w0 * float(n0) + w1 * float(n1)
    over = w0 * float(counts[b, 0, m.bins]) + w1 * float(counts[b, 1, m.bins])
    goal = m.percentile * total * (1.0 - 1.0e-6)
    at = int(0)
    n0 = int(0)
    n1 = int(0)
    for i in range(m.bins):
        if i >= first:
            n0 = n0 + counts[b, 0, i]
        n1 = n1 + counts[b, 1, i]
        at = i
        if w0 * float(n0) + w1 * float(n1) >= goal:
            break
    level = wp.pow(2.0, ((float(at) + 0.5) / float(m.bins) - 1.0) * m.stops)
    error = wp.log2(m.level / level)
    step = wp.clamp(m.gain * error, -m.max_down, m.max_up)
    size = wp.abs(error)
    moves = size > m.start or (moving[b] != 0 and size > m.stop)
    dark = total < m.min_lit
    blown = not dark and over > m.burnt * total
    burns = blown or (not dark and at == m.bins - 1)
    mean = wp.max(w0 * sums[b, 0] + w1 * sums[b, 1], 0.1)
    seen, met = wp.log2(mean), wp.log2(exposure[b])
    known = wp.isfinite(anchor[b, 0])
    more, longer = 0.0, 0.0
    if known:
        more = seen - anchor[b, 0]
        longer = met - anchor[b, 1]
    same = more > wp.min(longer, 0.0) - 1.0 and more < wp.max(longer, 0.0) + 1.0
    if known and top - anchor[b, 2] < wp.min(longer, 0.0) - 1.0:
        same = False
    if dark or (known and not same):
        ceiling[b] = wp.inf
        anchor[b, 0] = wp.inf
        anchor[b, 1] = wp.inf
        anchor[b, 2] = wp.inf
    elif not known or longer >= 0.1:
        anchor[b, 0] = seen
        anchor[b, 1] = met
        anchor[b, 2] = -wp.inf
        if top_seen != 0:
            anchor[b, 2] = top
    if burns:
        ceiling[b] = exposure[b] * wp.sqrt(0.5)
        anchor[b, 0] = wp.inf
        anchor[b, 1] = wp.inf
        anchor[b, 2] = wp.inf
    if dark:
        step = m.max_up + 0.0  # (a value, not the struct's field)
        moves = True
        level = 0.0
    elif blown:
        step = -m.max_down
        moves = True
    if not moves:
        step = 0.0
    moving[b] = int(moves)
    opened = wp.min(exposure[b] * wp.pow(2.0, step), ceiling[b])
    after[b] = wp.clamp(opened, m.shortest, m.longest)
    level_of[b] = level
    lit_of[b] = total


def _struct(kind, values):
    if values is None:
        return None
    _warp()
    p = kind()
    for name, value in values.items():
        setattr(p, name, value)
    return p


def numbers(values):
    return _struct(Numbers, values)


def meter_numbers(values):
    return _struct(Meter, values)


def _run(kernel, dim, device, inputs):
    """A launch; the tensors among `inputs` go as arrays."""
    launch = _launch.setdefault(str(device), Launcher())
    launch(kernel, dim, [wp.from_torch(v) if torch.is_tensor(v) else v for v in inputs],
           device=wp.device_from_torch(device), stream=_stream(device))  # fmt: skip


def _new(kernel, image, inputs):
    out = torch.empty_like(image)
    _run(kernel, tuple(image.shape), image.device, [*inputs, out])
    return out


def collect(rate, exposure, pixels, env, episode, step, p):
    rate = rate.contiguous()
    return _new(_collect_k, rate, [rate, exposure, pixels, env, episode, step, p])


def read(charge, pixels, env, episode, step, p):
    return _new(_read_k, charge, [charge, pixels, env, episode, step, p])


def bleed_around(charge, full, steps):
    other = torch.empty_like(charge)
    for _ in range(steps):
        _run(_bleed_k, tuple(charge.shape), charge.device, [charge, full, other])
        charge, other = other, charge
    return charge  # (the reading takes what is still over the well)


def turns(omega, exposure, instants, K, K_inv):
    b, n = len(omega), len(instants)
    out = torch.empty((b, n, 3, 3), device=omega.device)
    arrays = [wp.from_torch(omega.contiguous(), dtype=wp.vec3), exposure, instants,
              *(wp.from_torch(m.contiguous(), dtype=wp.mat33) for m in (K, K_inv, out))]
    _run(_turn_k, (b, n), omega.device, arrays)
    return out


def veil(direction, light, rates, angles, logs):
    out = torch.empty(tuple(light.shape), device=light.device)
    direction = wp.from_torch(direction.contiguous(), dtype=wp.vec3)
    _run(_veil_k, tuple(light.shape), light.device,
         [direction, light.contiguous(), rates, angles, logs, out])  # fmt: skip
    return out


def blur(image, exposure, smear, turns, flow, near, size, samples, still):
    image = image.contiguous()
    if turns is not None:
        turns = wp.from_torch(turns.contiguous(), dtype=wp.mat33)
    if flow is not None:
        flow, near = flow.contiguous(), near.contiguous()
    return _new(_blur_k, image, [image, smear, still, int(turns is not None), turns,
                                 int(flow is not None), exposure, flow, near, size,
                                 samples])  # fmt: skip


def meter(image, sums, exposure, mask, moving, ceiling, anchor, m):
    """(the next exposure, whether it moves, its ceiling and anchor, the level, the share lit)."""
    b, _, h, w = image.shape
    counts = torch.zeros((b, 2, m.bins + 2), dtype=torch.int32, device=image.device)
    if mask is not None:
        mask = mask.to(torch.float32).contiguous()
    _run(_count_k, (b, h, w), image.device, [image, int(mask is not None), mask, m, counts])
    moving, ceiling, anchor = moving.to(torch.int32), ceiling.clone(), anchor.clone()
    after, level, lit = (torch.empty_like(exposure) for _ in range(3))
    _run(_control_k, (b,), image.device, [counts, h * w, sums, exposure, m, moving, ceiling, anchor,
                                          after, level, lit])  # fmt: skip
    return after, moving != 0, ceiling, anchor, level, lit
