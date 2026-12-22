"""The Earth's samples reused from frame to frame on a lattice anchored to the ground
(`EarthRenderer(reuse="world")`, `orbital-earth serve --reuse world`).

A camera moving smoothly over the Earth sees nearly the same ground from one frame to the next.
Each frame here traces one ray for every two pixels, not on the pixel grid but on a lattice of
points fixed on the ground: the image grid of an anchor camera, SPAN = 2 px wide in x, offset by
one of CLASSES = 32 sub-pixel classes (a 4 x 4 Bayer order in each half of the step), one class a
frame. Over 32 frames every pixel's ground is sampled at 16 offsets, as 4 x 4 rays a pixel would,
and each frame's image is resolved from the last 32 frames' samples (their 2 x 2 lattice points
around the pixel's ground point, tent weights in this frame's pixels, kernels below). Two things
the older samples miss are put right in the resolve:

- the parallax of the clouds (Ring.parallax): a cloud is not on the ground, and a camera further
  back on the course saw it over another point of it (over 32 frames in low orbit, tenths of a
  pixel). Each lattice sample keeps the height of what it saw (kernels.trace); a pixel's older
  samples are looked up where their cameras saw that height (the highest of the 3 x 3 samples
  around it: a cloud's edge moves with the cloud), in proportion to each camera's way back;
- the lag of the light (Ring.lag): the air's light and the clouds' change with the direction of
  view, and the samples are half a ring old on average. When a class comes round again, its new
  samples lie on the same ground points as the ones they replace: their difference over the time
  between them is the change a frame, averaged over tiles of LAG_TILE px (the ground's and the
  clouds' apart) and over the last frames, and added over the samples' mean age (the last rate
  measured holds for the 32 frames after a new anchor, whose points are others).

Where the history cannot hold, the frame's own rays are drawn instead, in one pass
(`_View._edge`):

- the limb's last ground (mu, the cosine of the incidence on the sphere, < 0.02; blended into the
  reuse up to 0.04): 2 x 2 rays a pixel each frame;
- the space within 40 px of the Earth (the air's glow over the limb): 2 x 2 rays a pixel;
- the Earth's edge, 5 px on each side: 4 x 4 rays a pixel;
- the trail: ground just uncovered (an engine's vehicle moved, the frame's border) whose
  history covers less than half of a full one: 2 x 2 rays a pixel.

The lattice stays on the ground while the view moves, so its points drift from this frame's pixel
grid: seen in perspective from elsewhere, they spread or crowd (J = du/dx, the anchor's pixels
per this frame's, departs from the identity: on a camera following its target in low orbit at
1.6 px a frame, the larger |log| of its singular values grows ~0.0016 a frame, the lattice
coarser along the track). A tent in the anchor's pixels then blurs the image by the lattice's
spread: the error grew with the move since the anchor and passed production's after ~120 px.
The tent is taken in this frame's pixels instead (the lattice's offsets carried by J^-1, J from
the neighbouring pixels' anchor positions), and the lattice is anchored again when it has
deformed too far for its density (`deformation`, over REANCHOR_DEFORM = 0.2: a lattice ~1.22
times coarser or finer) or when more than 1 % of the ground in view lies off its tables
(`off_lattice`: the image and PAD around it). The new samples are then taken on the new anchor's
lattice and the ring's own stay until they leave it, 32 frames later: the resolve reads both
lattices meanwhile (Ring.move_anchor), and no frame renders more than its own class.

The ring starts afresh (its 32 classes rendered anew) after a cut and at the start. A cut: a move
of more than 8 px a frame (on a 16 x 9 grid of the image's points on the sphere), or a change of
the light the ring's samples would keep (a fade of the old light over 32 frames): the Sun moved
in the Earth's frame more than SUN_SPAN_DEG / 32 since the last frame (0.0021 deg: the hour 0.5 s
further; a jump of the hour of 4 s at the terminator left the error under production's, 12 s did
not), or the night side's emissions switched. The camera's exposure is applied after, on the
linear radiance (`compose`): it needs no cut. `reanchor`: "spread" (default) builds the new
ring 2 classes a frame beside the old one (production's render serves from a cut until the new
ring is whole: 15 frames, the 16th the new ring's), so that no frame renders more than 3 classes;
"whole" renders the 32 classes in the frame that needs them (production's render for the frame of
a cut). A change of the image's size or of its intrinsics (another camera's, a zoom) is a cut
too. A cut right after a cut (two cameras alternated on one renderer, of the same size or not, a
zoom or a view that jumps every frame) has production's render serve alone, no lattice begun for
a view the next frame leaves: the reuse holds one view's history. While under 2 % of a 64 x 36
grid of the image's rays meets the ground with mu >= 0.04 (nothing to reuse), production's render
serves (back to the reuse over 2.5 %).

A sample is reused as the ground point's light seen from another frame's camera. In low orbit at
30 frames a second the view turns ~0.03 deg a frame; with frames far apart in time it turns more,
and the reuse's error grows with it (at 0.25 s a frame it is over production's, its flicker still
under).

A frame takes over production's: the request's supersampling is replaced by the above. The
ring holds 32 frames of half the image and lattice tables, ~630 MiB at 1920 x 1080 (twice with
"spread").
"""

import numpy as np
import torch
import warp as wp

from ..constants import EARTH_RADIUS
from ..frames import Camera, as_utc, sun_direction

SPAN = 2  # the lattice's step in x (px): one ray for SPAN pixels a frame
CLASSES = 16 * SPAN  # the ring's frames: 16 samples a pixel
# the classes' offsets in the lattice's step, in the order of a 4 x 4 Bayer matrix of the pixel,
# each of its places in the step's SPAN pixels in turn (each run of frames spread over the step)
_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
_PLACES = [None] * 16
for _r in range(4):
    for _c in range(4):
        _PLACES[_BAYER[_r, _c]] = ((_c + 0.5) / 4 - 0.5, (_r + 0.5) / 4 - 0.5)
OFFSETS = [((_k + _x + 0.5) / SPAN - 0.5, _y) for _x, _y in _PLACES for _k in range(SPAN)]

REANCHOR_OFF = 0.01  # the ground off the lattice's tables that anchors again (see off_lattice)
JUMP_PX = 8.0  # a move larger than this a frame: production's render, then a new anchor
TRAIL_COVERAGE = 0.5  # uncovered ground with less history than this: its own rays
HALO_PX = 40  # the space around the Earth drawn with its own rays
LIMB_MU = 0.02  # the last ground: own rays below LIMB_MU, blended up to LIMB_MU + LIMB_BLEND
LIMB_BLEND = 0.02
RIM_PX = 5  # the Earth's edge: RIM_SS x RIM_SS own rays within RIM_PX of it
RIM_SS = 4
EDGE_SS = 2  # the halo's, the grazing band's and the trail's own rays: EDGE_SS x EDGE_SS
REANCHOR_DEFORM = 0.2  # the lattice's deformation that anchors again (see deformation)
REANCHOR_WARM = CLASSES  # "whole": all the classes (shared tables/setup via fill.rerun)
SUN_SPAN_DEG = 0.066  # the Sun's move over the ring's frames that they may keep (see _light)
SURFACE_MIN = 0.02  # the ground worth the reuse under which production's render serves
SURFACE_HYSTERESIS = 1.25
SPREAD = 2  # "spread": the new lattice's classes rendered a frame
INTMAX = 2147483647
RADIUS = float(EARTH_RADIUS)  # (in the single precision kernels)
PAD = 256  # the lattice tables' margin around the image (lattice points off the image)
LAG_TILE = 32  # the lag's correction: the change of the samples averaged over tiles (px)
LAG_STEP = 2  # of one row of samples in LAG_STEP
LAG_KEEP = 0.8  # and over frames (the part of the last frames' rate kept)
SCALED = True  # the resolve's tent in this frame's pixels (False: in the anchor's)


# --- host geometry (float64) ------------------------------------------------------------------


def camera_of(camera, stretch, when=None):
    """(origin, axes, intrinsics) of `camera` at `when` in the rendering space (z stretched by
    `stretch`): an image position x (pixel centres at + 1/2) has the ray axes K^-1 (x, 1)."""
    s = np.diag([1.0, 1.0, stretch])
    position, rotation = camera.in_ecef(when)
    return (s @ np.asarray(position, float), s @ np.asarray(rotation, float),
            np.asarray(camera.K, float))  # fmt: skip


def lattice_of(cam):
    """The camera of the lattice's samples: `cam`'s view, its pixels SPAN wide."""
    o, m, k = cam
    return o, m, np.diag([1.0 / SPAN, 1.0, 1.0]) @ k


def _rays(cam, xy):
    o, m, k = cam
    uv = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    d = (m @ (np.linalg.inv(k) @ uv.T)).T
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def _hit(o, d):
    b = d @ o
    disc = b * b - (o @ o - EARTH_RADIUS * EARTH_RADIUS)
    t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), -b)
    return o + t[:, None] * d, disc > 0


def _reproject(src, dst, xy):
    """The image positions in `dst` of the ground points the rays of `src` at `xy` meet, and
    whether they meet it and lie in front of `dst`."""
    o, d = _rays(src, xy)
    x, hit = _hit(o, d)
    o2, m2, k2 = dst
    v = np.linalg.solve(m2, (x - o2).T)
    uv = k2 @ v
    return (uv[:2] / uv[2]).T, hit & (uv[2] > 0)


def _grid(w, h, nx, ny):
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * w / nx, (np.arange(ny) + 0.5) * h / ny)
    return np.stack([gx.ravel(), gy.ravel()], 1)


def jump_px(a, b, w, h):
    """The largest move between cameras `a` and `b` of a 16 x 9 grid of the image's points on
    the sphere (inf: none of them on it)."""
    xy = _grid(w, h, 16, 9)
    p, ok = _reproject(a, b, xy)
    return float(np.linalg.norm(p - xy, axis=1)[ok].max()) if ok.any() else float("inf")


def deformation(anchor, cam, w, h):
    """How far the anchor's lattice is from this camera's pixel grid: over a 32 x 18 grid of the
    image's rays that meet the ground with mu >= LIMB_MU + LIMB_BLEND, the 95th percentile of
    the larger |log| of the singular values of J = du/dx (the anchor's pixels per this camera's:
    a lattice coarser than the pixels below 1, finer above); 0 without such ground."""
    xy = _grid(w, h, 32, 18)
    o, d = _rays(cam, xy)
    x, hit = _hit(o, d)
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    g = hit & (((x - o) * d).sum(1) > 0) & (-(d * n).sum(1) >= LIMB_MU + LIMB_BLEND)
    if not g.any():
        return 0.0
    xy, e = xy[g], 0.5
    ex, ey = np.array([e, 0.0]), np.array([0.0, e])
    jx = (_reproject(cam, anchor, xy + ex)[0] - _reproject(cam, anchor, xy - ex)[0]) / (2 * e)
    jy = (_reproject(cam, anchor, xy + ey)[0] - _reproject(cam, anchor, xy - ey)[0]) / (2 * e)
    sv = np.linalg.svd(np.stack([jx, jy], -1), compute_uv=False)
    return float(np.percentile(np.abs(np.log(np.maximum(sv, 1e-9))).max(1), 95))


def off_lattice(anchor, cam, w, h):
    """The fraction of the ground this camera sees (a 64 x 36 grid of its rays) that lies off the
    anchor's lattice: outside its image and PAD around it, or behind it. No sample of it is kept:
    its pixels have their own rays in every frame."""
    xy = _grid(w, h, 64, 36)
    o, d = _rays(cam, xy)
    x, hit = _hit(o, d)
    g = hit & (((x - o) * d).sum(1) > 0)
    if not g.any():
        return 0.0
    p, front = _reproject(cam, anchor, xy[g])
    on = front & (np.abs(p - [w / 2, h / 2]) < [w / 2 + PAD, h / 2 + PAD]).all(1)
    return 1.0 - float(np.mean(on))


def surface(cam, w, h):
    """The fraction of a 64 x 36 grid of the image's rays that meet the sphere in front of the
    camera with mu >= LIMB_MU + LIMB_BLEND: the ground the reuse serves (space and the limb
    cost it at least what they cost production)."""
    o, d = _rays(cam, _grid(w, h, 64, 36))
    x, hit = _hit(o, d)
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    mu = -(d * n).sum(1)
    front = ((x - o) * d).sum(1) > 0
    return float(np.mean(hit & front & (mu >= LIMB_MU + LIMB_BLEND)))


def _dilate(mask, r):
    m = mask.float()[None, None]
    m = torch.nn.functional.max_pool2d(m, (1, 2 * r + 1), 1, (0, r))
    m = torch.nn.functional.max_pool2d(m, (2 * r + 1, 1), 1, (r, 0))
    return m[0, 0] > 0


# --- the ring's kernels -----------------------------------------------------------------------


@wp.kernel
def _coords(o: wp.vec3d, mki: wp.mat33d, ao: wp.vec3d, aa: wp.mat33d, width: int,
            rad: wp.float64, u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32),
            mu: wp.array(dtype=float)):  # fmt: skip
    """Per pixel of a camera (origin `o`, rays mki (x, 1)): the anchor's image position u of
    the ground point its centre's ray meets, whether it meets the sphere (in front of the
    anchor) and the cosine of the incidence there."""
    i = wp.tid()
    row = i // width
    col = i - row * width
    half = wp.float64(0.5)
    zero = wp.float64(0.0)
    uv = wp.vec3d(wp.float64(col) + half, wp.float64(row) + half, wp.float64(1.0))
    d = mki @ uv
    d = d / wp.length(d)
    b = wp.dot(d, o)
    disc = b * b - (wp.dot(o, o) - rad * rad)
    good = int(0)
    uu = wp.vec2d(zero, zero)
    m = float(0.0)
    if disc > zero:
        t = -b - wp.sqrt(disc)
        if t > zero:
            x = o + t * d
            m = float(-wp.dot(d, x) / wp.length(x))
            v = aa @ (x - ao)
            if v[2] > zero:
                uu = wp.vec2d(v[0] / v[2], v[1] / v[2])
                good = 1
    u[i] = uu
    ok[i] = good
    mu[i] = m


@wp.func
def _on_sphere(o: wp.vec3, d: wp.vec3, c: float):
    """The distance to the sphere |o|^2 - c along d from o (c > 0: outside it); -1: none."""
    b = wp.dot(d, o)
    disc = b * b - c
    if disc <= 0.0:
        return -1.0
    return -b - wp.sqrt(disc)


@wp.kernel
def _parallax(o: wp.vec3, mki: wp.mat33, old: wp.vec3, c_now: float, c_old: float, ao: wp.vec3,
              aa: wp.mat33, width: int, span: int, lw: int, lh: int, height: wp.array(dtype=float),
              ok: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.vec2)):  # fmt: skip
    """Per pixel of the camera (o, mki): how far from its ground point, on the anchor's image, a
    camera at `old` sampled what the pixel sees, at `height` over the ground (the highest of the
    lattice camera's 3 x 3 pixels around: a cloud's edge moves with the cloud; 0 on the ground).
    `c_now`, `c_old`: |o|^2 - R^2 of each."""
    i = wp.tid()
    out[i] = wp.vec2(0.0, 0.0)
    if ok[i] == 0:
        return
    row = i // width
    col = i - row * width
    lc = col // span
    h = float(0.0)
    for y in range(wp.max(row - 1, 0), wp.min(row + 2, lh)):
        for x in range(wp.max(lc - 1, 0), wp.min(lc + 2, lw)):
            h = wp.max(h, height[y * lw + x])
    if h <= 0.0:
        return
    d = wp.normalize(mki @ wp.vec3(float(col) + 0.5, float(row) + 0.5, 1.0))
    t0 = _on_sphere(o, d, c_now)
    th = _on_sphere(o, d, c_now - h * (2.0 * RADIUS + h))
    if t0 <= 0.0 or th <= 0.0:
        return
    d1 = wp.normalize((o - old) + th * d)
    t1 = _on_sphere(old, d1, c_old)
    if t1 <= 0.0:
        return
    v0 = aa @ ((o - ao) + t0 * d)
    v1 = aa @ ((old - ao) + t1 * d1)
    if v0[2] > 0.0 and v1[2] > 0.0:
        out[i] = wp.vec2(v1[0] / v1[2] - v0[0] / v0[2], v1[1] / v1[2] - v0[1] / v0[2])


@wp.func
def _lag_pixel(i: int, width: int, span: int, lw: int, tw: int, th: int, tile: float, age: float,
               rate: wp.array3d(dtype=float), height: wp.array(dtype=float),
               res: wp.array(dtype=wp.vec3)):  # fmt: skip
    """The change the ring's samples miss (Ring.rate, bilinear between the tiles, by their samples
    of the pixel's kind: ground or cloud) added to pixel `i`."""
    row = i // width
    col = i - row * width
    k = 0
    if height[row * lw + col // span] > 0.0:
        k = 4
    y = (float(row) + 0.5) / tile - 0.5
    x = (float(col) + 0.5) / tile - 0.5
    y0 = int(wp.floor(y))
    x0 = int(wp.floor(x))
    total = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for oy in range(2):
        ty = wp.clamp(y0 + oy, 0, th - 1)
        wy = 1.0 - wp.abs(y - float(y0 + oy))
        for ox in range(2):
            tx = wp.clamp(x0 + ox, 0, tw - 1)
            w = wy * (1.0 - wp.abs(x - float(x0 + ox)))
            total = total + w * wp.vec4(rate[k, ty, tx], rate[k + 1, ty, tx], rate[k + 2, ty, tx],
                                        rate[k + 3, ty, tx])  # fmt: skip
    f = age / wp.max(total[3], 1.0e-3)
    v = res[i]
    res[i] = wp.vec3(wp.max(v[0] + f * total[0], 0.0), wp.max(v[1] + f * total[1], 0.0),
                     wp.max(v[2] + f * total[2], 0.0))  # fmt: skip


@wp.kernel
def _lag(width: int, span: int, lw: int, tw: int, th: int, tile: float, age: float,
         rate: wp.array3d(dtype=float), height: wp.array(dtype=float),
         res: wp.array(dtype=wp.vec3)):  # fmt: skip
    _lag_pixel(wp.tid(), width, span, lw, tw, th, tile, age, rate, height, res)


@wp.kernel
def _lag_list(idx: wp.array(dtype=wp.int32), width: int, span: int, lw: int, tw: int, th: int,
              tile: float, age: float, rate: wp.array3d(dtype=float),
              height: wp.array(dtype=float), res: wp.array(dtype=wp.vec3)):  # fmt: skip
    _lag_pixel(idx[wp.tid()], width, span, lw, tw, th, tile, age, rate, height, res)


@wp.func
def _cell(u: wp.vec2d, c: wp.vec2d, ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: wp.vec2i,
          tw: int, th: int):  # fmt: skip
    """The table index of the lattice point of class c a sample at u traced (-1: none, the
    kernel traced the pixel's own ray there, or off the table)."""
    half = wp.float64(0.5)
    ax = wp.floor(u[0] - c[0])
    ay = wp.floor(u[1] - c[1])
    d2 = amki @ wp.vec3d(ax + half + c[0], ay + half + c[1], wp.float64(1.0))
    d2 = d2 / wp.length(d2)
    b2 = wp.dot(d2, ao)
    if b2 * b2 - (wp.dot(ao, ao) - rad * rad) <= wp.float64(0.0):
        return -1
    ix = int(ax) + pad[0]
    iy = int(ay) + pad[1]
    if ix < 0 or ix >= tw or iy < 0 or iy >= th:
        return -1
    return iy * tw + ix


@wp.kernel
def _push(u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), c: wp.vec2d,
          ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: wp.vec2i, tw: int, th: int,
          slot: int, table: wp.array2d(dtype=wp.int32)):  # fmt: skip
    """A frame's samples into its slot's table: each lattice point the least pixel index
    that sampled it (atomic_min: the same whatever the threads' order)."""
    i = wp.tid()
    if ok[i] == 0:
        return
    cell = _cell(u[i], c, ao, amki, rad, pad, tw, th)
    if cell >= 0:
        wp.atomic_min(table, slot, cell, i)


@wp.kernel
def _changes(lw: int, step: int, u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32),
             c: wp.vec2d, ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: wp.vec2i, tw: int,
             th: int, slot: int, table: wp.array2d(dtype=wp.int32),
             frames: wp.array3d(dtype=wp.bfloat16), taken: wp.array(dtype=wp.vec3),
             out: wp.array(dtype=wp.vec4)):  # fmt: skip
    """Per pixel of one row in `step`: its new sample less the slot's own of the same lattice
    point (the same ground point, a ring before), and 1; zeros where the slot has none."""
    at = wp.tid()
    i = at + (at // lw) * lw * (step - 1)
    out[at] = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if ok[i] == 0:
        return
    cell = _cell(u[i], c, ao, amki, rad, pad, tw, th)
    if cell < 0:
        return
    q = table[slot, cell]
    if q == INTMAX:
        return
    out[at] = wp.vec4(taken[i][0] - float(frames[slot, q, 0]),
                      taken[i][1] - float(frames[slot, q, 1]),
                      taken[i][2] - float(frames[slot, q, 2]), 1.0)  # fmt: skip


@wp.kernel
def _push_list(idx: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.vec2d),
               ok: wp.array(dtype=wp.int32), c: wp.vec2d, ao: wp.vec3d, amki: wp.mat33d,
               rad: wp.float64, pad: wp.vec2i, tw: int, th: int, slot: int,
               table: wp.array2d(dtype=wp.int32)):  # fmt: skip
    """_push of the pixels `idx` alone."""
    i = idx[wp.tid()]
    if ok[i] == 0:
        return
    cell = _cell(u[i], c, ao, amki, rad, pad, tw, th)
    if cell >= 0:
        wp.atomic_min(table, slot, cell, i)


@wp.func
def _du(u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), i: int, step: int,
        lo: int, hi: int, at: int, unit: wp.vec2d):  # fmt: skip
    """The change of the anchor position u per pixel from pixel i along a direction of the
    image (step: the index's, `at` the pixel's coordinate along it, lo..hi its range): central
    where both neighbours meet the ground, else one-sided, else `unit` (no neighbour)."""
    two = wp.float64(2.0)
    up = False
    down = False
    if at + 1 <= hi:  # (nested: the neighbour read only inside the image)
        if ok[i + step] == 1:
            up = True
    if at - 1 >= lo:
        if ok[i - step] == 1:
            down = True
    if up and down:
        return (u[i + step] - u[i - step]) / two
    if up:
        return u[i + step] - u[i]
    if down:
        return u[i] - u[i - step]
    return unit


@wp.func
def _to_pixels(u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), i: int, width: int,
               height: int, span: float, scaled: int):  # fmt: skip
    """M = J^-1 at pixel i, J = du/dx: an offset between lattice points in this frame's pixels."""
    if scaled == 1:
        row = i // width
        col = i - row * width
        one = wp.float64(1.0)
        zero = wp.float64(0.0)
        jx = _du(u, ok, i, 1, 0, width - 1, col, wp.vec2d(one / wp.float64(span), zero))
        jy = _du(u, ok, i, width, 0, height - 1, row, wp.vec2d(zero, one))
        det = jx[0] * jy[1] - jy[0] * jx[1]
        if det > zero:
            return wp.mat22(float(jy[1] / det), float(-jy[0] / det), float(-jx[1] / det),
                            float(jx[0] / det))  # fmt: skip
    return wp.mat22(span, 0.0, 0.0, 1.0)


@wp.func
def _resolve_pixel(i: int, u0: wp.array(dtype=wp.vec2d), ok0: wp.array(dtype=wp.int32),
                   u1: wp.array(dtype=wp.vec2d), ok1: wp.array(dtype=wp.int32), two: int,
                   par0: wp.array(dtype=wp.vec2), par1: wp.array(dtype=wp.vec2),
                   back: wp.array(dtype=float), frames: wp.array3d(dtype=wp.bfloat16),
                   tables: wp.array2d(dtype=wp.int32),
                   slots: wp.array(dtype=wp.vec2i), cls: wp.array(dtype=wp.vec2), n: int,
                   pad: wp.vec2i, tw: int, th: int, width: int, height: int, r0: float,
                   scaled: int, span: float, out: wp.array(dtype=wp.vec3),
                   cov: wp.array(dtype=float)):  # fmt: skip
    """Resolve one pixel `i` from the ring's n frames (`slots`: each one's slot and which of the
    two anchors its lattice is of; `two`: whether both are in the ring; `par0`, `par1`, `back`:
    where on each lattice the frame saw what the pixel sees, Ring.parallax)."""
    num = wp.vec3(0.0, 0.0, 0.0)
    den = float(0.0)
    num_u = wp.vec3(0.0, 0.0, 0.0)
    den_u = float(0.0)
    r1 = 1.0 - r0
    if ok0[i] == 1:
        m0 = _to_pixels(u0, ok0, i, width, height, span, scaled)
        # (positions split into cell and part: single precision in the frames' loop)
        c0x = int(wp.floor(u0[i][0]))
        c0y = int(wp.floor(u0[i][1]))
        f0 = wp.vec2(float(u0[i][0] - wp.floor(u0[i][0])), float(u0[i][1] - wp.floor(u0[i][1])))
        m1 = m0
        c1x = c0x
        c1y = c0y
        f1 = f0
        if two == 1:
            m1 = _to_pixels(u1, ok1, i, width, height, span, scaled)
            c1x = int(wp.floor(u1[i][0]))
            c1y = int(wp.floor(u1[i][1]))
            f1 = wp.vec2(float(u1[i][0] - wp.floor(u1[i][0])),
                         float(u1[i][1] - wp.floor(u1[i][1])))  # fmt: skip
        for j in range(n):
            s = slots[j][0]
            m = m0
            cx = c0x
            cy = c0y
            p = f0 + back[j] * par0[i]
            if slots[j][1] == 1:
                if ok1[i] == 0:
                    continue
                m = m1
                cx = c1x
                cy = c1y
                p = f1 + back[j] * par1[i]
            tx = p[0] - 0.5 - cls[j][0]
            ty = p[1] - 0.5 - cls[j][1]
            a0x = wp.floor(tx)
            a0y = wp.floor(ty)
            fx = tx - a0x
            fy = ty - a0y
            ix = cx + int(a0x) + pad[0]
            iy = cy + int(a0y) + pad[1]
            for oy in range(2):
                dy = float(oy) - fy
                qy = iy + oy
                for ox in range(2):
                    dx = float(ox) - fx
                    wx = wp.clamp((r1 - wp.abs(m[0, 0] * dx + m[0, 1] * dy)) / (r1 - r0), 0.0, 1.0)
                    wy = wp.clamp((r1 - wp.abs(m[1, 0] * dx + m[1, 1] * dy)) / (r1 - r0), 0.0, 1.0)
                    # (the history's coverage: the tent in the anchor's pixels, as unscaled)
                    ux = wp.clamp((r1 - span * wp.abs(dx)) / (r1 - r0), 0.0, 1.0)
                    uy = wp.clamp((r1 - wp.abs(dy)) / (r1 - r0), 0.0, 1.0)
                    if wx * wy == 0.0 and ux * uy == 0.0:
                        continue
                    qx = ix + ox
                    if qx >= 0 and qx < tw and qy >= 0 and qy < th:
                        q = tables[s, qy * tw + qx]
                        if q != INTMAX:
                            w = wx * wy
                            v = wp.vec3(float(frames[s, q, 0]), float(frames[s, q, 1]),
                                        float(frames[s, q, 2]))  # fmt: skip
                            num = num + w * v
                            den = den + w
                            num_u = num_u + ux * uy * v
                            den_u = den_u + ux * uy
    if den > 1.0e-3:
        out[i] = num / den
    else:  # (no sample within this frame's tent: the anchor's)
        out[i] = num_u / wp.max(den_u, 1.0e-12)
    cov[i] = den_u * span / wp.max(float(n), 1.0e-12)


@wp.kernel
def _resolve(u0: wp.array(dtype=wp.vec2d), ok0: wp.array(dtype=wp.int32),
             u1: wp.array(dtype=wp.vec2d), ok1: wp.array(dtype=wp.int32), two: int,
             par0: wp.array(dtype=wp.vec2), par1: wp.array(dtype=wp.vec2),
             back: wp.array(dtype=float), frames: wp.array3d(dtype=wp.bfloat16),
             tables: wp.array2d(dtype=wp.int32),
             slots: wp.array(dtype=wp.vec2i), cls: wp.array(dtype=wp.vec2), n: int,
             pad: wp.vec2i, tw: int, th: int, width: int, height: int, r0: float, scaled: int,
             span: float, out: wp.array(dtype=wp.vec3), cov: wp.array(dtype=float)):  # fmt: skip
    """Per pixel: the samples of the ring's n frames at the 2 x 2 lattice points of each one's
    class around the pixel's ground point, weighted by a tent of plateau r0."""
    _resolve_pixel(wp.tid(), u0, ok0, u1, ok1, two, par0, par1, back, frames,
                   tables, slots, cls, n, pad, tw, th, width, height, r0, scaled, span, out,
                   cov)  # fmt: skip


@wp.kernel
def _resolve_list(idx: wp.array(dtype=wp.int32), u0: wp.array(dtype=wp.vec2d),
                  ok0: wp.array(dtype=wp.int32), u1: wp.array(dtype=wp.vec2d),
                  ok1: wp.array(dtype=wp.int32), two: int, par0: wp.array(dtype=wp.vec2),
                  par1: wp.array(dtype=wp.vec2), back: wp.array(dtype=float),
                  frames: wp.array3d(dtype=wp.bfloat16),
                  tables: wp.array2d(dtype=wp.int32), slots: wp.array(dtype=wp.vec2i),
                  cls: wp.array(dtype=wp.vec2), n: int, pad: wp.vec2i, tw: int, th: int,
                  width: int, height: int, r0: float, scaled: int, span: float,
                  out: wp.array(dtype=wp.vec3), cov: wp.array(dtype=float)):  # fmt: skip
    """_resolve of the pixels `idx` alone (in-place into `out` and `cov`)."""
    _resolve_pixel(idx[wp.tid()], u0, ok0, u1, ok1, two, par0, par1, back, frames,
                   tables, slots, cls, n, pad, tw, th, width, height, r0, scaled, span, out,
                   cov)  # fmt: skip


@wp.func
def _assemble_pixel(i: int, earth: wp.array(dtype=wp.uint8), cov: wp.array(dtype=float),
                    res: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3),
                    edge: wp.array(dtype=wp.vec3), trail: wp.array(dtype=wp.uint8),
                    limb: wp.array(dtype=wp.uint8), limb_w: wp.array(dtype=float),
                    halo: wp.array(dtype=wp.uint8), rim: wp.array(dtype=wp.uint8),
                    has_hidden: int, hidden: wp.array(dtype=wp.uint8),
                    image: wp.array(dtype=wp.vec3)):  # fmt: skip
    """Single-pixel fused assembly of resolved, single-ray, trail, limb, halo, rim and hidden."""
    if has_hidden != 0 and hidden[i] != wp.uint8(0):
        image[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    if halo[i] != wp.uint8(0) or rim[i] != wp.uint8(0):
        image[i] = edge[i]
        return
    c = cov[i]
    val = out[i]
    if earth[i] != wp.uint8(0) and c > 0.0:
        val = res[i]
    if trail[i] != wp.uint8(0):
        val = edge[i]
    if limb[i] != wp.uint8(0):
        w = float(0.0)
        if c > 0.0:
            w = limb_w[i]
        val = w * val + (1.0 - w) * edge[i]
    image[i] = val


@wp.kernel
def _assemble_kernel(earth: wp.array(dtype=wp.uint8), cov: wp.array(dtype=float),
                     res: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3),
                     edge: wp.array(dtype=wp.vec3), trail: wp.array(dtype=wp.uint8),
                     limb: wp.array(dtype=wp.uint8), limb_w: wp.array(dtype=float),
                     halo: wp.array(dtype=wp.uint8), rim: wp.array(dtype=wp.uint8),
                     has_hidden: int, hidden: wp.array(dtype=wp.uint8),
                     image: wp.array(dtype=wp.vec3)):  # fmt: skip
    """Single-pass fused assembly of resolved, single-ray, trail, limb, halo, rim and hidden."""
    _assemble_pixel(wp.tid(), earth, cov, res, out, edge, trail, limb, limb_w, halo, rim,
                    has_hidden, hidden, image)  # fmt: skip


@wp.kernel
def _assemble_list_kernel(idx: wp.array(dtype=wp.int32), earth: wp.array(dtype=wp.uint8),
                          cov: wp.array(dtype=float), res: wp.array(dtype=wp.vec3),
                          out: wp.array(dtype=wp.vec3), edge: wp.array(dtype=wp.vec3),
                          trail: wp.array(dtype=wp.uint8), limb: wp.array(dtype=wp.uint8),
                          limb_w: wp.array(dtype=float), halo: wp.array(dtype=wp.uint8),
                          rim: wp.array(dtype=wp.uint8), has_hidden: int,
                          hidden: wp.array(dtype=wp.uint8),
                          image: wp.array(dtype=wp.vec3)):  # fmt: skip
    """_assemble_kernel of the pixels `idx` alone (in-place into `image`)."""
    _assemble_pixel(idx[wp.tid()], earth, cov, res, out, edge, trail, limb, limb_w, halo, rim,
                    has_hidden, hidden, image)  # fmt: skip


class Ring:
    """The last CLASSES frames' samples on the lattice of an anchor camera: their images
    (slot x pixels x 3, bfloat16) and per slot the table of the pixel that sampled each lattice
    point (int32, the image and PAD around it)."""

    def __init__(self, width, height, anchor, device):
        self.w, self.h = width, height
        self.n = width * height
        self.lw = -(-width // SPAN)  # the lattice camera's image: SPAN pixels wide each
        self.ln = self.lw * height
        self.pad = wp.vec2i(PAD // SPAN, PAD)
        self.tw, self.th = self.lw + 2 * (PAD // SPAN), height + 2 * PAD
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        n = self.n
        self.frames = torch.zeros((CLASSES, self.ln, 3), dtype=torch.bfloat16, device=dev)
        self.tables = torch.full((CLASSES, self.tw * self.th), INTMAX, dtype=torch.int32,
                                 device=dev)  # fmt: skip
        self.us = [torch.zeros((n, 2), dtype=torch.float64, device=dev) for _ in range(2)]
        self.oks = [torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(2)]
        self.mu = torch.zeros(n, dtype=torch.float32, device=dev)
        self.out = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self.cov = torch.zeros(n, dtype=torch.float32, device=dev)
        self.edge_buf = torch.zeros((self.h, self.w, 3), dtype=torch.float32, device=dev)
        self.slots = torch.zeros((CLASSES, 2), dtype=torch.int32, device=dev)
        self.cls = torch.zeros((CLASSES, 2), dtype=torch.float32, device=dev)
        self.lu = torch.zeros((self.ln, 2), dtype=torch.float64, device=dev)
        self.lok = torch.zeros(self.ln, dtype=torch.int32, device=dev)
        self.lmu = torch.zeros(self.ln, dtype=torch.float32, device=dev)
        self.height = torch.zeros(self.ln, dtype=torch.float32, device=dev)  # what they see
        self.w_height = wp.from_torch(self.height)
        self.pars = [torch.zeros((n, 2), dtype=torch.float32, device=dev) for _ in range(2)]
        self.w_pars = [wp.from_torch(p, dtype=wp.vec2) for p in self.pars]
        self.back = torch.zeros(CLASSES, dtype=torch.float32, device=dev)
        self.w_back = wp.from_torch(self.back)
        self.w_lu = wp.from_torch(self.lu, dtype=wp.vec2d)
        self.w_lok = wp.from_torch(self.lok)
        self.w_lmu = wp.from_torch(self.lmu)
        self.w_frames = wp.from_torch(self.frames)
        self.w_tables = wp.from_torch(self.tables)
        self.w_us = [wp.from_torch(u, dtype=wp.vec2d) for u in self.us]
        self.w_oks = [wp.from_torch(ok) for ok in self.oks]
        self.w_mu = wp.from_torch(self.mu)
        self.w_out = wp.from_torch(self.out, dtype=wp.vec3)
        self.w_cov = wp.from_torch(self.cov)
        self.w_slots = wp.from_torch(self.slots, dtype=wp.vec2i)
        self.w_cls = wp.from_torch(self.cls, dtype=wp.vec2)
        # on torch's stream: ordered with the renderer's launches and torch's copies (none on
        # the CPU: Warp's CPU backend, for the tests)
        self.device = wp.device_from_torch(dev)
        self.stream = (wp.stream_from_torch(torch.cuda.current_stream(dev))
                       if dev.type == "cuda" else None)  # fmt: skip
        self._ring_key = None
        self.set_anchor(anchor)

    def set_anchor(self, anchor):
        """A new anchor camera (origin, axes, intrinsics): the ring emptied."""
        self.views = [None, None]  # the anchors' geometry: their lattices' samples in the ring
        self.now = 0  # the one the new samples are taken on
        self._place(anchor)
        self.ring = []  # (slot, class offset, anchor), oldest first
        self.count = 0
        self._ring_key = None
        self.time = 0  # frames since the anchor
        self.taken = {}  # slot -> (the frame its samples were taken in, their anchor)
        self.rate = None  # the samples' change a frame, by tiles (LAG_TILE)

    def _place(self, anchor):
        o, m, k = lattice_of(anchor)
        mki = m @ np.linalg.inv(k)
        self.views[self.now] = (wp.vec3d(*np.asarray(o, np.float64)), wp.mat33d(*mki.ravel()),
                                wp.mat33d(*np.linalg.inv(mki).ravel()))  # fmt: skip
        self.ao, self.amki, _ = self.views[self.now]
        self._key = None

    def both(self):
        """Whether the ring still holds samples of the anchor before this one."""
        return any(a != self.now for _, _, a in self.ring)

    def move_anchor(self, anchor):
        """The next samples on a new anchor's lattice, the ring's own kept until they leave it
        (not while `both`: the ring holds two lattices at most)."""
        self.now = 1 - self.now
        self._place(anchor)

    def coords(self, cam):
        """The pixels' anchor positions, ground hit and mu for camera `cam` (kept while the
        camera and the anchors are the same)."""
        key = tuple(np.asarray(v).tobytes() for v in cam)
        if key == self._key:
            return

        def launch(view, n, width, camera, u, ok, mu):
            o, m, k = camera
            wp.launch(_coords, dim=n,
                      inputs=[wp.vec3d(*np.asarray(o, np.float64)),
                              wp.mat33d(*(m @ np.linalg.inv(k)).ravel()), view[0], view[2], width,
                              wp.float64(EARTH_RADIUS), u, ok,
                              mu],
                      device=self.device, stream=self.stream)  # fmt: skip

        for a in ((1 - self.now, self.now) if self.both() else (self.now,)):
            launch(self.views[a], self.n, self.w, cam, self.w_us[a], self.w_oks[a], self.w_mu)
        launch(self.views[self.now], self.ln, self.lw, lattice_of(cam), self.w_lu, self.w_lok,
               self.w_lmu)  # fmt: skip
        self.ok = self.oks[self.now]
        self._key = key

    def push(self, frame, cam, c, mask=None):
        """A frame of class offset c (`mask`: (H, W) bool, the pixels it rendered; None: all)
        into the oldest slot; returns the slot."""
        slot = self.count % CLASSES
        self.count += 1
        self.coords(cam)
        ok = self.w_lok
        if mask is not None:
            self._okm = self.lok * mask.reshape(-1).to(torch.int32)
            ok = wp.from_torch(self._okm)
        then, on, _ = self.taken.get(slot, (self.time, self.now, None))
        age = self.time - then
        if age > 0 and on == self.now:  # (the same lattice: the same ground points)
            self._change(frame, c, ok, slot, age)
        self.taken[slot] = (self.time, self.now, np.asarray(cam[0], np.float64))
        self.frames[slot].copy_(frame.reshape(-1, 3))
        self.tables[slot].fill_(INTMAX)
        wp.launch(_push, dim=self.ln,
                  inputs=[self.w_lu, ok, wp.vec2d(float(c[0]), float(c[1])), self.ao, self.amki,
                          wp.float64(EARTH_RADIUS), self.pad, self.tw, self.th, slot,
                          self.w_tables], device=self.device, stream=self.stream)  # fmt: skip
        self.ring = [r for r in self.ring if r[0] != slot]
        self.ring.append((slot, (float(c[0]), float(c[1])), self.now))
        return slot

    def _change(self, frame, c, ok, slot, age):
        """The samples' change a frame (`rate`), from the new samples and the slot's own, `age`
        frames older, of the same ground points: averaged over tiles and frames."""
        rows = -(-self.h // LAG_STEP)
        d = torch.empty((rows * self.lw, 4), dtype=torch.float32, device=frame.device)
        wp.launch(_changes, dim=rows * self.lw,
                  inputs=[self.lw, LAG_STEP, self.w_lu, ok, wp.vec2d(float(c[0]), float(c[1])),
                          self.ao, self.amki, wp.float64(EARTH_RADIUS), self.pad, self.tw, self.th,
                          slot, self.w_tables, self.w_frames,
                          wp.from_torch(frame.reshape(-1, 3), dtype=wp.vec3),
                          wp.from_torch(d, dtype=wp.vec4)],
                  device=self.device, stream=self.stream)  # fmt: skip
        cloud = self.height.view(self.h, self.lw)[::LAG_STEP].reshape(-1, 1) > 0.0
        d = torch.cat([d * ~cloud, d * cloud], 1).view(rows, self.lw, 8).permute(2, 0, 1)[None]
        tile = torch.nn.functional.avg_pool2d(d, (LAG_TILE // LAG_STEP, LAG_TILE // SPAN),
                                              ceil_mode=True,
                                              count_include_pad=False)  # fmt: skip
        tile[:, :3] /= age
        tile[:, 4:7] /= age
        self.rate = tile if self.rate is None else self.rate * LAG_KEEP + tile

    def lag(self, res, idx=None):
        """What the ring's samples, `age` frames old on average, miss of this frame's light added
        to the image `res` (H, W, 3), in place (`idx`: to these pixels): their change a frame by
        their mean age."""
        ages = [self.time - self.taken[r[0]][0] for r in self.ring]
        age = sum(ages) / max(len(ages), 1)
        if self.rate is None or age <= 0:
            return
        rate = self.rate[0].contiguous()
        inputs = [self.w, SPAN, self.lw, rate.shape[2], rate.shape[1], float(LAG_TILE), float(age),
                  wp.from_torch(rate), self.w_height,
                  wp.from_torch(res.view(-1, 3), dtype=wp.vec3)]  # fmt: skip
        if idx is None:
            wp.launch(_lag, dim=self.n, inputs=inputs, device=self.device, stream=self.stream)
        elif idx.numel():
            wp.launch(_lag_list, dim=int(idx.numel()), inputs=[wp.from_torch(idx), *inputs],
                      device=self.device, stream=self.stream)  # fmt: skip

    def push_pixels(self, slot, frame, idx, cam, c):
        """The pixels `idx` (int32, on the device) of `frame` (this camera's, class c) into
        `slot`, the frame's own."""
        m = int(idx.numel())
        if m == 0:
            return
        self.coords(cam)
        idx_l = idx.long()
        self.frames[slot].index_copy_(
            0, idx_l, frame.reshape(-1, 3).index_select(0, idx_l).to(torch.bfloat16))
        self._idx = idx.to(torch.int32).contiguous()
        wp.launch(_push_list, dim=m,
                  inputs=[wp.from_torch(self._idx), self.w_lu, self.w_lok,
                          wp.vec2d(float(c[0]), float(c[1])), self.ao, self.amki,
                          wp.float64(EARTH_RADIUS), self.pad, self.tw, self.th, slot,
                          self.w_tables], device=self.device, stream=self.stream)  # fmt: skip

    def _lattices(self):
        """The resolve's first inputs: the anchors' positions of the pixels (the one the ring's
        entries call 0 first) and whether both are in use."""
        two = self.both()
        a, b = (0, 1) if two else (self.now, self.now)
        return (self.w_us[a], self.w_oks[a], self.w_us[b], self.w_oks[b], int(two),
                self.w_pars[a], self.w_pars[b], self.w_back)  # fmt: skip

    def parallax(self, cam):
        """The ring's cameras along the way from this one to the farthest (`back`), and how far
        that one's samples of what each pixel sees lie from the pixel's ground point (`pars`)."""
        o, m, k = cam
        o = np.asarray(o, np.float64)
        moves = np.stack([self.taken[r[0]][2] - o for r in self.ring])
        far = moves[np.argmax((moves * moves).sum(1))]
        d2, old = float(far @ far), o + far
        self.back[: len(moves)].copy_(torch.tensor(moves @ far / max(d2, 1e-12),
                                                   dtype=torch.float32))  # fmt: skip
        for a in ((0, 1) if self.both() else (self.now,)):
            if d2 < 1.0:
                self.pars[a].zero_()
                continue
            view = self.views[a]
            wp.launch(_parallax, dim=self.n,
                      inputs=[wp.vec3(*o), wp.mat33(*(m @ np.linalg.inv(k)).ravel()),
                              wp.vec3(*old), float(o @ o - EARTH_RADIUS**2),
                              float(old @ old - EARTH_RADIUS**2), wp.vec3(*view[0]),
                              wp.mat33(*np.asarray(view[2]).ravel()), self.w, SPAN, self.lw, self.h,
                              self.w_height, self.w_oks[a], self.w_pars[a]],
                      device=self.device, stream=self.stream)  # fmt: skip

    def _sync_ring_meta(self):
        n = len(self.ring)
        rkey = tuple(self.ring)
        if rkey != self._ring_key:
            self.slots[:n].copy_(torch.tensor([(s, a) for s, _, a in self.ring], dtype=torch.int32))
            self.cls[:n].copy_(torch.tensor([c for _, c, _ in self.ring], dtype=torch.float32))
            self._ring_key = rkey
        m = n // SPAN
        r0 = 0.25 if m < 8 else (0.32 if m < 16 else 0.375)  # the tent's plateau
        return n, float(r0)

    def resolve(self, cam):
        """The image (H, W, 3) and coverage (H, W) of camera `cam` from the ring."""
        self.coords(cam)
        n, r0 = self._sync_ring_meta()
        self.parallax(cam)
        wp.launch(_resolve, dim=self.n,
                  inputs=[*self._lattices(), self.w_frames, self.w_tables, self.w_slots,
                          self.w_cls, n, self.pad, self.tw, self.th, self.w, self.h, r0,
                          int(SCALED), float(SPAN), self.w_out, self.w_cov],
                  device=self.device, stream=self.stream)  # fmt: skip
        return self.out.view(self.h, self.w, 3), self.cov.view(self.h, self.w)

    def resolve_list(self, cam, idx, out, cov):
        """Resolve only pixels `idx` (int32) in-place into `out` (H, W, 3) and `cov` (H, W)."""
        m = int(idx.numel())
        if m == 0:
            return
        self.coords(cam)
        n, r0 = self._sync_ring_meta()
        self.parallax(cam)
        wp.launch(_resolve_list, dim=m,
                  inputs=[wp.from_torch(idx), *self._lattices(), self.w_frames, self.w_tables,
                          self.w_slots, self.w_cls, n, self.pad, self.tw, self.th, self.w, self.h,
                          r0, int(SCALED), float(SPAN),
                          wp.from_torch(out.view(-1, 3), dtype=wp.vec3),
                          wp.from_torch(cov.view(-1))],
                  device=self.device, stream=self.stream)  # fmt: skip


# --- a frame ----------------------------------------------------------------------------------


class _View:
    """One frame of the reuse: its class's samples rendered and pushed into the ring, the image
    resolved from the ring, the edge's own rays drawn, the image assembled (`image`); later(need)
    renders the pixels hidden then seen (EarthRenderer.render_behind's fill)."""

    def __init__(self, reuse, camera, when, chunk, night, hidden, ring, cam):
        self.reuse, self.camera, self.when, self.chunk, self.night = (reuse, camera, when, chunk,
                                                                     night)  # fmt: skip
        self.fast = reuse.renderer._fast
        self.ring, self.cam = ring, cam
        h, w = camera.height, camera.width
        self.hidden = None if hidden is None else hidden.reshape(h, w).bool()
        self.hid_u8 = None
        self.vis = None if hidden is None else ~self.hidden
        self.low = Camera(camera.position, camera.rotation,
                          np.diag([1.0 / SPAN, 1.0, 1.0]) @ np.asarray(camera.K, np.float64),
                          ring.lw, h, camera.frame)  # fmt: skip
        if hidden is not None:
            self.lhid = ~self._narrow(self.vis)
            self.hid_u8 = self.lhid.to(torch.uint8).contiguous()
        self.fill = None
        self.out = None
        self.edge_img = ring.edge_buf
        self.drawn_edge = None
        self.trail_mask = None
        self._halo_full = self._limb_full = self._rim_full = None
        self.halo_mask = self.limb_mask = self.rim_mask = self.limb_w = None

    def _narrow(self, mask):
        """(H, W) bool -> the lattice camera's (H, lw): where any of its SPAN pixels is."""
        if SPAN == 1:
            return mask
        m = torch.nn.functional.pad(mask, (0, self.ring.lw * SPAN - mask.shape[1]))
        return m.view(m.shape[0], self.ring.lw, SPAN).any(-1)

    def _wide(self, image):
        """The lattice camera's image (H, lw, 3) on the pixels (H, W, 3)."""
        if SPAN == 1:
            return image
        return image.repeat_interleave(SPAN, 1)[:, : self.ring.w].contiguous()

    def sample(self):
        """The next class of the reuse's anchor rendered and pushed into the ring."""
        r = self.reuse
        cls = OFFSETS[r.k % CLASSES]
        r.k += 1
        if self.fill is not None and hasattr(self.fill, "rerun"):
            self.fill.geo.lattice_c = self.fast.wp.vec2d(float(cls[0]), float(cls[1]))
            self.fill.rerun()
            out = self.out
        else:
            o, m, k = lattice_of(r.anchor)
            self.fast.lattice = (o, m, k, cls, float(np.asarray(self.camera.K)[0, 0]),
                                 self.camera, self.ring.w_height)
            try:
                out = self.fast.render(self.low, self.when, 1, None, self.chunk, None,
                                       self.night, True, 1.0, hidden=self.hid_u8)  # fmt: skip
            finally:
                self.fast.lattice = None
            self.fill = self.fast._fill
        if self.vis is not None:  # (the heights the ring keeps under a vehicle: another frame's)
            self.ring.height.masked_fill_(self.lhid.reshape(-1), 0.0)
        self.slot = self.ring.push(out, self.cam, cls,
                                   mask=None if self.vis is None else ~self.lhid)
        self.cls, self.out = cls, out

    def finish(self):
        """After the frame's sample: the resolve, the edge's rays and the image."""
        self.earth = self.ring.ok.view(self.camera.height, self.camera.width).bool()
        self.geo = self.fill.geo
        self.res, self.cov = self.ring.resolve(self.cam)
        self.ring.lag(self.res)
        self._halo_full = ~self.earth & _dilate(self.earth, HALO_PX)
        mu = self.ring.mu.view(self.earth.shape)
        self._limb_full = self.earth & (mu < LIMB_MU + LIMB_BLEND)
        self.limb_w = ((mu - LIMB_MU) / LIMB_BLEND).clamp(0.0, 1.0)
        self._rim_full = _dilate(self.earth, RIM_PX) & _dilate(~self.earth, RIM_PX)
        low = (self.cov < TRAIL_COVERAGE) & self.earth
        if self.vis is not None:
            low &= self.vis
        self._edge(self.vis, low)
        self.image = self._assemble()

    def _own(self, mask, n, dst):
        """The pixels `mask` with their own rays, n x n a pixel, written directly into `dst`
        at the masked pixels (no clone/copy of `self.out`)."""
        idx = torch.nonzero(mask.reshape(-1)).reshape(-1).to(torch.int32)
        if idx.numel() == 0:
            return
        g = self.geo
        keep = (g.lattice, g.ss, g.sub_width, g.first, g.width)
        k = np.asarray(self.camera.K, np.float64).copy()
        k[0, :] *= n
        k[1, :] *= n
        g.lattice, g.ss, g.sub_width, g.first = 0, int(n), int(self.camera.width) * int(n), 0
        g.width = int(self.camera.width)
        g.inv_k = self.fast.wp.mat33d(*np.linalg.inv(k).ravel())
        try:
            self.fill(mask, dst=dst, idx=idx)
        finally:
            g.lattice, g.ss, g.sub_width, g.first, g.width = keep
            g.inv_k = self.fast.wp.mat33d(*np.linalg.inv(self.low.K).ravel())

    def _edge(self, sel, trail):
        """Draw halo, grazing band, rim and trail (within `sel`) into `self.edge_img`."""
        halo = self._halo_full if sel is None else (self._halo_full & sel)
        limb = self._limb_full if sel is None else (self._limb_full & sel)
        rim = self._rim_full if sel is None else (self._rim_full & sel)
        self.halo_mask = halo
        self.limb_mask = limb
        self.rim_mask = rim
        self.trail_mask = trail
        edge2 = (limb | trail | halo) & ~rim
        self._own(edge2, EDGE_SS, self.edge_img)
        self._own(rim, RIM_SS, self.edge_img)
        self.drawn_edge = edge2 | rim

    def _assemble(self):
        image = torch.empty_like(self.edge_img)
        self.wout = self._wide(self.out)
        has_hid = 1 if self.hidden is not None else 0
        hid_u8 = (self.hidden if has_hid else self.earth).reshape(-1).view(torch.uint8)
        wp.launch(
            _assemble_kernel,
            dim=self.ring.n,
            inputs=[
                wp.from_torch(self.earth.reshape(-1).view(torch.uint8)),
                wp.from_torch(self.cov.reshape(-1)),
                wp.from_torch(self.res.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(self.wout.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(self.edge_img.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(self.trail_mask.reshape(-1).view(torch.uint8)),
                wp.from_torch(self.limb_mask.reshape(-1).view(torch.uint8)),
                wp.from_torch(self.limb_w.reshape(-1)),
                wp.from_torch(self.halo_mask.reshape(-1).view(torch.uint8)),
                wp.from_torch(self.rim_mask.reshape(-1).view(torch.uint8)),
                has_hid,
                wp.from_torch(hid_u8),
                wp.from_torch(image.reshape(-1, 3), dtype=wp.vec3),
            ],
            device=self.ring.device,
            stream=self.ring.stream,
        )
        return image

    def later(self, need, listed=None):
        """The pixels `need` (hidden then, seen now; `listed`: their indices, where they are
        known) rendered into `image`, in place; False, having done nothing, once the renderer
        has rendered another view (as render_behind's fill without the reuse)."""
        if self.fast._views != self.views:  # another view rendered since: its tables in place
            return False
        if listed is not None and listed.numel() == 0:
            return True
        need = need.reshape(self.hidden.shape).to(self.hidden.device).bool() & self.hidden
        need_idx = torch.nonzero(need.reshape(-1)).reshape(-1).to(torch.int32)
        if need_idx.numel() == 0:
            return True
        lneed = self._narrow(need) & self.lhid  # (the lattice's pixels not rendered yet)
        l_idx = torch.nonzero(lneed.reshape(-1)).reshape(-1).to(torch.int32)
        self.fill(lneed, idx=l_idx)
        self.ring.push_pixels(self.slot, self.out, l_idx, self.cam, self.cls)  # (the ground's)
        self.lhid = self.lhid & ~lneed
        self.wout = self._wide(self.out)
        self.vis = self.vis | need
        self.hidden = self.hidden & ~need
        # Re-resolve only `need` and its 2-pixel border (whose 2x2 tent could touch new samples)
        patch = _dilate(need, 2) & self.vis
        patch_idx = torch.nonzero(patch.reshape(-1)).reshape(-1).to(torch.int32)
        self.ring.resolve_list(self.cam, patch_idx, self.res, self.cov)
        self.ring.lag(self.res, patch_idx)
        # Update masks and draw own rays only for newly uncovered / newly low-coverage pixels
        halo_n = self._halo_full & need
        limb_n = self._limb_full & need
        rim_n = self._rim_full & need
        self.halo_mask = self.halo_mask | halo_n
        self.limb_mask = self.limb_mask | limb_n
        self.rim_mask = self.rim_mask | rim_n
        trail_p = (self.cov < TRAIL_COVERAGE) & self.earth & patch
        self.trail_mask = (self.trail_mask & ~patch) | trail_p
        edge2_new = ((halo_n | limb_n | trail_p) & ~self._rim_full) & ~self.drawn_edge
        rim_new = rim_n & ~self.drawn_edge
        self._own(edge2_new, EDGE_SS, self.edge_img)
        self._own(rim_new, RIM_SS, self.edge_img)
        self.drawn_edge = self.drawn_edge | edge2_new | rim_new
        # Assemble in-place ONLY on `patch_idx` using the exact same _assemble_pixel kernel
        if patch_idx.numel() > 0:
            earth_u8 = self.earth.reshape(-1).view(torch.uint8)
            wp.launch(
                _assemble_list_kernel,
                dim=int(patch_idx.numel()),
                inputs=[
                    wp.from_torch(patch_idx),
                    wp.from_torch(earth_u8),
                    wp.from_torch(self.cov.reshape(-1)),
                    wp.from_torch(self.res.reshape(-1, 3), dtype=wp.vec3),
                    wp.from_torch(self.wout.reshape(-1, 3), dtype=wp.vec3),
                    wp.from_torch(self.edge_img.reshape(-1, 3), dtype=wp.vec3),
                    wp.from_torch(self.trail_mask.reshape(-1).view(torch.uint8)),
                    wp.from_torch(self.limb_mask.reshape(-1).view(torch.uint8)),
                    wp.from_torch(self.limb_w.reshape(-1)),
                    wp.from_torch(self.halo_mask.reshape(-1).view(torch.uint8)),
                    wp.from_torch(self.rim_mask.reshape(-1).view(torch.uint8)),
                    0,
                    wp.from_torch(earth_u8),
                    wp.from_torch(self.image.reshape(-1, 3), dtype=wp.vec3),
                ],
                device=self.ring.device,
                stream=self.ring.stream,
            )
        return True


# --- the reuse --------------------------------------------------------------------------------

COUNTS = ("anchors", "cuts", "guarded", "lit_cuts", "deform_anchors")  # (kept across a resize)


class WorldReuse:
    """The reuse's state across frames for an EarthRenderer with the warp backend (see the
    module). frame(...) is None where production's render serves the frame, else (image,
    later)."""

    def __init__(self, renderer, reanchor="spread"):
        if reanchor not in ("spread", "whole"):
            raise ValueError('reanchor: "spread" or "whole"')
        self.renderer = renderer
        self.reanchor = reanchor
        self.stretch = float(renderer.stretch)
        self.ring = None  # the ring serving
        self.anchor = None  # its anchor camera
        self.k = 0  # the classes rendered on the anchor
        self.last = None  # the last frame's camera
        self.size = None  # (width, height, K) of the rings
        self.frames = 0
        self.force = False  # production's render served: anchor afresh
        self.guard = False  # under the surface the reuse serves
        self.build = None  # "spread": the ring being built (ring, anchor, classes)
        self.hard = False  # "spread": production's render serves until the ring is built
        self.spare = None  # "spread": the ring given up, built into next
        self.anchors = self.cuts = self.guarded = 0  # (counts, for tests and profiles)
        self.surface = None
        self.sun = None  # the last frame's Sun (ECEF) and night
        self.night = None
        self.cut = False  # this frame a cut (the view's move, the light's change)
        self.cut_before = False  # the frame before a cut
        self.deform = 0.0  # the lattice's deformation (deformation), this frame
        self.off = 0.0  # the ground off the lattice (off_lattice), this frame
        self.lit_cuts = self.deform_anchors = 0  # (counts, for tests and profiles)

    def _size_check(self, camera):
        """Whether the image's size or intrinsics changed (a zoom, another camera's): no history
        then, and the frame a cut (two such cameras alternated, or a zoom in every frame: cut
        after cut, production's render alone)."""
        size = (camera.width, camera.height, np.asarray(camera.K, np.float64).tobytes())
        if size == self.size:
            return False
        first = self.size is None
        keep = {key: getattr(self, key) for key in COUNTS + ("cut",)}
        self.__init__(self.renderer, self.reanchor)
        self.__dict__.update(keep)
        self.size = size
        return not first

    def _light(self, when, night):
        """Whether the light changed since the last frame beyond what the ring's samples hold:
        the Sun moved more than SUN_SPAN_DEG / CLASSES (in the Earth's frame: the hour; the Moon
        moves with it), or the night side's emissions were switched."""
        sun = sun_direction(as_utc(when), "ecef")
        before, night_before = self.sun, self.night
        self.sun, self.night = sun, bool(night)
        if before is None:
            return False
        turn = np.degrees(np.arccos(np.clip(float(np.dot(sun, before)), -1.0, 1.0)))
        return bool(turn > SUN_SPAN_DEG / CLASSES or self.night != night_before)

    def _guarded(self, cam, w, h):
        """Whether the surface guard has production's render serve this frame."""
        self.surface = surface(cam, w, h)
        lo = SURFACE_MIN * (SURFACE_HYSTERESIS if self.guard else 1.0)
        self.guard = self.surface < lo
        if self.guard:
            self.guarded += 1
        return self.guard

    def _production_whole(self, cam, w, h):
        """"whole": whether production's render serves (the surface guard, a cut)."""
        if self._guarded(cam, w, h):
            self.last, self.force = cam, True
            return True
        if self.cut:
            self.last, self.force = cam, True
            self.cuts += 1
            return True
        return False

    def _production_spread(self, camera, when, chunk, night, hidden, cam, w, h):
        """"spread": the new lattice's classes rendered (SPREAD a frame) into the ring being
        built, swapped in when whole; whether production's render serves (the surface guard,
        a cut, the start: until the new ring is whole)."""
        if self._guarded(cam, w, h):
            self.hard, self.build, self.last = True, None, cam
            return True
        b = self.build
        if self.cut and self.cut_before:  # cut after cut (cameras alternated): production's
            self.hard, self.build, self.last, self.force = True, None, cam, False  # alone
            return True
        hard = self.last is None or self.force or self.hard and b is None or self.cut
        self.force = False
        if hard and self.last is not None and self.ring is not None and not self.hard:
            self.cuts += 1
        if hard:
            if b is not None:
                ring = b["ring"]
            else:
                ring, self.spare = self.spare, None
            if ring is None:
                ring = Ring(w, h, cam, self.renderer.device)
            else:
                ring.set_anchor(cam)
            b = self.build = {"ring": ring, "anchor": cam, "k": 0}
            self.hard = True
        if b is not None:
            view = _View(self, camera, when, chunk, night, hidden, b["ring"], cam)
            keep = (self.k, self.anchor)
            self.k, self.anchor = b["k"], b["anchor"]
            try:
                for _ in range(SPREAD):
                    if self.k >= CLASSES:
                        break
                    view.sample()
            finally:
                b["k"] = self.k
                self.k, self.anchor = keep
            if b["k"] >= CLASSES:  # the new ring whole: it serves
                self.spare = self.ring
                self.ring, self.anchor, self.k = b["ring"], b["anchor"], b["k"]
                self.build, self.hard = None, False
                self.anchors += 1
            else:
                b["ring"].time += 1  # (its samples' ages count from its first class)
        if self.hard:
            self.last = cam
            return True
        return False

    def frame(self, camera, when, chunk=None, night=True, hidden=None):
        """The reuse's frame of `camera` at `when` (`hidden`: (H, W) of the pixels left out,
        render_behind's): None where production's render serves it, else (image, later)."""
        resized = self._size_check(camera)
        cam = camera_of(camera, self.stretch, when)
        w, h = camera.width, camera.height
        move = 0.0 if self.last is None else jump_px(self.last, cam, w, h)
        lit = self._light(when, night)
        self.cut_before, self.cut = self.cut, move > JUMP_PX or lit or resized
        if lit:
            self.lit_cuts += 1
        if self.reanchor == "spread":
            if self._production_spread(camera, when, chunk, night, hidden, cam, w, h):
                return None
            fresh = False
        else:
            if self._production_whole(cam, w, h):
                return None
            fresh = self.last is None or self.force
            self.force = False
        if self.ring is None:
            self.ring = Ring(w, h, cam, self.renderer.device)
        # (of the anchor that serves now: "spread" may just have taken another)
        self.deform = 0.0 if self.anchor is None else deformation(self.anchor, cam, w, h)
        self.off = 0.0 if self.anchor is None else off_lattice(self.anchor, cam, w, h)
        if fresh:
            self.ring.set_anchor(cam)
            self.anchor, self.k = cam, 0
            self.anchors += 1
        elif ((self.deform > REANCHOR_DEFORM or self.off > REANCHOR_OFF)
              and not self.ring.both()):  # fmt: skip
            self.ring.move_anchor(cam)
            self.anchor = cam
            self.anchors += 1
            self.deform_anchors += int(self.deform > REANCHOR_DEFORM)
        view = _View(self, camera, when, chunk, night, hidden, self.ring, cam)
        if fresh:
            for _ in range(REANCHOR_WARM - 1):
                view.sample()
        view.sample()
        view.finish()
        self.ring.time += 1
        view.views = self.renderer._fast._views  # (later: none rendered since)
        self.last = cam
        self.frames += 1
        return view.image, (None if hidden is None else view.later)
