"""The Earth's samples reused from frame to frame on a lattice anchored to the ground
(`EarthRenderer(reuse="world")`, `orbital-worlds serve --reuse world`).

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
of more than 8 px a frame (on a 16 x 9 grid of the image's points on the sphere; as many times
more, as PAD, in an image over 1920 x 1080: 16 px at 4K), or a change of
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

Several cameras of a scene (`EarthRenderer.for_camera`) share their samples: a camera takes from the
rings of the others, for the same step, the ground they see too (`_Borrowed`) and renders its own
samples of the rest. Where they hold nearly all of it (GUEST_IN) it is their guest and keeps no
ring (`_Guest`): its image is resolved from theirs, and what they miss has its own rays, as a trail.
Neither its own cuts nor its lattice matter then. A guest its hosts see less and less of (GUEST_OUT)
draws on from them while a ring of its own is built, SPREAD classes a frame, and is a guest again
once they have held its ground for GUEST_WAIT frames; hosts gone at once are a cut.

A sample is reused as the ground point's light seen from another frame's camera. In low orbit at
30 frames a second the view turns ~0.03 deg a frame; with frames far apart in time it turns more,
and the reuse's error grows with it (at 0.25 s a frame it is over production's, its flicker still
under).

A frame takes over production's: the request's supersampling is replaced by the above. The
ring holds 32 frames' samples, each at its lattice point: ~570 MiB at 1920 x 1080 (twice with
"spread").
"""

import functools
import math

import numpy as np
import torch
import warp as wp

from ..constants import EARTH_RADIUS
from ..frames import Camera, as_utc, sun_direction
from .launch import Launcher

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
JUMP_PX = 8.0  # a move larger than this a frame: production's render, then a new anchor (_size_of)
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
PAD = 256  # the lattice tables' margin around the image (lattice points off the image; _size_of)
LAG_TILE = 32  # the lag's correction: the change of the samples averaged over tiles (px)
LAG_STEP = 2  # of one row of samples in LAG_STEP
LAG_KEEP = 0.8  # and over frames (the part of the last frames' rate kept)
SHARE_M = 5e3  # a camera takes the samples of others (`_Borrowed`) this far from it at most (m)
SHARE_DEFORM = 0.3  # whose lattice is as far from its pixels as this (see deformation)
SHARE_MIN = 0.05  # and that see this much of the ground it sees
SHARE_COVERAGE = 0.5  # a pixel is another's where its history covers this much
SHARE_EDGE = 2  # and it lies this far inside its image (pixels of its lattice)
GUEST_IN = 0.95  # a camera keeps no samples of its own where others see this much of its ground
GUEST_OUT = 0.88  # until they see less than this, or their samples miss more than the rest of it
GUEST_FAR = 1.2  # (SHARE_M and SHARE_DEFORM this much wider while a ring of its own is built)
GUEST_LAG = 4  # (what they miss counted on the device, read this many frames later: no waiting)
GUEST_WAIT = CLASSES  # the frames in a row with hosts for it that make a guest of it again
GUEST_AWAY = 256  # the same after its hosts' samples missed too much
WIDTH = 1920  # the image's width of JUMP_PX and PAD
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


@functools.lru_cache(maxsize=64)
def _axes(k, w, h, nx, ny, dx=0.0, dy=0.0):
    """K^-1 (x, 1), (3, nx ny), of an nx x ny grid of the image's positions moved by (dx, dy)
    (`k`: the intrinsics' bytes): the same for every frame of a camera."""
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * w / nx + dx, (np.arange(ny) + 0.5) * h / ny + dy)
    uv = np.stack([gx.ravel(), gy.ravel(), np.ones(nx * ny)])
    out = np.ascontiguousarray(np.linalg.inv(np.frombuffer(k).reshape(3, 3)) @ uv)
    out.setflags(write=False)
    return out


@functools.lru_cache(maxsize=64)
def _corners(k, w, h):
    """K^-1 (x, 1), (3, 4), of the image's corners."""
    uv = np.array([[0.0, w, 0.0, w], [0.0, 0.0, h, h], [1.0, 1.0, 1.0, 1.0]])
    return np.linalg.inv(np.frombuffer(k).reshape(3, 3)) @ uv


def _to_sphere(cam, axes):
    """The unit rays (3, N) of `cam` along `axes` (_axes'), the distance to the sphere (to the
    closest approach where they miss it), the cosine of the incidence there (sqrt(disc) / R: the
    ray's d . x is -sqrt(disc)) and whether they meet it in front of the camera."""
    o, m, _ = cam
    d = m @ axes
    d /= np.sqrt((d * d).sum(0))
    b = o @ d
    disc = b * b - (o @ o - EARTH_RADIUS * EARTH_RADIUS)
    root = np.sqrt(np.maximum(disc, 0.0))
    t = -b - root
    return d, t, root / EARTH_RADIUS, (disc > 0) & (t > 0)


def _seen_from(dst, o, d, t):
    """The image positions (2, N) in `dst` of the points o + t d, and whether they lie in front
    of it."""
    o2, m2, k2 = dst
    a = k2 @ np.linalg.inv(m2)
    uv = a @ (d * t)
    uv += (a @ (o - o2))[:, None]
    return uv[:2] / uv[2], uv[2] > 0


def jump_px(a, b, w, h):
    """The largest move between cameras `a` and `b` of a 16 x 9 grid of the image's points on
    the sphere (inf: none of them on it)."""
    axes = _axes(a[2].tobytes(), w, h, 16, 9)
    d, t, _, hit = _to_sphere(a, axes)
    p, front = _seen_from(b, a[0], d, t)
    ok = hit & front
    move = p - (a[2] @ axes)[:2]
    return float(np.sqrt((move * move).sum(0)[ok].max())) if ok.any() else float("inf")


def _stretch_of(dst, cam, w, h, on):
    """The 95th percentile, over the points `on` of a 32 x 18 grid of the image of `cam`, of the
    larger |log| of the singular values of J = du/dx, u the ground's position in the image of
    `dst` (central differences over a pixel)."""
    k = cam[2].tobytes()
    axes = np.concatenate([_axes(k, w, h, 32, 18, dx, dy)[:, on] for dx, dy in (
        (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5))], 1)  # fmt: skip
    d, t, _, _ = _to_sphere(cam, axes)
    right, left, down, up = np.split(_seen_from(dst, cam[0], d, t)[0], 4, 1)
    (a, c), (b, d) = right - left, down - up
    # (the singular values of a 2 x 2 matrix, closed form)
    q, r = np.hypot(a + d, c - b) / 2, np.hypot(a - d, c + b) / 2
    logs = np.log(np.maximum(np.stack([q + r, np.abs(q - r)]), 1e-9))
    worst = np.sort(np.abs(logs).max(0))
    at = 0.95 * (len(worst) - 1)  # (np.percentile's, linear between the samples)
    i = int(at)
    return float(worst[i] + (at - i) * (worst[min(i + 1, len(worst) - 1)] - worst[i]))


def deformation(anchor, cam, w, h):
    """How far the anchor's lattice is from this camera's pixel grid: over a 32 x 18 grid of the
    image's rays that meet the ground with mu >= LIMB_MU + LIMB_BLEND, the 95th percentile of
    the larger |log| of the singular values of J = du/dx (the anchor's pixels per this camera's:
    a lattice coarser than the pixels below 1, finer above); 0 without such ground."""
    k = cam[2].tobytes()
    _, _, mu, hit = _to_sphere(cam, _axes(k, w, h, 32, 18))
    g = hit & (mu >= LIMB_MU + LIMB_BLEND)
    return _stretch_of(anchor, cam, w, h, g) if g.any() else 0.0


def all_ground(cam, w, h):
    """Whether every pixel of the image meets the ground above the limb's band (mu >= LIMB_MU +
    LIMB_BLEND): its corners do. (The rays at most so far from the nadir are a convex cone, and
    the image's rays lie between its corners'.)"""
    d, t, mu, hit = _to_sphere(cam, _corners(cam[2].tobytes(), w, h))
    return bool((hit & (mu > LIMB_MU + LIMB_BLEND + 1e-4)).all())


def _size_of(px, w, h):
    """The pixels of an image w x h that see what `px` of WIDTH x 9/16 WIDTH see, no fewer than
    `px`: a move of the view is as many times more pixels as the image has."""
    return px * max(1.0, w / WIDTH, h / (WIDTH * 9 / 16))


def _pad(w, h):
    """PAD in an image w x h, in whole steps of the lattice."""
    return SPAN * math.ceil(_size_of(PAD, w, h) / SPAN)


def off_lattice(anchor, cam, w, h):
    """The fraction of the ground this camera sees (a 64 x 36 grid of its rays) that lies off the
    anchor's lattice: outside its image and PAD around it, or behind it. No sample of it is kept:
    its pixels have their own rays in every frame."""
    d, t, _, hit = _to_sphere(cam, _axes(cam[2].tobytes(), w, h, 64, 36))
    if not hit.any():
        return 0.0
    p, front = _seen_from(anchor, cam[0], d, t)
    pad = _pad(w, h)
    on = front & (np.abs(p[0] - w / 2) < w / 2 + pad) & (np.abs(p[1] - h / 2) < h / 2 + pad)
    return 1.0 - float(np.mean(on[hit]))


def overlap(host, cam, w, h, wh, hh):
    """Over a 32 x 18 grid of this camera's rays: those that meet the ground with mu >= LIMB_MU +
    LIMB_BLEND, those of them whose ground lies in the image, wh x hh, of `host`, and the
    `deformation` of that ground's pixels on `host`'s."""
    k = cam[2].tobytes()
    d, t, mu, hit = _to_sphere(cam, _axes(k, w, h, 32, 18))
    g = hit & (mu >= LIMB_MU + LIMB_BLEND)
    if not g.any():
        return g, g, 0.0
    p, front = _seen_from(host, cam[0], d, t)
    on = g & front & (p[0] > 0) & (p[0] < wh) & (p[1] > 0) & (p[1] < hh)
    return g, on, _stretch_of(host, cam, w, h, on) if on.any() else 0.0


def surface(cam, w, h):
    """The fraction of a 64 x 36 grid of the image's rays that meet the sphere in front of the
    camera with mu >= LIMB_MU + LIMB_BLEND: the ground the reuse serves (space and the limb
    cost it at least what they cost production)."""
    _, _, mu, hit = _to_sphere(cam, _axes(cam[2].tobytes(), w, h, 64, 36))
    return float(np.mean(hit & (mu >= LIMB_MU + LIMB_BLEND)))


def _dilate(mask, r):
    """The mask, (H, W) or some (C, H, W), grown by r pixels in the square around each: a max
    filter of 2 r + 1 along each axis, in two passes of k where 2 r + 1 = k^2 (k in a row, then k
    of them k apart): the same pixels, at half the cost for r = 40."""
    pool = torch.nn.functional.max_pool2d
    m = mask.float()[None] if mask.ndim == 3 else mask.float()[None, None]
    size = 2 * r + 1
    k = math.isqrt(size)
    if k * k == size and k > 3:
        m = torch.nn.functional.pad(m, (r, r, r, r))
        m = pool(pool(m, (1, k), 1), (1, k), 1, 0, (1, k))
        m = pool(pool(m, (k, 1), 1), (k, 1), 1, 0, (k, 1))
    else:
        m = pool(m, (1, size), 1, (0, r))
        m = pool(m, (size, 1), 1, (r, 0))
    return (m[0] if mask.ndim == 3 else m[0, 0]) > 0


# --- the ring's kernels -----------------------------------------------------------------------

Sample = wp.types.vector(3, wp.bfloat16)  # a lattice point's (NaN: none)


@wp.kernel
def _coords(mki: wp.mat33d, q: wp.mat33d, p: wp.vec3d, down: wp.vec3d, c: wp.float64, rad: float,
            width: int, u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32),
            mu: wp.array(dtype=float)):  # fmt: skip
    """Per pixel of a camera (origin o, rays d = mki (x, 1)): the anchor's image position u of
    the ground point its centre's ray meets, whether it meets the sphere (in front of the
    anchor) and the cosine of the incidence there. The anchor (origin ao, aa into its image):
    q = aa mki, p = aa (o - ao); down = mki^T o, c = o . o - rad^2. The ray is not made unit:
    double precision's square roots and divisions are most of the kernel's cost."""
    i = wp.tid()
    row = i // width
    col = i - row * width
    half = wp.float64(0.5)
    zero = wp.float64(0.0)
    uv = wp.vec3d(wp.float64(col) + half, wp.float64(row) + half, wp.float64(1.0))
    d = mki @ uv
    a = wp.dot(d, d)
    b = wp.dot(down, uv)
    disc = b * b - a * c
    good = int(0)
    uu = wp.vec2d(zero, zero)
    m = float(0.0)
    if disc > zero:
        root = wp.sqrt(disc)
        near = -b - root  # (the ground at o + near / a d)
        if near > zero:
            m = float(root) / (wp.sqrt(float(a)) * rad)
            v = p * a + (q @ uv) * near  # (times a: the image position is the same)
            if v[2] > zero:
                w = wp.float64(1.0) / v[2]
                uu = wp.vec2d(v[0] * w, v[1] * w)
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
def _lag_list(idx: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32), width: int,
              span: int, lw: int, tw: int, th: int, tile: float, age: float,
              rate: wp.array3d(dtype=float), height: wp.array(dtype=float),
              res: wp.array(dtype=wp.vec3)):  # fmt: skip
    """_lag of the first count[0] pixels of `idx` alone (as every _..._list kernel: launched with
    the list's bound, its count being the device's)."""
    if wp.tid() >= count[0]:
        return
    _lag_pixel(idx[wp.tid()], width, span, lw, tw, th, tile, age, rate, height, res)


@wp.kernel
def _borrow(at: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), mu: wp.array(dtype=float),
            cov: wp.array(dtype=float), hw: int, hh: int, edge: int, least_mu: float,
            least: float, tile: float, tw: int, th: int, age: float, span: int,
            rate: wp.array3d(dtype=float), heights: wp.array(dtype=float),
            res: wp.array(dtype=wp.vec3), taken: wp.array(dtype=wp.uint8)):  # fmt: skip
    """Per pixel, what another camera's ring gave it (`res`, `cov`): `taken`, whether that camera
    draws its ground too, at `at` on its lattice image (hw x hh), its history whole enough: no ray
    of this camera's then; the change its samples miss (_lag_pixel's, that camera's tiles)
    added; no coverage where the ground is off its image (nothing of it is new)."""
    i = wp.tid()
    taken[i] = wp.uint8(0)
    if ok[i] == 0:
        cov[i] = 0.0
        return
    x = float(at[i][0])
    y = float(at[i][1])
    e = float(edge)
    if x >= e and x < float(hw) - e and y >= e and y < float(hh) - e:
        if cov[i] >= least and mu[i] >= least_mu:
            taken[i] = wp.uint8(1)
    if age <= 0.0 or cov[i] <= 0.0:
        return
    k = 0
    cx = wp.clamp(int(x), 0, hw - 1)
    cy = wp.clamp(int(y), 0, hh - 1)
    if heights[cy * hw + cx] > 0.0:
        k = 4
    ty = y / tile - 0.5
    tx = x * float(span) / tile - 0.5
    y0 = int(wp.floor(ty))
    x0 = int(wp.floor(tx))
    total = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for oy in range(2):
        qy = wp.clamp(y0 + oy, 0, th - 1)
        wy = 1.0 - wp.abs(ty - float(y0 + oy))
        for ox in range(2):
            qx = wp.clamp(x0 + ox, 0, tw - 1)
            w = wy * (1.0 - wp.abs(tx - float(x0 + ox)))
            total = total + w * wp.vec4(rate[k, qy, qx], rate[k + 1, qy, qx], rate[k + 2, qy, qx],
                                        rate[k + 3, qy, qx])  # fmt: skip
    f = age / wp.max(total[3], 1.0e-3)
    v = res[i]
    res[i] = wp.vec3(wp.max(v[0] + f * total[0], 0.0), wp.max(v[1] + f * total[1], 0.0),
                     wp.max(v[2] + f * total[2], 0.0))  # fmt: skip


@wp.kernel
def _borrow_heights(at: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), hw: int, hh: int,
                    heights: wp.array(dtype=float), width: int, span: int, lw: int,
                    out: wp.array(dtype=float)):  # fmt: skip
    """What another camera saw (`heights`, its lattice image's) at this one's lattice pixels."""
    i = wp.tid()
    row = i // lw
    col = wp.min((i - row * lw) * span + span // 2, width - 1)
    j = row * width + col
    out[i] = 0.0
    if ok[j] == 0:
        return
    x = int(wp.floor(float(at[j][0])))
    y = int(wp.floor(float(at[j][1])))
    if x >= 0 and x < hw and y >= 0 and y < hh:
        out[i] = heights[y * hw + x]


@wp.kernel
def _mix(a: wp.array(dtype=wp.vec3), ca: wp.array(dtype=float), skip: wp.array(dtype=wp.uint8),
         b: wp.array(dtype=wp.vec3), cb: wp.array(dtype=float), which: wp.array(dtype=wp.uint8),
         listed: int):  # fmt: skip
    """The pixels of `a`, with `b`'s mixed in by their coverages, in place (`skip`: those `a` has
    nothing for; `listed`: only the pixels `which` marks): both sample the same ground."""
    i = wp.tid()
    if listed == 1 and which[i] == wp.uint8(0):
        return
    x = ca[i]
    if skip[i] != wp.uint8(0):
        x = 0.0
    y = cb[i]
    if y <= 0.0:
        ca[i] = x
        return
    a[i] = (x * a[i] + y * b[i]) / (x + y)
    ca[i] = x + y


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


@wp.func
def _own_cell(i: int, u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), c: wp.vec2d,
              ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: wp.vec2i, tw: int, th: int,
              cells: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32)):  # fmt: skip
    """The lattice point pixel `i` sampled (`cells`, -1: none), and the point's `owner`: the least
    pixel index that sampled it (atomic_min: the same whatever the threads' order)."""
    cell = -1
    if ok[i] != 0:
        cell = _cell(u[i], c, ao, amki, rad, pad, tw, th)
    cells[i] = cell
    if cell >= 0:
        wp.atomic_min(owner, cell, i)


@wp.func
def _store_pixel(i: int, slot: int, taken: wp.array(dtype=wp.vec3),
                 cells: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32),
                 samples: wp.array2d(dtype=Sample)):  # fmt: skip
    """The sample of pixel `i` into its slot, at the lattice point it owns."""
    cell = cells[i]
    if cell < 0:
        return
    if owner[cell] == i:
        v = taken[i]
        samples[slot, cell] = Sample(wp.bfloat16(v[0]), wp.bfloat16(v[1]), wp.bfloat16(v[2]))


@wp.kernel
def _cells(u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), c: wp.vec2d, ao: wp.vec3d,
           amki: wp.mat33d, rad: wp.float64, pad: wp.vec2i, tw: int, th: int,
           cells: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32)):  # fmt: skip
    """The lattice points a frame's pixels sampled, and their owners."""
    _own_cell(wp.tid(), u, ok, c, ao, amki, rad, pad, tw, th, cells, owner)


@wp.kernel
def _cells_list(idx: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32),
                u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), c: wp.vec2d,
                ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: wp.vec2i, tw: int, th: int,
                cells: wp.array(dtype=wp.int32), owner: wp.array(dtype=wp.int32)):  # fmt: skip
    """_cells of the pixels `idx` alone."""
    if wp.tid() >= count[0]:
        return
    _own_cell(idx[wp.tid()], u, ok, c, ao, amki, rad, pad, tw, th, cells, owner)


@wp.kernel
def _store(slot: int, taken: wp.array(dtype=wp.vec3), cells: wp.array(dtype=wp.int32),
           owner: wp.array(dtype=wp.int32), samples: wp.array2d(dtype=Sample)):  # fmt: skip
    """A frame's samples into its slot."""
    _store_pixel(wp.tid(), slot, taken, cells, owner, samples)


@wp.kernel
def _store_list(idx: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32), slot: int,
                taken: wp.array(dtype=wp.vec3), cells: wp.array(dtype=wp.int32),
                owner: wp.array(dtype=wp.int32),
                samples: wp.array2d(dtype=Sample)):  # fmt: skip
    """_store of the pixels `idx` alone."""
    if wp.tid() >= count[0]:
        return
    _store_pixel(idx[wp.tid()], slot, taken, cells, owner, samples)


@wp.kernel
def _changes(lw: int, step: int, slot: int, taken: wp.array(dtype=wp.vec3),
             cells: wp.array(dtype=wp.int32), samples: wp.array2d(dtype=Sample),
             out: wp.array(dtype=wp.vec4)):  # fmt: skip
    """Per pixel of one row in `step`: its new sample less the slot's own of the same lattice
    point (the same ground point, a ring before), and 1; zeros where the slot has none."""
    at = wp.tid()
    i = at + (at // lw) * lw * (step - 1)
    out[at] = wp.vec4(0.0, 0.0, 0.0, 0.0)
    cell = cells[i]
    if cell < 0:
        return
    old = samples[slot, cell]
    r = float(old[0])
    if wp.isnan(r):
        return
    out[at] = wp.vec4(taken[i][0] - r, taken[i][1] - float(old[1]), taken[i][2] - float(old[2]),
                      1.0)  # fmt: skip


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
def _one_column(m: wp.mat22, span: float, r1: float):
    """Whether, of a frame's 2 x 2 lattice points around a place, those of the farther column (half
    a step away or more, less than one in y) are always out of the tent (of reach r1): 1 or 0."""
    if 0.5 * span < r1:
        return 0
    return wp.where(0.5 * wp.abs(m[0, 0]) - wp.abs(m[0, 1]) >= r1, 1, 0)


@wp.func
def _resolve_pixel(i: int, u0: wp.array(dtype=wp.vec2d), ok0: wp.array(dtype=wp.int32),
                   u1: wp.array(dtype=wp.vec2d), ok1: wp.array(dtype=wp.int32), two: int,
                   par0: wp.array(dtype=wp.vec2), par1: wp.array(dtype=wp.vec2),
                   back: wp.array(dtype=float), samples: wp.array2d(dtype=Sample),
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
        l0 = _one_column(m0, span, r1)
        m1 = m0
        l1 = l0
        c1x = c0x
        c1y = c0y
        f1 = f0
        if two == 1:
            m1 = _to_pixels(u1, ok1, i, width, height, span, scaled)
            l1 = _one_column(m1, span, r1)
            c1x = int(wp.floor(u1[i][0]))
            c1y = int(wp.floor(u1[i][1]))
            f1 = wp.vec2(float(u1[i][0] - wp.floor(u1[i][0])),
                         float(u1[i][1] - wp.floor(u1[i][1])))  # fmt: skip
        for j in range(n):
            s = slots[j][0]
            m = m0
            near = l0
            cx = c0x
            cy = c0y
            p = f0 + back[j] * par0[i]
            if slots[j][1] == 1:
                if ok1[i] == 0:
                    continue
                m = m1
                near = l1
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
                for t in range(2):
                    ox = t
                    if near == 1:  # (the nearer column alone)
                        if t == 1:
                            continue
                        ox = wp.where(fx > 0.5, 1, 0)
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
                        e = samples[s, qy * tw + qx]
                        if not wp.isnan(float(e[0])):
                            w = wx * wy
                            v = wp.vec3(float(e[0]), float(e[1]), float(e[2]))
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
             back: wp.array(dtype=float), samples: wp.array2d(dtype=Sample),
             slots: wp.array(dtype=wp.vec2i), cls: wp.array(dtype=wp.vec2), n: int,
             pad: wp.vec2i, tw: int, th: int, width: int, height: int, r0: float, scaled: int,
             span: float, out: wp.array(dtype=wp.vec3), cov: wp.array(dtype=float)):  # fmt: skip
    """Per pixel: the samples of the ring's n frames at the 2 x 2 lattice points of each one's
    class around the pixel's ground point, weighted by a tent of plateau r0."""
    _resolve_pixel(wp.tid(), u0, ok0, u1, ok1, two, par0, par1, back, samples,
                   slots, cls, n, pad, tw, th, width, height, r0, scaled, span, out,
                   cov)  # fmt: skip


@wp.kernel
def _resolve_list(idx: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32),
                  u0: wp.array(dtype=wp.vec2d), ok0: wp.array(dtype=wp.int32),
                  u1: wp.array(dtype=wp.vec2d), ok1: wp.array(dtype=wp.int32), two: int,
                  par0: wp.array(dtype=wp.vec2), par1: wp.array(dtype=wp.vec2),
                  back: wp.array(dtype=float),
                  samples: wp.array2d(dtype=Sample), slots: wp.array(dtype=wp.vec2i),
                  cls: wp.array(dtype=wp.vec2), n: int, pad: wp.vec2i, tw: int, th: int,
                  width: int, height: int, r0: float, scaled: int, span: float,
                  out: wp.array(dtype=wp.vec3), cov: wp.array(dtype=float)):  # fmt: skip
    """_resolve of the pixels `idx` alone (in-place into `out` and `cov`)."""
    if wp.tid() >= count[0]:
        return
    _resolve_pixel(idx[wp.tid()], u0, ok0, u1, ok1, two, par0, par1, back, samples,
                   slots, cls, n, pad, tw, th, width, height, r0, scaled, span, out,
                   cov)  # fmt: skip


MARKS = ("halo", "limb", "rim", "trail", "own", "drawn")  # Ring.marks' rows


@wp.kernel
def _marks(ok: wp.array(dtype=wp.int32), mu: wp.array(dtype=float), cov: wp.array(dtype=float),
           edged: int, near: wp.array(dtype=wp.uint8), sides: wp.array2d(dtype=wp.uint8),
           has_hidden: int, hidden: wp.array(dtype=wp.uint8),
           marks: wp.array2d(dtype=wp.uint8), limb_w: wp.array(dtype=float)):  # fmt: skip
    """Per pixel, what of it has rays of its own (MARKS): the halo (space with ground `near`), the
    limb's band, the rim (`sides`: ground and space within RIM_PX), the ground without history
    (`trail`), those of EDGE_SS x EDGE_SS (`own`) and all of them (`drawn`), these three among the
    pixels not `hidden`; and the reuse's weight in the limb's band. `edged` 0: an image of ground
    alone (all_ground), without the first three."""
    i = wp.tid()
    earth = ok[i] != 0
    halo = False
    limb = False
    rim = False
    if edged == 1:
        halo = (not earth) and near[i] != wp.uint8(0)
        limb = earth and mu[i] < LIMB_MU + LIMB_BLEND
        rim = sides[0, i] != wp.uint8(0) and sides[1, i] != wp.uint8(0)
    shown = has_hidden == 0 or hidden[i] == wp.uint8(0)
    trail = earth and shown and cov[i] < TRAIL_COVERAGE
    own = shown and (halo or limb or trail) and not rim
    marks[0, i] = wp.uint8(halo)
    marks[1, i] = wp.uint8(limb)
    marks[2, i] = wp.uint8(rim)
    marks[3, i] = wp.uint8(trail)
    marks[4, i] = wp.uint8(own)
    marks[5, i] = wp.uint8(own or (rim and shown))
    limb_w[i] = wp.clamp((mu[i] - LIMB_MU) * (1.0 / LIMB_BLEND), 0.0, 1.0)


@wp.func
def _assemble_pixel(i: int, earth: wp.array(dtype=wp.int32), cov: wp.array(dtype=float),
                    res: wp.array(dtype=wp.vec3), width: int, lw: int, span: int,
                    out: wp.array(dtype=wp.vec3), edge: wp.array(dtype=wp.vec3),
                    marks: wp.array2d(dtype=wp.uint8), trail: wp.array(dtype=wp.uint8),
                    limb_w: wp.array(dtype=float), has_hidden: int,
                    hidden: wp.array(dtype=wp.uint8), image: wp.array(dtype=wp.vec3)):  # fmt: skip
    """Single-pixel fused assembly of resolved, single-ray (`out`: the lattice camera's), trail,
    limb, halo, rim and hidden."""
    if has_hidden != 0 and hidden[i] != wp.uint8(0):
        image[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    if marks[0, i] != wp.uint8(0) or marks[2, i] != wp.uint8(0):  # (the halo, the rim)
        image[i] = edge[i]
        return
    c = cov[i]
    if earth[i] != 0 and c > 0.0:
        val = res[i]
    else:
        row = i // width
        val = out[row * lw + (i - row * width) // span]
    if trail[i] != wp.uint8(0):
        val = edge[i]
    if marks[1, i] != wp.uint8(0):  # (the limb's band)
        w = float(0.0)
        if c > 0.0:
            w = limb_w[i]
        val = w * val + (1.0 - w) * edge[i]
    image[i] = val


@wp.kernel
def _over(earth: wp.array(dtype=wp.int32), mu: wp.array(dtype=float), cov: wp.array(dtype=float),
          res: wp.array(dtype=wp.vec3), image: wp.array(dtype=wp.vec3),
          got: wp.array(dtype=wp.uint8)):  # fmt: skip
    """The ground resolved (`res`) over other cameras' images turned (`image`, in place, the
    pixels `got`): these alone in the space, the last ground (blended, as the limb's band) and
    where the history holds less than TRAIL_COVERAGE."""
    i = wp.tid()
    if earth[i] == 0 or cov[i] < TRAIL_COVERAGE:
        return
    w = wp.clamp((mu[i] - LIMB_MU) * (1.0 / LIMB_BLEND), 0.0, 1.0)
    if got[i] != wp.uint8(0):
        image[i] = w * res[i] + (1.0 - w) * image[i]
    elif w == 1.0:
        image[i] = res[i]
        got[i] = wp.uint8(1)


@wp.kernel
def _assemble_kernel(earth: wp.array(dtype=wp.int32), cov: wp.array(dtype=float),
                     res: wp.array(dtype=wp.vec3), width: int, lw: int, span: int,
                     out: wp.array(dtype=wp.vec3), edge: wp.array(dtype=wp.vec3),
                     marks: wp.array2d(dtype=wp.uint8), trail: wp.array(dtype=wp.uint8),
                     limb_w: wp.array(dtype=float), has_hidden: int,
                     hidden: wp.array(dtype=wp.uint8), image: wp.array(dtype=wp.vec3)):  # fmt: skip
    """Single-pass fused assembly of resolved, single-ray, trail, limb, halo, rim and hidden."""
    _assemble_pixel(wp.tid(), earth, cov, res, width, lw, span, out, edge, marks, trail,
                    limb_w, has_hidden, hidden, image)  # fmt: skip


@wp.kernel
def _assemble_list_kernel(idx: wp.array(dtype=wp.int32), count: wp.array(dtype=wp.int32),
                          earth: wp.array(dtype=wp.int32), cov: wp.array(dtype=float),
                          res: wp.array(dtype=wp.vec3), width: int, lw: int, span: int,
                          out: wp.array(dtype=wp.vec3), edge: wp.array(dtype=wp.vec3),
                          marks: wp.array2d(dtype=wp.uint8), trail: wp.array(dtype=wp.uint8),
                          limb_w: wp.array(dtype=float), has_hidden: int,
                          hidden: wp.array(dtype=wp.uint8),
                          image: wp.array(dtype=wp.vec3)):  # fmt: skip
    """_assemble_kernel of the pixels `idx` alone (in-place into `image`)."""
    if wp.tid() >= count[0]:
        return
    _assemble_pixel(idx[wp.tid()], earth, cov, res, width, lw, span, out, edge, marks, trail,
                    limb_w, has_hidden, hidden, image)  # fmt: skip


class Ring:
    """The last CLASSES frames' samples, each kept at the point it sampled of the lattice of an
    anchor camera (slot x lattice points x 3, bfloat16, NaN where there is none: the image and PAD
    around it)."""

    def __init__(self, width, height, anchor, device):
        self.w, self.h = width, height
        self.n = width * height
        self.lw = -(-width // SPAN)  # the lattice camera's image: SPAN pixels wide each
        self.ln = self.lw * height
        pad = _pad(width, height)
        self.pad = wp.vec2i(pad // SPAN, pad)
        self.tw, self.th = self.lw + 2 * (pad // SPAN), height + 2 * pad
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        n = self.n
        self.samples = torch.full((CLASSES, self.tw * self.th, 3), float("nan"),
                                  dtype=torch.bfloat16, device=dev)  # fmt: skip
        # of the last slot pushed: the point each pixel sampled, and the pixel each point keeps
        self.cells = torch.full((self.ln,), -1, dtype=torch.int32, device=dev)
        self.owner = torch.full((self.tw * self.th,), INTMAX, dtype=torch.int32, device=dev)
        self.us = [torch.zeros((n, 2), dtype=torch.float64, device=dev) for _ in range(2)]
        self.oks = [torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(2)]
        self.mu = torch.zeros(n, dtype=torch.float32, device=dev)
        self.out = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self.cov = torch.zeros(n, dtype=torch.float32, device=dev)
        self.edge_buf = torch.zeros((self.h, self.w, 3), dtype=torch.float32, device=dev)
        self.marks = torch.zeros((len(MARKS), n), dtype=torch.bool, device=dev)
        self.limb_w = torch.zeros(n, dtype=torch.float32, device=dev)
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
        self.w_samples = wp.from_torch(self.samples, dtype=Sample)
        self.w_cells = wp.from_torch(self.cells)
        self.w_owner = wp.from_torch(self.owner)
        self.w_us = [wp.from_torch(u, dtype=wp.vec2d) for u in self.us]
        self.w_oks = [wp.from_torch(ok) for ok in self.oks]
        self.w_mu = wp.from_torch(self.mu)
        self.w_out = wp.from_torch(self.out, dtype=wp.vec3)
        self.w_cov = wp.from_torch(self.cov)
        self.w_marks = wp.from_torch(self.marks.view(torch.uint8))
        self.w_trail = wp.from_torch(self.marks[MARKS.index("trail")].view(torch.uint8))
        self.w_limb_w = wp.from_torch(self.limb_w)
        self.w_edge = wp.from_torch(self.edge_buf.view(-1, 3), dtype=wp.vec3)
        self.w_none = wp.zeros(1, dtype=wp.uint8, device=wp.device_from_torch(dev))
        self.w_none2 = wp.zeros((1, 1), dtype=wp.uint8, device=wp.device_from_torch(dev))
        self.w_slots = wp.from_torch(self.slots, dtype=wp.vec2i)
        self.w_cls = wp.from_torch(self.cls, dtype=wp.vec2)
        # on torch's stream: ordered with the renderer's launches and torch's copies (none on
        # the CPU: Warp's CPU backend, for the tests)
        self.device = wp.device_from_torch(dev)
        self.stream = (wp.stream_from_torch(torch.cuda.current_stream(dev))
                       if dev.type == "cuda" else None)  # fmt: skip
        self.launch = Launcher()
        self._ring_key = None
        self.set_anchor(anchor)

    @staticmethod
    def size(width, height):
        """The bytes a ring takes on the device, its buffers a pixel included."""
        pad = _pad(width, height)
        table = (-(-width // SPAN) + 2 * (pad // SPAN)) * (height + 2 * pad)
        return CLASSES * table * 6 + 170 * width * height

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

    @staticmethod
    def _view_of(camera):
        """A camera's lattice image: (its origin, its rays' axes, their inverse)."""
        o, m, k = lattice_of(camera)
        mki = m @ np.linalg.inv(k)
        return (wp.vec3d(*np.asarray(o, np.float64)), wp.mat33d(*mki.ravel()),
                wp.mat33d(*np.linalg.inv(mki).ravel()))  # fmt: skip

    def _place(self, anchor):
        self.views[self.now] = self._view_of(anchor)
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
        for a in ((1 - self.now, self.now) if self.both() else (self.now,)):
            self._seen_on(self.views[a], self.n, self.w, cam, self.w_us[a], self.w_oks[a],
                          self.w_mu)  # fmt: skip
        self._seen_on(self.views[self.now], self.ln, self.lw, lattice_of(cam), self.w_lu,
                      self.w_lok, self.w_lmu)  # fmt: skip
        self.ok = self.oks[self.now]
        self._key = key

    def _seen_on(self, view, n, width, camera, u, ok, mu):
        """_coords of the n pixels of `camera` on the image of `view` (`_view_of`'s)."""
        o, m, k = camera
        o, mki = np.asarray(o, np.float64), m @ np.linalg.inv(k)
        aa = np.array(view[2], np.float64).reshape(3, 3)
        self.launch(_coords, dim=n,
                    inputs=[wp.mat33d(*mki.ravel()), wp.mat33d(*(aa @ mki).ravel()),
                            wp.vec3d(*(aa @ (o - np.array(view[0], np.float64)))),
                            wp.vec3d(*(mki.T @ o)),
                            wp.float64(float(o @ o) - EARTH_RADIUS**2), RADIUS, width, u, ok, mu],
                    device=self.device, stream=self.stream)  # fmt: skip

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
        taken = wp.from_torch(frame.reshape(-1, 3).contiguous(), dtype=wp.vec3)
        self.owner.fill_(INTMAX)
        self.launch(_cells, dim=self.ln, inputs=[self.w_lu, ok, *self._lattice(c)],
                    device=self.device, stream=self.stream)  # fmt: skip
        then, on, _ = self.taken.get(slot, (self.time, self.now, None))
        age = self.time - then
        if age > 0 and on == self.now:  # (the same lattice: the same ground points)
            self._change(taken, slot, age)
        self.taken[slot] = (self.time, self.now, np.asarray(cam[0], np.float64))
        self.samples[slot].fill_(float("nan"))
        self.launch(_store, dim=self.ln,
                    inputs=[slot, taken, self.w_cells, self.w_owner, self.w_samples],
                    device=self.device, stream=self.stream)  # fmt: skip
        self.ring = [r for r in self.ring if r[0] != slot]
        self.ring.append((slot, (float(c[0]), float(c[1])), self.now))
        return slot

    def _lattice(self, c):
        """_cells' inputs after the pixels': the lattice of class offset c and its tables."""
        return (wp.vec2d(float(c[0]), float(c[1])), self.ao, self.amki, wp.float64(EARTH_RADIUS),
                self.pad, self.tw, self.th, self.w_cells, self.w_owner)  # fmt: skip

    def _change(self, taken, slot, age):
        """The samples' change a frame (`rate`), from the new samples and the slot's own, `age`
        frames older, of the same ground points: averaged over tiles and frames."""
        rows = -(-self.h // LAG_STEP)
        d = torch.empty((rows * self.lw, 4), dtype=torch.float32, device=self.height.device)
        self.launch(_changes, dim=rows * self.lw,
                    inputs=[self.lw, LAG_STEP, slot, taken, self.w_cells, self.w_samples,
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

    def lag(self, res, picked=None):
        """What the ring's samples, `age` frames old on average, miss of this frame's light added
        to the image `res` (H, W, 3), in place (`picked`, a renderer.Listed: to these pixels):
        their change a frame by their mean age."""
        ages = [self.time - self.taken[r[0]][0] for r in self.ring]
        age = sum(ages) / max(len(ages), 1)
        if self.rate is None or age <= 0:
            return
        rate = self.rate[0].contiguous()
        inputs = [self.w, SPAN, self.lw, rate.shape[2], rate.shape[1], float(LAG_TILE), float(age),
                  wp.from_torch(rate), self.w_height,
                  wp.from_torch(res.view(-1, 3), dtype=wp.vec3)]  # fmt: skip
        if picked is None:
            self.launch(_lag, dim=self.n, inputs=inputs, device=self.device, stream=self.stream)
        elif picked.most:
            self.launch(_lag_list, dim=picked.most, inputs=[picked.idx, picked.count, *inputs],
                        device=self.device, stream=self.stream)  # fmt: skip

    def push_pixels(self, slot, frame, picked, cam, c):
        """The pixels `picked` (a renderer.Listed) of `frame` (this camera's, class c) into
        `slot`, the last pushed."""
        m, which = picked.most, (picked.idx, picked.count)
        if m == 0:
            return
        self.coords(cam)
        self.launch(_cells_list, dim=m, inputs=[*which, self.w_lu, self.w_lok, *self._lattice(c)],
                    device=self.device, stream=self.stream)  # fmt: skip
        self.launch(_store_list, dim=m,
                    inputs=[*which, slot,
                            wp.from_torch(frame.reshape(-1, 3).contiguous(), dtype=wp.vec3),
                            self.w_cells, self.w_owner, self.w_samples],
                    device=self.device, stream=self.stream)  # fmt: skip

    def mix(self, other, skip, which=None):
        """`other`'s pixels (res, cov) mixed into this ring's, by their coverages."""
        self.launch(_mix, dim=self.n,
                    inputs=[self.w_out, self.w_cov, wp.from_torch(skip),
                            wp.from_torch(other[0], dtype=wp.vec3), wp.from_torch(other[1]),
                            wp.from_torch(skip if which is None else which),
                            int(which is not None)],
                    device=self.device, stream=self.stream)  # fmt: skip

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
        self._up(self.back, moves @ far / max(d2, 1e-12))
        for a in ((0, 1) if self.both() else (self.now,)):
            if d2 < 1.0:
                self.pars[a].zero_()
                continue
            view = self.views[a]
            self.launch(_parallax, dim=self.n,
                        inputs=[wp.vec3(*o), wp.mat33(*(m @ np.linalg.inv(k)).ravel()),
                                wp.vec3(*old), float(o @ o - EARTH_RADIUS**2),
                                float(old @ old - EARTH_RADIUS**2), wp.vec3(*view[0]),
                                wp.mat33(*np.asarray(view[2]).ravel()), self.w, SPAN, self.lw,
                                self.h, self.w_height, self.w_oks[a], self.w_pars[a]],
                        device=self.device, stream=self.stream)  # fmt: skip

    @staticmethod
    def _up(dst, rows):
        """Small host values into the first rows of `dst`, in the stream's order, without waiting
        (a copy from memory that is not pinned waits for all the GPU has queued)."""
        t = torch.as_tensor(np.asarray(rows), dtype=dst.dtype)
        dst[: len(t)].copy_(t.pin_memory() if dst.is_cuda else t, non_blocking=True)

    def _sync_ring_meta(self):
        n = len(self.ring)
        rkey = tuple(self.ring)
        if rkey != self._ring_key:
            self._up(self.slots, [(s, a) for s, _, a in self.ring])
            self._up(self.cls, [c for _, c, _ in self.ring])
            self._ring_key = rkey
        m = n // SPAN
        r0 = 0.25 if m < 8 else (0.32 if m < 16 else 0.375)  # the tent's plateau
        return n, float(r0)

    def resolve(self, cam):
        """The image (H, W, 3) and coverage (H, W) of camera `cam` from the ring."""
        self.coords(cam)
        n, r0 = self._sync_ring_meta()
        self.parallax(cam)
        self.launch(_resolve, dim=self.n,
                    inputs=[*self._lattices(), self.w_samples, self.w_slots,
                            self.w_cls, n, self.pad, self.tw, self.th, self.w, self.h, r0,
                            int(SCALED), float(SPAN), self.w_out, self.w_cov],
                    device=self.device, stream=self.stream)  # fmt: skip
        return self.out.view(self.h, self.w, 3), self.cov.view(self.h, self.w)

    def resolve_list(self, cam, picked, out, cov):
        """Resolve only the pixels `picked` (a renderer.Listed) in-place into `out` (H, W, 3) and
        `cov` (H, W)."""
        m = picked.most
        if m == 0:
            return
        self.coords(cam)
        n, r0 = self._sync_ring_meta()
        self.parallax(cam)
        self.launch(_resolve_list, dim=m,
                    inputs=[picked.idx, picked.count, *self._lattices(), self.w_samples,
                            self.w_slots, self.w_cls, n, self.pad, self.tw, self.th, self.w, self.h,
                            r0, int(SCALED), float(SPAN),
                            wp.from_torch(out.view(-1, 3), dtype=wp.vec3),
                            wp.from_torch(cov.view(-1))],
                    device=self.device, stream=self.stream)  # fmt: skip


class _Borrowed(Ring):
    """The ring of another camera of the scene (`host`; cameras.CameraRenderer) resolved for the
    pixels of this one (w x h), for the same step: buffers of its own and the host's
    samples (every attribute it has not is the host's as it is now)."""

    def __init__(self, w, h, host):
        self.host = host
        self.w, self.h, self.n, self.lw = w, h, w * h, -(-w // SPAN)
        self.ln = self.lw * h
        n, dev = self.n, host.out.device
        self.us = [torch.zeros((n, 2), dtype=torch.float64, device=dev) for _ in range(2)]
        self.oks = [torch.zeros(n, dtype=torch.int32, device=dev) for _ in range(2)]
        self.at = torch.zeros((n, 2), dtype=torch.float64, device=dev)  # on the host's image now
        self.at_ok = torch.zeros(n, dtype=torch.int32, device=dev)
        self.mu = torch.zeros(n, dtype=torch.float32, device=dev)
        self.out = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self.cov = torch.zeros(n, dtype=torch.float32, device=dev)
        self.pars = [torch.zeros((n, 2), dtype=torch.float32, device=dev) for _ in range(2)]
        self.back = torch.zeros(CLASSES, dtype=torch.float32, device=dev)
        self.height = torch.zeros(self.ln, dtype=torch.float32, device=dev)
        self.taken_px = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.no_rate = torch.zeros((8, 1, 1), dtype=torch.float32, device=dev)
        self.w_us = [wp.from_torch(u, dtype=wp.vec2d) for u in self.us]
        self.w_oks = [wp.from_torch(ok) for ok in self.oks]
        self.w_at, self.w_at_ok = wp.from_torch(self.at, dtype=wp.vec2d), wp.from_torch(self.at_ok)
        self.w_mu, self.w_cov = wp.from_torch(self.mu), wp.from_torch(self.cov)
        self.w_out = wp.from_torch(self.out, dtype=wp.vec3)
        self.w_pars = [wp.from_torch(p, dtype=wp.vec2) for p in self.pars]
        self.w_back, self.w_height = wp.from_torch(self.back), wp.from_torch(self.height)
        self.w_taken_px = wp.from_torch(self.taken_px)
        self.launch = Launcher()
        self._ring_key = None

    @staticmethod
    def size(w, h):
        """The bytes it takes, about."""
        return 125 * w * h

    def sheet(self):
        """The buffers of a frame drawn from it alone (_Guest)."""
        if "edge_buf" not in self.__dict__:
            n, dev = self.n, self.out.device
            self.edge_buf = torch.zeros((self.h, self.w, 3), dtype=torch.float32, device=dev)
            self.marks = torch.zeros((len(MARKS), n), dtype=torch.bool, device=dev)
            self.limb_w = torch.zeros(n, dtype=torch.float32, device=dev)
            self.seen = torch.zeros(self.ln, dtype=torch.float32, device=dev)
            self.w_edge = wp.from_torch(self.edge_buf.view(-1, 3), dtype=wp.vec3)
            self.w_marks = wp.from_torch(self.marks.view(torch.uint8))
            self.w_trail = wp.from_torch(self.marks[MARKS.index("trail")].view(torch.uint8))
            self.w_limb_w, self.w_seen = wp.from_torch(self.limb_w), wp.from_torch(self.seen)
        return self

    def __getattr__(self, name):
        if "host" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.host, name)

    def coords(self, cam):
        for a in ((1 - self.now, self.now) if self.both() else (self.now,)):
            self._seen_on(self.views[a], self.n, self.w, cam, self.w_us[a], self.w_oks[a],
                          self.w_mu)  # fmt: skip

    def look(self, cam, host_cam):
        """What the host's ring holds of the ground `cam` sees, `host_cam` the host's camera now:
        `out` and `cov`, the pixels `taken_px` it draws itself and the heights it saw."""
        host = self.host
        self._ring_key = None
        self._seen_on(self._view_of(host_cam), self.n, self.w, cam, self.w_at, self.w_at_ok,
                      self.w_mu)  # fmt: skip
        self.launch(_borrow_heights, dim=self.ln,
                    inputs=[self.w_at, self.w_at_ok, host.lw, host.h, host.w_height, self.w, SPAN,
                            self.lw, self.w_height],
                    device=self.device, stream=self.stream)  # fmt: skip
        self.resolve(cam)
        # (its samples as old as they were in its own frame of this step, that `time` counts)
        ages = [host.time - 1 - host.taken[r[0]][0] for r in host.ring]
        age = sum(ages) / max(len(ages), 1) if host.rate is not None else 0.0
        rate = self.no_rate if host.rate is None else host.rate[0].contiguous()
        self.launch(_borrow, dim=self.n,
                    inputs=[self.w_at, self.w_at_ok, self.w_mu, self.w_cov, host.lw, host.h,
                            SHARE_EDGE, LIMB_MU + LIMB_BLEND, SHARE_COVERAGE, float(LAG_TILE),
                            rate.shape[2], rate.shape[1], float(age), SPAN, wp.from_torch(rate),
                            host.w_height, self.w_out, self.w_taken_px],
                    device=self.device, stream=self.stream)  # fmt: skip
        return self


# --- a frame ----------------------------------------------------------------------------------


class _View:
    """One frame of the reuse: its class's samples rendered and pushed into the ring, the image
    resolved from the ring, the edge's own rays drawn, the image assembled (`image`); later(need)
    renders the pixels hidden then seen (EarthRenderer.render_behind's fill)."""

    def __init__(self, reuse, camera, when, chunk, night, hidden, ring, cam, lent=()):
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
        self.lhid = None if hidden is None else ~self._narrow(self.vis)
        self.lent = self.theirs = None
        if lent:
            self._take(lent)
        if self.lhid is not None:
            self.hid_u8 = self.lhid.to(torch.uint8).contiguous()
        self.fill = None
        self.out = None
        self.edge_img = ring.edge_buf
        self.drawn_edge = None
        self.trail_mask = None
        self.halo = self.limb = self.rim = None

    def _take(self, lent):
        """The pixels other cameras draw for this step (`lent`: their _Borrowed, looked at): no
        ray of this one's there."""
        first = lent[0]
        for other in lent[1:]:
            skip = torch.zeros_like(first.taken_px)
            first.mix((other.out, other.cov), skip)
            seen = other.taken_px & ~first.taken_px
            wide = self._narrow(seen.view(self.camera.height, self.camera.width).bool())
            first.height.copy_(torch.where(wide.reshape(-1), other.height, first.height))
            first.taken_px |= other.taken_px
        self.lent = first
        self.theirs = first.taken_px.view(self.camera.height, self.camera.width).bool()
        self.ltheirs = ~self._narrow(~self.theirs)
        self.lhid = self.ltheirs if self.lhid is None else self.lhid | self.ltheirs

    def _narrow(self, mask):
        """(H, W) bool -> the lattice camera's (H, lw): where any of its SPAN pixels is."""
        if SPAN == 1:
            return mask
        m = torch.nn.functional.pad(mask, (0, self.ring.lw * SPAN - mask.shape[1]))
        return m.view(m.shape[0], self.ring.lw, SPAN).any(-1)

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
        if self.lhid is not None:  # (the heights the ring keeps under a vehicle: another frame's)
            self.ring.height.masked_fill_(self.lhid.reshape(-1), 0.0)
        if self.lent is not None:
            torch.where(self.ltheirs.reshape(-1), self.lent.height, self.ring.height,
                        out=self.ring.height)  # fmt: skip
        self.slot = self.ring.push(out, self.cam, cls,
                                   mask=None if self.lhid is None else ~self.lhid)
        self.cls, self.out = cls, out

    def finish(self):
        """After the frame's sample: the resolve, the edge's rays and the image."""
        self._resolve()
        self._edge()
        self.image = self._assemble()

    def _resolve(self):
        self.ring.coords(self.cam)
        self.earth = self.ring.ok.view(self.camera.height, self.camera.width).bool()
        self.w_earth = self.ring.w_oks[self.ring.now]
        self.geo = self.fill.geo
        if self.lent is None:
            self.res, self.cov = self.ring.resolve(self.cam)
            self.ring.lag(self.res)
        else:  # (its own ring where no other camera draws the ground, with what theirs held)
            ring = self.ring
            self.res, self.cov = ring.out.view(ring.h, ring.w, 3), ring.cov.view(ring.h, ring.w)
            mine = self.fast.compact(~self.theirs)
            ring.resolve_list(self.cam, mine, self.res, self.cov)
            ring.lag(self.res, mine)
            ring.mix((self.lent.out, self.lent.cov), self.lent.taken_px)

    def _own(self, mask, n, dst):
        """The pixels `mask` with their own rays, n x n a pixel, written directly into `dst`
        at the masked pixels (no clone/copy of `self.out`)."""
        g = self.geo
        keep = (g.lattice, g.ss, g.sub_width, g.first, g.width)
        k = np.asarray(self.camera.K, np.float64).copy()
        k[0, :] *= n
        k[1, :] *= n
        g.lattice, g.ss, g.sub_width, g.first = 0, int(n), int(self.camera.width) * int(n), 0
        g.width = int(self.camera.width)
        g.inv_k = self.fast.wp.mat33d(*np.linalg.inv(k).ravel())
        try:
            self.fill(mask, dst=dst)
        finally:
            g.lattice, g.ss, g.sub_width, g.first, g.width = keep
            g.inv_k = self.fast.wp.mat33d(*np.linalg.inv(self.low.K).ravel())

    def _edged(self):
        """Whether the image has anything but ground of the lattice."""
        return not (self.reuse.off == 0.0 and all_ground(self.cam, self.ring.w, self.ring.h))

    def _edge(self):
        """Draw halo, grazing band, rim and trail (the pixels not hidden) into `self.edge_img`."""
        ring = self.ring
        # (an image of ground alone, all of it on the lattice, has no edge: nothing to look for)
        edged = self._edged()
        near, sides = ring.w_none, ring.w_none2
        if edged:
            near = wp.from_torch(_dilate(self.earth, HALO_PX).view(-1).view(torch.uint8))
            sides = wp.from_torch(_dilate(torch.stack([self.earth, ~self.earth]), RIM_PX)
                                  .view(2, -1).view(torch.uint8))  # fmt: skip
        self.w_hidden = (ring.w_none if self.hidden is None else
                         wp.from_torch(self.hidden.reshape(-1).view(torch.uint8)))  # fmt: skip
        self.ring.launch(_marks, dim=ring.n,
                         inputs=[self.w_earth, ring.w_mu, ring.w_cov, int(edged), near,
                                 sides, int(self.hidden is not None), self.w_hidden, ring.w_marks,
                                 ring.w_limb_w],
                         device=ring.device, stream=ring.stream)  # fmt: skip
        self.halo, self.limb, self.rim, self.trail_mask, own, self.drawn_edge = (
            ring.marks.view(len(MARKS), *self.earth.shape))  # fmt: skip
        self._own(own, EDGE_SS, self.edge_img)
        if edged:
            self._own(self.rim if self.vis is None else self.rim & self.vis, RIM_SS, self.edge_img)

    def _parts(self, trail, has_hidden, hidden, image):
        """The assembly kernels' inputs."""
        ring = self.ring
        return [self.w_earth, ring.w_cov, ring.w_out, ring.w, ring.lw, SPAN,
                wp.from_torch(self.out.view(-1, 3), dtype=wp.vec3), ring.w_edge, ring.w_marks,
                trail, ring.w_limb_w, has_hidden, hidden,
                wp.from_torch(image.view(-1, 3), dtype=wp.vec3)]  # fmt: skip

    def _assemble(self):
        image = torch.empty_like(self.edge_img)
        self.ring.launch(_assemble_kernel, dim=self.ring.n,
                         inputs=self._parts(self.ring.w_trail, int(self.hidden is not None),
                                            self.w_hidden, image),
                         device=self.ring.device, stream=self.ring.stream)  # fmt: skip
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
        mine = need if self.theirs is None else need & ~self.theirs  # (theirs: resolved)
        lneed = self._narrow(mine) & self.lhid  # (the lattice's pixels not rendered yet)
        l_idx = self.fast.compact(lneed)
        self.fill(lneed, idx=l_idx)
        self.ring.push_pixels(self.slot, self.out, l_idx, self.cam, self.cls)  # (the ground's)
        self.lhid = self.lhid & ~lneed
        self.vis = self.vis | need
        self.hidden = self.hidden & ~need
        # Re-resolve only `need` and its 2-pixel border (whose 2x2 tent could touch new samples)
        patch = _dilate(mine, 2) & self.vis
        if self.theirs is not None:
            patch &= ~self.theirs
        patch_idx = self.fast.compact(patch)
        self.ring.resolve_list(self.cam, patch_idx, self.res, self.cov)
        self.ring.lag(self.res, patch_idx)
        if self.lent is not None:
            self.ring.mix((self.lent.out, self.lent.cov), self.lent.taken_px,
                          patch.to(torch.uint8).reshape(-1).contiguous())  # fmt: skip
            patch_idx = self.fast.compact(patch | need)
        # Update masks and draw own rays only for newly uncovered / newly low-coverage pixels
        trail_p = (self.cov < TRAIL_COVERAGE) & self.earth & patch
        self.trail_mask = (self.trail_mask & ~patch) | trail_p
        edge2_new = (((self.halo | self.limb) & need) | trail_p) & ~self.rim & ~self.drawn_edge
        rim_new = self.rim & need & ~self.drawn_edge
        self._own(edge2_new, EDGE_SS, self.edge_img)
        self._own(rim_new, RIM_SS, self.edge_img)
        self.drawn_edge = self.drawn_edge | edge2_new | rim_new
        self._assemble_again(patch_idx)
        return True

    def _assemble_again(self, patch_idx):
        """The pixels `patch_idx` alone assembled in place, by _assemble's own function."""
        if patch_idx.most > 0:
            trail = wp.from_torch(self.trail_mask.view(-1).view(torch.uint8))
            self.ring.launch(_assemble_list_kernel, dim=patch_idx.most,
                             inputs=[patch_idx.idx, patch_idx.count,
                                     *self._parts(trail, 0, self.ring.w_none, self.image)],
                             device=self.ring.device, stream=self.ring.stream)  # fmt: skip


def settings(view):
    """What the light of a camera's image depends on besides the camera and the instant, which each
    camera may have of its own (cameras.py): only those alike share theirs."""
    fast = view._fast
    return (tuple(view.camera_model.k), id(view.globe), id(view.atmosphere), fast._quality,
            fast.jitter_mode, fast.options)  # fmt: skip


def _counted(*masks):
    """How many pixels each has, on their way to the host: (counts, event)."""
    count = torch.stack([m.sum() for m in masks])
    if not count.is_cuda:
        return count, None
    kept = torch.empty(len(masks), dtype=count.dtype, pin_memory=True)
    kept.copy_(count, non_blocking=True)
    event = torch.cuda.Event()
    event.record()
    return kept, event


class _Guest(_View):
    """A frame of a camera whose ground others see at the same step (`lent`: their _Borrowed,
    looked at): resolved from their samples, without a ring of its own; what they do not hold
    (the border, what a vehicle hides from them) has its own rays, as a trail."""

    def __init__(self, reuse, camera, when, chunk, night, hidden, cam, lent):
        self.reuse, self.camera, self.cam = reuse, camera, cam
        self.fast, self.ring = reuse.renderer._fast, lent[0].sheet()
        h, w = camera.height, camera.width
        self.hidden = None if hidden is None else hidden.reshape(h, w).bool()
        self.vis = None if hidden is None else ~self.hidden
        ring = self.ring
        for other in lent[1:]:
            ring.mix((other.out, other.cov), torch.zeros_like(ring.taken_px))
            ring.taken_px |= other.taken_px
        self.theirs = ring.taken_px.view(h, w).bool()
        self.res, self.cov = ring.out.view(h, w, 3), ring.cov.view(h, w)
        self.edge_img = ring.edge_buf
        self.earth = (ring.mu > 0.0).view(h, w)
        self.w_earth = wp.from_torch(self.earth.reshape(-1).to(torch.int32))
        # the space beyond the halo has the lattice camera's rays; without any, only their setup
        self.low = Camera(camera.position, camera.rotation,
                          np.diag([1.0 / SPAN, 1.0, 1.0]) @ np.asarray(camera.K, np.float64),
                          ring.lw, h, camera.frame)  # fmt: skip
        self.edged = not all_ground(cam, w, h)
        self.space = self._narrow(~self.earth) if self.edged else None
        shown = self.space
        if self.edged and self.vis is not None:
            shown = self._narrow(~self.earth & self.vis)
        o, m, k = lattice_of(cam)
        self.fast.lattice = (o, m, k, OFFSETS[0], float(np.asarray(camera.K)[0, 0]), camera,
                             ring.w_seen)  # fmt: skip
        try:
            self.out = self.fast.render(
                self.low, when, 1, None, chunk, None, night, True, 1.0,
                hidden=None if shown is None else (~shown).to(torch.uint8).contiguous(),
                trace=self.edged)  # fmt: skip
        finally:
            self.fast.lattice = None
        self.shown = shown
        self.fill = self.fast._fill
        self.geo = self.fill.geo

    def _resolve(self):
        """(Done: the others' rings, looked at.)"""

    def missed(self):
        """How many pixels had to be drawn as a trail, and how many the ground has, on their way
        to the host: (counts, event)."""
        return _counted(self.trail_mask, self.earth)

    def _edged(self):
        return self.edged

    def later(self, need, listed=None):
        """_View.later: nothing to resolve again, the others' samples were taken whole."""
        if self.fast._views != self.views:
            return False
        if listed is not None and listed.numel() == 0:
            return True
        need = need.reshape(self.hidden.shape).to(self.hidden.device).bool() & self.hidden
        if self.edged:
            wide = self._narrow(need & ~self.earth) & ~self.shown
            self.fill(wide, idx=self.fast.compact(wide))
            self.shown = self.shown | wide
        self.vis = self.vis | need
        self.hidden = self.hidden & ~need
        trail = (self.cov < TRAIL_COVERAGE) & self.earth & need
        self.trail_mask = self.trail_mask | trail
        own = (((self.halo | self.limb) & need) | trail) & ~self.rim & ~self.drawn_edge
        rim = self.rim & need & ~self.drawn_edge
        self._own(own, EDGE_SS, self.edge_img)
        self._own(rim, RIM_SS, self.edge_img)
        self.drawn_edge = self.drawn_edge | own | rim
        self._assemble_again(self.fast.compact(need))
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
        self.step = None  # the scene's step served from the ring (_round), else None
        self.lent = {}  # another camera's ring -> this one's view of it (_Borrowed)
        self.borrowed = 0  # (a count, for tests and profiles: the frames others' rings helped)
        self.guest = False  # no ring of its own: others' samples hold its ground (_as_guest)
        self.steady = 0  # the frames in a row whose hosts could have it as a guest
        self.wait = 0  # those it takes to be one again (GUEST_WAIT with a ring of its own)
        self.spared = -GUEST_AWAY  # the frame a guest last found no host and was still one
        self.missed = []  # a guest's last frames' _Guest.missed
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
        if self.guard:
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
        if self.guard:
            self.hard, self.build, self.last = True, None, cam
            return True
        if self.cut and self.cut_before:  # cut after cut (cameras alternated): production's
            self.hard, self.build, self.last, self.force = True, None, cam, False  # alone
            return True
        b = self.build
        hard = self.last is None or self.force or self.hard and b is None or self.cut
        self.force = False
        if hard and self.last is not None and self.ring is not None and not self.hard:
            self.cuts += 1
        if hard:
            if b is not None:
                ring = b["ring"]
            else:
                ring = self._another(w, h, cam)
            if ring is None:  # (no memory for this camera's: production's render serves it)
                self.hard, self.last = True, cam
                return True
            ring.set_anchor(cam)
            b = self.build = {"ring": ring, "anchor": cam, "k": 0}
            self.hard = True
        if b is not None:
            self._grow(camera, when, chunk, night, hidden, cam)
        if self.hard:
            self.last = cam
            return True
        return False

    def _grow(self, camera, when, chunk, night, hidden, cam):
        """The next SPREAD classes of the ring being built; once it is whole, it serves."""
        b = self.build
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
        if b["k"] >= CLASSES:
            self._give_up(self.ring)
            self.ring, self.anchor, self.k = b["ring"], b["anchor"], b["k"]
            self.build, self.hard = None, False
            self.anchors += 1
        else:
            b["ring"].time += 1  # (its samples' ages count from its first class)

    def _another(self, w, h, cam):
        """A ring to build: the one given up, by another of the scene's cameras too, or a new
        one; None without the memory for it (a camera of `for_camera`: the renderer's own goes
        ahead)."""
        r = self.renderer
        ring, self.spare = self.spare, None
        ring = ring or r._root().rings.pop((w, h), None)
        if ring is None and (r is r._root() or r._fits(Ring.size(w, h))):
            ring = Ring(w, h, cam, r.device)
        return ring

    def _give_up(self, ring):
        """A ring kept for the next one built: this camera's, or the scene's with several."""
        root = self.renderer._root()
        if ring is not None and root.cameras:
            root.rings[ring.w, ring.h] = ring
        else:
            self.spare = ring

    def _round(self, when, night):
        """The scene's step this frame belongs to: a new one when the hour (or the night) changes
        or a camera already drawn in it comes round again (the hour may stand still)."""
        root = self.renderer._root()
        n, light, seen = root.round
        if light != (as_utc(when), bool(night)) or id(self) in seen:
            n, seen = n + 1, set()
        root.round = (n, (as_utc(when), bool(night)), seen | {id(self)})
        return n

    def _hosts(self, cam, step, w, h):
        """The other cameras of the scene whose rings hold at this step ground this one sees, the
        one that holds most first, each with ground those before it do not hold; the fraction of
        its ground they hold together; and whether all are within SHARE_M and SHARE_DEFORM (a
        guest's may lie GUEST_FAR times as far, until it has a ring of its own)."""
        r = self.renderer
        root = r._root()
        ground, found = None, []
        far = GUEST_FAR if self.guest else 1.0
        mine = settings(r)
        for v in (root, *root.cameras.values()):
            o = getattr(v, "reuse", None)
            if o is None or o is self or o.step is None or o.step != step or settings(v) != mine:
                continue
            away = np.linalg.norm(np.asarray(o.last[0]) - np.asarray(cam[0]))
            if away > far * SHARE_M:
                continue
            ground, on, deform = overlap(o.last, cam, w, h, o.size[0], o.size[1])
            if on.any() and deform <= far * SHARE_DEFORM:
                found.append((o, on, away <= SHARE_M and deform <= SHARE_DEFORM))
        hosts, held, near = [], np.zeros_like(ground) if found else None, True
        while found:
            o, on, close = max(found, key=lambda f: (f[2], (f[1] & ~held).sum()))
            if (on & ~held).sum() < SHARE_MIN * ground.sum():
                break
            hosts.append(o)
            held, near = held | on, near and close
            found = [f for f in found if f[0] is not o]
        return hosts, float(held.sum() / ground.sum()) if hosts else 0.0, near

    def _lent(self, cam, w, h, hosts):
        """The rings of `hosts` (_hosts') looked at for this camera's pixels."""
        r = self.renderer
        out, rings = [], {}
        for o in hosts:
            b = self.lent.get(id(o.ring))
            if b is None or b.host is not o.ring:
                if not r._fits(_Borrowed.size(w, h)):
                    continue
                b = _Borrowed(w, h, o.ring)
            rings[id(o.ring)] = b
            out.append(b.look(cam, o.last))
        self.lent = rings  # (those not asked for let go)
        self.borrowed += bool(out)
        return out

    def _as_guest(self, camera, when, chunk, night, hidden, cam, hosts, share, near):
        """The frame drawn from the samples of `hosts` (_hosts'), or None: not where they hold too
        little of the ground (`share`), nor soon after they did. A guest that is to leave them
        draws on from what they hold, with a ring built beside it, `_grow`, that serves it once
        whole."""
        w, h = camera.width, camera.height
        turns = self.renderer._root().turns
        self.steady = self.steady + 1 if near and share >= GUEST_IN else 0
        if len(self.missed) >= GUEST_LAG:
            counts, event = self.missed.pop(0)
            if event is not None:
                event.synchronize()
            trail, ground = counts.tolist()
            if trail > (1.0 - GUEST_OUT) * ground:
                self.steady, self.wait = 0, GUEST_AWAY
        if self.guest:
            stays = (near and share >= GUEST_OUT and self.wait < GUEST_AWAY
                     and self.build is None)  # fmt: skip
        else:
            wait = self.wait if self.ring is None else max(self.wait, GUEST_WAIT)
            stays = self.steady > 0 and (self.steady >= wait or self.cut)
        if not (stays or self.guest):
            return None
        lent = self._lent(cam, w, h, hosts)
        if len(lent) < len(hosts):  # (no memory for what they lend)
            return None
        if stays:
            for ring in (None if self.build is None else self.build["ring"], self.ring):
                self._give_up(ring)
            self.ring = self.anchor = self.build = None
            self.guest, self.hard, self.wait = True, False, 0
        else:
            self.missed = []  # (what they miss is no longer theirs to hold)
            if self.build is None:
                ring = self._another(w, h, cam)
                if ring is not None:
                    self.build = {"ring": ring, "k": 0}
            if self.build is not None:
                if self.cut or self.build["k"] == 0:
                    self.build["ring"].set_anchor(cam)
                    self.build.update(anchor=cam, k=0)
                self._grow(camera, when, chunk, night, hidden, cam)
                if self.ring is not None:
                    self.ring.time += 1
                    self._leave()
        behind = turns.behind(self.renderer, camera, cam, when, night) if stays else None
        if behind is not None:  # (rays of its own only where neither has a pixel)
            image, got, whole = behind
            ring = lent[0]
            for other in lent[1:]:
                ring.mix((other.out, other.cov), torch.zeros_like(ring.taken_px))
            ring.launch(_over, dim=ring.n,
                        inputs=[ring.w_at_ok, ring.w_mu, ring.w_cov, ring.w_out,
                                wp.from_torch(image.view(-1, 3), dtype=wp.vec3),
                                wp.from_torch(got)],
                        device=ring.device, stream=ring.stream)  # fmt: skip
            self.last, self.force = cam, False
            self.frames += 1
            if whole:
                return image, None
            earth = ring.at_ok != 0
            lacks = (got == 0) & earth
            if hidden is not None:
                lacks &= ~hidden.reshape(-1).bool()
            self.missed.append(_counted(lacks, earth))
            return turns.rest(self.renderer, camera, when, EDGE_SS, night, hidden, image, got)
        view = _Guest(self, camera, when, chunk, night, hidden, cam, lent)
        view.finish()
        view.views = self.renderer._fast._views
        if stays:
            self.missed.append(view.missed())
        self.last, self.force = cam, False
        self.frames += 1
        return view.image, (None if hidden is None else view.later)

    def _leave(self):
        """A guest no more: again once its hosts have been there for `wait` frames in a row."""
        self.guest, self.steady, self.wait = False, 0, max(self.wait, GUEST_WAIT)
        self.missed = []

    def _without_hosts(self, camera, when, chunk, night, hidden, cam):
        """A guest whose hosts are gone: whether production's render serves the frame and it stays
        a guest (as in a cut of theirs with "whole": they are back in the next). Else the ring
        begun beside them, if any, is ended ("spread": as the frames go), or one started."""
        once = self.reanchor == "whole" and self.steady > 1 and self.build is None
        if once and self.frames - self.spared >= GUEST_AWAY:
            self.last, self.spared, self.steady = cam, self.frames, 0
            return True
        self._leave()
        self.lent = {}
        if self.build is None or self.cut:
            self.force, self.build = True, None
        elif self.reanchor == "spread":
            self.hard = True
        else:
            while self.build is not None:
                self._grow(camera, when, chunk, night, hidden, cam)
        return False

    def free(self):
        """Whether the camera may be taken from another's image (turn.py): not while it has
        samples of its own (or makes them), nor soon after it had (`_as_guest`)."""
        if self.ring is not None or self.build is not None:
            return False
        return self.wait < GUEST_AWAY if self.guest else self.steady >= self.wait

    def turned(self, camera, when, night):
        """The frame was taken from another camera's image (turn.py): a guest's, without its
        samples being looked at."""
        self._round(when, night)
        self._size_check(camera)
        self._light(when, night)
        self.anchor = self.step = None
        self.guest, self.hard, self.force, self.wait = True, False, False, 0
        self.cut_before, self.cut, self.missed, self.lent = self.cut, False, [], {}
        self.last = camera_of(camera, self.stretch, when)
        self.steady += 1
        self.frames += 1

    def frame(self, camera, when, chunk=None, night=True, hidden=None):
        """The reuse's frame of `camera` at `when` (`hidden`: (H, W) of the pixels left out,
        render_behind's): None where production's render serves it, else (image, later)."""
        step = self._round(when, night)
        resized = self._size_check(camera)
        self.step = None
        cam = camera_of(camera, self.stretch, when)
        w, h = camera.width, camera.height
        move = 0.0 if self.last is None else jump_px(self.last, cam, w, h)
        lit = self._light(when, night)
        self.cut_before, self.cut = self.cut, move > _size_of(JUMP_PX, w, h) or lit or resized
        if lit:
            self.lit_cuts += 1
        if self._guarded(cam, w, h) and self.guest:
            self.last, self.build = cam, None
            return None
        hosts, share, near = ([], 0.0, False) if self.guard else self._hosts(cam, step, w, h)
        if hosts:
            made = self._as_guest(camera, when, chunk, night, hidden, cam, hosts, share, near)
            if made is not None:
                return made
        elif not self.guest:
            self.steady = 0
        if self.guest and self._without_hosts(camera, when, chunk, night, hidden, cam):
            return None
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
            self.ring = self._another(w, h, cam)
            if self.ring is None:
                self.last, self.force = cam, True
                return None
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
        lent = () if fresh else self._lent(cam, w, h, hosts)
        view = _View(self, camera, when, chunk, night, hidden, self.ring, cam, lent)
        if fresh:
            for _ in range(REANCHOR_WARM - 1):
                view.sample()
        view.sample()
        view.finish()
        self.ring.time += 1
        view.views = self.renderer._fast._views  # (later: none rendered since)
        self.last = cam
        self.step = step
        self.frames += 1
        return view.image, (None if hidden is None else view.later)
