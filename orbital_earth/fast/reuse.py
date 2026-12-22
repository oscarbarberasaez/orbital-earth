"""The Earth's samples reused from frame to frame on a lattice anchored to the ground
(`EarthRenderer(reuse="world")`, `orbital-earth serve --reuse world`).

A camera moving smoothly over the Earth sees nearly the same ground from one frame to the next.
Each frame here traces one ray a pixel, not on the pixel grid but on a lattice of points fixed
on the ground (the image grid of an anchor camera, offset by one of 16 sub-pixel classes, a 4 x 4
Bayer order, one class a frame): over 16 frames every pixel's ground is sampled at 16 offsets,
as 4 x 4 rays a pixel would, and each frame's image is resolved from the last 16 frames' samples
(their 2 x 2 lattice points around the pixel's ground point, tent weights in this frame's pixels,
kernels below). Where the history cannot hold, the frame's own rays are drawn instead, in one
pass (`_View._edge`):

- the limb: the ground seen grazing (mu, the cosine of the incidence on the sphere, < 0.28;
  blended into the reuse from 0.20 to 0.28): the air's light there changes with the direction
  of view, which a sample of another frame does not follow (a lag of the limb's brightness):
  2 x 2 rays a pixel each frame;
- the space within 40 px of the Earth (the air's glow over the limb): 2 x 2 rays a pixel;
- the Earth's edge, 5 px on each side: 4 x 4 rays a pixel;
- the trail: ground just uncovered (an engine's vehicle moved, the frame's border) whose
  history covers less than 0.75 of a full one: 2 x 2 rays a pixel.

The lattice stays on the ground while the view moves, so its points drift from this frame's pixel
grid: seen in perspective from elsewhere, they spread or crowd (J = du/dx, the anchor's pixels
per this frame's, departs from the identity: on a camera following its target in low orbit at
1.6 px a frame, the larger |log| of its singular values grows ~0.0016 a frame, the lattice
coarser along the track). A tent in the anchor's pixels then blurs the image by the lattice's
spread: the error grew with the move since the anchor and passed production's after ~120 px.
The tent is taken in this frame's pixels instead (the lattice's offsets carried by J^-1, J from
the neighbouring pixels' anchor positions), and the lattice is anchored again when it has
deformed too far for its density (`deformation`, over REANCHOR_DEFORM = 0.2: a lattice ~1.22
times coarser or finer; over 320 frames at 1.6 px a frame the error and the flicker stayed under
production's in every band of the image, at a common exposure: the automatic exposure meters
each image's own content, and set this image ~0.4 % darker than the reference's, production's
~0.6 % brighter).

The lattice is anchored again (its 16 classes rendered anew) when it has deformed (above), when
the history leaves more than 2 % more of the visible ground short of samples than after the last
anchor (the ground an engine's vehicle hid in one of the last 16 frames, widened by the view's
move over them, is left out of that count: its history is short by the vehicle, which a new
anchor does not mend), after a cut, and at the start. A cut: a move of more than 8 px a frame (on
a 16 x 9 grid of the image's points on the sphere), or a change of the light the ring's samples
would keep (a fade of the old light over 16 frames): the Sun moved in the Earth's frame more
than SUN_SPAN_DEG / 16 since the last frame (0.0021 deg: the hour 0.5 s further; a jump of the
hour of 4 s at the terminator left the error under production's, 12 s did not), or the night
side's emissions switched. The camera's exposure is applied after, on the linear radiance
(`compose`): it needs no cut. `reanchor`: "spread" (default) builds the new lattice 2 classes a
frame in a second ring while the current one serves (production's render serves from a cut until
the new ring is whole: 7 frames, the 8th the new ring's), so that no frame renders more than 3
classes; "whole" renders the 16 classes in the frame that needs them (production's render for the
frame of a cut). A change of the image's size or of its intrinsics (another camera's, a zoom) is
a cut too. A cut right after a cut (two cameras alternated on one renderer, of the same size or
not, a zoom or a view that jumps every frame) has production's render serve alone, no lattice
begun for a view the next frame leaves: the reuse holds one view's history. While under 5 % of a
64 x 36 grid of the image's rays meets the ground with mu >= 0.28 (a view of the limb against
space: nothing to reuse), production's render serves (back to the reuse over 6.25 %).

A sample is reused as the ground point's light seen from another frame's camera: right while the
cameras of 16 frames see the ground from nearly the same direction. In low orbit at 30 frames a
second the view turns ~0.03 deg a frame; with frames far apart in time it turns more, and past
~0.5 deg a frame the reuse's error on the ground exceeds production's (and grows until the
lattice is anchored again: nothing measures the turn).

A frame takes over production's: the request's supersampling is replaced by the above. The
ring holds 16 frames and lattice tables, ~650 MiB at 1920 x 1080 (twice with "spread").
"""

import numpy as np
import torch
import warp as wp

from ..constants import EARTH_RADIUS
from ..frames import as_utc, sun_direction

CLASSES = 16
# the classes' sub-pixel offsets, in the order of a 4 x 4 Bayer matrix (each run of 4, 8, 16
# frames spread over the pixel)
_BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
OFFSETS = [None] * CLASSES
for _r in range(4):
    for _c in range(4):
        OFFSETS[_BAYER[_r, _c]] = ((_c + 0.5) / 4 - 0.5, (_r + 0.5) / 4 - 0.5)

COVERAGE_FILL = 0.5  # a pixel whose history covers less than this is short of samples
REANCHOR_FILL = 0.02  # the drift that anchors again: this much more of the ground short
JUMP_PX = 8.0  # a move larger than this a frame: production's render, then a new anchor
TRAIL_COVERAGE = 0.75  # uncovered ground with less history than this: its own rays
HALO_PX = 40  # the space around the Earth drawn with its own rays
LIMB_MU = 0.20  # the grazing band: own rays below LIMB_MU, blended up to LIMB_MU + LIMB_BLEND
LIMB_BLEND = 0.08
RIM_PX = 5  # the Earth's edge: RIM_SS x RIM_SS own rays within RIM_PX of it
RIM_SS = 4
EDGE_SS = 2  # the halo's, the grazing band's and the trail's own rays: EDGE_SS x EDGE_SS
REANCHOR_DEFORM = 0.2  # the lattice's deformation that anchors again (see deformation)
REANCHOR_WARM = CLASSES  # "whole": all 16 Bayer classes (shared tables/setup via fill.rerun)
SUN_SPAN_DEG = 0.033  # the Sun's move over a ring's CLASSES frames the reuse holds (8 s)
SURFACE_MIN = 0.05  # the ground worth the reuse under which production's render serves
SURFACE_HYSTERESIS = 1.25
SPREAD = 2  # "spread": the new lattice's classes rendered a frame
OCCLUDED_PAD_MAX = 64  # the widening of the ground hidden in the last frames (px, at most)
INTMAX = 2147483647
PAD = 256  # the lattice tables' margin around the image (lattice points off the image)
SCALED = True  # the resolve's tent in this frame's pixels (False: in the anchor's)


# --- host geometry (float64) ------------------------------------------------------------------


def camera_of(camera, stretch, when=None):
    """(origin, axes, intrinsics) of `camera` at `when` in the rendering space (z stretched by
    `stretch`): an image position x (pixel centres at + 1/2) has the ray axes K^-1 (x, 1)."""
    s = np.diag([1.0, 1.0, stretch])
    position, rotation = camera.in_ecef(when)
    return (s @ np.asarray(position, float), s @ np.asarray(rotation, float),
            np.asarray(camera.K, float))  # fmt: skip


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
def _cell(u: wp.vec2d, c: wp.vec2d, ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: int,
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
    ix = int(ax) + pad
    iy = int(ay) + pad
    if ix < 0 or ix >= tw or iy < 0 or iy >= th:
        return -1
    return iy * tw + ix


@wp.kernel
def _push(u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32), c: wp.vec2d,
          ao: wp.vec3d, amki: wp.mat33d, rad: wp.float64, pad: int, tw: int, th: int,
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
def _push_list(idx: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.vec2d),
               ok: wp.array(dtype=wp.int32), c: wp.vec2d, ao: wp.vec3d, amki: wp.mat33d,
               rad: wp.float64, pad: int, tw: int, th: int, slot: int,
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
def _resolve_pixel(i: int, u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32),
                   frames: wp.array3d(dtype=wp.bfloat16), tables: wp.array2d(dtype=wp.int32),
                   slots: wp.array(dtype=wp.int32), cls: wp.array(dtype=wp.vec2d), n: int,
                   pad: int, tw: int, th: int, width: int, height: int, r0: float, scaled: int,
                   out: wp.array(dtype=wp.vec3), cov: wp.array(dtype=float)):  # fmt: skip
    """Resolve one pixel `i` from the ring's n frames."""
    num = wp.vec3(0.0, 0.0, 0.0)
    den = float(0.0)
    num_u = wp.vec3(0.0, 0.0, 0.0)
    den_u = float(0.0)
    r1 = 1.0 - r0
    half = wp.float64(0.5)
    if ok[i] == 1:
        # x = M (q - u): the lattice point q's offset in this frame's pixels, M = J^-1
        m00 = float(1.0)
        m01 = float(0.0)
        m10 = float(0.0)
        m11 = float(1.0)
        if scaled == 1:
            row = i // width
            col = i - row * width
            jx = _du(u, ok, i, 1, 0, width - 1, col, wp.vec2d(wp.float64(1.0), wp.float64(0.0)))
            jy = _du(u, ok, i, width, 0, height - 1, row,
                     wp.vec2d(wp.float64(0.0), wp.float64(1.0)))  # fmt: skip
            det = jx[0] * jy[1] - jy[0] * jx[1]
            if det > wp.float64(0.0):
                m00 = float(jy[1] / det)
                m01 = float(-jy[0] / det)
                m10 = float(-jx[1] / det)
                m11 = float(jx[0] / det)
        for j in range(n):
            s = slots[j]
            c = cls[j]
            tx = u[i][0] - half - c[0]
            ty = u[i][1] - half - c[1]
            a0x = wp.floor(tx)
            a0y = wp.floor(ty)
            fx = wp.float32(tx - a0x)
            fy = wp.float32(ty - a0y)
            ix = int(a0x) + pad
            iy = int(a0y) + pad
            for oy in range(2):
                dy = float(oy) - fy
                qy = iy + oy
                for ox in range(2):
                    dx = float(ox) - fx
                    wx = wp.clamp((r1 - wp.abs(m00 * dx + m01 * dy)) / (r1 - r0), 0.0, 1.0)
                    wy = wp.clamp((r1 - wp.abs(m10 * dx + m11 * dy)) / (r1 - r0), 0.0, 1.0)
                    # (the history's coverage: the tent in the anchor's pixels, as unscaled)
                    ux = wp.clamp((r1 - wp.abs(dx)) / (r1 - r0), 0.0, 1.0)
                    uy = wp.clamp((r1 - wp.abs(dy)) / (r1 - r0), 0.0, 1.0)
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
    cov[i] = den_u / wp.max(float(n), 1.0e-12)


@wp.kernel
def _resolve(u: wp.array(dtype=wp.vec2d), ok: wp.array(dtype=wp.int32),
             frames: wp.array3d(dtype=wp.bfloat16), tables: wp.array2d(dtype=wp.int32),
             slots: wp.array(dtype=wp.int32), cls: wp.array(dtype=wp.vec2d), n: int, pad: int,
             tw: int, th: int, width: int, height: int, r0: float, scaled: int,
             out: wp.array(dtype=wp.vec3), cov: wp.array(dtype=float)):  # fmt: skip
    """Per pixel: the samples of the ring's n frames at the 2 x 2 lattice points of each one's
    class around the pixel's ground point, weighted by a tent of plateau r0."""
    _resolve_pixel(wp.tid(), u, ok, frames, tables, slots, cls, n, pad, tw, th, width, height, r0,
                   scaled, out, cov)  # fmt: skip


@wp.kernel
def _resolve_list(idx: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.vec2d),
                  ok: wp.array(dtype=wp.int32), frames: wp.array3d(dtype=wp.bfloat16),
                  tables: wp.array2d(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
                  cls: wp.array(dtype=wp.vec2d), n: int, pad: int, tw: int, th: int, width: int,
                  height: int, r0: float, scaled: int, out: wp.array(dtype=wp.vec3),
                  cov: wp.array(dtype=float)):  # fmt: skip
    """_resolve of the pixels `idx` alone (in-place into `out` and `cov`)."""
    _resolve_pixel(idx[wp.tid()], u, ok, frames, tables, slots, cls, n, pad, tw, th, width, height,
                   r0, scaled, out, cov)  # fmt: skip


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
        self.tw, self.th = width + 2 * PAD, height + 2 * PAD
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        n = self.n
        self.frames = torch.zeros((CLASSES, n, 3), dtype=torch.bfloat16, device=dev)
        self.tables = torch.full((CLASSES, self.tw * self.th), INTMAX, dtype=torch.int32,
                                 device=dev)  # fmt: skip
        self.u = torch.zeros((n, 2), dtype=torch.float64, device=dev)
        self.ok = torch.zeros(n, dtype=torch.int32, device=dev)
        self.mu = torch.zeros(n, dtype=torch.float32, device=dev)
        self.out = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        self.cov = torch.zeros(n, dtype=torch.float32, device=dev)
        self.edge_buf = torch.zeros((self.h, self.w, 3), dtype=torch.float32, device=dev)
        self.slots = torch.zeros(CLASSES, dtype=torch.int32, device=dev)
        self.cls = torch.zeros((CLASSES, 2), dtype=torch.float64, device=dev)
        self.w_frames = wp.from_torch(self.frames)
        self.w_tables = wp.from_torch(self.tables)
        self.w_u = wp.from_torch(self.u, dtype=wp.vec2d)
        self.w_ok = wp.from_torch(self.ok)
        self.w_mu = wp.from_torch(self.mu)
        self.w_out = wp.from_torch(self.out, dtype=wp.vec3)
        self.w_cov = wp.from_torch(self.cov)
        self.w_slots = wp.from_torch(self.slots)
        self.w_cls = wp.from_torch(self.cls, dtype=wp.vec2d)
        # on torch's stream: ordered with the renderer's launches and torch's copies (none on
        # the CPU: Warp's CPU backend, for the tests)
        self.device = wp.device_from_torch(dev)
        self.stream = (wp.stream_from_torch(torch.cuda.current_stream(dev))
                       if dev.type == "cuda" else None)  # fmt: skip
        self._ring_key = None
        self.set_anchor(anchor)

    def set_anchor(self, anchor):
        """A new anchor camera (origin, axes, intrinsics): the ring emptied."""
        o, m, k = anchor
        mki = m @ np.linalg.inv(k)
        self.ao = wp.vec3d(*np.asarray(o, np.float64))
        self.amki = wp.mat33d(*mki.ravel())
        self.aa = wp.mat33d(*np.linalg.inv(mki).ravel())
        self.ring = []  # (slot, class offset), oldest first
        self.count = 0
        self._key = None
        self._ring_key = None

    def coords(self, cam):
        """The pixels' anchor positions, ground hit and mu for camera `cam` (kept while the
        camera is the same)."""
        key = tuple(np.asarray(v).tobytes() for v in cam)
        if key == self._key:
            return
        o, m, k = cam
        wp.launch(_coords, dim=self.n,
                  inputs=[wp.vec3d(*np.asarray(o, np.float64)),
                          wp.mat33d(*(m @ np.linalg.inv(k)).ravel()), self.ao, self.aa, self.w,
                          wp.float64(EARTH_RADIUS), self.w_u, self.w_ok, self.w_mu],
                  device=self.device, stream=self.stream)  # fmt: skip
        self._key = key

    def push(self, frame, cam, c, mask=None):
        """A frame of class offset c (`mask`: (H, W) bool, the pixels it rendered; None: all)
        into the oldest slot; returns the slot."""
        slot = self.count % CLASSES
        self.count += 1
        self.coords(cam)
        self.frames[slot].copy_(frame.reshape(-1, 3))
        self.tables[slot].fill_(INTMAX)
        ok = self.w_ok
        if mask is not None:
            self._okm = self.ok * mask.reshape(-1).to(torch.int32)
            ok = wp.from_torch(self._okm)
        wp.launch(_push, dim=self.n,
                  inputs=[self.w_u, ok, wp.vec2d(float(c[0]), float(c[1])), self.ao, self.amki,
                          wp.float64(EARTH_RADIUS), PAD, self.tw, self.th, slot,
                          self.w_tables], device=self.device, stream=self.stream)  # fmt: skip
        self.ring = [r for r in self.ring if r[0] != slot] + [(slot, (float(c[0]), float(c[1])))]
        return slot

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
                  inputs=[wp.from_torch(self._idx), self.w_u, self.w_ok,
                          wp.vec2d(float(c[0]), float(c[1])), self.ao, self.amki,
                          wp.float64(EARTH_RADIUS), PAD, self.tw, self.th, slot,
                          self.w_tables], device=self.device, stream=self.stream)  # fmt: skip

    def _sync_ring_meta(self):
        n = len(self.ring)
        rkey = tuple(self.ring)
        if rkey != self._ring_key:
            self.slots[:n].copy_(torch.tensor([s for s, _ in self.ring], dtype=torch.int32))
            self.cls[:n].copy_(torch.tensor([c for _, c in self.ring], dtype=torch.float64))
            self._ring_key = rkey
        r0 = 0.25 if n < 8 else (0.32 if n < 16 else 0.375)  # the tent's plateau
        return n, float(r0)

    def resolve(self, cam):
        """The image (H, W, 3) and coverage (H, W) of camera `cam` from the ring."""
        self.coords(cam)
        n, r0 = self._sync_ring_meta()
        wp.launch(_resolve, dim=self.n,
                  inputs=[self.w_u, self.w_ok, self.w_frames, self.w_tables, self.w_slots,
                          self.w_cls, n, PAD, self.tw, self.th, self.w, self.h, r0,
                          int(SCALED), self.w_out, self.w_cov],
                  device=self.device, stream=self.stream)  # fmt: skip
        return self.out.view(self.h, self.w, 3), self.cov.view(self.h, self.w)

    def resolve_list(self, cam, idx, out, cov):
        """Resolve only pixels `idx` (int32) in-place into `out` (H, W, 3) and `cov` (H, W)."""
        m = int(idx.numel())
        if m == 0:
            return
        self.coords(cam)
        n, r0 = self._sync_ring_meta()
        wp.launch(_resolve_list, dim=m,
                  inputs=[wp.from_torch(idx), self.w_u, self.w_ok, self.w_frames, self.w_tables,
                          self.w_slots, self.w_cls, n, PAD, self.tw, self.th, self.w, self.h, r0,
                          int(SCALED), wp.from_torch(out.view(-1, 3), dtype=wp.vec3),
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
        self.hid_u8 = None if hidden is None else self.hidden.to(torch.uint8).contiguous()
        self.vis = None if hidden is None else ~self.hidden
        self.inv_k = np.linalg.inv(np.asarray(camera.K, np.float64))
        self.fill = None
        self.out = None
        self.edge_img = ring.edge_buf
        self.drawn_edge = None
        self.trail_mask = None
        self._halo_full = self._limb_full = self._rim_full = None
        self.halo_mask = self.limb_mask = self.rim_mask = self.limb_w = None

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
            o, m, k = r.anchor
            self.fast.lattice = (o, m, k, cls)
            try:
                out = self.fast.render(self.camera, self.when, 1, None, self.chunk, None,
                                       self.night, True, 1.0, hidden=self.hid_u8)  # fmt: skip
            finally:
                self.fast.lattice = None
            self.fill = self.fast._fill
        self.slot = self.ring.push(out, self.cam, cls, mask=self.vis)
        self.cls, self.out = cls, out

    def finish(self):
        """After the frame's sample: the resolve, the edge's rays and the image."""
        self.earth = self.ring.ok.view(self.camera.height, self.camera.width).bool()
        self.geo = self.fill.geo
        self.res, self.cov = [v.clone() for v in self.ring.resolve(self.cam)]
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
        keep = (g.lattice, g.ss, g.sub_width, g.first)
        k = np.asarray(self.camera.K, np.float64).copy()
        k[0, :] *= n
        k[1, :] *= n
        g.lattice, g.ss, g.sub_width, g.first = 0, int(n), int(self.camera.width) * int(n), 0
        g.inv_k = self.fast.wp.mat33d(*np.linalg.inv(k).ravel())
        try:
            self.fill(mask, dst=dst, idx=idx)
        finally:
            g.lattice, g.ss, g.sub_width, g.first = keep
            g.inv_k = self.fast.wp.mat33d(*self.inv_k.ravel())

    def _edge(self, sel, trail):
        """Draw halo, grazing band, rim and trail (within `sel`) into `self.edge_img`."""
        halo = self._halo_full if sel is None else (self._halo_full & sel)
        limb = self._limb_full if sel is None else (self._limb_full & sel)
        rim = self._rim_full if sel is None else (self._rim_full & sel)
        self.halo_mask = halo
        self.limb_mask = limb
        self.rim_mask = rim
        self.trail_mask = trail
        edge2 = (halo | limb | trail) & ~rim
        self._own(edge2, EDGE_SS, self.edge_img)
        self._own(rim, RIM_SS, self.edge_img)
        self.drawn_edge = edge2 | rim

    def _assemble(self):
        image = torch.empty_like(self.out)
        has_hid = 1 if self.hidden is not None else 0
        hid_u8 = (self.hidden if has_hid else self.earth).reshape(-1).view(torch.uint8)
        wp.launch(
            _assemble_kernel,
            dim=self.ring.n,
            inputs=[
                wp.from_torch(self.earth.reshape(-1).view(torch.uint8)),
                wp.from_torch(self.cov.reshape(-1)),
                wp.from_torch(self.res.reshape(-1, 3), dtype=wp.vec3),
                wp.from_torch(self.out.reshape(-1, 3), dtype=wp.vec3),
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
        self.fill(need, idx=need_idx)
        ground = need & self.earth
        g_idx = torch.nonzero(ground.reshape(-1)).reshape(-1).to(torch.int32)
        self.ring.push_pixels(self.slot, self.out, g_idx, self.cam, self.cls)
        self.vis = self.vis | need
        self.hidden = self.hidden & ~need
        # Re-resolve only `need` and its 2-pixel border (whose 2x2 tent could touch new samples)
        patch = _dilate(need, 2) & self.vis
        patch_idx = torch.nonzero(patch.reshape(-1)).reshape(-1).to(torch.int32)
        self.ring.resolve_list(self.cam, patch_idx, self.res, self.cov)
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
                    wp.from_torch(self.out.reshape(-1, 3), dtype=wp.vec3),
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
        self.fill = self.fill0 = 0.0  # the ground short of samples, now and after the anchor
        self.frames = 0
        self.force = False  # production's render served: anchor afresh
        self.guard = False  # under the surface the reuse serves
        self.build = None  # "spread": the ring being built (ring, anchor, classes)
        self.hard = False  # "spread": production's render serves until the ring is built
        self.spare = None  # "spread": the ring given up, built into next
        self.fill0_pending = False
        self.anchors = self.cuts = self.guarded = 0  # (counts, for tests and profiles)
        self.surface = None
        self.hid_age = None  # (H, W): frames since each pixel was last hidden, 0 after CLASSES
        self.moves = []  # the view's moves of the last CLASSES frames (px)
        self.sun = None  # the last frame's Sun (ECEF) and night
        self.night = None
        self.cut = False  # this frame a cut (the view's move, the light's change)
        self.cut_before = False  # the frame before a cut
        self.deform = 0.0  # the lattice's deformation (deformation), this frame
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

    def _track(self, hidden, move, w, h):
        """The pixels hidden in the last CLASSES frames (`hidden`, this frame's) and the view's
        moves over them: the ground left out of the drift's count (see the module)."""
        if hidden is None:
            self.hid_age, self.moves = None, []
            return
        hid = hidden.reshape(h, w).bool()
        age = (torch.zeros((h, w), dtype=torch.int32, device=hid.device) if self.hid_age is None
               else (self.hid_age - 1).clamp_(min=0))  # fmt: skip
        self.hid_age = torch.where(hid, CLASSES, age)
        self.moves = (self.moves + [min(move, float(OCCLUDED_PAD_MAX))])[-CLASSES:]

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
        soft = not hard and b is None and (self.fill > self.fill0 + REANCHOR_FILL
                                           or self.deform > REANCHOR_DEFORM)  # fmt: skip
        if soft and self.deform > REANCHOR_DEFORM:
            self.deform_anchors += 1
        if hard or soft:
            if b is not None:
                ring = b["ring"]
            else:
                ring, self.spare = self.spare, None
            if ring is None:
                ring = Ring(w, h, cam, self.renderer.device)
            else:
                ring.set_anchor(cam)
            b = self.build = {"ring": ring, "anchor": cam, "k": 0}
            if hard:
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
                self.fill, self.fill0_pending = 0.0, True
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
        self._track(hidden, move, w, h)
        self.deform = 0.0 if self.anchor is None else deformation(self.anchor, cam, w, h)
        if self.reanchor == "spread":
            if self._production_spread(camera, when, chunk, night, hidden, cam, w, h):
                return None
            fresh = False
        else:
            if self._production_whole(cam, w, h):
                return None
            deformed = self.deform > REANCHOR_DEFORM
            fresh = (self.last is None or self.force or deformed
                     or self.fill > self.fill0 + REANCHOR_FILL)  # fmt: skip
            if deformed and not (self.last is None or self.force):
                self.deform_anchors += 1
            self.force = False
        if self.ring is None:
            self.ring = Ring(w, h, cam, self.renderer.device)
        if fresh:
            self.ring.set_anchor(cam)
            self.anchor, self.k = cam, 0
            self.anchors += 1
        view = _View(self, camera, when, chunk, night, hidden, self.ring, cam)
        if fresh:
            for _ in range(REANCHOR_WARM - 1):
                view.sample()
        view.sample()
        view.finish()
        view.views = self.renderer._fast._views  # (later: none rendered since)
        pending, self.fill0_pending = self.fill0_pending, False
        if self.frames % 5 == 0 or fresh or pending:  # (a read on the host: one frame in 5)
            sel = view.earth if view.vis is None else view.earth & view.vis
            need = (view.cov < COVERAGE_FILL) & sel
            if self.hid_age is not None:  # (the ground hidden lately: see the module)
                pad = min(int(np.ceil(sum(self.moves))) + 1, OCCLUDED_PAD_MAX)
                need &= ~_dilate(self.hid_age > 0, pad)
            self.fill = float(need.sum()) / max(float(sel.sum()), 1.0)
            if fresh or pending:
                self.fill0 = self.fill
        self.last = cam
        self.frames += 1
        return view.image, (None if hidden is None else view.later)
