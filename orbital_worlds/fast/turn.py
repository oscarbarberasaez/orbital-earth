"""A camera's Earth taken from the image another camera of the scene has just drawn.

Cameras a few metres apart, hundreds of kilometres above the ground, see the same Earth: what
arrives along a direction is the same light at both. A camera whose view lies in that of one already
drawn for the same step (`EarthRenderer.for_camera`) is that image turned: each of its pixels is
looked up where the other camera has its direction, with the step from one to the other corrected
for on the ground (`_turn`), and nothing is traced. What the others did not draw (their border, what
a vehicle hid from them) has the camera's own rays, and no other pixel does.

The images are linear radiance, before any vehicle or exposure; the lookup is a cubic one
(Catmull-Rom, kept within the 4 x 4 pixels it reads: no ringing at the limb or on a glint).

A lookup between pixels blurs the finest detail. One ray a pixel is no finer than that, but
production's image is: there it serves alone where the pixels fall on the other's (NEAR_PX: cameras
that look the same way), and between cameras turned to each other the ground comes from the samples
they share (reuse.py) and only the rest, the limb and the space, from the image turned
(`Turns.behind`).

It serves where it holds (`Turns._from`):

- it was drawn for the same instant with the same settings (`reuse.settings`);
- what stands over the ground (clouds, RELIEF_M) is out of place by less than PARALLAX_PX;
- the pixels are alike: the other's no more than COARSER times larger, no more than FINER times
  smaller;
- the others hold enough of the image: ENOUGH; with the reuse, whose own samples are better than the
  rays that fill the rest, ENOUGH_REUSE. Below it the reuse shares its samples (reuse.py).

With the reuse, a camera with samples of its own gives them up as a guest does (reuse.py), after a
while with others that hold its view: not each time another happens to draw first.

A camera others were taken from draws, the next time, the pixels its own vehicle hides too (they are
not hidden from the others): cheaper than rays of their own for each."""

import numpy as np
import torch
import warp as wp

from ..constants import EARTH_RADIUS
from ..frames import as_utc
from .launch import Launcher
from .reuse import camera_of, settings

RELIEF_M = 15e3  # the highest there is over the sphere (the clouds)
PARALLAX_PX = 0.1  # what it may be out of place
AIR_M = 100e3  # the highest there is to see over the limb (the airglow)
FINER = 1.35  # the other's pixels this much smaller at most (they would alias)
COARSER = 1.1  # or larger (they would blur)
NEAR_PX = 0.15  # the lookup this far from the other's pixels loses nothing
ENOUGH = 0.5  # the part of the image the others hold, at least
ENOUGH_REUSE = 0.95
GRID = (32, 18)  # the parts of the image where that is looked at (their centres, and the edge)
BORDER = 0.25  # px out of the other's image at most (its last pixels stand for those beyond)
INSIDE = 0.05  # px further in for an image to be known to hold them all


def _air(c):
    """The squared radius of a ray's closest approach, less R^2, up to which it passes through the
    air (`c`: the camera's); a quarter of the camera's own at most."""
    return min((EARTH_RADIUS + AIR_M) ** 2 - EARTH_RADIUS**2, c / 4.0)


def _near(a, b, c):
    """1 / the length of the rays d to the sphere (a = |d|^2, b = -o.d, c = |o|^2 - R^2; in d's
    units); to their closest approach where they pass by it, and from the top of the air on ever
    less, to 0: what is there to see is at infinity. As `_turn`."""
    past = a / np.maximum(b, 1e-9) * np.clip(2.0 - (c - b * b / a) / _air(c), 0.0, 1.0)
    hit = b * b >= a * c
    first = (b + np.sqrt(np.maximum(b * b - a * c, 0.0))) / c
    return np.where(b > 0, np.where(hit, first, past), 0.0)


@wp.kernel
def _turn(src: wp.array(dtype=wp.vec3), left: wp.array(dtype=wp.uint8), sw: int, sh: int, w: int,
          turn: wp.mat33, step: wp.vec3, rays: wp.mat33, o: wp.vec3, c: float,
          air: float, out: wp.array(dtype=wp.vec3), got: wp.array(dtype=wp.uint8)):  # fmt: skip
    """The pixels not `got` yet from the image `src` (sw x sh; its pixels `left` out are not
    there). `turn`: this image's pixels to `src`'s, homogeneous; `step`: the way from one camera to
    the other, there too, to be divided by the ray's length to the sphere (`_near`);
    `rays`, `o`, `c`, `air`: the rays, their origin, |o|^2 - R^2 and `_air`'s."""
    i = wp.tid()
    if got[i] != wp.uint8(0):
        return
    p = wp.vec3(float(i % w) + 0.5, float(i // w) + 0.5, 1.0)
    d = rays * p
    b = -wp.dot(o, d)
    a = wp.dot(d, d)
    near = 0.0  # 1 / the ray's length, in d
    if b > 0.0:
        near = (b + wp.sqrt(wp.max(b * b - a * c, 0.0))) / c
        if b * b < a * c:
            near = a / b * wp.clamp(2.0 - (c - b * b / a) / air, 0.0, 1.0)
    q = turn * p + near * step
    if q[2] <= 0.0:
        return
    x = q[0] / q[2] - 0.5
    y = q[1] / q[2] - 0.5
    if (x < -BORDER or y < -BORDER or x > float(sw - 1) + BORDER
            or y > float(sh - 1) + BORDER):  # fmt: skip
        return
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    fx = x - float(x0)
    fy = y - float(y0)
    wx = _cubic(fx)
    wy = _cubic(fy)
    total = wp.vec3(0.0, 0.0, 0.0)
    low = wp.vec3(1e30, 1e30, 1e30)
    high = wp.vec3(0.0, 0.0, 0.0)
    for r in range(4):
        row = wp.clamp(y0 - 1 + r, 0, sh - 1) * sw
        for k in range(4):
            j = row + wp.clamp(x0 - 1 + k, 0, sw - 1)
            if left:  # noqa: SIM102 (Warp evaluates both sides of an `and`)
                if left[j] != wp.uint8(0):
                    return
            v = src[j]
            total = total + v * (wy[r] * wx[k])
            low = wp.min(low, v)
            high = wp.max(high, v)
    out[i] = wp.min(wp.max(total, low), high)
    got[i] = wp.uint8(1)


@wp.func
def _cubic(f: float):
    """Catmull-Rom's weights of the four pixels around."""
    return wp.vec4(((-0.5 * f + 1.0) * f - 0.5) * f, (1.5 * f - 2.5) * f * f + 1.0,
                   ((-1.5 * f + 2.0) * f + 0.5) * f, (0.5 * f - 0.5) * f * f)  # fmt: skip


class _Drawn:
    """A camera's image of the step: who drew it, its settings then, its `camera_of`, size, rays a
    pixel (`grazing`: only where the Earth is seen so, one elsewhere), the image (H, W, 3) and the
    pixels left out of it ((H, W) uint8, or None)."""

    def __init__(self, view, cam, size, ss, grazing, image, left):
        self.view, self.cam, self.size, self.ss, self.grazing = view, cam, size, ss, grazing
        self.settings = settings(view)
        self.image, self.left = image, left


class Turns:
    """The images of a scene's cameras for the step being drawn (the renderer's `turns`)."""

    def __init__(self, renderer):
        self.root = renderer
        self.on = True  # (False: every camera draws its own)
        self.light, self.drew = None, set()
        self.images = []
        self.lent, self.lending = set(), set()  # who was taken from: the step before, this one
        self.launch = Launcher()

    def serves(self):
        r = self.root
        return self.on and bool(r.cameras) and r._fast._quality == "realtime"

    def drop(self):
        on = self.on
        self.__init__(self.root)
        self.on = on

    def begin(self, view, when, night):
        """`view` is about to draw: a new step when the hour (or the night) changes or it has
        drawn in this one already (the hour may stand still)."""
        light = (as_utc(when), bool(night))
        if light != self.light or id(view) in self.drew:
            self.light, self.drew, self.images = light, set(), []
            self.lent, self.lending = self.lending, set()
        self.drew.add(id(view))

    def lends(self, view):
        """Whether others were taken from this one's image the last time."""
        return id(view) in self.lent

    def keep(self, view, camera, when, ss, image, left=None, grazing=False):
        """`view` drew `image`: a copy for the cameras to come (the caller's is its own, and
        so are the pixels `left` out of it)."""
        cam = camera_of(camera, self.root.stretch, when)
        left = None if left is None else left.reshape(-1).to(torch.uint8, copy=True)
        self.images.append(_Drawn(view, cam, (camera.width, camera.height), int(ss),
                                  grazing, image.clone(), left))  # fmt: skip

    def _from(self, view, camera, cam, ss, enough, near_px=None, grazing=False):
        """The images drawn that hold the view (the module's conditions), the one that holds most
        first: [(image, its turn, its step)]; and whether one alone holds it all. `near_px`:
        only those whose pixels this one's fall on, so far at most."""
        w, h = camera.width, camera.height
        nx, ny = GRID
        x, y = np.meshgrid((np.arange(nx) + 0.5) * w / nx, (np.arange(ny) + 0.5) * h / ny)
        u, v = np.linspace(0.5, w - 0.5, nx), np.linspace(0.5, h - 0.5, ny)
        x = np.concatenate([x.ravel(), u, u, np.full(ny, u[0]), np.full(ny, u[-1])])
        y = np.concatenate([y.ravel(), np.full(nx, v[0]), np.full(nx, v[-1]), v, v])
        p = np.stack([x, y, np.ones(len(x))])
        rays = cam[1] @ np.linalg.inv(cam[2])
        d = rays @ p
        a, b = (d * d).sum(0), -(cam[0] @ d)
        c = float(cam[0] @ cam[0]) - EARTH_RADIUS**2
        near = _near(a, b, c)
        # the clouds' own, where the ray enters their shell and, passing by the sphere, leaves it
        ct = float(cam[0] @ cam[0]) - (EARTH_RADIUS + RELIEF_M) ** 2
        if ct <= 0:
            return [], False
        root = np.sqrt(np.maximum(b * b - a * ct, 0.0))
        out = np.where(b * b < a * c, near - (b - root) / ct, 0.0)
        relief = np.where((b > 0) & (b * b > a * ct), np.maximum((b + root) / ct - near, out), 0.0)
        hits = b * b >= a * c  # (at the limb, between the points looked at, the most)
        if hits.any() and not hits.all():
            limb = 1 / (np.sqrt(c) - np.sqrt(c - ct)) - 1 / np.sqrt(c)
        else:
            limb = 0.0
        found, mine = [], settings(view)
        for it in self.images:
            if (1 if it.grazing and not grazing else it.ss) < ss or it.settings != mine:
                continue
            o, m, k = it.cam
            back = k @ np.linalg.inv(m)
            away = cam[0] - o
            turn, step = back @ rays, back @ away
            q = turn @ p + step[:, None] * near
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = q[0] / q[2], q[1] / q[2]
            sw, sh = it.size
            in_ = 0.5 - BORDER
            on = (q[2] > 0) & (u > in_) & (u < sw - in_) & (v > in_) & (v < sh - in_)
            if not on.any():
                continue
            # the pixels a step of 1 / length moves, off the axis too
            px = max(k[0, 0], k[1, 1]) * np.linalg.norm(away) * a[on] / q[2][on] ** 2
            if (px * np.maximum(relief[on] / np.sqrt(a[on]), limb)).max() > PARALLAX_PX:
                continue
            # (further in by what the step varies between the points looked at)
            in_ += INSIDE + float(np.ptp(px * near[on] / np.sqrt(a[on])))
            inside = on.all() and bool(((u > in_) & (u < sw - in_) & (v > in_)
                                        & (v < sh - in_)).all())  # fmt: skip
            if near_px is not None:
                off = np.stack([u[on] - p[0][on], v[on] - p[1][on]])
                if np.abs(off - np.round(off)).max() > near_px:
                    continue
            z = q[2][on]
            j = np.stack([(turn[0, 0] - u[on] * turn[2, 0]) / z, (turn[0, 1] - u[on] * turn[2, 1])
                          / z, (turn[1, 0] - v[on] * turn[2, 0]) / z,
                          (turn[1, 1] - v[on] * turn[2, 1]) / z])  # fmt: skip
            e, det = (j * j).sum(0), j[0] * j[3] - j[1] * j[2]
            root = np.sqrt(np.maximum(e * e - 4 * det * det, 0.0))
            if (np.sqrt((e + root).max() / 2) > FINER
                    or np.sqrt(np.maximum(e - root, 0.0) / 2).min() < 1 / COARSER):  # fmt: skip
                continue
            found.append((on, it, turn, step, inside))
        chosen, held = [], np.zeros(len(x), bool)
        while found:
            best = max(found, key=lambda f: (f[0] & ~held).sum())
            if not (best[0] & ~held).any():
                break
            chosen.append(best)
            held |= best[0]
            found = [f for f in found if f is not best]
        if held[: nx * ny].mean() < enough:
            return [], False
        # (the image's border maps to straight lines: inside at its points, inside everywhere)
        whole = len(chosen) == 1 and chosen[0][4] and chosen[0][1].left is None
        return [f[1:4] for f in chosen], whole

    def take(self, view, camera, when, ss=1, night=True, hidden=None, grazing=False):
        """`view`'s frame from the images the step's other cameras drew: (image, later) as
        render_behind's, or None where they do not serve. The pixels `hidden` marks have no rays
        of their own until `later` asks for them. `grazing`: ss x ss rays where the Earth is
        seen so are enough."""
        ss, reuse = int(ss), view.reuse
        if not self.images or not (reuse is None or reuse.free()):
            return None
        cam = camera_of(camera, self.root.stretch, when)
        found, whole = self._from(view, camera, cam, ss, ENOUGH if reuse is None else ENOUGH_REUSE,
                                  None if reuse is None and ss == 1 else NEAR_PX,
                                  grazing)  # fmt: skip
        if not found:
            return None
        out, got = self._draw(view, camera, cam, found)
        if reuse is not None:
            reuse.turned(camera, when, night)
        return (out, None) if whole else self.rest(view, camera, when, ss, night, hidden, out,
                                                   got, few=reuse is not None)  # fmt: skip

    @staticmethod
    def rest(view, camera, when, ss, night, hidden, out, got, few=True):
        """`out` with `view`'s own rays, ss x ss a pixel, where it has not `got` them: (image,
        later) as render_behind's. `few`: those pixels alone are drawn, by their list; else as
        a frame with the others hidden, whose adaptive supersampling looks at all of it."""
        got = got.view(out.shape[:2]).bool()
        skip = got if hidden is None else got | hidden.view(got.shape).bool()
        fast = view._fast
        if few:
            rest = fast.render(camera, when, ss, night=night, as_tensor=True, trace=False)
            fast._fill(~skip)
            views = fast._views

            def more(need):
                if fast._views != views or fast._fill is None:
                    return False
                fast._fill(need)
                return True
        else:
            rest, more = fast.render_behind(camera, when, skip, ss, night=night)
        out = torch.where(skip[..., None], out, rest)

        def later(need, listed=None):
            wanted = need.view(got.shape).bool() & skip & ~got
            if not more(wanted):
                return False
            out[...] = torch.where(wanted[..., None], rest, out)
            return True

        return out, None if hidden is None else later

    def behind(self, view, camera, cam, when, night):
        """The images of the step's other cameras turned to `view`'s, for what the samples they
        share do not hold: (image, the pixels it has, whether they are all), or None."""
        if not self.images or not self.serves() or self.light != (as_utc(when), bool(night)):
            return None
        found, whole = self._from(view, camera, cam, 1, ENOUGH_REUSE)
        return (*self._draw(view, camera, cam, found), whole) if found else None

    def _draw(self, view, camera, cam, found):
        """The image (H, W, 3) from the images `found` (_from's), and the pixels they have."""
        w, h = camera.width, camera.height
        dev = self.root.device
        out = torch.zeros((h, w, 3), dtype=torch.float32, device=dev)
        got = torch.zeros(w * h, dtype=torch.uint8, device=dev)
        w_out, w_got = wp.from_torch(out.view(-1, 3), dtype=wp.vec3), wp.from_torch(got)
        rays, o = cam[1] @ np.linalg.inv(cam[2]), cam[0]
        c = float(o @ o) - EARTH_RADIUS**2
        for it, turn, step in found:
            left = None if it.left is None else wp.from_torch(it.left)
            self.launch(_turn, w * h, [
                wp.from_torch(it.image.view(-1, 3), dtype=wp.vec3), left, *it.size, w,
                wp.mat33(*turn.ravel()), wp.vec3(*step), wp.mat33(*rays.ravel()), wp.vec3(*o), c,
                _air(c), w_out, w_got],
                device=w_out.device, stream=view._fast._stream())  # fmt: skip
            self.lending.add(id(it.view))
        return out, got
