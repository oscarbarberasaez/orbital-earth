"""The Moon seen by a camera: `render.EarthRenderer`'s interface over the Moon's product.

A view is drawn by two kernels, with no air: what a pixel's rays meet of the relief and its shadow
(`kernels.hits_k`), and its light (`kernels.view_k`). The product's blocks a view needs are chosen
on the host from their bounding spheres (`Atlas.needed`), so an image depends on its camera and its
date alone, never on what was drawn before; they stay in one atlas on the device, shared by every
camera and every sequence: a block two cameras see is there once, and only the new ones are read."""

import math

import numpy as np
import torch
import warp as wp

from .. import look
from ..frames import EARTH_RADIUS as _EARTH_RADIUS
from ..frames import Camera, as_utc, latlong_directions
from ..radiometry import CameraModel
from . import eclipse
from . import kernels as k
from .frames import (
    AU,
    MOON_RADIUS,
    _sun_vector,
    earth_from_moon,
    earth_shadow,
    earthlight,
    eci_to_moon,
    sun_direction,
    sun_irradiance,
)
from .photometry import GROUNDS, ROUGHNESS, channel_parameters, normal_factor
from .product import SIDE, TILE, Product, albedo_value
from .sky import HALF_RADII, EarthDisc
from .sky import SIDE as SKY_SIDE

SLOTS = 768  # blocks in the atlas (2.1 MB each): four cameras of 1080p that look around need ~520
HITS = 1 << 24  # rays traced at a time (12 bytes each): an image of more is drawn in bands
RESERVE = 1.25  # GB left for the frames and the kernels out of `vram_gb`

# the exposure of a sequence (as look.sequence_white's, for a ground four times darker with
# black shadows): the lit ground's median at mid grey, within a band around the exposure of the
# mean Moon under that Sun
MEAN_FACTOR = 0.07  # the Moon's mean radiance factor at (30, 0, 30) deg in green
# the band: brighter and darker than that exposure (EV). Wide to the dark side: under a low Sun the
# slopes that face it are many times as bright as the flat ground of `moon_white`
OPEN_EV, CLOSE_EV = 1.0, 4.0
LOWEST_COSINE = 0.03  # of the Sun: beyond the terminator the exposure stays there
# a satellite's brightest parts at the white (the Earth's exposure keeps them at half of it):
# Apollo's setting for a spacecraft, f/8 at 1/250 s of ISO 64, was the high Sun's for the ground
TARGET_LEVEL = 1.0
# by night the exposure opens to the Earth's light on the ground, as the Earth's does to its own
# night; between them by the share of the ground in the Sun
SUNLIT, SUNLIT_SHARE = 1e-3, 0.02  # brighter than this times a white panel; all day from that share
NIGHT_WHITE = look.SEQUENCE_NIGHT_WHITE
AIR_EV = 0.5
SHADOW = 0.05  # of the brightest ground: darker is in shadow for the exposure


def moon_white(cosine, k_luminance=1.0):
    """The white that puts the mean Moon at mid grey under a Sun of that cosine."""
    c = max(float(cosine), LOWEST_COSINE)
    return MEAN_FACTOR * (c / (c + 1)) / (0.8660 / 1.8660) * k_luminance / look.MID_GREY


def sequence_white(ground, cosine, target=None, k_luminance=1.0, open_ev=OPEN_EV,
                   level=look.SEQUENCE_LEVEL, target_level=TARGET_LEVEL,
                   target_share=look.SEQUENCE_TARGET_SHARE, mean=moon_white, air=None):  # fmt: skip
    """The white of a frame: the ground's median at mid grey, its brightest 3 % under `level`
    times the white, within the band around `mean` (`moon_white`); a target brighter than that (a
    satellite is several times as bright as the Moon) closes it by its share of what is seen, all
    of it from `target_share` on, and as a white panel square to the Sun at most (brighter is the
    Sun in a mirror: it burns). `air` (Mars's: the pixels beyond the ground): what glows there
    under `level` times the white too, as over the Earth, up to `AIR_EV` over a high Sun's
    exposure. None with neither ground nor target. Continuous in the image."""
    ev = None
    n, m = len(ground), 0 if target is None else len(target)
    if n >= look.MIN_TARGET_PX:
        # (the shadows, black without an air, say nothing of the ground's light)
        high = np.percentile(ground, 97)
        median = np.median(ground[ground >= SHADOW * high])
        white = max(median / look.MID_GREY, high / level, 1e-12)
        middle = math.log2(mean(cosine, k_luminance))
        ev = min(max(math.log2(white), middle - float(open_ev)), middle + CLOSE_EV)
        day = min(float(np.mean(ground > SUNLIT * k_luminance)) / SUNLIT_SHARE, 1.0)
        if day < 1:
            ev = day * ev + (1 - day) * math.log2(max(white, NIGHT_WHITE))
    else:
        n = 0
    if air is not None and len(air) >= look.MIN_TARGET_PX:
        seen = np.concatenate([ground, air]) if n else air
        glow = float(np.percentile(seen, look.SEQUENCE_HIGHLIGHT)) / level
        top = math.log2(mean(1.0, k_luminance)) + AIR_EV
        arc = min(math.log2(max(glow, NIGHT_WHITE)), top)
        ev = arc if ev is None else max(ev, arc)
        n = len(seen)
    if m >= look.MIN_TARGET_PX:
        peak = float(np.percentile(target, 99))
        if peak > 0:
            bound = math.log2(min(peak, k_luminance) / target_level)
            if ev is None:
                ev = bound
            elif bound > ev:
                ev += min(m / (m + n) / float(target_share), 1.0) * (bound - ev)
    return None if ev is None else 2.0**ev


class Atlas:
    """The blocks of a product on the device: `slots` of them, the longest unused replaced."""

    def __init__(self, product, device, slots):
        self.product, self.device = product, device
        grid = self.grid = product.grid
        self.slots = min(int(slots), grid.count)
        self.wp_device = wp.device_from_torch(device)
        self.data = wp.empty(self.slots * SIDE * SIDE, dtype=wp.vec4us,
                             device=self.wp_device)  # fmt: skip
        self.page = np.full(grid.count, -1, np.int32)
        self.held = np.full(self.slots, -1, np.int64)  # each slot's block
        self.used = np.zeros(self.slots, np.int64)
        self.turn = 0
        self.loaded = 0  # (blocks read so far)
        centres, self.radii, self.level = grid.bounds()
        # (a sample can fall a border, or a thirty-second of a block for a shadow, outside)
        self.radii = np.float32(self.radii * 1.07)
        self.centres = np.float32(centres * grid.radius)
        self.always = self.level >= grid.levels - 2
        if self.slots < self.always.sum():
            raise ValueError(f"slots={self.slots}: the two coarsest levels alone need "
                             f"{self.always.sum()}")  # fmt: skip
        self.page_wp = None
        row, col = (np.concatenate(x) for x in zip(*[grid.blocks(n) for n in range(grid.levels)],
                                                   strict=True))  # fmt: skip
        rows = np.array(grid.rows)[self.level]
        around = np.concatenate([grid.around[n][grid.blocks(n)[0]] for n in range(grid.levels)])
        dlat = np.pi / rows / TILE
        top = np.pi / 2 - row * np.pi / rows + 1.5 * dlat
        pitch = [dlat, 2 * np.pi / around / TILE, top, 0 * dlat]
        self.pitch = np.float32(np.stack(pitch, 1))
        self.codes = wp.array(np.float32(albedo_value(np.arange(256))), dtype=float,
                              device=self.wp_device)  # fmt: skip
        self.staging, self.copied = None, None

    def needed(self, origin, planes, pixel):
        """The blocks a view may sample: those that meet its pyramid (`planes`: inward normals
        of its sides, (N, 3); None: every direction) this side of the horizon, of a level no
        finer than what `pixel` (rad) resolves at their nearest point. With more than the slots,
        the pixel is widened until they fit: (the blocks, the pixel)."""
        v = self.centres - np.float32(origin)
        distance = np.sqrt((v * v).sum(1))
        reach = self.radii + np.float32(max(self.product.high, -self.product.low))
        rho = float(np.linalg.norm(origin))
        low, high = self.grid.radius + self.product.low, self.grid.radius + self.product.high
        far = math.sqrt(max(rho**2 - low**2, 0.0)) + math.sqrt(high**2 - low**2)
        near = np.maximum(distance - reach, max(rho - high, 1.0))
        seen = distance - reach < far
        if planes is not None:
            seen &= (v @ np.float32(planes).T > -reach[:, None]).all(1)
        while True:
            finest = np.log2(np.maximum(near * pixel / self.grid.texel, 1e-9))
            blocks = np.nonzero(self.always | (seen & (self.level + 1 > finest)))[0]
            if len(blocks) <= self.slots:
                return blocks, pixel
            pixel *= 2**0.25

    def hold(self, blocks):
        """`blocks` in the atlas, those missing read; returns the page table on the device."""
        self.turn += 1
        slots = self.page[blocks]
        missing = blocks[slots < 0]
        self.used[slots[slots >= 0]] = self.turn
        if len(missing):
            free = np.argsort(self.used, kind="stable")[: len(missing)]
            old = self.held[free]
            self.page[old[old >= 0]] = -1
            self.page[missing], self.held[free], self.used[free] = free, missing, self.turn
            for i in range(0, len(missing), 64):
                self._load(missing[i : i + 64], free[i : i + 64])
            self.loaded += len(missing)
        if len(missing) or self.page_wp is None:
            # (a new array: the launches before keep theirs)
            self.page_wp = wp.array(self.page, dtype=wp.int32, device=self.wp_device)
        return self.page_wp

    def _load(self, blocks, slots):
        n, cuda = len(blocks), self.device.type == "cuda"
        if self.staging is None:
            self.staging = [torch.empty((64, SIDE, SIDE), dtype=t, pin_memory=cuda)
                            for t in (torch.int16, torch.uint8)]  # fmt: skip
        if self.copied is not None:
            self.copied.synchronize()
        height, albedo = (s.numpy() for s in self.staging)
        for i, block in enumerate(blocks):
            self.product.read(block, height[i], albedo[i])
        on = [s[:n].to(self.device, non_blocking=True) for s in self.staging]
        if cuda:
            self.copied = torch.cuda.Event()
            self.copied.record()
        device = self.wp_device
        wp.launch(k.pack_k, dim=(n, SIDE, SIDE), inputs=[
            wp.from_torch(on[0]), wp.from_torch(on[1]),
            wp.array(np.int32(slots), dtype=wp.int32, device=device),
            wp.array(self.pitch[blocks], dtype=wp.vec4, device=device), self.codes,
            self.grid.radius, self.product.step, self.data,
        ], device=device, stream=stream_of(self.device))  # fmt: skip


def stream_of(device):
    if device.type != "cuda":
        return None
    return wp.stream_from_torch(torch.cuda.current_stream(device))


def hapke_struct(q):
    """kernels.Hapke of a table (3 channels, its 6 values)."""
    out = k.Hapke()
    for name, values in zip(("w", "b", "c", "bs", "hs", "normal"), np.transpose(q), strict=True):
        setattr(out, name, wp.vec3(*values))
    return out


class MoonRenderer:
    """`render.EarthRenderer` over a product of the Moon (`globe`): the methods, the cameras and
    the units are its own ("ecef": the Moon's fixed frame, `frames`). The settings of the Earth's
    that have no meaning here (patch, tiles, quality, the reuse) are taken and not used."""

    backend = "warp"
    stretch = 1.0  # a sphere
    reuse = None
    _fast = None  # (the server's work for the Earth's kernels alone)
    # what another body with a product of blocks changes (mars.render)
    body = "moon"
    kernels = k
    to_fixed = staticmethod(eci_to_moon)
    to_sun = staticmethod(sun_direction)
    mean_white = staticmethod(moon_white)
    air_top = 0.0  # m: the air over the ground that the exposure looks at

    def __init__(self, globe, patch=None, *, device=None, camera_model=None, vram_gb=None,
                 slots=None, backend="auto", earth=None, **unused):  # fmt: skip
        """`earth`: a global product of the Earth, for its disc in the sky (`sky.EarthDisc`)."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.globe = globe if isinstance(globe, Product) else Product(globe, self.body)
        self.camera_model = camera_model or CameraModel()
        if slots is None:
            slots = SLOTS
            if vram_gb is not None:
                fits = int((float(vram_gb) - RESERVE) * 1e9 / (8 * SIDE * SIDE))
                slots = min(slots, max(fits, 96))
        self.atlas = Atlas(self.globe, self.device, slots)
        self._dates = {}
        self.sky = EarthDisc(earth, self.device, self.camera_model)
        self.scene = self._scene()
        self._stub = wp.zeros(1, dtype=wp.uint8, device=self.atlas.wp_device)
        self._hits = None  # what the rays of an image meet (kernels.hits_k)

    def for_camera(self, name):
        """The renderer of another camera of the scene: this one (its atlas is shared and an
        image depends on nothing drawn before)."""
        return self

    def drop_camera(self, name):
        return True

    def prefetch(self, camera, when, sun=None):
        """The blocks of a view to come, read now."""
        origin, rotation = self._pose(camera, when)
        self._hold(origin, self._planes(rotation, camera), self._pixel(camera, 1))

    # --- the scene ---------------------------------------------------------------------------

    def _scene(self):
        grid, device = self.globe.grid, self.atlas.wp_device
        s = k.Scene()
        ints = lambda x: wp.array(np.int32(x), dtype=wp.int32, device=device)  # noqa: E731
        s.atlas = self.atlas.data
        s.rows = ints(grid.rows)
        s.row0 = ints(np.concatenate([[0], np.cumsum(grid.rows)[:-1]]))
        s.around = ints(np.concatenate(grid.around))
        s.first = ints(np.concatenate(grid.first))
        s.colour = wp.array(self.globe.colour, dtype=wp.vec3, device=device)
        s.levels, s.texel = grid.levels, grid.texel
        s.radius, s.step = grid.radius, self.globe.step
        s.top, s.bottom = self.globe.high + 1.0, self.globe.low - 1.0
        sea, high = (np.c_[q, normal_factor(q)] for q in map(channel_parameters, (0.0, 1.0)))
        s.hapke, s.more = hapke_struct(sea), hapke_struct(high - sea)
        half = normal_factor(channel_parameters(0.5))
        s.bend = wp.vec3(*(4 * half - 2 * (sea[:, 5] + high[:, 5])))
        s.sea, s.rise = GROUNDS[0], 1 / (GROUNDS[1] - GROUNDS[0])
        s.tan_theta = math.tan(ROUGHNESS)
        s.shadow_steps, s.shadow_fine, s.shadow_growth = 480, 0.0075, 0.12
        s.shadow_slope, s.ray_slope = 0.8, 0.7
        s.limb = wp.vec3(*eclipse.LIMB)
        s.eclipse = wp.zeros(2, dtype=wp.vec3, device=device)
        s.sky = wp.zeros(1, dtype=wp.vec4, device=device)
        return s

    def _light(self, when, sun, night, disc):
        """The scene lit on a date."""
        when = as_utc(when)
        if len(self._dates) > 8:
            self._dates.clear()
        if when not in self._dates:
            f = sun_irradiance(when)
            earth, distance = earth_from_moon(when)
            sun_distance = float(np.linalg.norm(_sun_vector(when)))
            radius = math.asin(k.SUN_RADIUS / sun_distance)
            to_the_sun, shade = sun_direction(when), None
            # (somewhere on the Moon or in a low orbit of it)
            apart = math.acos(float(np.clip(earth @ to_the_sun, -1, 1)))
            if apart < eclipse.edge(distance, sun_distance) + 2 * MOON_RADIUS / distance:
                shade = eclipse.profile(distance, sun_distance)
            self._dates[when] = (to_the_sun, f, earth * distance, earthlight(when), radius, shade)
        to_sun, f, earth, light, radius, shade = self._dates[when]
        if sun is not None:
            to_sun = np.asarray(sun, np.float64) / np.linalg.norm(sun)
        s = self.scene
        rgb = np.array(self.camera_model.k) * f
        s.sun, s.k_sun, s.sun_radius = wp.vec3(*to_sun), wp.vec3(*rgb), radius
        s.earth, s.earth_at = wp.vec3(*(earth / np.linalg.norm(earth))), wp.vec3(*earth)
        s.eclipse_step = 0.0
        if shade is not None and sun is None:
            s.eclipse = wp.array(np.float32(shade[1]), dtype=wp.vec3, device=self.atlas.wp_device)
            s.eclipse_step = float(shade[0][1])
        s.sky_side = 0
        s.k_earth = wp.vec3(*(rgb * light if night and sun is None else 0 * rgb))
        s.disc = (AU / k.SUN_RADIUS) ** 2 / f if disc else 0.0  # pi k / (pi radius^2)
        return s

    def _heavens(self, s, when, origin, planes):
        """The Earth in the scene `s`, if the view (`planes`: see Atlas.needed) may hold it."""
        earth = self._dates[as_utc(when)][2] - origin
        distance = float(np.linalg.norm(earth))
        margin = 1.5 * HALF_RADII * _EARTH_RADIUS / distance
        if planes is not None and (planes @ earth / distance < -margin).any():
            return
        # (behind the Moon)
        rho, along = float(np.linalg.norm(origin)), float(origin @ earth) / distance
        if along < 0 and math.asin(min(1.0, (MOON_RADIUS + self.globe.low) / rho)) > (
                math.acos(min(1.0, -along / rho)) + margin):  # fmt: skip
            return
        s.sky, axes, s.sky_half = self.sky.at(when)
        axes = eci_to_moon(as_utc(when)) @ axes
        s.sky_x, s.sky_y, s.sky_side = wp.vec3(*axes[:, 0]), wp.vec3(*axes[:, 1]), SKY_SIDE

    def _pose(self, camera, when):
        if camera.frame == "ecef":
            return camera.position, camera.rotation
        m = self.to_fixed(as_utc(when))
        return m @ camera.position, m @ camera.rotation

    @staticmethod
    def _planes(rotation, camera):
        w, h = camera.width, camera.height
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64)
        c = corners @ np.linalg.inv(camera.K).T @ rotation.T
        n = np.cross(c, np.roll(c, -1, axis=0))
        n *= np.sign((n * c.sum(0)).sum(1))[:, None]
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    @staticmethod
    def _pixel(camera, ss):
        """The angle a sample resolves: a pixel's; between it and a sub-ray's when there are
        several (they are averaged)."""
        return 1 / math.sqrt(abs(np.linalg.det(camera.K[:2, :2]))) / math.sqrt(ss)

    def _hold(self, origin, planes, pixel):
        blocks, pixel = self.atlas.needed(origin, planes, pixel)
        return self.atlas.hold(blocks), pixel

    def _view(self, origin, rays, width, ss, pixel, height=1):
        v = k.View()
        v.origin = wp.vec3(*origin)
        v.below = float(origin @ origin - self.globe.grid.radius**2)
        v.rays = wp.mat33(*np.asarray(rays).ravel())
        v.width, v.height, v.ss, v.pixel = width, height, ss, pixel
        return v

    def _air(self, s, view, rays, height):
        """What the kernels take after the scene (Mars's: its air): for an image of `height` rows
        of the matrix `rays`, or of the directions of an environment (H, W, 3)."""
        return ()

    # --- the images --------------------------------------------------------------------------

    def _draw(self, camera, when, ss, sun, night, out, pick=None, mode=0, first=0):
        origin, rotation = self._pose(camera, when)
        s = self._light(when, sun, night, True)
        planes = self._planes(rotation, camera)
        self._heavens(s, when, origin, planes)
        s.page, pixel = self._hold(origin, planes, self._pixel(camera, ss))
        inverse = np.linalg.inv(camera.K)
        if first:  # (an image of the rows from `first` on)
            inverse = inverse @ np.array([[1, 0, 0], [0, 1, first], [0, 0, 1]], np.float64)
        view = self._view(origin, rotation @ inverse, camera.width, ss, pixel, out.shape[0])
        air = self._air(s, view, rotation @ inverse, out.shape[0])
        n, device = out.shape[0] * out.shape[1], self.atlas.wp_device
        band = max(min(HITS // (ss * ss), n), 1)
        if self._hits is None or len(self._hits) < band * ss * ss:
            self._hits = torch.empty((band * ss * ss, 3), device=self.device)
        choice = self._stub if pick is None else wp.from_torch(pick)
        hits = wp.from_torch(self._hits, dtype=wp.vec3)
        image, on = wp.from_torch(out.view(-1, 3), dtype=wp.vec3), stream_of(self.device)
        for at in range(0, n, band):
            size = min(band, n - at)
            wp.launch(k.hits_k, dim=size, inputs=[s, view, choice, mode, at, hits],
                      device=device, stream=on)  # fmt: skip
            wp.launch(self.kernels.view_k, dim=size,
                      inputs=[s, *air, view, choice, mode, at, hits, image],
                      device=device, stream=on)  # fmt: skip

    def render(self, camera, when, supersample=1, rows=None, chunk=None, sun=None, night=True,
               as_tensor=False, scale=1.0):  # fmt: skip
        """Linear radiance (H, W, 3, float32) seen by `camera` at `when`: EarthRenderer.render's.
        `night`: with the Earth's light."""
        if scale != 1.0:
            if rows is not None:
                raise ValueError("rows and scale together are not supported")
            from ..render import scaled_camera

            low = self.render(scaled_camera(camera, scale), when, supersample, sun=sun,
                              night=night, as_tensor=True)  # fmt: skip
            out = torch.nn.functional.interpolate(low.permute(2, 0, 1)[None],
                                                  size=(camera.height, camera.width),
                                                  mode="bicubic", align_corners=False)  # fmt: skip
            out = out[0].permute(1, 2, 0).clamp(min=0).contiguous()
        else:
            first, last = (0, camera.height) if rows is None else rows
            out = torch.empty((last - first, camera.width, 3), device=self.device)
            self._draw(camera, when, int(supersample), sun, night, out, first=first)
        return out if as_tensor else out.cpu().numpy()

    def render_behind(self, camera, when, hidden, supersample=1, scale=1.0, sun=None,
                      night=True):  # fmt: skip
        """EarthRenderer.render_behind: without the pixels `hidden`, and what fills them."""
        if scale != 1.0 or hidden is None:
            return self.render(camera, when, supersample, sun=sun, night=night, as_tensor=True,
                               scale=scale), None  # fmt: skip
        if tuple(hidden.shape) != (camera.height, camera.width):
            raise ValueError(f"hidden {tuple(hidden.shape)} is not the camera's "
                             f"{(camera.height, camera.width)}")  # fmt: skip
        out = torch.empty((camera.height, camera.width, 3), device=self.device)
        ss = int(supersample)
        self._draw(camera, when, ss, sun, night, out, hidden.reshape(-1).to(torch.uint8), 1)

        def fill(need, listed=None):
            pick = (need & hidden.bool()).reshape(-1).to(torch.uint8)
            self._draw(camera, when, ss, sun, night, out, pick, 2)
            return True

        return out, fill

    def environment(self, position, when, axes=None, width=512, frame="ecef", sun=None,
                    chunk=None, night=True):  # fmt: skip
        """EarthRenderer.environment: the Moon around a scene, without the Sun's disc."""
        axes = np.eye(3) if axes is None else np.asarray(axes, np.float64)
        origin, axes = self._pose(Camera(position, axes, np.eye(3), 1, 1, frame), when)
        dirs = latlong_directions(int(width)) @ axes.T
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        s = self._light(when, sun, night, False)
        self._heavens(s, when, origin, None)
        s.page, pixel = self._hold(origin, None, 2 * math.pi / width)
        out = torch.empty(dirs.shape, dtype=torch.float32, device=self.device)
        rays = wp.array(np.float32(dirs.reshape(-1, 3)), dtype=wp.vec3, device=self.atlas.wp_device)
        view = self._view(origin, np.eye(3), int(width), 1, pixel, dirs.shape[0])
        wp.launch(self.kernels.rays_k, dim=len(rays), inputs=[
            s, *self._air(s, view, dirs, dirs.shape[0]), view, rays,
            wp.from_torch(out.view(-1, 3), dtype=wp.vec3),
        ], device=self.atlas.wp_device, stream=stream_of(self.device))  # fmt: skip
        return out.cpu().numpy()

    # --- the camera's look -------------------------------------------------------------------

    def balance(self, radiance, alpha=None):
        if self.camera_model.automatic:
            gains = look.auto_balance(radiance, alpha)
            if gains is not None:
                return gains
        return self.camera_model.balance

    def white(self, radiance, camera, when, alpha=None, sun=None):
        """The automatic exposure's white of an image."""
        white = self.sequence_white(radiance, camera, when, alpha, sun)
        if white is not None:
            return white
        return self.mean_white(0.5, self.camera_model.k_luminance * self._sunshine(when))

    def sequence_white(self, radiance, camera, when, alpha=None, sun=None, **settings):
        return self.sequence_white_later(radiance, camera, when, alpha, sun, **settings)()

    def sequence_white_later(self, radiance, camera, when, alpha=None, sun=None, **settings):
        """EarthRenderer.sequence_white_later: launched here, waited for in what it returns."""
        from ..fast.look import meter_samples

        rgb = torch.as_tensor(radiance)
        stride = max(1, min(camera.height // 270, camera.width // 480))
        origin, rotation = self._pose(camera, when)
        to_sun = self.to_sun(as_utc(when)) if sun is None else np.asarray(sun, np.float64)
        radius = self.globe.grid.radius
        to_body = rotation @ np.linalg.inv(camera.K)
        samples = meter_samples(rgb, alpha, stride, look.LUMA, origin, to_body, to_sun, radius,
                                radius + self.air_top)  # fmt: skip
        dimmed = self._sunshine(when) * (self._dimmed(origin, when) if sun is None else 1.0)
        done = None
        if samples.is_cuda:
            host = torch.empty(samples.shape, dtype=samples.dtype, pin_memory=True)
            host.copy_(samples, non_blocking=True)
            samples, done = host, torch.cuda.Event()
            done.record()

        def finish():
            if done is not None:
                done.synchronize()
            luminance, kind, cosine = samples.numpy().T
            ground = kind == 1
            lit = float(cosine[ground].mean(dtype=np.float64)) if ground.any() else 0.0
            return sequence_white(luminance[ground], lit, luminance[kind == 4],
                                  self.camera_model.k_luminance * dimmed,
                                  mean=self.mean_white,
                                  air=luminance[kind == 2] if self.air_top else None,
                                  **settings)  # fmt: skip

        return finish

    def _sunshine(self, when):
        """The Sun's light at the planet's distance over that of `mean_white`."""
        return 1.0

    def _dimmed(self, origin, when):
        """The Sun's light under the camera over a day's (in an eclipse: what is left)."""
        return float(earth_shadow(origin, as_utc(when)) @ look.LUMA)

    def to_srgb(self, radiance, camera, when, alpha=None, white=None, exposure=1.0, toe=look.TOE,
                blur=0.0, sun=None, settings=None):  # fmt: skip
        """EarthRenderer.to_srgb."""
        balance = self.balance(radiance, alpha)
        if settings is not None:
            return look.photo_look(radiance, settings["exposure_time"], settings["f_number"],
                                   settings["iso"], self.camera_model.k_luminance,
                                   settings.get("response", "iso"), balance)  # fmt: skip
        if white is None:
            white = self.white(radiance, camera, when, alpha, sun)
        return look.camera_look(radiance, white, exposure, toe, balance, blur)
