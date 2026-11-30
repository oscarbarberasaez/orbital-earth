"""The renderer: the Earth seen by a camera at a UTC instant, and its composition."""

import functools
import math
from pathlib import Path

import numpy as np
import torch

from . import clouds as _clouds
from . import look, memory
from ._core import (
    EARTH_RADIUS,
    GPU_THREADS_LOCK,
    POLAR_RADIUS,
    drop_cuda_graphs,
    earth_shape,
    ray_sphere,
    set_cuda_graphs,
    tensor,
)
from .atmosphere import Atmosphere
from .frames import Camera, as_utc, latlong_directions, moon_position, moonlight, sun_direction
from .globe import load_globe
from .patch import load_patch
from .radiometry import CameraModel

# the night side, per unit of luminance of k_rgb (a white Lambertian panel square to the Sun):
# city lights at the Black Marble's saturation (~12 nW cm-2 sr-1 of the VIIRS day/night band,
# data.lights.calibrate; ~3.5e-3 cd m-2 per nW at ~350 lm W-1 in the band, against
# ~42 000 cd m-2: 7.5e-8 per nW), warm white; the airglow's zenith radiance (~400 R of
# visible emission, mostly the 557.7 nm oxygen line: ~8e-5 cd m-2), green, in a thin layer at
# 95 km; above it the red oxygen lines (630.0 and 636.4 nm, ~150 R, 0.23 times as luminous per
# rayleigh as the green line) in a thick layer at ~250 km; the moonlight's colour (the lunar
# reflectance grows with the wavelength). The lines lie outside the sRGB gamut: each colour is
# the line's own (CIE 1931 to linear sRGB) mixed with white just enough to enter it, so its hue
# is kept (557.7 nm: yellowish green, 630 nm: red with a trace of blue)
NIGHT_LIGHTS_RADIANCE = 9e-7
NIGHT_LIGHTS_COLOUR = (1.0 / 0.824, 0.80 / 0.824, 0.55 / 0.824)
AIRGLOW_ZENITH = 1.9e-9
AIRGLOW_COLOUR = (0.396, 1.280, 0.0)
AIRGLOW_RED_ZENITH = 1.7e-10
AIRGLOW_RED_COLOUR = (4.60, 0.0, 0.307)
# (zenith radiance, colour, height m, Gaussian standard deviation m) of each airglow layer
AIRGLOW_LAYERS = ((AIRGLOW_ZENITH, AIRGLOW_COLOUR, 95e3, 5e3),
                  (AIRGLOW_RED_ZENITH, AIRGLOW_RED_COLOUR, 250e3, 40e3))  # fmt: skip
MOON_COLOUR = (1.03, 1.0, 0.95)


def _stretch(shape):
    """a / b of the Earth's shape: the stretch of the rendering space along z."""
    if shape == "wgs84":
        return EARTH_RADIUS / POLAR_RADIUS
    if shape == "sphere":
        return 1.0
    raise ValueError(f"unknown Earth shape {shape!r}")


GRAPHS_MIN_GB = 6.0  # the GPU budget from which the CUDA graphs are used by default
GRAPHS_GB = 1.2  # what they hold (measured: ~1.1 GB)
TILED_MARGIN_BLOCKS = 1  # blocks of a tiled patch around the box it is used in


def scaled_camera(camera, scale):
    """The camera with its image `scale` times as large on each side (at least 16 px), the
    same view: the intrinsics scaled with the pixel grid (pixel edges at integers)."""
    width = max(16, round(camera.width * scale))
    height = max(16, round(camera.height * scale))
    k = np.diag([width / camera.width, height / camera.height, 1.0]) @ camera.K
    return Camera(camera.position, camera.rotation, k, width, height, camera.frame)


class EarthRenderer:
    """The Earth from orbit: a global product, an optional regional patch and the atmosphere.

    `globe`: folder of `orbital_earth.data.globe`; `patch`: folder of
    `orbital_earth.data.patch` (or None); `atmosphere`, `clouds`: dicts overriding the
    defaults of `Atmosphere` and of the volume clouds (`globe.Globe`); `camera_model`: the
    Sun in the camera's channels (`radiometry.CameraModel`); `shape`: "wgs84" (the ellipsoid,
    default) or "sphere" (of the equatorial radius).

    GPU memory (`memory.plan`): `vram_gb`, the budget of this renderer (default: what is free
    on the device; given, the process is held to it); `memory_fraction`, alternatively, a share
    of the device's memory (torch.cuda.set_per_process_memory_fraction). Within it the plan
    takes 16-bit textures, else 8-bit sRGB ones (luminance within 0.5 %), else the global layer
    at 1/2 or 1/4 of its resolution, and as many rays per call as the rest allows (faster with
    more). `texture_bits` (16 or 8) and `globe_reduce` (1, 2, 4) fix those choices instead.
    The plan is `memory_plan`; on the CPU there is none (16-bit, full resolution, 2 million
    rays per call).

    `tiles`: a tiled product (`data.tiles`) instead of a patch: each view assembles the
    full-resolution patch it needs from it (`tiled`), at most `tiled_px` texels on a side
    (default: 5120, ~22.5 deg, else smaller within the memory plan).

    `cuda_graphs`: replay the render's loops as CUDA graphs (calls up to ~1 M rays: the
    per-frame cost of a 256 x 256 image 0.08 -> 0.04 s), holding ~1 GB of GPU memory; by
    default when the budget is at least `GRAPHS_MIN_GB`."""

    def __init__(self, globe, patch=None, device=None, atmosphere=None, clouds=None,
                 camera_model=None, memory_fraction=None, shape="wgs84", vram_gb=None,
                 texture_bits=None, globe_reduce=None, tiles=None, tiled_px=None,
                 cuda_graphs=None):  # fmt: skip
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.memory_plan = None
        self.chunk = 2_000_000
        if self.device.type == "cuda":
            memory.expandable_segments()
            index = (self.device.index if self.device.index is not None
                     else torch.cuda.current_device())  # fmt: skip
            self.device = torch.device("cuda", index)
            total = torch.cuda.get_device_properties(index).total_memory
            if vram_gb is not None and memory_fraction is None:
                memory_fraction = min(1.0, float(vram_gb) * memory.GB / total)
            if memory_fraction is not None:
                torch.cuda.set_per_process_memory_fraction(float(memory_fraction), index)
            budget = vram_gb if vram_gb is not None else memory.default_budget(
                self.device, memory_fraction)
            # the loops of calls up to ~1 M rays replayed as CUDA graphs (_core.graphed): the
            # per-frame cost of small images halved, ~1 GB held for them
            graphs = budget >= GRAPHS_MIN_GB if cuda_graphs is None else bool(cuda_graphs)
            set_cuda_graphs(graphs)
            plan_budget = budget - (GRAPHS_GB if graphs else 0.0)  # what the graphs hold
            if tiles is None:
                self.memory_plan = memory.plan(plan_budget, globe, patch, texture_bits,
                                               globe_reduce)  # fmt: skip
            else:  # the largest assembled patch that fits
                for side in ([tiled_px] if tiled_px else [4096, 3072, 2048, 1024]):
                    full = side + 2 * TILED_MARGIN_BLOCKS * 1024  # with its margin of blocks
                    try:
                        # the current patch, a prefetched one and its sources (the plan
                        # counts twice patch_px)
                        self.memory_plan = memory.plan(plan_budget, globe, None, texture_bits,
                                                       globe_reduce,
                                                       patch_px=int(1.5 * full * full))
                        tiled_px = side
                        break
                    except MemoryError:
                        if side == 1024 or tiled_px:
                            raise
            texture_bits = self.memory_plan["texture_bits"]
            globe_reduce = self.memory_plan["reduce"]
            self.chunk = self.memory_plan["chunk"]
        texture_bits = texture_bits or 16
        globe_reduce = globe_reduce or 1
        self.camera_model = camera_model or CameraModel()
        self.shape, self.stretch = shape, _stretch(shape)
        self.atmosphere = Atmosphere(atmosphere, self.device)
        if clouds is not None and "real_tops" in clouds:  # one switch for globe and patch
            self.atmosphere.real_tops = bool(clouds["real_tops"])
        if texture_bits not in (8, 16):
            raise ValueError("texture_bits: 8 (sRGB codes) or 16 (float16)")
        if globe_reduce not in (1, 2, 4):
            raise ValueError("globe_reduce: 1, 2 or 4")
        texture_dtype = torch.uint8 if texture_bits == 8 else torch.float16
        if isinstance(globe, (str, Path)):
            globe = load_globe(globe, self.atmosphere, clouds, dtype=texture_dtype,
                               reduce=globe_reduce)  # fmt: skip
        self.globe = globe
        if isinstance(patch, (str, Path)):
            patch = load_patch(patch, self.atmosphere, self.globe.g, texture_dtype)
        self.patch = patch
        self.tiled = None
        if tiles is not None:
            from .tiled import TiledLayer

            self.tiled = TiledLayer(tiles, self.atmosphere, self.globe.g, texture_dtype)
            self.tiled_deg = (tiled_px or 4096) * self.tiled.deg
            self.tiled_box = None  # the box of the current assembled patch (deg)
            self.tiled_pending = None  # (box, future) of a patch being prefetched
            self.tiled_worker = None
            o, h, w = (int(x) for x in self.globe.ground.levels[0])
            self.globe_texel_m = math.pi * EARTH_RADIUS / h
            self.tiled.fade_m = self.globe_texel_m  # its patches fade into the global layer

    @staticmethod
    def _covers(box, need):
        """Whether `box` (lat_min, lat_max, lon_min, lon_max; deg) holds the box `need`."""
        if box is None:
            return False
        mid = 0.5 * (box[2] + box[3])
        lo = mid + ((need[2] - mid + 180.0) % 360.0 - 180.0)
        hi = lo + (need[3] - need[2])
        return box[0] <= need[0] and need[1] <= box[1] and box[2] <= lo and hi <= box[3]

    def _tiled_need(self, view, camera):
        """The box a view needs at full resolution (tiled.needed_box), or None."""
        from .tiled import needed_box

        # where the patch has a share: footprints under twice the global layer's texel
        # (96 samples a side: the focus that follows it moves smoothly from frame to frame)
        return needed_box(view, camera.K, camera.width, camera.height,
                          2.0 * self.globe_texel_m, self.tiled_deg, samples=96)  # fmt: skip

    def _tiled_box_for(self, need):
        """The box a patch is assembled for `need`: `tiled_deg` centred on it (a moving camera
        keeps it a while), in whole blocks; the patch holds a margin of blocks around it. A need
        nearly `tiled_deg` wide can straddle one block more than the box holds."""
        clat, clon = 0.5 * (need[0] + need[1]), 0.5 * (need[2] + need[3])
        d = self.tiled.block_deg
        n = max(1, round(self.tiled_deg / d))  # exactly n blocks a side: a known size
        r0 = min(max(0, round((90.0 - clat) / d - n / 2)), self.tiled.rows - n)
        c0 = round((clon + 180.0) / d - n / 2)
        return 90.0 - (r0 + n) * d, 90.0 - r0 * d, -180.0 + c0 * d, -180.0 + (c0 + n) * d

    def _assemble(self, box):
        """The patch of `box` with its margin of blocks (smoothings such as the cirrus veil's
        reach ~3 deg: they see real ground beyond what is drawn)."""
        m = TILED_MARGIN_BLOCKS * self.tiled.block_deg
        return self.tiled.patch_for(max(-90.0, box[0] - m), min(90.0, box[1] + m),
                                    box[2] - m, box[3] + m)  # fmt: skip

    def _set_focus(self, need):
        """The patch's focus (patch_weight) on the ground the view needs; none without it."""
        if self.patch is None or getattr(self.patch, "focus", None) is None:
            return
        if need is None:
            values = (0.0, -1.0, 0.0, -1.0)  # an empty box: the global layer everywhere
        else:
            values = tuple(math.radians(x) for x in (need[0], need[1], need[2],
                                                     need[3] - need[2]))  # fmt: skip
        self.patch.focus.copy_(torch.tensor(values, dtype=torch.float64), non_blocking=True)

    def _tiled_patch(self, view, camera):
        """Assemble the full-resolution patch the view needs when it is not the current one;
        a prefetched one (`prefetch`) that holds it is taken instead, at once."""
        need = self._tiled_need(view, camera)
        if need is None or self._covers(self.tiled_box, need):
            self._set_focus(need)
            return
        pending = self.tiled_pending
        if pending is not None and self._covers(pending[0], need):
            patch = pending[1].result()  # assembled meanwhile (or finished now)
            drop_cuda_graphs()  # they hold the patch given up
            self.patch, self.tiled_box = patch, pending[0]
            self.tiled_pending = None
            self._set_focus(need)
            return
        box = self._tiled_box_for(need)
        if self.patch is not None and box == self.tiled_box:
            # the need straddles more blocks than a patch holds: the best patch for it is the
            # current one (assembled again, every frame, it took ~1.7 s at 4096 px)
            self._set_focus(need)
            return
        self.patch = None  # its memory back before the next one is assembled
        drop_cuda_graphs()  # (the graphs of it hold it)
        if pending is not None:
            pending[1].result()
            self.tiled_pending = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.patch, self.tiled_box = self._assemble(box), box
        self._set_focus(need)

    def prefetch(self, camera, when, sun=None):
        """Start assembling, in a thread, the tiled patch a later view (`camera` at `when`)
        will need, when the current patch does not hold it: `render` then takes it at once
        instead of stopping for seconds (call it a few frames ahead in a sequence). Takes the
        memory of a second patch while both are held. Without a tiled product, nothing."""
        if self.tiled is None:
            return
        need = self._tiled_need(self.view(camera, as_utc(when), sun), camera)
        if need is None or self._covers(self.tiled_box, need):
            return
        box = self._tiled_box_for(need)
        if box == self.tiled_box:  # the best for it is the current one (see _tiled_patch)
            return
        if self.tiled_pending is not None:
            if self._covers(self.tiled_pending[0], need) or self.tiled_pending[0] == box:
                return  # already on its way
            self.tiled_pending[1].result()  # one at a time
        if self.tiled_worker is None:
            from concurrent.futures import ThreadPoolExecutor

            self.tiled_worker = ThreadPoolExecutor(1)
        def assemble():
            with GPU_THREADS_LOCK:  # not during the capture of a CUDA graph
                return self._assemble(box)

        self.tiled_pending = (box, self.tiled_worker.submit(assemble))

    @classmethod
    def from_parts(cls, globe, patch, atmosphere, camera_model=None, shape="wgs84"):
        """A renderer of already loaded parts (`globe.Globe`, `patch.Patch` or None,
        `atmosphere.Atmosphere`)."""
        self = cls.__new__(cls)
        self.shape, self.stretch = shape, _stretch(shape)
        self.device = atmosphere.device
        self.memory_plan, self.chunk = None, 2_000_000
        self.camera_model = camera_model or CameraModel()
        self.atmosphere, self.globe, self.patch = atmosphere, globe, patch
        self.tiled = None
        return self

    # --- geometry ------------------------------------------------------------------------------

    def view(self, camera, when, sun=None):
        """The view dict of `clouds.radiance` (ECEF; float64 tensors) for `camera` at `when`;
        `sun`: an ECEF direction overriding the ephemeris."""
        position, rotation = camera.in_ecef(when)
        sun = sun_direction(when, "ecef") if sun is None else np.asarray(sun, np.float64)
        # into the rendering space: z stretched by a / b, where the ellipsoid is the sphere of
        # radius a (positions, the camera's axes and the Sun's direction, renormalised)
        s = np.diag([1.0, 1.0, self.stretch])
        position, rotation, sun = s @ position, s @ rotation, s @ sun
        sun = sun / np.linalg.norm(sun)
        dev = self.device
        return {"frame_from_optical": tensor(rotation, dev), "origin": tensor(position, dev),
                "sun": tensor(sun, dev), "turn": tensor(np.eye(3), dev)}  # fmt: skip

    def sun_cosine(self, camera, when, sun=None):
        """Cosine of the Sun's zenith angle at the ground point under the image centre (or the
        lowest image row that sees the ground; 1 without ground: the target alone)."""
        view = self.view(camera, when, sun)
        from ._core import pixel_rays

        k = tensor(camera.K, self.device)
        for frac in (0.5, 0.75, 0.9, 1.0, 0.25, 0.0):
            u = torch.tensor([camera.width / 2], dtype=torch.float64, device=self.device)
            v = torch.tensor([max(camera.height * frac - 0.5, 0.5)], dtype=torch.float64,
                             device=self.device)  # fmt: skip
            ray = pixel_rays(view["frame_from_optical"], k, u, v)
            hit, d = ray_sphere(view["origin"], ray)
            if bool(hit[0]):
                p = view["origin"] + d[0] * ray[0]
                return float((p / torch.linalg.norm(p)) @ view["sun"])
        return 1.0

    # --- rendering -----------------------------------------------------------------------------

    def _night(self):
        """The lights' radiance (3,) and the airglow's layers [(zenith radiance (3,), height,
        width)] in this camera model's units, as tensors."""
        lum = self.camera_model.k_luminance
        lights = tensor([NIGHT_LIGHTS_RADIANCE * lum * c for c in NIGHT_LIGHTS_COLOUR],
                        self.device).to(torch.float32)  # fmt: skip
        airglow = [(tensor([zenith * lum * c for c in colour], self.device).to(torch.float32),
                    height, width) for zenith, colour, height, width in AIRGLOW_LAYERS]  # fmt: skip
        return lights, airglow

    def sunlight(self, position, when, frame="ecef", sun=None):
        """Sunlight (3,) at a point in space relative to the unobstructed Sun (`sunlight`), with
        this renderer's atmosphere and Earth shape."""
        return sunlight(position, when, frame, sun, self.shape, self.atmosphere)

    def needs_moon(self, camera, when, step=64):
        """Whether some ground the camera sees is at night with the Moon above its horizon."""
        from ._core import pixel_rays

        view = self.view(camera, when)
        moon, _ = moon_position(when)
        moon = np.diag([1.0, 1.0, self.stretch]) @ moon
        moon = tensor(moon / np.linalg.norm(moon), self.device)
        vv, uu = np.mgrid[0 : camera.height : step, 0 : camera.width : step]
        u = torch.as_tensor(uu.ravel() + 0.5, dtype=torch.float64, device=self.device)
        v = torch.as_tensor(vv.ravel() + 0.5, dtype=torch.float64, device=self.device)
        rays = pixel_rays(view["frame_from_optical"], tensor(camera.K, self.device), u, v)
        hit, d = ray_sphere(view["origin"], rays)
        if not bool(hit.any()):
            return False
        p = view["origin"] + d[hit][:, None] * rays[hit]
        up = p / torch.linalg.norm(p, dim=1, keepdim=True)
        night = (up @ view["sun"]) < 0.05
        return bool(((up @ moon) > 0)[night].any())

    def render(self, camera, when, supersample=1, rows=None, chunk=None, sun=None,
               night=True, as_tensor=False, scale=1.0):  # fmt: skip
        """Linear radiance (H, W, 3, float32) of the Earth seen by `camera` (frames.Camera) at
        `when` (UTC datetime or ISO string), in the units of the camera model. `supersample`:
        rays per pixel side (area average); `rows`: (first, last) image rows to render (all by
        default); `chunk`: rays per call of the ray marcher (default: the memory plan's; the
        sample jitter is drawn per call: keep it to reproduce an image exactly). `night`: the
        night side's city lights, airglow and, where the Moon is up over the night side, a
        second pass lit by it. `as_tensor`: a tensor on the renderer's device instead of a
        NumPy array (no copy to the host: for a consumer on the GPU, and for `to_srgb`, whose
        look then runs there too). `scale` (< 1): the rays at that fraction of the resolution
        (the same view, scale^2 of the rays and of the time), resampled to the camera's size
        (bicubic): the sources are no finer than ~500 m (the tiled product's texel), so a
        1080p camera whose pixels see ~150 m keeps nearly all of them at 0.5."""
        if scale != 1.0:
            if rows is not None:
                raise ValueError("rows and scale together are not supported")
            low = scaled_camera(camera, scale)
            out = self.render(low, when, supersample, None, chunk, sun, night, True)
            out = torch.nn.functional.interpolate(out.permute(2, 0, 1)[None],
                                                  size=(camera.height, camera.width),
                                                  mode="bicubic", align_corners=False)
            out = torch.clamp(out[0].permute(1, 2, 0), min=0.0).contiguous()
            return out if as_tensor else out.cpu().numpy()
        when = as_utc(when)
        view = self.view(camera, when, sun)
        ss = int(supersample)
        k = tensor(camera.K, self.device)
        k[0, :] *= ss
        k[1, :] *= ss
        first, last = (0, camera.height) if rows is None else rows
        width = camera.width * ss
        sub_rows = np.arange(first * ss, last * ss)
        cols = torch.arange(width, dtype=torch.float64, device=self.device) + 0.5
        out = torch.empty((len(sub_rows), width, 3), dtype=torch.float32, device=self.device)
        step = max(1, (chunk or self.chunk) // width)
        if self.tiled is not None:
            self._tiled_patch(view, camera)
        moon = night and sun is None and self.needs_moon(camera, when)
        passes = self._passes(camera, when, view, night, moon, sun_disc=True)
        with torch.no_grad(), earth_shape(self.stretch):
            for r0 in range(0, len(sub_rows), step):
                rr = torch.as_tensor(sub_rows[r0 : r0 + step], dtype=torch.float64,
                                     device=self.device) + 0.5  # fmt: skip
                v, u = torch.meshgrid(rr, cols, indexing="ij")
                values = 0
                for view_p, k_p, disc_p, lights_p, airglow_p in passes:
                    values = values + _clouds.radiance(
                        view_p, k, u.reshape(-1), v.reshape(-1), self.globe, self.atmosphere,
                        self.patch, k_p, samples=1, sun_disc=disc_p, lights=lights_p,
                        airglow=airglow_p)  # fmt: skip
                out[r0 : r0 + len(rr)] = values.reshape(len(rr), width, 3)
        if ss > 1:
            out = out.reshape(last - first, ss, camera.width, ss, 3).mean(dim=(1, 3))
        return out if as_tensor else out.cpu().numpy()

    def _passes(self, camera, when, view, night, moon, sun_disc):
        """The lighting passes: (view, k_rgb, solar disc, lights, airglow) lit by the Sun with
        the night side's emissions if `night`, plus one lit by the Moon if `moon`."""
        lights, airglow = self._night() if night else (None, None)
        passes = [(view, self.camera_model.k, sun_disc, lights, airglow)]
        if moon:
            # moonlight: the same Earth lit by the Moon, its irradiance relative to the Sun's
            direction, _ = moon_position(when)
            ratio = moonlight(when)
            k_moon = tuple(k * ratio * c for k, c in zip(self.camera_model.k, MOON_COLOUR,
                                                          strict=True))  # fmt: skip
            passes.append((self.view(camera, when, direction), k_moon, False, None, None))
        return passes

    def balance(self, radiance, alpha=None):
        """White balance gains of an image: the camera model's, or per image with "auto"."""
        if self.camera_model.automatic:
            gains = look.auto_balance(radiance, alpha)
            if gains is not None:
                return gains
        return self.camera_model.balance

    def environment(self, position, when, axes=None, width=512, frame="ecef", sun=None,
                    chunk=None, night=True):  # fmt: skip
        """Equirectangular environment map (width / 2, width, 3, float32) of the radiance
        arriving at `position` (m, in `frame`) from every direction: the Earth, its clouds and
        its air lit by the Sun, without the solar disc (the Sun is a light of the scene). Its
        axes are the columns of `axes` (3 x 3 in `frame`; default: the frame's), laid out as
        `frames.latlong_directions`. In the units of the camera model: lit by it as a dome, a
        scene receives the earthshine on top of the Sun. A ray per pixel. `night`: also the
        night side's city lights and airglow, and (without a `sun` override) the Earth lit by
        the Moon."""
        when = as_utc(when)
        position = np.asarray(position, np.float64)
        axes = np.eye(3) if axes is None else np.asarray(axes, np.float64)
        if frame == "eci":
            from .frames import eci_to_ecef

            m = eci_to_ecef(when)
            position, axes = m @ position, m @ axes
        elif frame != "ecef":
            raise ValueError(f"unknown frame {frame!r}")
        camera = Camera(position, np.eye(3), np.eye(3), 1, 1)
        view = self.view(camera, when, sun)
        dirs = latlong_directions(int(width)) @ axes.T  # in ECEF
        rays = tensor(dirs.reshape(-1, 3) * np.array([1.0, 1.0, self.stretch]), self.device)
        rays = rays / torch.linalg.norm(rays, dim=1, keepdim=True)
        k = tensor(np.diag([width / (2 * math.pi), width / (2 * math.pi), 1.0]), self.device)
        out = torch.empty((len(rays), 3), dtype=torch.float32, device=self.device)
        passes = self._passes(camera, when, view, night, night and sun is None, sun_disc=False)
        with torch.no_grad(), earth_shape(self.stretch):
            chunk = chunk or self.chunk
            for r0 in range(0, len(rays), chunk):
                part = rays[r0 : r0 + chunk]
                values = 0
                for view_p, k_p, disc_p, lights_p, airglow_p in passes:
                    values = values + _clouds.radiance(
                        view_p, k, part[:, 0], part[:, 1], self.globe, self.atmosphere,
                        self.patch, k_p, rays=part, sun_disc=disc_p, lights=lights_p,
                        airglow=airglow_p)  # fmt: skip
                out[r0 : r0 + len(part)] = values
        return out.reshape(*dirs.shape).cpu().numpy()

    def white(self, radiance, camera, when, alpha=None, sun=None):
        """The automatic exposure's white of an image (look.earth_white)."""
        return look.earth_white(radiance, self.sun_cosine(camera, when, sun), alpha,
                                k_luminance=self.camera_model.k_luminance,
                                balance=self.balance(radiance, alpha))  # fmt: skip

    def to_srgb(self, radiance, camera, when, alpha=None, white=None, exposure=1.0,
                toe=look.TOE, blur=0.0, sun=None, settings=None):  # fmt: skip
        """8-bit sRGB image (H, W, 3) of a linear radiance with the camera look; `white`: the
        exposure's white (default: the automatic exposure of this image). `settings`: a camera
        in manual mode instead, {"exposure_time": s, "f_number": N, "iso": S, "response":
        "iso" or "iss-catalogue-jpeg-20260922"} (look.photo_look): set by the camera, not by
        the image. A tensor radiance (`render(..., as_tensor=True)`) is processed on its
        device and a uint8 tensor returned."""
        if settings is not None:
            return look.photo_look(radiance, settings["exposure_time"], settings["f_number"],
                                   settings["iso"], self.camera_model.k_luminance,
                                   settings.get("response", "iso"),
                                   self.balance(radiance, alpha))  # fmt: skip
        if white is None:
            white = self.white(radiance, camera, when, alpha, sun)
        balance = self.balance(radiance, alpha)
        return look.camera_look(radiance, white, exposure, toe, balance, blur)


@functools.lru_cache(maxsize=1)
def _default_atmosphere():
    """The standard atmosphere on the CPU, built once (its tables take a few seconds)."""
    return Atmosphere({"multiple_scattering": False}, device="cpu")


def sunlight(position, when, frame="ecef", sun=None, shape="wgs84", atmosphere=None):
    """Sunlight (3,) at a point in space (m, in `frame`, above the air) relative to the
    unobstructed Sun, per channel of the camera model: 1 in full sun, 0 in the Earth's umbra,
    dimmed and reddened in the penumbra through the air (`atmosphere.Atmosphere.sunlight`).
    Multiply a scene's sunlight by it (the intensity and colour of a distant light) so that a
    target eclipses. `atmosphere`: default the standard one, on the CPU."""
    when = as_utc(when)
    position = np.asarray(position, np.float64)
    if frame == "eci":
        from .frames import eci_to_ecef

        position = eci_to_ecef(when) @ position
    elif frame != "ecef":
        raise ValueError(f"unknown frame {frame!r}")
    sun = sun_direction(when, "ecef") if sun is None else np.asarray(sun, np.float64)
    atmosphere = atmosphere or _default_atmosphere()
    stretch = _stretch(shape)
    s = np.diag([1.0, 1.0, stretch])
    sun = s @ sun
    with torch.no_grad(), earth_shape(stretch):
        light = atmosphere.sunlight(s @ position, sun / np.linalg.norm(sun))
    return light.cpu().numpy().astype(np.float64)


def write_hdr(path, image):
    """Write a linear RGB image (H, W, 3) as Radiance .hdr (RGBE), readable as a dome light's
    texture by Isaac Sim, Blender and most renderers."""
    import cv2

    rgb = np.ascontiguousarray(np.asarray(image, np.float32)[..., ::-1])
    if not cv2.imwrite(str(path), rgb):
        raise OSError(f"could not write {path}")


def composite_hdr(earth, target, alpha):
    """Linear radiance of a rendered object over the Earth: `target` (H, W, 3) the object's
    radiance on a black background (premultiplied by its coverage), `alpha` (H, W) its
    coverage in [0, 1]; both in the renderer's units (see radiometry.fit_k_rgb)."""
    a = np.clip(np.asarray(alpha, np.float32), 0, 1)[..., None]
    return np.asarray(earth, np.float32) * (1 - a) + np.asarray(target, np.float32)


def composite_ldr(earth_srgb, target_rgba):
    """8-bit sRGB image of an 8-bit RGBA render (straight alpha) over an 8-bit sRGB Earth,
    blended in linear light."""
    lut = ((np.arange(256) / 255.0 + 0.055) / 1.055) ** 2.4
    lut = np.where(np.arange(256) / 255.0 <= 0.04045, np.arange(256) / 255.0 / 12.92, lut)
    rgba = np.asarray(target_rgba)
    a = rgba[..., 3:4].astype(np.float64) / 255.0
    x = lut[np.asarray(earth_srgb)[..., :3]] * (1 - a) + lut[rgba[..., :3]] * a
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)


__all__ = ["Camera", "EarthRenderer", "composite_hdr", "composite_ldr", "write_hdr"]
