"""The renderer: the Earth seen by a camera at a UTC instant, and its composition."""

import concurrent.futures
import contextlib
import functools
import gc
import math
import time
import types
from datetime import timedelta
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
    paced,
    ray_sphere,
    set_cuda_graphs,
    tensor,
)
from .atmosphere import Atmosphere
from .frames import (
    Camera,
    as_utc,
    latlong_directions,
    moon_position,
    moonlight,
    sun_direction,
    sun_irradiance,
)
from .globe import load_globe
from .patch import load_patch
from .radiometry import CameraModel

# the night side, per unit of luminance of k_rgb (a white Lambertian panel square to the Sun):
# city lights at the Black Marble's saturation (~12 nW cm-2 sr-1 of the VIIRS day/night band,
# an own measurement, data.lights.calibrate; ~3.5e-3 cd m-2 per nW at ~350 lm W-1 in the band,
# an own estimate: the band's response, NOAA's, and street lamps' spectra, LICA-UCM's, give
# 333-451 lm W-1 for high-pressure sodium and ~600 for 4000 K LEDs, our calculation; against
# ~42 000 cd m-2: 7.5e-8 per nW), warm white; the airglow's zenith radiance (~400 R of
# visible emission, mostly the 557.7 nm oxygen line: ~8e-5 cd m-2; Leinert et al. 1998,
# Table 13, give ~250 R for that line), green, in a thin layer at 95 km; above it the red
# oxygen lines (630.0 and 636.4 nm, ~80 R: Leinert et al. 1998, Table 13, p. 26, give 60 + 20 R;
# 0.23 times as luminous per rayleigh as the green line; 80 / 150 of the 1.7e-10 of the ~150 R
# taken until 2026-12-19) in a thick layer at ~250 km; the moonlight's colour (the lunar
# reflectance grows with the wavelength). The lines
# lie outside the sRGB gamut: each colour is the line's own (CIE 1931 to linear sRGB) mixed with
# white just enough to enter it, so its hue is kept (557.7 nm: yellowish green, 630 nm: red with
# a trace of blue)
NIGHT_LIGHTS_RADIANCE = 9e-7
NIGHT_LIGHTS_COLOUR = (1.0 / 0.824, 0.80 / 0.824, 0.55 / 0.824)
AIRGLOW_ZENITH = 1.9e-9
AIRGLOW_COLOUR = (0.396, 1.280, 0.0)
AIRGLOW_RED_ZENITH = 9.1e-11
AIRGLOW_RED_COLOUR = (4.60, 0.0, 0.307)
# (zenith radiance, colour, height m, Gaussian standard deviation m) of each airglow layer
AIRGLOW_LAYERS = ((AIRGLOW_ZENITH, AIRGLOW_COLOUR, 95e3, 5e3),
                  (AIRGLOW_RED_ZENITH, AIRGLOW_RED_COLOUR, 250e3, 40e3))  # fmt: skip
MOON_COLOUR = (1.03, 1.0, 0.95)


def _check_reuse(reuse, reanchor):
    if reuse not in ("none", "world"):
        raise ValueError('reuse: "none" or "world"')
    if reanchor not in ("spread", "whole"):
        raise ValueError('reanchor: "spread" or "whole"')


def _stretch(shape):
    """a / b of the Earth's shape: the stretch of the rendering space along z."""
    if shape == "wgs84":
        return EARTH_RADIUS / POLAR_RADIUS
    if shape == "sphere":
        return 1.0
    raise ValueError(f"unknown Earth shape {shape!r}")


def _rotated(r1, r2, k):
    """The rotation that took `r1` to `r2` (3 x 3), continued: its angle times k."""
    m = r2 @ r1.T
    angle = math.acos(min(1.0, max(-1.0, 0.5 * (np.trace(m) - 1.0))))
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    return _axis_rotation(axis / norm, angle * k)


def _axis_rotation(axis, angle):
    x = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * x + (1.0 - math.cos(angle)) * (x @ x)


def _turned(p1, p2, k):
    """A point moving from `p1` to `p2` (m) continued k times as far: turning about the centre
    as it did, its distance from the centre changing linearly (an orbit, a ground track)."""
    axis = np.cross(p1, p2)
    norm = np.linalg.norm(axis)
    r1, r2 = np.linalg.norm(p1), np.linalg.norm(p2)
    radius = r2 + (r2 - r1) * k
    if norm < 1e-9 * r1 * r2:
        return p2 + (p2 - p1) * k
    angle = math.atan2(norm, float(p1 @ p2))
    return _axis_rotation(axis / norm, angle * k) @ p2 * (radius / r2)


GPU_SPARE = 2**30  # bytes left free where a camera more takes memory (an engine shares the GPU)
RECENT_ROUNDS = 2  # the needs of the cameras drawn in the last rounds count for the patch's box


def hull(a, b):
    """The box (lat_min, lat_max, lon_min, lon_max; deg) around two, `b` turned next to `a`."""
    mid = 0.5 * (a[2] + a[3])
    lo = mid + ((0.5 * (b[2] + b[3]) - mid + 180.0) % 360.0 - 180.0) - 0.5 * (b[3] - b[2])
    return min(a[0], b[0]), max(a[1], b[1]), min(a[2], lo), max(a[3], lo + (b[3] - b[2]))


AUTO_PREFETCH_MAX_DT = 10.0  # (s) a camera moved by a longer step is not extrapolated
AUTO_PREFETCH_MAX_S = 300.0  # (s) the furthest the auto prefetch looks ahead in a sequence
GRAPHS_MIN_GB = 6.0  # the GPU budget from which the CUDA graphs are used by default
GRAPHS_GB = 1.2  # what they hold (measured: ~1.1 GB)
TILED_MARGIN_BLOCKS = 1  # blocks of a tiled patch around the box it is used in


def _warp_unavailable(device, backend="auto"):
    """Why the warp backend cannot run on `device` (None: it can). Asked for by name
    (`backend` "warp") it also runs on the CPU (Warp's CPU backend: slow, for the tests)."""
    import importlib.util

    if device.type != "cuda" and not (device.type == "cpu" and backend == "warp"):
        return f"it needs a CUDA device, not {device}"
    if importlib.util.find_spec("warp") is None:
        return 'NVIDIA Warp is not installed (pip install -e ".[fast]")'
    return None


def scaled_camera(camera, scale):
    """The camera with its image `scale` times as large on each side (at least 16 px), the
    same view: the intrinsics scaled with the pixel grid (pixel edges at integers)."""
    width = max(16, round(camera.width * scale))
    height = max(16, round(camera.height * scale))
    k = np.diag([width / camera.width, height / camera.height, 1.0]) @ camera.K
    return Camera(camera.position, camera.rotation, k, width, height, camera.frame)


class EarthRenderer:
    """The Earth from orbit: a global product, an optional regional patch and the atmosphere.

    `globe`: folder of `orbital_worlds.data.globe`; `patch`: folder of
    `orbital_worlds.data.patch` (or None); the rest by keyword only. `atmosphere`, `clouds`:
    dicts overriding the defaults of `Atmosphere` and of the volume clouds (`globe.Globe`);
    `camera_model`: the Sun in the camera's channels (`radiometry.CameraModel`); `shape`:
    "wgs84" (the ellipsoid, default) or "sphere" (of the equatorial radius).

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
    (default: 5120, ~22.5 deg, else smaller within the memory plan). `handover`: how a view
    that leaves the patch gets the next one. "prefetch" (default): assembled meanwhile, in a
    thread, while the current one is drawn (see `prefetch`); both are held then, and when the
    next is taken depends on how long its assembly took. "single": one patch at a time; the
    current one, its margin of blocks included, is drawn as long as it holds the view, then
    given up and the next assembled in the frame that needs it (a pause of the assembly's
    time, 1.7-2.0 s at 7168 px on an RTX 5080; `prefetch` does nothing). It holds about 3 GB
    less memory at its peak (6.7-7.0 GB against 9.5-9.9 measured at 7168 px) and its frames do
    not depend on timing.

    `cuda_graphs`: replay the render's loops as CUDA graphs (calls up to ~1 M rays: the
    per-frame cost of a 256 x 256 image 0.08 -> 0.04 s), holding ~1 GB of GPU memory; by
    default when the budget is at least `GRAPHS_MIN_GB`.

    `backend`: what computes `render` and `environment`. "torch" (default): PyTorch, on the
    CPU or a GPU, the validated reference. "warp": one NVIDIA Warp kernel per frame on a CUDA
    device (on the CPU, Warp's CPU backend: slow, for the tests; `orbital_worlds.fast`,
    `pip install -e ".[fast]"`), ~7-18 x faster, equal to
    "torch" up to rounding (relative p99 < 1e-3) with `jitter="exact"`; its first frame
    compiles the kernel (~15 s, then cached on disk). "auto": "warp" where it can run (Warp
    importable, a CUDA device, the renderer's settings supported), else "torch"; `backend`
    says which was taken. `jitter` (warp): the cloud march's sample offsets, "hash" (default:
    a hash of each sub-pixel, the same whatever the calls or rows) or "exact" (the torch
    backend's draws, for the same image up to rounding). `quality` (warp): "exact" (default,
    the reference's estimator) or "realtime" (approximations for 30 fps video, see
    `orbital_worlds.fast.FastRenderer`); it can be changed between frames. `realtime`: the
    settings of "realtime" (`orbital_worlds.fast.RealtimeOptions` or a dict of them).

    `reuse` (warp, hash jitter): "none" (default) or "world": the samples reused from frame to
    frame on a lattice anchored to the ground, one ray for two pixels and own rays at the
    Earth's edge and on the ground just uncovered (`orbital_worlds.fast.reuse`), for the whole
    frames at scale 1 without `sun` of `render(as_tensor=True)` and `render_behind`; it
    replaces their supersampling. `reanchor`: how its samples start afresh after a cut,
    "spread" (default: 2 of their 32 classes a frame, production's render meanwhile) or "whole"
    (the 32 in the frame that needs them)."""

    cameras, drawn = types.MappingProxyType({}), 0  # (see _set_backend)

    def __init__(self, globe, patch=None, *, device=None, atmosphere=None, clouds=None,
                 camera_model=None, memory_fraction=None, shape="wgs84", vram_gb=None,
                 texture_bits=None, globe_reduce=None, tiles=None, tiled_px=None,
                 cuda_graphs=None, backend="torch", jitter=None, quality="exact",
                 realtime=None, handover="prefetch", reuse="none",
                 reanchor="spread"):  # fmt: skip
        if handover not in ("prefetch", "single"):
            raise ValueError('handover: "prefetch" or "single"')
        _check_reuse(reuse, reanchor)
        self.handover = handover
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
                self.memory_limit = float(memory_fraction)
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
        self._set_backend(backend, jitter, quality, realtime)
        self._set_reuse(reuse, reanchor)

    def _set_backend(self, backend, jitter, quality, realtime=None):
        """The backend of render and environment (see the class)."""
        if backend not in ("auto", "torch", "warp"):
            raise ValueError('backend: "auto", "torch" or "warp"')
        self._fast = None
        self.cameras, self.drawn = {}, 0  # (for_camera's; the views drawn, theirs included)
        self.rings = {}  # (the reuse's given up, by size, for the next camera that needs one)
        self.turns = None  # (the step's images, for the cameras that see the same: fast.turn)
        self.round = (0, None, set())  # the reuse's step: (its number, its light, who drew)
        self._need = None  # (the box this view needed last, `drawn` then)
        self.patch_hooks = []  # called with each tiled patch assembled (in its thread)
        self.prefetch_lead_s = None  # see prefetch
        self._seen = []  # the last views rendered: (wall time, when, camera)
        self._auto_next = None  # the instant of the next look ahead
        if backend != "torch":
            reason = _warp_unavailable(self.device, backend)
            if reason is None:
                try:
                    from .fast import FastRenderer
                    from .fast.turn import Turns

                    self._fast = FastRenderer(self, jitter=jitter or "hash", quality=quality,
                                              realtime=realtime)  # fmt: skip
                    self.turns = Turns(self)
                except NotImplementedError as e:
                    reason = str(e)
            if reason is not None and backend == "warp":
                raise RuntimeError(f"the warp backend cannot run: {reason}")
        # the torch backend keeps the prefetch to its caller: its frames stay those of the
        # validated sequences (another prefetch can choose another patch box); none with a
        # single patch
        self.auto_prefetch = self._fast is not None and not self._single()
        if self._fast is None and backend == "auto" and (jitter, quality) != (None, "exact"):
            import warnings

            warnings.warn(f"backend auto: torch ({reason}), with its own jitter and the exact "
                          "quality", stacklevel=3)  # fmt: skip
            jitter, quality = None, "exact"
        if self._fast is None:
            if jitter not in (None, "exact"):
                raise ValueError('the torch backend draws its jitter per call: jitter="exact"')
            if quality != "exact":
                raise ValueError('quality "realtime" needs the warp backend')
        self.backend = "torch" if self._fast is None else "warp"

    def _set_reuse(self, reuse, reanchor):
        """The reuse of `render` and `render_behind` (see the class): `reuse`, None if "none"."""
        self.reuse = None
        if reuse == "none":
            return
        if self._fast is None:
            raise ValueError('reuse "world" needs the warp backend')
        if self._fast.jitter_mode != "hash":
            raise ValueError('reuse "world" needs the hash jitter')
        from .fast.reuse import WorldReuse

        self.reuse = WorldReuse(self, reanchor)

    @property
    def quality(self):
        """The warp backend's quality level ("exact" with the torch backend)."""
        return "exact" if self._fast is None else self._fast.quality

    @quality.setter
    def quality(self, value):
        if self._fast is None:
            if value != "exact":
                raise ValueError('quality "realtime" needs the warp backend')
            return
        root = self._root()
        for r in (root, *root.cameras.values()):  # (the scene's: every camera's)
            r._fast.quality = value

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
        # on the host (~0.5 ms, no synchronisation with the frames queued on the GPU)
        return needed_box(view.get("host", view), camera.K, camera.width, camera.height,
                          2.0 * self.globe_texel_m, self.tiled_deg, samples=96)  # fmt: skip

    def _tiled_box_for(self, need):
        """The box a patch is assembled for `need`: `tiled_deg` centred on it (a moving camera
        keeps it a while), in whole blocks; the patch holds a margin of blocks around it. A need
        nearly `tiled_deg` wide can straddle one block more than the box holds. With several
        cameras (`for_camera`), centred on the needs of all where the box holds them (else, on
        `need` and as many others as it holds)."""
        for other in self._others():
            both = hull(need, other)
            if self._covers(self._box_about(both), both):
                need = both
        return self._box_about(need)

    def _box_about(self, need, tight=False):
        """The box of `tiled_deg`, in whole blocks, centred on `need` (`tight`: no wider than
        `need` takes, with a block to move in)."""
        clat, clon = 0.5 * (need[0] + need[1]), 0.5 * (need[2] + need[3])
        d = self.tiled.block_deg
        n = m = max(1, round(self.tiled_deg / d))  # exactly n blocks a side: a known size
        if tight:
            n = min(n, math.ceil((need[1] - need[0]) / d) + 1)
            m = min(m, math.ceil((need[3] - need[2]) / d) + 1)
        r0 = min(max(0, round((90.0 - clat) / d - n / 2)), self.tiled.rows - n)
        c0 = round((clon + 180.0) / d - m / 2)
        return 90.0 - (r0 + n) * d, 90.0 - r0 * d, -180.0 + c0 * d, -180.0 + (c0 + m) * d

    def _assemble(self, box, background=False):
        """The patch of `box` with its margin of blocks (smoothings such as the cirrus veil's
        reach ~3 deg: they see real ground beyond what is drawn); `background`: a prefetch
        (tiled.patch_for)."""
        m = TILED_MARGIN_BLOCKS * self.tiled.block_deg
        patch = self.tiled.patch_for(max(-90.0, box[0] - m), min(90.0, box[1] + m),
                                     box[2] - m, box[3] + m, background)  # fmt: skip
        for hook in self.patch_hooks:  # what a backend derives from it, made with it
            hook(patch)
        return patch

    def _set_focus(self, need):
        """The patch's focus (patch_weight) on the ground the view needs; none without it."""
        if self.patch is None or getattr(self.patch, "focus", None) is None:
            return
        if need is None:
            values = (0.0, -1.0, 0.0, -1.0)  # an empty box: the global layer everywhere
        else:
            values = tuple(math.radians(x) for x in (need[0], need[1], need[2],
                                                     need[3] - need[2]))  # fmt: skip
        self.focus_rad = values  # its host copy (clouds.highest_top)
        self.patch.focus.copy_(torch.tensor(values, dtype=torch.float64), non_blocking=True)

    def _single(self):
        """Whether the patches are handed over one at a time (`handover`)."""
        return getattr(self, "handover", "prefetch") == "single"

    def _give_up_patch(self):
        """Let go of the current patch so that its memory goes back to the GPU: the
        renderer's reference, the warp backend's (its Patch and the last view's fill hold the
        patch's tensors) and the CUDA graphs' (they hold the tensors they were captured with);
        then what PyTorch's pool keeps of it returned."""
        self.patch = None
        self._release_views()
        drop_cuda_graphs()
        if self.device.type == "cuda":
            gc.collect()  # (a reference cycle through a closure would keep it)
            torch.cuda.synchronize(self.device)  # (the frames queued on it done)
            torch.cuda.empty_cache()

    def _release_views(self):
        """The warp backend's hold on the patch let go, in every camera's that draws it."""
        for r in self._drawing():
            r._own = (None, None)
            if getattr(r, "_fast", None) is not None:
                r._fast.release_patch()

    def _root(self):
        """The renderer whose cameras these are (itself, but for one of them)."""
        return self.__dict__.get("base", self)

    def for_camera(self, name):
        """One of several cameras of the scene drawn in turn with this renderer: an
        EarthRenderer with its own history (`cameras`), the same one for the same `name`."""
        root = self._root()
        view = root.cameras.get(name)
        if view is None:
            from .cameras import CameraRenderer

            view = root.cameras[name] = CameraRenderer(root, name)
        return view

    def drop_camera(self, name):
        """Let go of the camera `name` and its history; not (False) while others draw its
        patch."""
        root = self._root()
        view = root.cameras.get(name)
        if view is None or any(v is not view and v.holder is view for v in root.cameras.values()):
            return False
        view._hold(root)
        if getattr(root, "turns", None) is not None:
            root.turns.drop()
        del root.cameras[name], view
        for v in (root, *root.cameras.values()):
            if v.reuse is not None:
                v.reuse.lent = {}  # (their views of its samples)
        if not root.cameras:
            root.rings.clear()
        gc.collect()  # (the camera, its backend and its reuse name each other)
        if root.device.type == "cuda":
            torch.cuda.empty_cache()
        return True

    def _fits(self, wanted):
        """Whether the GPU has `wanted` bytes left, and GPU_SPARE for whoever shares it (within
        the renderer's `memory_limit`)."""
        if self.device.type != "cuda":
            return True
        free = torch.cuda.mem_get_info(self.device)[0]
        used = torch.cuda.memory_allocated(self.device)
        free += torch.cuda.memory_reserved(self.device) - used
        total = torch.cuda.get_device_properties(self.device).total_memory
        limit = getattr(self, "memory_limit", None) or 1.0
        return wanted < min(free - GPU_SPARE, limit * total - used)

    def _drawing(self, of=None):
        """The scene's cameras (`for_camera`) that draw this one's patch (or `of`'s), itself
        included."""
        root = self._root()
        mine = getattr(of or self, "holder", root)
        return [v for v in (root, *root.cameras.values()) if getattr(v, "holder", root) is mine]

    def _others(self, of=None):
        """The needs of the other cameras lately drawn with this one's patch (all, `of` it)."""
        root = self._root()
        since = root.drawn - RECENT_ROUNDS * (1 + len(root.cameras))
        return [v._need[0] for v in self._drawing(of)
                if (v is not self or of is not None) and v._need is not None
                and v._need[1] > since and v._need[0] is not None]  # fmt: skip

    def _choose_patch(self, need):
        """(A camera's: which patch it draws, see cameras.)"""

    def _held_box(self):
        """The ground the current patch holds: its box and its margin of blocks."""
        if self.patch is None or self.tiled_box is None:
            return None
        m = TILED_MARGIN_BLOCKS * self.tiled.block_deg
        b = self.tiled_box
        return max(-90.0, b[0] - m), min(90.0, b[1] + m), b[2] - m, b[3] + m

    def _tiled_patch(self, view, camera, wait=True):
        """Assemble the full-resolution patch the view needs when it is not the current one;
        a prefetched one (`prefetch`) that holds it is taken instead, at once. Without `wait`,
        while the current patch's margin still holds the view, a prefetch on its way is not
        waited for (the margin is drawn meanwhile: the same ground at full resolution) and one
        is started if none is. With a single patch (`handover`), the margin is drawn as long as
        it holds the view, whatever `wait`, and the next patch is then assembled at once."""
        if self._single():
            wait = False  # (nothing prefetched: the margin, then the assembly here)
        self._margin_swap = not wait  # (what the auto prefetch aims at)
        need = self._tiled_need(view, camera)
        root = self._root()
        root.drawn += 1
        self._need = (need, root.drawn)
        self._choose_patch(need)
        if need is None or self._covers(self.tiled_box, need):
            self._set_focus(need)
            return
        pending = self.tiled_pending
        ready = pending is not None and pending[1].done() and self._covers(pending[0], need)
        if not wait and not ready and self._covers(self._held_box(), need):
            self._set_focus(need)  # (the auto prefetch asks for the next patch)
            return
        if pending is not None and self._covers(pending[0], need):
            patch = self._handed_over(pending[1].result())  # assembled meanwhile (or now)
            drop_cuda_graphs()  # they hold the patch given up
            self.patch, self.tiled_box = patch, pending[0]
            self.tiled_pending = None
            self._release_views()  # (their Patch and fill: the patch given up, until now)
            if self.device.type == "cuda":
                # the patch given up back to the GPU, not kept in PyTorch's pool: an engine
                # beside the server fell into shared memory (its steps 10 x slower) for as
                # long as the pool held it
                del patch, pending
                torch.cuda.empty_cache()
            self._set_focus(need)
            return
        box = self._tiled_box_for(need)
        if self.patch is not None and box == self.tiled_box:
            # the need straddles more blocks than a patch holds: the best patch for it is the
            # current one (assembled again, every frame, it took ~1.7 s at 4096 px)
            self._set_focus(need)
            return
        self._give_up_patch()  # its memory back before the next one is assembled
        if pending is not None:  # (one prefetched for another view: dropped)
            self._handed_over(pending[1].result())
            self.tiled_pending = None
            del pending
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        for v in (root, *root.cameras.values()):  # (not beside another camera's: their memory)
            other = getattr(v, "tiled_pending", None)
            if other is not None:
                concurrent.futures.wait([other[1]])
        self.patch, self.tiled_box = self._assemble(box), box
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # the assembly's temporaries back (~3.5 GB at
            torch.cuda.empty_cache()  # 7168 px), not kept in PyTorch's pool
        self._set_focus(need)

    def prefetch(self, camera, when, sun=None):
        """Start assembling, in a thread, the tiled patch a later view (`camera` at `when`)
        will need, when the current patch does not hold it: `render` then takes it at once
        instead of stopping for seconds (call it a few frames ahead in a sequence). Takes the
        memory of a second patch while both are held. Without a tiled product, nothing.

        With a single patch (`handover`) it does nothing.

        `render` also prefetches by itself (`auto_prefetch`, on by default): from the motion
        of the last views it renders it foresees where the camera will be `prefetch_lead_s`
        of wall time ahead (at the rate the sequence's time advances; by default twice the
        last assembly's time, ~1.2-2.7 s), and starts the patch of the first instant whose
        need leaves the current patch. A camera that jumps is not extrapolated."""
        need = self._need_of(camera, when, sun)
        if need is not None:
            self._prefetch_box(need)

    def _need_of(self, camera, when, sun=None):
        """The box a view needs when the current patch does not hold it, else None: when it
        leaves the patch's box, or, for a renderer drawing the margin meanwhile (one that does
        not wait, see _tiled_patch), the ground the patch holds."""
        if self.tiled is None:
            return None
        need = self._tiled_need(self.view(camera, as_utc(when), sun, host=True), camera)
        drawn = self._held_box() if getattr(self, "_margin_swap", False) else self.tiled_box
        if need is None or self._covers(drawn, need):
            return None
        return need

    def _prefetch_box(self, need, later=()):
        if self._single():
            return
        box = self._tiled_box_ahead(need, later)
        if box == self.tiled_box:  # the best for it is the current one (see _tiled_patch)
            return
        if self.tiled_pending is not None:
            if self._covers(self.tiled_pending[0], need) or self.tiled_pending[0] == box:
                return  # already on its way
            if not self.tiled_pending[1].done():
                return  # one at a time: asked again later (not waited for here)
            self._handed_over(self.tiled_pending[1].result())  # done, not taken: dropped
            self.tiled_pending = None
        root = self._root()
        for v in (root, *root.cameras.values()):  # (nor beside another camera's)
            other = getattr(v, "tiled_pending", None)
            if v is not self and other is not None and not other[1].done():
                return
        if self.tiled_worker is None:
            from concurrent.futures import ThreadPoolExecutor

            self.tiled_worker = ThreadPoolExecutor(1)
        stream = None
        if self.device.type == "cuda":
            # its own stream: the frames rendered meanwhile do not queue behind its kernels;
            # of high priority, its many small kernels go before a frame's long ones (a frame
            # is late by them, not the frame that needs the patch)
            if getattr(self, "_tiled_stream", None) is None:
                self._tiled_stream = torch.cuda.Stream(self.device, priority=-1)
            stream = self._tiled_stream
            stream.wait_stream(torch.cuda.current_stream(self.device))

        def assemble():
            t0 = time.perf_counter()
            with GPU_THREADS_LOCK, contextlib.ExitStack() as stack:  # (not during a capture)
                if stream is not None:
                    stack.enter_context(torch.cuda.stream(stream))
                    stack.enter_context(paced(stream))
                patch = self._assemble(box, background=True)
                done = None
                if stream is not None:
                    done = torch.cuda.Event()
                    done.record(stream)
            self.assembly_s = time.perf_counter() - t0
            return patch, done

        self.tiled_pending = (box, self.tiled_worker.submit(assemble))

    def _tiled_box_ahead(self, need, later=()):
        """The box for `need` (`_tiled_box_for`) or, given the needs of later views in order
        (`later`), the box of whole blocks holding `need` that holds the most of them in a
        row (the patch lasts longest; centred on `need` if no other holds more)."""
        best = self._tiled_box_for(need)
        if not later:
            return best

        def run(box):
            k = 0
            while k < len(later) and self._covers(box, later[k]):
                k += 1
            return k

        others = self._others()

        def worth(box):  # (the other cameras' ground first, then how long it lasts)
            return sum(self._covers(box, o) for o in others), run(box)

        best_run = worth(best)
        d = self.tiled.block_deg
        for dr in (-2, -1, 0, 1, 2):
            for dc in (-2, -1, 0, 1, 2):
                box = (best[0] + dr * d, best[1] + dr * d, best[2] + dc * d, best[3] + dc * d)
                if box[0] < -90.0 or box[1] > 90.0 or not self._covers(box, need):
                    continue
                k = worth(box)
                if k > best_run:
                    best, best_run = box, k
        return best

    def _handed_over(self, result):
        """A patch assembled on the prefetch's stream, usable on the current one: the current
        stream waits for its kernels, and its memory is not reused before the current
        stream's work on it is done."""
        patch, done = result
        if done is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(done)

            def mark(x):
                if isinstance(x, torch.Tensor):
                    if x.is_cuda:
                        x.record_stream(current)
                elif isinstance(x, (tuple, list)):
                    for y in x:
                        mark(y)

            mark(tuple(patch))
        return patch

    def _auto_prefetch(self, camera, when, sun, enabled=None):
        """The prefetch of `render` (see `prefetch`): every quarter of the lead, the view the
        camera's motion leads to; if its need leaves the current patch, the first instant it
        does (bisected) is prefetched, in the box that holds the needs after it longest.
        `enabled`: instead of `auto_prefetch`."""
        if self.tiled is None or not (self.auto_prefetch if enabled is None else enabled) or (
                self._single()):  # fmt: skip
            return
        now = time.perf_counter()
        seen = self._seen
        seen.append((now, when, camera))
        del seen[:-2]
        if len(seen) < 2:
            return
        (w1, t1, c1), (w2, t2, c2) = seen
        dt = (t2 - t1).total_seconds()
        if not 0.0 < dt <= AUTO_PREFETCH_MAX_DT or not now - w1 > 0.0 or (
                c1.width, c1.height) != (c2.width, c2.height):  # fmt: skip
            self._auto_next = None
            return
        rate = dt / max(w2 - w1, 1e-3)  # sequence seconds per wall second
        lead_s = self.prefetch_lead_s or 2.0 * getattr(self, "assembly_s", 2.0)
        horizon = min(rate * lead_s, AUTO_PREFETCH_MAX_S)
        if getattr(self, "_auto_next", None) is not None and t2 < self._auto_next:
            return
        if self.tiled_pending is not None and not self.tiled_pending[1].done():
            # one patch assembled at a time: nothing to start; looked at again once it is
            # (its views, ~20 needs, would take the frame's thread from the assembly's)
            return
        self._auto_next = t2 + timedelta(seconds=horizon / 4)
        p1, r1 = c1.in_ecef(t1)
        p2, r2 = c2.in_ecef(t2)

        def ahead(s):
            k = s / dt
            cam = Camera(_turned(p1, p2, k), _rotated(r1, r2, k) @ r2, c2.K, c2.width,
                         c2.height)  # fmt: skip
            return cam, t2 + timedelta(seconds=s)

        need = self._need_of(*ahead(horizon), sun)  # (where the renderer will swap patches)
        pending = self.tiled_pending
        if need is None or (pending is not None and self._covers(pending[0], need)):
            return
        lo, hi = 0.0, horizon  # the first instant whose need leaves it, to ~1/16
        for _ in range(4):
            mid = 0.5 * (lo + hi)
            n = self._need_of(*ahead(mid), sun)
            if n is None:
                lo = mid
            else:
                hi, need = mid, n
        later = []  # the needs after it, every eighth of the lead over one and a half
        for k in range(1, 13):
            cam, t = ahead(hi + k * horizon / 8)
            n = self._tiled_need(self.view(cam, as_utc(t), sun, host=True), cam)
            if n is None:
                break
            later.append(n)
        self._prefetch_box(need, later)

    @classmethod
    def from_parts(cls, globe, patch, atmosphere, camera_model=None, shape="wgs84",
                   backend="torch", jitter=None, quality="exact", realtime=None,
                   handover="prefetch", reuse="none", reanchor="spread"):  # fmt: skip
        """A renderer of already loaded parts (`globe.Globe`, `patch.Patch` or None,
        `atmosphere.Atmosphere`)."""
        if handover not in ("prefetch", "single"):
            raise ValueError('handover: "prefetch" or "single"')
        _check_reuse(reuse, reanchor)
        self = cls.__new__(cls)
        self.handover = handover
        self.shape, self.stretch = shape, _stretch(shape)
        self.device = atmosphere.device
        self.memory_plan, self.chunk = None, 2_000_000
        self.camera_model = camera_model or CameraModel()
        self.atmosphere, self.globe, self.patch = atmosphere, globe, patch
        self.tiled = None
        self._set_backend(backend, jitter, quality, realtime)
        self._set_reuse(reuse, reanchor)
        return self

    # --- geometry ------------------------------------------------------------------------------

    def view(self, camera, when, sun=None, host=False):
        """The view dict of `clouds.radiance` (ECEF; float64 tensors) for `camera` at `when`;
        `sun`: an ECEF direction overriding the ephemeris; `host`: its tensors on the host
        alone (nothing sent to the GPU), for the frame's small geometric tests."""
        position, rotation = camera.in_ecef(when)
        sun = sun_direction(when, "ecef") if sun is None else np.asarray(sun, np.float64)
        # into the rendering space: z stretched by a / b, where the ellipsoid is the sphere of
        # radius a (positions, the camera's axes and the Sun's direction, renormalised)
        s = np.diag([1.0, 1.0, self.stretch])
        position, rotation, sun = s @ position, s @ rotation, s @ sun
        sun = sun / np.linalg.norm(sun)
        dev = torch.device("cpu") if host else self.device
        out = {"frame_from_optical": tensor(rotation, dev), "origin": tensor(position, dev),
               "sun": tensor(sun, dev), "turn": tensor(np.eye(3), dev)}  # fmt: skip
        if dev.type != "cpu":  # the same on the host: the frame's small geometric tests there
            # (tiled need, Sun cosine, Moon) do not wait for the GPU's queue to drain
            out["host"] = {"frame_from_optical": tensor(rotation, "cpu"),
                           "origin": tensor(position, "cpu"), "sun": tensor(sun, "cpu"),
                           "turn": tensor(np.eye(3), "cpu")}  # fmt: skip
        return out

    def sun_cosine(self, camera, when, sun=None):
        """Cosine of the Sun's zenith angle at the ground point under the image centre (or the
        lowest image row that sees the ground; 1 without ground: the target alone)."""
        view = self.view(camera, when, sun)
        view = view.get("host", view)  # on the host: no synchronisation with the GPU
        from ._core import pixel_rays

        dev = view["origin"].device
        k = tensor(camera.K, dev)
        for frac in (0.5, 0.75, 0.9, 1.0, 0.25, 0.0):
            u = torch.tensor([camera.width / 2], dtype=torch.float64, device=dev)
            v = torch.tensor([max(camera.height * frac - 0.5, 0.5)], dtype=torch.float64,
                             device=dev)  # fmt: skip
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
        view = view.get("host", view)  # on the host: no synchronisation with the GPU
        dev = view["origin"].device
        moon, _ = moon_position(when)
        moon = np.diag([1.0, 1.0, self.stretch]) @ moon
        moon = tensor(moon / np.linalg.norm(moon), dev)
        vv, uu = np.mgrid[0 : camera.height : step, 0 : camera.width : step]
        u = torch.as_tensor(uu.ravel() + 0.5, dtype=torch.float64, device=dev)
        v = torch.as_tensor(vv.ravel() + 0.5, dtype=torch.float64, device=dev)
        rays = pixel_rays(view["frame_from_optical"], tensor(camera.K, dev), u, v)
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
        1080p camera whose pixels see ~150 m keeps nearly all of them at 0.5. With several cameras
        (`for_camera`), one that sees what another drew for the same instant is drawn from that
        image (fast.turn)."""
        turns = getattr(self, "turns", None)
        if turns is None or not turns.serves() or not (
                as_tensor and rows is None and chunk is None and scale == 1.0 and sun is None):
            return self._render(camera, when, supersample, rows, chunk, sun, night, as_tensor,
                                scale)  # fmt: skip
        turns.begin(self, when, night)
        made = turns.take(self, camera, when, supersample, night)
        if made is not None:
            return made[0]
        out = self._render(camera, when, supersample, night=night, as_tensor=True)
        turns.keep(self, camera, when, supersample, out)
        return out

    def _render(self, camera, when, supersample=1, rows=None, chunk=None, sun=None,
                night=True, as_tensor=False, scale=1.0):  # fmt: skip
        """`render`, with this camera's own rays."""
        if (getattr(self, "reuse", None) is not None and as_tensor and rows is None
                and scale == 1.0 and sun is None):  # fmt: skip
            made = self.reuse.frame(camera, when, chunk, night)
            if made is not None:
                return made[0]
        if self._fast is not None:
            return self._fast.render(camera, when, supersample, rows, chunk, sun, night,
                                     as_tensor, scale)  # fmt: skip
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
        k = tensor(camera.K, self.device).clone()  # (on the CPU it shares the camera's memory)
        k[0, :] *= ss
        k[1, :] *= ss
        first, last = (0, camera.height) if rows is None else rows
        width = camera.width * ss
        sub_rows = np.arange(first * ss, last * ss)
        cols = torch.arange(width, dtype=torch.float64, device=self.device) + 0.5
        out = torch.empty((len(sub_rows), width, 3), dtype=torch.float32, device=self.device)
        step = max(1, (chunk or self.chunk) // width)
        if self.tiled is not None:
            self._auto_prefetch(camera, when, sun)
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

    def render_behind(self, camera, when, hidden, supersample=1, scale=1.0, sun=None,
                      night=True):  # fmt: skip
        """`render` (a tensor) without the pixels `hidden` marks ((H, W) bool or uint8 on the
        device: what a target in front hid in the frame before; 0 there for now), and
        fill(need): renders the pixels of them `need` marks ((H, W), on the device: those the
        target leaves seen after all) into it, as `render` would have to the bit; it returns
        False, having done nothing, once the renderer has rendered another view (render again
        then). The fill is None when nothing was left out (the warp backend at scale 1 leaves
        pixels out; the others render everything)."""
        turns = getattr(self, "turns", None)
        if turns is None or not turns.serves() or scale != 1.0 or sun is not None:
            return self._render_behind(camera, when, hidden, supersample, scale, sun, night)
        if hidden is not None and tuple(hidden.shape) != (camera.height, camera.width):
            raise ValueError(f"hidden {tuple(hidden.shape)} is not the camera's "
                             f"{(camera.height, camera.width)}")  # fmt: skip
        turns.begin(self, when, night)
        made = turns.take(self, camera, when, supersample, night, hidden)
        if made is not None:
            return made
        if turns.lends(self):  # (what its vehicle hides, others see)
            out, later = self._render(camera, when, supersample, night=night, as_tensor=True), None
        else:
            out, later = self._render_behind(camera, when, hidden, supersample, night=night)
        turns.keep(self, camera, when, supersample, out, None if later is None else hidden)
        return out, later

    def _render_behind(self, camera, when, hidden, supersample=1, scale=1.0, sun=None,
                       night=True):  # fmt: skip
        """`render_behind`, with this camera's own rays."""
        if (getattr(self, "reuse", None) is not None and hidden is not None and scale == 1.0
                and sun is None):  # fmt: skip
            if tuple(hidden.shape) != (camera.height, camera.width):
                raise ValueError(f"hidden {tuple(hidden.shape)} is not the camera's "
                                 f"{(camera.height, camera.width)}")  # fmt: skip
            made = self.reuse.frame(camera, when, None, night, hidden)
            if made is not None:
                return made
        if self._fast is not None:
            return self._fast.render_behind(camera, when, hidden, supersample, scale, sun, night)
        return self._render(camera, when, supersample, sun=sun, night=night, as_tensor=True,
                            scale=scale), None  # fmt: skip

    def _passes(self, camera, when, view, night, moon, sun_disc):
        """The lighting passes: (view, k_rgb, solar disc, lights, airglow) lit by the Sun with
        the night side's emissions if `night`, plus one lit by the Moon if `moon`."""
        lights, airglow = self._night() if night else (None, None)
        k_sun = sun_k(self.camera_model.k, when)  # the Sun on the date (the units: at 1 AU)
        passes = [(view, k_sun, sun_disc, lights, airglow)]
        if moon:
            # moonlight: the same Earth lit by the Moon, its irradiance relative to the Sun's
            direction, _ = moon_position(when)
            ratio = moonlight(when)
            k_moon = tuple(k * ratio * c for k, c in zip(k_sun, MOON_COLOUR,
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
        if self._fast is not None:
            return self._fast.environment(position, when, axes, width, frame, sun, chunk, night)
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

    def sequence_white(self, radiance, camera, when, alpha=None, sun=None, **settings):
        """The white of one frame of a sequence exposed live (look.sequence_white, `settings`
        its keywords), or None with nothing to meter on: metered on a grid of every
        `stride`-th pixel (about 480 x 270 of them at most), split into the ground (the
        pixels whose ray meets the Earth, the target's, `alpha` > 0.5, left out) with its
        mean Sun cosine, the air beyond it (the rays through the atmosphere, below its top,
        that miss the Earth: the limb's glow) and the target."""
        return self.sequence_white_later(radiance, camera, when, alpha, sun, **settings)()

    def sequence_white_later(self, radiance, camera, when, alpha=None, sun=None, **settings):
        """`sequence_white` in two halves: its work on the device launched here, without waiting
        for it, and the function returned, which waits for it and gives the white (in any
        thread; `radiance` may be let go or changed in between)."""
        rgb = torch.as_tensor(radiance)
        h, w = int(camera.height), int(camera.width)
        stride = max(1, min(h // 270, w // 480))
        # (N, 3): each pixel's luminance, kind (1 ground, 2 air alone, 4 target) and Sun's cosine
        if self._fast is not None:
            from .fast.look import meter_samples

            view = self.view(camera, when, sun, host=True)
            origin, rotation, to_sun = (view[k].numpy() for k in ("origin", "frame_from_optical",
                                                                  "sun"))  # fmt: skip
            rays = rotation @ np.linalg.inv(np.asarray(camera.K, np.float64))
            samples = meter_samples(rgb, alpha, stride, look.LUMA, origin, rays, to_sun,
                                    EARTH_RADIUS, EARTH_RADIUS + self.atmosphere.top)  # fmt: skip
        else:
            samples = self._meter_samples(rgb, camera, when, alpha, sun, stride)
        done = None
        if samples.is_cuda:
            host = torch.empty(samples.shape, dtype=samples.dtype, pin_memory=True)
            host.copy_(samples, non_blocking=True)
            samples, done = host, torch.cuda.Event()
            done.record()

        def finish():
            if done is not None:
                done.synchronize()
            # (NumPy: Torch's CPU operations would wake a thread per core, and keep it spinning)
            luminance, kind, cosine = samples.numpy().T
            ground, air, target = (luminance[kind == k] for k in (1, 2, 4))
            lit = float(cosine.sum(dtype=np.float64))
            return look.sequence_white(ground, lit / len(ground) if len(ground) else 0.0, target,
                                       self.camera_model.k_luminance, air, **settings)  # fmt: skip

        return finish

    def _meter_samples(self, rgb, camera, when, alpha, sun, stride):
        """fast.look.meter_samples in PyTorch: the metering without the warp backend."""
        from ._core import pixel_rays

        dev = rgb.device
        ys = torch.arange(stride // 2, int(camera.height), stride, device=dev)
        xs = torch.arange(stride // 2, int(camera.width), stride, device=dev)
        # (the small host values go up without waiting: a blocking copy waits for the queue)
        up = lambda t: torch.as_tensor(t).to(dev, non_blocking=True)  # noqa: E731
        luminance = rgb[ys][:, xs].reshape(-1, 3).float() @ up(look.LUMA)
        target = torch.zeros(luminance.shape, dtype=torch.bool, device=dev)
        if alpha is not None:
            target = torch.as_tensor(alpha, device=dev)[ys][:, xs].reshape(-1) > 0.5
        view = self.view(camera, when, sun)
        v, u = torch.meshgrid(ys.double() + 0.5, xs.double() + 0.5, indexing="ij")
        origin = up(view["origin"])
        rays = pixel_rays(up(view["frame_from_optical"]), up(tensor(camera.K, "cpu")),
                          u.reshape(-1), v.reshape(-1))  # fmt: skip
        hit, d = ray_sphere(origin, rays)
        ground = hit & ~target
        air, _ = ray_sphere(origin, rays, EARTH_RADIUS + self.atmosphere.top)
        air = air & ~hit & ~target
        p = origin + d[:, None] * rays
        cosine = ((p / torch.linalg.norm(p, dim=1, keepdim=True)) @ up(view["sun"]))
        cosine = torch.where(ground, cosine.clamp(min=0), 0.0).float()
        return torch.stack([luminance, ground.float() + 2 * air + 4 * target, cosine], 1)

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


def sun_k(k_rgb, when):
    """The camera model's units `k_rgb` (a white Lambertian panel square to the Sun at 1 AU)
    scaled to the Sun's irradiance on the date."""
    f = sun_irradiance(when)
    return tuple(float(k) * f for k in k_rgb)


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
