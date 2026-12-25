"""The tiled product (`data.tiles`) in the renderer: the full-resolution blocks around a view,
assembled into a patch (`patch.Patch`) on the fly.

`TiledLayer.patch_for(box)` reads the blocks covering a box of latitude and longitude (from a
cache of decoded blocks in host memory), moves their clouds by the wind field the product
carries (advection.npz: each texel at the product's instant reads its source where the
satellite saw it, sampled on the GPU; the clear surface and the relief stay), and builds the
patch exactly as a patch folder would be (`patch.patch_from_arrays`).

`needed_box(...)` finds what a camera needs: the ground its pixels see with a footprint finer
than the global layer's texel (where the global layer would blur), as a box of whole blocks
centred on it and at most `max_px` texels on a side (the patch's memory: ~34 bytes a texel);
`EarthRenderer` builds a new patch only when the needed part leaves the current one.
"""

import functools
import json
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._core import pace, srgb_decode_table
from .constants import EARTH_RADIUS
from .patch import patch_from_arrays

VEIL_RING_BLOCKS = 2  # blocks around a patch whose cirrus orients its veil (_veil_wide)
# the threads reading blocks for a patch assembled in the background (`patch_for(background=
# True)`, a prefetch), in a pool of their own. Each takes the interpreter's lock back after each
# member it inflates, and the frames' thread waits as often (a few ms more a frame while a patch
# is assembled), but too few and a fast sequence outruns its prefetch. A 1080p orbit video at
# 3 s a frame (a patch every ~60 frames, RTX 5080), in frames/s with 4 / 8 / 16 readers: from a
# local disk on Windows 54.5 / 57 / 55, on Linux 53-55 / 56.5 / 51-54; from WSL's files on
# Windows (\\wsl.localhost, each read a round trip to the VM), with its page cache emptied,
# 35-39 / 48-49 / 53. A product read over a network path (`_remote`) gets the remote count.
BACKGROUND_READERS = 8
BACKGROUND_READERS_REMOTE = 16


def _remote(folder):
    """Whether `folder` is a network path (\\\\server\\share, as \\\\wsl.localhost\\... is on
    Windows): its reads wait on round trips more than on the interpreter's lock."""
    s = str(folder)
    return s.startswith(("\\\\", "//"))


def load_npz(path, names=None):
    """The arrays of an .npz file as np.load gives them, in its order (or those of `names` it
    holds, in that order), each member read and inflated in one call: the file read, zlib and
    the copy release the interpreter's lock for the whole member, where np.load takes it back
    every 256 kB (8 block readers then held the frames' thread ~45 ms a frame while a patch was
    assembled). Members it does not read (another compression, encrypted, an object or empty
    array, a format above 2.0, a file not .npy) come from np.load."""
    import io
    import struct
    import zipfile
    import zlib

    out, rest = {}, []
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for info in z.infolist():
            name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            if names is not None and name not in names:
                continue
            if (not info.filename.endswith(".npy") or info.flag_bits & 1
                    or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                out[name] = None
                rest.append(name)
                continue
            f.seek(info.header_offset)
            local = f.read(30)
            if local[:4] != b"PK\x03\x04":
                raise zipfile.BadZipFile(f"{path}: no local header for {info.filename}")
            n_name, n_extra = struct.unpack("<HH", local[26:30])
            f.seek(info.header_offset + 30 + n_name + n_extra)
            data = f.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15, max(info.file_size, 1))
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                raise zipfile.BadZipFile(f"{path}: bad size or CRC-32 of {info.filename}")
            head = io.BytesIO(data[:65536])
            version = np.lib.format.read_magic(head)
            read_header = {(1, 0): np.lib.format.read_array_header_1_0,
                           (2, 0): np.lib.format.read_array_header_2_0}.get(version)  # fmt: skip
            shape, fortran, dtype = read_header(head) if read_header else (None, None, None)
            if read_header is None or dtype.hasobject or math.prod(shape) == 0:
                out[name] = None
                rest.append(name)
                continue
            flat = np.frombuffer(data, dtype=dtype, count=math.prod(shape), offset=head.tell())
            array = np.empty(shape[::-1] if fortran else shape, dtype=dtype)
            np.copyto(array.reshape(-1), flat)  # (a view: the new array is C-contiguous)
            out[name] = array.transpose() if fortran else array
    if rest:
        with np.load(path) as z:
            out.update({name: z[name] for name in rest})
    return out if names is None else {k: out[k] for k in names if k in out}


class TiledLayer:
    """The tiled product in `folder`, for the atmosphere `atm` and the clouds' asymmetry `g`."""

    def __init__(self, folder, atm, g, texture_dtype=torch.float16, cache_blocks=96):
        self.folder = Path(folder).expanduser()
        self.index = json.loads((self.folder / "index.json").read_text(encoding="utf-8"))
        self.atm, self.g, self.texture_dtype = atm, g, texture_dtype
        self.deg = float(self.index["deg_per_px"])
        self.block_deg = float(self.index["block_deg"])
        self.block_px = int(self.index["block_px"])
        self.rows, self.cols = int(self.index["rows"]), int(self.index["cols"])
        self.field = None
        if (self.folder / "advection.npz").exists():
            f = np.load(self.folder / "advection.npz")
            self.field = {k: f[k] for k in ("lat", "lon", "src_lat", "src_lon")}
        self.cache = OrderedDict()
        self.cache_blocks = self.room = int(cache_blocks)  # (room: at least the last patch's)
        self.veil_cache = OrderedDict()  # (row, col) -> the block's coarse veil sheet (host)
        self.veil_cache_blocks = 4096  # 64 kB each: the whole product's would fit
        self.lock = threading.Lock()
        self.globe_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(8)  # zlib and NumPy release the interpreter's lock
        self.background_pool = None  # background_readers threads, made when first used
        self.background_readers = (BACKGROUND_READERS_REMOTE if _remote(self.folder)
                                   else BACKGROUND_READERS)  # fmt: skip
        # the patches' fading into the global layer (_core.patch_weight), set by the renderer:
        # the global layer's texel (m) and the width of the fade around the focus (deg)
        self.fade_m = None
        self.feather_deg = 1.5

    # --- blocks -----------------------------------------------------------------------------

    def _read(self, key):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        row, col = key
        path = self.folder / f"b{row:03d}_{col:03d}.npz"
        # (not built, a partial product: the global layer's, resampled)
        arrays = load_npz(path) if path.exists() else self._from_globe(row, col)
        with self.lock:
            self.cache[key] = arrays
            while len(self.cache) > self.room:
                self.cache.popitem(last=False)
        return arrays

    def _blocks(self, keys, background):
        """The blocks `keys`, read by the pool's threads. The cache holds them all until the next
        patch, even past `cache_blocks`, and those it has are the last it gives up: the next
        patch, that shares over half of its blocks with this one, reads only the others (with
        room for fewer, a new block pushed out one that the same patch had still to ask for)."""
        with self.lock:
            self.room = max(self.cache_blocks, len(set(keys)))
            for key in keys:
                if key in self.cache:
                    self.cache.move_to_end(key)
            while len(self.cache) > self.room:
                self.cache.popitem(last=False)
        return dict(zip(keys, self._readers(background).map(self._read, keys), strict=True))

    def _globe_maps(self):
        """The global layer's images and cloud maps (host memory, read once)."""
        with self.globe_lock:
            if getattr(self, "_globe", None) is None:
                import cv2

                g = self.folder / Path(self.index["globe"]).expanduser()  # relative: to the tiles
                maps = {"own": cv2.imread(str(g / "own.png"))[..., ::-1],
                        "surface": cv2.imread(str(g / "surface.png"))[..., ::-1]}  # fmt: skip
                if (g / "fractions.png").exists():  # open water and ice (x 255)
                    maps["fractions"] = np.ascontiguousarray(
                        cv2.imread(str(g / "fractions.png"))[..., ::-1][..., :2])
                for name in ("tops", "thick"):
                    if (g / f"{name}.npy").exists():
                        maps[name] = np.load(g / f"{name}.npy").astype(np.float32)
                self._globe = maps
        return self._globe

    def _from_globe(self, row, col):
        """A block of the global layer resampled to the block's grid: no relief, no cirrus
        veil, no cloud texture (the product's maps at their neutral values)."""
        import cv2

        g = self._globe_maps()
        px, d = self.block_px, self.block_deg
        out = {}
        for name, image in g.items():
            h, w = image.shape[:2]
            ys = (row * d + (np.arange(px) + 0.5) * d / px) / 180.0 * h - 0.5
            xs = (col * d + (np.arange(px) + 0.5) * d / px) / 360.0 * w - 0.5
            mx, my = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
            out[name] = cv2.remap(np.ascontiguousarray(image), mx, my, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_WRAP)  # fmt: skip
        out["tops"] = out.get("tops", np.full((px, px), 2000.0)).astype(np.float16)
        out["thick"] = out.get("thick", np.full((px, px), 1000.0)).astype(np.float16)
        for name in ("terrain", "veil_tau", "veil_halo_tau", "cot"):
            out[name] = np.zeros((px, px), np.float16)
        out["cirrus"] = np.zeros((px, px), bool)
        return out

    def assemble(self, r0, r1, c0, c1, background=False):
        """The maps of block rows r0..r1 and columns c0..c1 (inclusive, columns wrapping)
        joined into one image each."""
        keys = [(r, c % self.cols) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        blocks = self._blocks(keys, background)
        names = set.intersection(*(set(b) for b in blocks.values()))
        out = {}
        for name in names:
            rows = [np.concatenate([blocks[(r, c % self.cols)][name]
                                    for c in range(c0, c1 + 1)], axis=1)
                    for r in range(r0, r1 + 1)]  # fmt: skip
            out[name] = np.concatenate(rows, axis=0)
        return out

    def _readers(self, background):
        """The pool of threads that read blocks (see BACKGROUND_READERS)."""
        if not background:
            return self.pool
        if self.background_pool is None:
            self.background_pool = ThreadPoolExecutor(self.background_readers)
        return self.background_pool

    def blocks_on(self, r0, r1, c0, c1, device, background=False):
        """The blocks of rows r0..r1 and columns c0..c1 (as `assemble`), read now, as a map
        whose maps are joined on `device` when asked for, one at a time (`_Joined`)."""
        keys = [(r, c % self.cols) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        blocks = self._blocks(keys, background)
        names = set.intersection(*(set(b) for b in blocks.values()))
        grid = [[blocks[(r, c % self.cols)] for c in range(c0, c1 + 1)] for r in range(r0, r1 + 1)]
        return _Joined(grid, names, self.block_px, device)

    def _veil_read(self, key):
        """("coarse", the block's cached coarse cirrus sheet) or ("arrays", the maps it is made
        of) (read in the pool's threads: no GPU work there, it would run on their stream)."""
        with self.lock:
            if key in self.veil_cache:
                self.veil_cache.move_to_end(key)
                return "coarse", self.veil_cache[key]
            arrays = self.cache.get(key)
        if arrays is None:  # only the maps it needs (not the block cache's whole block)
            path = self.folder / f"b{key[0]:03d}_{key[1]:03d}.npz"
            if path.exists():
                arrays = load_npz(path, ("own", "cirrus", "veil_tau", "veil_halo_tau"))
            else:
                arrays = self._from_globe(*key)
        return "arrays", arrays

    def _veil_coarse(self, keys, background=False):
        """The blocks' cirrus sheets at 1/VEIL_Q resolution (patch.veil_block_coarse), cached;
        None for a block without cirrus maps."""
        from .patch import veil_block_coarse

        out = {}
        read = self._readers(background).map(self._veil_read, keys)
        for key, (kind, value) in zip(keys, read, strict=True):
            if kind == "arrays":
                value = veil_block_coarse(self.atm, value, self.atm.device)
                with self.lock:
                    self.veil_cache[key] = value
                    while len(self.veil_cache) > self.veil_cache_blocks:
                        self.veil_cache.popitem(last=False)
            out[key] = value
        return out

    def _veil_wide(self, r0, r1, c0, c1, device, background=False):
        """The cirrus sheet at 1/VEIL_Q resolution over the blocks r0..r1, c0..c1 grown by
        VEIL_RING_BLOCKS (its streaks' orientation reaches ~1800 texels, beyond the patch's
        margin), moved by the wind like the patch's maps: (map, (row, col) of the patch's first
        coarse texel in it), or None without cirrus maps. A function of the place only: two
        patches over the same ground get the same orientation."""
        from .patch import VEIL_Q

        ring = VEIL_RING_BLOCKS
        wr0, wr1 = max(0, r0 - ring), min(self.rows - 1, r1 + ring)
        wc0, wc1 = c0 - ring, c1 + ring
        b = self.block_px // VEIL_Q  # coarse texels a block
        step = self.deg * VEIL_Q  # deg a coarse texel
        lat_max, lon_min = 90.0 - wr0 * self.block_deg, -180.0 + wc0 * self.block_deg
        if self.field is None:
            sr0, sr1, sc0, sc1 = wr0, wr1, wc0, wc1
        else:  # the sources: grown by the largest move (as patch_for)
            lat = np.linspace(lat_max, 90.0 - (wr1 + 1) * self.block_deg, 64)
            lon = np.linspace(lon_min, -180.0 + (wc1 + 1) * self.block_deg, 64)
            dlat, dlon = self._offsets(lat, lon, device)
            gr = math.ceil((float(dlat.abs().max()) + step) / self.block_deg)
            gc = math.ceil((float(dlon.abs().max()) + step) / self.block_deg)
            sr0, sr1, sc0, sc1 = max(0, wr0 - gr), min(self.rows - 1, wr1 + gr), wc0 - gc, wc1 + gc
        keys = [(r, c % self.cols) for r in range(sr0, sr1 + 1) for c in range(sc0, sc1 + 1)]
        coarse = self._veil_coarse(keys, background)
        if any(v is None for v in coarse.values()):
            return None
        source = np.concatenate([np.concatenate([coarse[(r, c % self.cols)]
                                                 for c in range(sc0, sc1 + 1)], axis=1)
                                 for r in range(sr0, sr1 + 1)], axis=0)  # fmt: skip
        source = torch.as_tensor(source, device=device)
        if self.field is not None:
            rows = (wr0 - sr0) * b + np.arange((wr1 + 1 - wr0) * b) + 0.5
            cols = (wc0 - sc0) * b + np.arange((wc1 + 1 - wc0) * b) + 0.5
            s_lat, s_lon = 90.0 - sr0 * self.block_deg, -180.0 + sc0 * self.block_deg
            dlat, dlon = self._offsets(s_lat - rows * step, s_lon + cols * step, device)
            h, w = source.shape
            src_r = torch.as_tensor(rows, dtype=torch.float32, device=device)[:, None] - dlat / step
            src_c = torch.as_tensor(cols, dtype=torch.float32, device=device)[None, :] + dlon / step
            grid = torch.stack([(src_c / w) * 2 - 1, (src_r / h) * 2 - 1], dim=-1)[None]
            source = F.grid_sample(source[None, None], grid, mode="bilinear",
                                   align_corners=False, padding_mode="border")[0, 0]  # fmt: skip
        return source, ((r0 - wr0) * b, (c0 - wc0) * b)

    # --- the wind's displacement ---------------------------------------------------------------

    def _offsets(self, lat, lon, device):
        """The field's (source - here) in degrees at latitudes (H,) and longitudes (W,) of a
        grid: (H, W) each, bilinear in the field's grid (longitude periodic)."""
        f = self.field
        grid_lat, grid_lon = f["lat"], f["lon"]
        n_lon = len(grid_lon)
        field = self._field_on(str(device))
        step_lon = 360.0 / n_lon
        i = (float(grid_lat[0]) - np.asarray(lat)) / (float(grid_lat[0]) - float(grid_lat[-1]))
        j = ((np.asarray(lon) - float(grid_lon[0])) % 360.0) / step_lon  # in [0, n_lon)
        gy = torch.as_tensor(2 * i - 1, dtype=torch.float32, device=device)
        gx = torch.as_tensor(2 * j / n_lon - 1, dtype=torch.float32, device=device)
        grid = torch.stack(torch.broadcast_tensors(gx[None, :], gy[:, None]), dim=-1)[None]
        out = F.grid_sample(field, grid, mode="bilinear", align_corners=True,
                            padding_mode="border")[0]  # fmt: skip
        return out[0], out[1]

    @functools.lru_cache(maxsize=2)  # noqa: B019 (one layer per renderer, held as long)
    def _field_on(self, device):
        """The field's offsets (1, 2, H, W + 1) on `device`, its first column repeated (the
        wrap): made once (~20 ms of NumPy and an upload a call, four calls a patch)."""
        f = self.field
        dlat = (f["src_lat"] - f["lat"][:, None]).astype(np.float32)
        dlon = (((f["src_lon"] - f["lon"][None, :]) + 180.0) % 360.0 - 180.0).astype(np.float32)
        field = torch.as_tensor(np.stack([dlat, dlon]), device=device)[None]
        field = torch.cat([field, field[..., :1]], dim=-1)
        if field.is_cuda:  # made on one thread's stream, read on others': done before
            torch.cuda.current_stream(field.device).synchronize()
        return field

    def _moved(self, arrays, box, target, device):
        """The cloud maps of `arrays` (on the block box `box`) on the `target` box (rows, cols
        within it) moved by the wind: each target texel reads its source."""
        (r0, r1), (c0, c1) = target
        lat_max, lon_min = box[1], box[2]
        rows = torch.arange(r0, r1, device=device, dtype=torch.float64) + 0.5
        cols = torch.arange(c0, c1, device=device, dtype=torch.float64) + 0.5
        lat = (lat_max - rows * self.deg).cpu().numpy()
        lon = (lon_min + cols * self.deg).cpu().numpy()
        dlat, dlon = self._offsets(lat, lon, device)
        h, w = arrays.shape if isinstance(arrays, _Joined) else arrays["own"].shape[:2]
        # source texel coordinates in `arrays`, normalised for grid_sample (texel centres)
        shift_r, shift_c = dlat / self.deg, dlon / self.deg
        if self.atm.cloud_advection == "nearest":
            # whole texels: each texel reads one source texel's centre. A bilinear read at the
            # wind's fractional shifts averaged neighbours and widened the clouds (~x1.1 in
            # size at equal cover on ISS075-E-150533's cumulus); the place errs by <= half a
            # texel (~250 m at level 7)
            shift_r, shift_c = torch.round(shift_r), torch.round(shift_c)
        src_r = (rows.to(torch.float32)[:, None] - shift_r).contiguous()
        src_c = (cols.to(torch.float32)[None, :] + shift_c).contiguous()
        fast_adv = _fast_advect(device)
        grid = None
        lut = torch.tensor(srgb_decode_table(), dtype=torch.float32, device=device)
        out = {}
        for name in list(arrays.keys()):
            pace()
            if name in ("surface", "terrain", "fractions"):  # the ground does not move
                if isinstance(arrays, _Joined):
                    out[name] = arrays.region(name, r0, r1, c0, c1)
                else:
                    out[name] = arrays[name][r0:r1, c0:c1]
                continue
            value = arrays[name]
            t = torch.as_tensor(np.ascontiguousarray(value) if isinstance(value, np.ndarray)
                                else value, device=device)  # fmt: skip
            if fast_adv is not None and name == "own" and t.dtype == torch.uint8 and t.ndim == 3:
                out[name] = fast_adv.warp_own_u8(t, lut, src_r, src_c)
                del t
                continue
            if fast_adv is not None and name == "cirrus" and t.dtype == torch.bool and t.ndim == 2:
                out[name] = fast_adv.warp_bool(t, src_r, src_c)
                del t
                continue
            if fast_adv is not None and t.dtype == torch.float16 and t.ndim == 2:
                out[name] = fast_adv.warp_scalar_f16(t, src_r, src_c)
                del t
                continue
            if grid is None:
                grid = torch.stack([(src_c / w) * 2 - 1, (src_r / h) * 2 - 1], dim=-1)[None]
            channels = []
            # one channel at a time (a source of ~60 Mpx: its RGB at once as int64 indices and
            # float32 took ~2.5 GB while the current patch was held)
            for c in range(t.shape[2] if t.ndim == 3 else 1):
                ch = t[..., c] if t.ndim == 3 else t
                # the colour in linear light: the warp averages reflectances
                ch = lut[ch.long()] if name == "own" else ch.float()
                channels.append(F.grid_sample(ch[None, None], grid, mode="bilinear",
                                              align_corners=False,
                                              padding_mode="border")[0, 0])  # fmt: skip
                del ch
            moved = torch.stack(channels, dim=-1) if t.ndim == 3 else channels[0]
            del channels
            if name == "cirrus":
                moved = moved > 0.5
            elif name != "own":
                moved = moved.half()
            out[name] = moved
        return out

    # --- the patch of a box -------------------------------------------------------------------

    def block_range(self, lat_min, lat_max, lon_min, lon_max):
        """Block rows and columns (inclusive; columns may run past the antimeridian)."""
        r0 = max(0, int(math.floor((90.0 - lat_max) / self.block_deg)))
        r1 = min(self.rows - 1, int(math.ceil((90.0 - lat_min) / self.block_deg)) - 1)
        c0 = int(math.floor((lon_min + 180.0) / self.block_deg))
        c1 = int(math.ceil((lon_max + 180.0) / self.block_deg)) - 1
        return r0, max(r0, r1), c0, max(c0, c1)

    def patch_for(self, lat_min, lat_max, lon_min, lon_max, background=False):
        """The patch of the blocks covering the box (deg), its clouds moved by the wind.
        `background`: made while frames are rendered (a prefetch): its blocks read by a pool
        of its own (`background_readers` threads)."""
        device = self.atm.device
        r0, r1, c0, c1 = self.block_range(lat_min, lat_max, lon_min, lon_max)
        meta = {"deg_per_px": self.deg,
                "box_deg": {"lat_max": 90.0 - r0 * self.block_deg,
                            "lat_min": 90.0 - (r1 + 1) * self.block_deg,
                            "lon_min": -180.0 + c0 * self.block_deg,
                            "lon_max": -180.0 + (c1 + 1) * self.block_deg},
                "day": self.index.get("day")}  # fmt: skip
        if self.field is None:
            arrays = self.assemble(r0, r1, c0, c1, background)
        else:
            # the sources: the box grown by the largest move inside it (in whole blocks)
            lat = np.linspace(meta["box_deg"]["lat_max"], meta["box_deg"]["lat_min"], 64)
            lon = np.linspace(meta["box_deg"]["lon_min"], meta["box_deg"]["lon_max"], 64)
            dlat, dlon = self._offsets(lat, lon, device)
            m_lat = float(dlat.abs().max()) + self.deg
            m_lon = float(dlon.abs().max()) + self.deg
            gr = math.ceil(m_lat / self.block_deg)
            gc = math.ceil(m_lon / self.block_deg)
            sr0, sr1 = max(0, r0 - gr), min(self.rows - 1, r1 + gr)
            sc0, sc1 = c0 - gc, c1 + gc
            source = self.blocks_on(sr0, sr1, sc0, sc1, device, background)
            box = (90.0 - (sr1 + 1) * self.block_deg, 90.0 - sr0 * self.block_deg,
                   -180.0 + sc0 * self.block_deg)  # fmt: skip
            b = self.block_px
            target = (((r0 - sr0) * b, (r1 + 1 - sr0) * b), ((c0 - sc0) * b, (c1 + 1 - sc0) * b))
            arrays = self._moved(source, box, target, device)
            del source
        wide = None
        if self.atm.cirrus and "cirrus" in arrays:
            wide = self._veil_wide(r0, r1, c0, c1, device, background)
        patch = patch_from_arrays(arrays, meta, self.atm, self.g, self.texture_dtype, wide)
        if self.fade_m:
            def scalar(x):
                return torch.tensor(float(x), dtype=torch.float64, device=device)

            patch = patch._replace(fade=scalar(self.fade_m),
                                   feather=scalar(math.radians(self.feather_deg)),
                                   focus=torch.zeros(4, dtype=torch.float64, device=device))
        return patch


def _fast_advect(device):
    """orbital_worlds.fast.advect on CUDA when warp-lang is installed, else None."""
    if torch.device(device).type != "cuda":
        return None
    import importlib.util

    if importlib.util.find_spec("warp") is None:
        return None
    from .fast import advect

    return advect


class _Joined:
    """The maps of a grid of blocks (rows of block dicts), each joined into one tensor on the
    device when asked for (no copy kept: one map at a time in memory)."""

    def __init__(self, grid, names, block_px, device):
        self.grid, self.names, self.b, self.device = grid, names, block_px, device
        self.shape = (len(grid) * block_px, len(grid[0]) * block_px)

    def keys(self):
        return sorted(self.names)

    def __getitem__(self, name):
        return self.region(name, 0, self.shape[0], 0, self.shape[1])

    def region(self, name, r0, r1, c0, c1):
        """Rows r0..r1 and columns c0..c1 (texels, exclusive ends) of a map."""
        b = self.b
        first = self.grid[0][0][name]
        cuda = torch.device(self.device).type == "cuda"
        # joined on the host in pinned memory, then one copy (not one a block from pageable
        # memory); the copy is queued on the current stream and the buffer kept until it is
        # done (PyTorch's pinned allocator)
        host = torch.empty((r1 - r0, c1 - c0) + first.shape[2:],
                           dtype=torch.from_numpy(first[:1, :1]).dtype,
                           pin_memory=cuda)  # fmt: skip
        joined = host.numpy()
        for i, row in enumerate(self.grid):
            y0, y1 = max(r0, i * b), min(r1, (i + 1) * b)
            if y0 >= y1:
                continue
            for j, block in enumerate(row):
                x0, x1 = max(c0, j * b), min(c1, (j + 1) * b)
                if x0 >= x1:
                    continue
                joined[y0 - r0 : y1 - r0, x0 - c0 : x1 - c0] = block[name][
                    y0 - i * b : y1 - i * b, x0 - j * b : x1 - j * b]  # fmt: skip
        return host.to(self.device, non_blocking=cuda)


@functools.lru_cache(maxsize=8)
def _sample_rays(camera_k, width, height, samples):
    """needed_box's sample grid of pixels as rays of the camera's optical frame, unnormalised
    (N, 3), float64."""
    u = np.linspace(0.5, width - 0.5, samples)
    v = np.linspace(0.5, height - 0.5, max(2, samples * height // max(width, 1)))
    vv, uu = np.meshgrid(v, u, indexing="ij")
    pixels = np.stack([uu.reshape(-1), vv.reshape(-1), np.ones(uu.size)], axis=1)
    rays = pixels @ np.linalg.inv(np.asarray(camera_k, np.float64)).T
    rays.setflags(write=False)
    return rays


def needed_box(view, camera_k, width, height, globe_texel_m, max_deg, samples=48):
    """The box (lat_min, lat_max, lon_min, lon_max; deg, longitudes possibly past 180) a view
    needs at full resolution: around the ground its pixels see with a footprint finer than
    `globe_texel_m`, at most `max_deg` on a side (the finest footprints kept first), or None
    when no pixel needs it. `view`: the renderer's view dict (its tensors on any device: read
    on the host); `camera_k`: its intrinsics."""
    from ._core import SHAPE

    def host(x):
        return x.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(x) else (
            np.asarray(x, np.float64))  # fmt: skip

    k = host(camera_k)
    rays = _sample_rays(tuple(map(tuple, k)), int(width), int(height), int(samples))
    axes = host(view["frame_from_optical"])
    origin = host(view["origin"]).reshape(3)
    # (`axes` is no rotation: it holds the stretch of the Earth's shape, unit rays do not stay so)
    dx, dy, dz = axes @ rays.T
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    # (a frame waits for this: the distances from the rays' components along the origin alone, and
    # the points of the fine ones only)
    b = (rays @ (origin @ axes)) / norm
    disc = b * b - (origin @ origin - EARTH_RADIUS**2)
    root = np.sqrt(np.maximum(disc, 0.0))
    d = -b - root
    hit = (disc > 0) & (d > 0)
    if not hit.any():
        return None
    cosine = np.maximum(root / EARTH_RADIUS, 0.05)  # (of the incidence)
    footprint = d / float(k[0, 0]) / np.sqrt(cosine)  # m per pixel on the ground
    fine = np.flatnonzero(hit & (footprint < globe_texel_m))
    if not len(fine):
        return None
    turn = host(view["turn"])
    x, y, z = (turn @ axes @ rays[fine].T) * (d / norm)[fine] + (turn @ origin)[:, None]
    z = np.clip(z / EARTH_RADIUS, -1, 1)
    first = int(np.argmin(footprint[fine]))  # the finest point
    stretch = SHAPE["stretch"]

    def degrees(at):
        lat = np.arcsin(z[at])
        if stretch != 1.0:  # (_core.geodetic)
            lat = np.clip(np.arctan2(stretch * np.sin(lat), np.cos(lat)), -np.pi / 2, np.pi / 2)
        lon = np.rad2deg(np.arctan2(y[at], x[at]))
        # longitudes unwrapped around the finest point
        lon0 = np.rad2deg(np.arctan2(y[first], x[first]))
        return np.rad2deg(lat), lon0 + ((lon - lon0 + 180.0) % 360.0 - 180.0)

    def ends(v):  # the least and the greatest, with those a rounding away
        return np.flatnonzero((v <= v.min() + 1e-11) | (v >= v.max() - 1e-11))

    # the finest points that fit the size around the finest one. Usually all: then the angles
    # of the extremes alone (latitudes grow with z; longitudes, within a quarter turn of the
    # finest point's, with the tangent of their difference), a tenth of the arcs of tangent
    size = max_deg / 2
    along = x[first] * x + y[first] * y
    if along.min() > 0.0:
        across = (x[first] * y - y[first] * x) / along
        if max(across.max(), -across.min()) < 10.0:
            at = np.concatenate([ends(z), ends(across), [first]])
            if len(at) < len(z):
                lat, lon = degrees(at)
                if (np.abs(lat - lat[-1]) <= size).all() and (np.abs(lon - lon[-1]) <= size).all():
                    return (float(lat.min()), float(lat.max()), float(lon.min()),
                            float(lon.max()))  # fmt: skip
    lat, lon = degrees(slice(None))
    keep = (np.abs(lat - lat[first]) <= size) & (np.abs(lon - lon[first]) <= size)
    lat, lon = lat[keep], lon[keep]
    return (float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max()))


__all__ = ["TiledLayer", "needed_box"]
