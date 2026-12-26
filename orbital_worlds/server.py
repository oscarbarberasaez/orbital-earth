"""orbital-worlds as a server for render engines without PyTorch (Blender, MuJoCo, your own):
`orbital-worlds serve --globe <globe>` reads one JSON request per line on its standard input
and answers one JSON line on its standard output (its log goes to the standard error). An
engine starts it as a subprocess (`orbital_worlds.client.EarthServer`), anywhere PyTorch runs: in
WSL for an engine on Windows, where it runs several times faster than PyTorch on Windows.

Requests ("op"):

- "environment": the Earth's light at a point (position_ecef, utc, axes: 3 x 3 columns,
  width, out: an .hdr path, its .json beside it): `EarthRenderer.environment`. Answer:
  {"out", "k_rgb"}, the files written before it. With "reply": "raw" (protocol 2) the answer
  also carries the map's bytes (float32, "shape" (H, W, 3), rows top first, in the server's
  units) and its files ("out": optional then) are written in a worker thread after it, as
  "compose"'s.
- "compose": the Earth for an engine's camera (camera: world_from_camera, K, width, height,
  world_to_ecef; utc), its rays at `scale` of the resolution (0.5: the fastest) and
  `supersample` x `supersample` a pixel (1; for a video: scale 1, supersample 2), behind the
  engine's frame (its bytes after the request: linear RGBA of `shape` and `dtype`, float16 or
  float32, straight colour, in the engine's units k_rgb, raised by its gain), with the camera
  look and an automatic exposure that follows the sequence (sequence: a name, dt: s since its
  last frame; several cameras of one scene: a name each, their requests in turn, and they share
  what they see of it: `EarthRenderer.for_camera`).
  Each frame is metered with `look.sequence_white` (`EarthRenderer.sequence_white`:
  the ground's light, from the night's floor to the sunlit Earth's exposure and a band around
  it, the arc of the air lit beyond the limb kept unburnt through the twilight, the target
  counted by its share of the Earth seen), continuous through the terminator and one way
  through a dawn or a dusk,
  and the exposure (log2 of the white) follows it with `look.follow_exposure`: a time
  constant of max(lag, lag_steps x dt), lag_steps_up when it rises (defaults 0.3 s, 6 and 2
  steps: a camera's 0.3 s at 30 steps a second, a few steps in a time-lapse whose steps are
  seconds apart). From a sequence's second frame on, it follows the metering of the frame
  before: launched on the GPU with that frame, read in a worker thread (its waits for the GPU
  off the answer's path). Answer: {"white"} and the 8-bit PNG's bytes.
  Optional (protocol 2):

  - "exposure": "sequence" (default, as above) or "frame": each frame metered as a still
    (`EarthRenderer.white`) and followed with the lag alone (lag_steps 0): the exposure before
    "sequence", whose rules switch at the terminator (jumps of several EV in a frame);
  - "lag" (s), "lag_steps", "lag_steps_up": the follower's time constants (0: no following);
  - "metering": {name: value} passed to `look.sequence_white` (e.g. "open_ev": the EV the
    exposure opens by day at most beyond the sunlit Earth's, 1.0; "level", "highlight",
    "target_share");

  - "bbox": [x0, y0, x1, y1] (pixels, the ends excluded): the bytes are that box of the frame
    alone, the rest of the frame is the Earth (no bytes at all: the Earth alone);
  - "premultiplied": true when the colour is already multiplied by the alpha;
  - "supersample_where": "all" (default: `supersample` x `supersample` rays in every pixel) or
    "grazing": one ray a pixel, and `supersample` x `supersample` only where the Earth is seen
    grazing (the ray's incidence cosine under GRAZING_COS, or passing over it lower than
    GRAZING_MISS_M: near the limb, where one ray aliases the ground squeezed into few pixels
    and the limb's edge), those pixels the same as with "all"; elsewhere one ray, whose
    difference from 2 x 2 is small where the ground is seen from above (its texels larger
    than the pixels). At scale 1 with the warp backend (else as "all"); also for "earth";
  - "earth": the id of an "earth" request sent before for the same camera, instant and rays:
    its render is used instead of rendering again (rendered here if it is missing or differs);
  - "reply": "png" (default), "raw" (the 8-bit RGB's bytes, rows top first: "shape") or
    "none" (no bytes);
  - "out": a path the PNG is written to; with "png" before the answer, with "raw" or "none" in
    a worker thread after it (the file appears complete, written under a temporary name and
    renamed: "flush" waits for them; on CUDA with "none" the 8-bit image itself is made
    behind the answer);
  - "profile": true: the answer's "profile" has the time of each stage (ms; the GPU waited
    for at each one, which costs a little). With an "earth" rendered ahead it also has
    "earth_host" (that request's render call: the host's part, a tiled patch waited for or
    assembled included), "earth_gpu" (from that call to the end of its GPU work, on the GPU's
    clock) and "earth_wait" (how long this request waited for that GPU work still running:
    the Earth's true wait, which the "earth" stage, waiting for all the GPU's work, a patch
    assembled meanwhile included, does not isolate).

  - "sensor": this camera is a real one's: instead of the picture (the look and its exposure,
    whose options say nothing then) the answer is what its sensor reads (`orbital_worlds.sensor`,
    docs/sensor.md), and the other cameras are not touched. A profile's name ("navcam",
    "navcam-rgb", "ideal") or {"profile": name, "changes": {field: value}, "seed": 0,
    "omega_cam": the camera's turn (3,) in rad/s, its optical axes x right, y down, z ahead,
    "exposure_s": this frame's, "sun_light": the share of the Sun that the scene's own objects
    let through (1), "body_light": the same of the bright Earth (Moon, Mars) out of the image,
    whose stray light is an estimate (1; 0 leaves it out), "target_mask": true, the engine's
    opaque pixels as the exposure's target}.
    A sequence keeps its sensor (its exposure, its noise's count), of the last 32 sequences; a
    frame with "dt" 0 starts an episode, and so does a change of profile, seed, size or K.
    "png" is of 16 bits, "raw" the DN ("format" "dn16", or "dn32f" without `quantise` or over
    16 bits; "shape" (H, W, 1 or 3)); the answer's "sensor" has the exposure, the black level
    and the saturation.

- "earth" (protocol 2): the Earth for a camera (camera, utc, scale, supersample as "compose";
  "id": a name for it) rendered now and kept for the "compose" naming it: sent as soon as a
  step's state is known, it renders while the engine renders its frame. Answer: {"id"}. At
  scale 1 (the warp backend) it leaves out the pixels the opaque part of its "sequence"'s
  (default "") frame before hid, eroded by HIDE_MARGIN pixels, and the "compose" renders the
  ones of them its frame does not hide: the same frame to the bit, the Earth's rays behind a
  target that fills a quarter of the view mostly saved (Session's `skip_hidden`).
- "flush" (protocol 2): waits for the files still being written. Answer: {"ok"}.
- "tcp" (protocol 2): the requests and answers move to a TCP connection: the server listens
  on a free port and answers {"port", "hosts"} (its addresses), the client connects to one of
  them and sends its "token" and a newline; the server then answers {"tcp": true} (from here
  on, everything goes through the connection) or {"tcp": false} (no connection within
  "timeout" s, or an empty line from the client that could not connect: everything stays
  where it was). Through WSL the connection to the VM's address
  carries a frame several times faster than the pipe through wsl.exe.
- "quit": waits for the files still being written. Answer: {"ok"}.

A request or an answer with bytes says how many in its "payload" field; the bytes follow its
line. Answers come in the order of the requests, so a client can send a request ahead (a map
while its engine renders) and collect the answer later. An answer can carry "write_errors": the
files that could not be written since the previous answer.

Windows paths (C:\\... or C:/...) are read as /mnt/c/... when the server runs on Linux.
"""

import contextlib
import functools
import json
import math
import os
import re
import select
import socket
import subprocess
import sys
import threading
import time
import traceback
import zlib
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from pathlib import Path

import numpy as np

PROTOCOL = 2
# pixels the opaque part of the frame before is eroded by, for the "earth" that follows: the
# pixels a target moving less than that a step uncovers rendered ahead, the others at the
# compose (measured at 1080p under a full synthetic load, a target moving 3 px a step: the
# step's median 29.4 ms at 0, 30.3 at 2, 33.5 at 8)
HIDE_MARGIN = 2
# a sequence is another camera of the scene (EarthRenderer.for_camera), CAMERAS_MAX at most, once
# its requests come in turn with the others' (it is back within TURN_ROUNDS rounds of theirs);
# idle for IDLE_REQUESTS of theirs, its memory is let go
CAMERAS_MAX = 8
TURN_ROUNDS = 8
IDLE_REQUESTS = 600
# "supersample_where": "grazing": the pixels supersampled, those whose ray meets the Earth at an
# incidence whose cosine is under GRAZING_COS or passes it lower than GRAZING_MISS_M (m)
GRAZING_COS = 0.3
GRAZING_MISS_M = 10e3


def local_path(path):
    r"""A path as this machine names it: a Windows drive path under /mnt on Linux, in its long
    form too (\\?\C:\..., which Path.resolve can give on Windows)."""
    path = str(path)
    if sys.platform != "win32":
        m = re.match(r"^(?:\\\\\?\\)?([A-Za-z]):[\\/](.*)$", path)
        if m:
            return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return path


def serve(globe, patch=None, tiles=None, vram=None, backend="auto", quality="exact",
          tiled_px=None, handover="prefetch", reuse="none", reanchor="spread",
          sky_earth=None):  # fmt: skip
    """Serve the requests of standard input. `backend`: the renderer's (EarthRenderer; by
    default the warp kernel where it can run, else PyTorch); `quality`: the warp backend's;
    `tiled_px`: the side of the patch assembled from `tiles` and `handover`: how the next
    patch is got; `reuse` and `reanchor`: the samples reused from frame to frame
    (EarthRenderer's; no reuse where the backend is PyTorch's). `sky_earth`: under the Moon, the
    global product of the Earth in its sky (none: a plain disc)."""
    from ._host import ask_full_speed
    from .moon import is_product
    from .render import EarthRenderer

    ask_full_speed()
    reply_to = sys.stdout.buffer
    requests = sys.stdin.buffer
    sys.stdout = sys.stderr  # the protocol alone on the standard output
    if is_product(local_path(globe)):  # the Moon: the same requests, "ecef" its fixed frame
        from .moon.render import MoonRenderer

        renderer = MoonRenderer(local_path(globe), vram_gb=vram,
                                earth=sky_earth and local_path(sky_earth))  # fmt: skip
        print("orbital-worlds server: the Moon, warp backend", file=sys.stderr, flush=True)
        Session(renderer).run(requests, reply_to)
        return
    if is_product(local_path(globe), "mars"):
        from .mars.render import MarsRenderer

        renderer = MarsRenderer(local_path(globe), vram_gb=vram)
        print("orbital-worlds server: Mars, warp backend", file=sys.stderr, flush=True)
        Session(renderer).run(requests, reply_to)
        return
    renderer = EarthRenderer(local_path(globe), patch and local_path(patch),
                             tiles=tiles and local_path(tiles), vram_gb=vram, backend=backend,
                             quality=quality, tiled_px=tiled_px, handover=handover,
                             reanchor=reanchor)  # fmt: skip
    print(f"orbital-worlds server: {renderer.backend} backend", file=sys.stderr, flush=True)
    if reuse != "none" and renderer.backend != "warp":  # the requests' supersampling then
        print(f"orbital-worlds server: no reuse {reuse} without the warp backend", file=sys.stderr,
              flush=True)  # fmt: skip
    elif reuse != "none":
        renderer._set_reuse(reuse, reanchor)
        print(f"orbital-worlds server: reuse {reuse}, reanchor {reanchor}", file=sys.stderr,
              flush=True)  # fmt: skip
    Session(renderer).run(requests, reply_to)


MAX_SENSORS = 32  # sequences whose sensor is kept (its exposure and its noise's count)


def _png(image):
    import cv2

    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return png


def write_png(path, rgb):
    """An RGB image (H, W, 3) of 8 or 16 bits, or a grey one (H, W, 1), as a PNG at `path`,
    written under a temporary name and renamed: a reader never sees it half written."""
    png = _png(rgb)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(png.tobytes())
    os.replace(part, path)


def write_environment(path, env, meta):
    """An environment map as .hdr at `path` and its `meta` as .json beside it, each written
    under a temporary name and renamed (the .json last)."""
    from .render import write_hdr

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part" + path.suffix)  # (OpenCV: the format's suffix)
    write_hdr(part, env)
    os.replace(part, path)
    meta_path = path.with_suffix(".json")
    part = meta_path.with_name(meta_path.name + ".part")
    part.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    os.replace(part, meta_path)


def _opaque(payload, dtype, shape):
    """The pixels of a frame's bytes (`payload`: a buffer, or a uint8 tensor on the host) whose
    alpha is at least 1, (H, W) bool, on the host."""
    buf = payload.numpy() if hasattr(payload, "numpy") else payload
    if np.dtype(dtype) == np.float16:  # (its bits: numpy has no fast comparison of halves)
        a = np.frombuffer(buf, np.int16).reshape(shape)[..., 3]
        return (a >= 0x3C00) & (a <= 0x7C00)
    return np.frombuffer(buf, dtype).reshape(shape)[..., 3] >= 1


def _eroded(opaque, margin):
    """`Session._hidden`'s erosion on the host: `opaque` without the pixels that have one not
    opaque, or the box's outside, within `margin`."""
    import cv2

    if margin <= 0 or opaque.size == 0:
        return opaque
    kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
    return cv2.erode(opaque.view(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0).astype(bool)  # fmt: skip


def _seen(hidden, opaque, origin, width):
    """The flat indices (int32, ascending, in a frame `width` pixels wide) of the pixels of
    `hidden` (a box's bool, its (x0, y0)) not under `opaque` (another box's, at `origin`)."""
    hid, (hx, hy) = hidden
    x0, y0 = origin
    left, top = max(hx, x0), max(hy, y0)
    right = min(hx + hid.shape[1], x0 + opaque.shape[1])
    low = min(hy + hid.shape[0], y0 + opaque.shape[0])
    need = hid.copy()
    if right > left and low > top:
        need[top - hy : low - hy, left - hx : right - hx] &= (
            ~opaque[top - y0 : low - y0, left - x0 : right - x0])  # fmt: skip
    rows, cols = np.nonzero(need)
    return ((rows + hy) * width + cols + hx).astype(np.int32)


class Files:
    """Files written behind the answers in worker threads (OpenCV and the file system release
    the GIL), at most `backlog` waiting (a new one waits for the oldest); the errors kept for
    the next answer."""

    def __init__(self, workers=6, backlog=16):
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="orbital-worlds-files")
        self.pending, self.backlog = deque(), backlog
        self.errors, self.lock = [], threading.Lock()

    def submit(self, fn, *args):
        while self.pending and self.pending[0].done():
            self.pending.popleft()
        if len(self.pending) >= self.backlog:
            wait_futures([self.pending.popleft()])
        self.pending.append(self.pool.submit(self._run, fn, args))

    def _run(self, fn, args):
        try:
            fn(*args)
        except Exception as e:  # kept for the next answer, the server keeps serving
            traceback.print_exc()
            with self.lock:
                self.errors.append(f"{args[0]}: {e!r}" if args else repr(e))

    def take_errors(self):
        with self.lock:
            errors, self.errors = self.errors, []
        return errors

    def flush(self):
        wait_futures(list(self.pending))
        self.pending.clear()


def _read_into(stream, view):
    """Fill `view` (a writable memoryview) from `stream`."""
    pos, n = 0, len(view)
    while pos < n:
        k = stream.readinto(view[pos:])
        if not k:
            raise EOFError(f"the request's bytes ended after {pos} of {n}")
        pos += k


def _addresses():
    """This machine's IPv4 addresses, the loopback's last (through WSL: the VM's address;
    on native Windows loopback alone avoids LAN/firewall stalls)."""
    if sys.platform == "win32":
        return ["127.0.0.1"]
    found = []
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5)
        found = [a for a in out.stdout.split() if re.match(r"^\d+\.\d+\.\d+\.\d+$", a)]
    except (OSError, subprocess.SubprocessError):
        pass
    if not found:
        with contextlib.suppress(OSError):
            found = socket.gethostbyname_ex(socket.gethostname())[2]
    found = [a for a in dict.fromkeys(found) if not a.startswith("127.")]
    return found + ["127.0.0.1"]


class _Stages:
    """The time of each stage of a request (ms), the GPU waited for at each one; nothing when
    off."""

    def __init__(self, on, device):
        self.on = on
        self.cuda = on and device.type == "cuda"
        self.times, self.t = {}, time.perf_counter()
        self.extra = {}

    def __call__(self, name):
        if not self.on:
            return
        if self.cuda:
            import torch

            torch.cuda.synchronize()
        t = time.perf_counter()
        self.times[name] = round(1e3 * (t - self.t), 3)
        self.t = t


class _Marks:
    """An Earth render's host time and, on CUDA, events around its GPU work (made per render
    call: ~10 us)."""

    def __init__(self, device):
        self.t0 = time.perf_counter()
        self.start = self.stop = None
        if device.type == "cuda":
            import torch

            self.start = torch.cuda.Event(enable_timing=True)
            self.start.record()

    def end(self):
        self.host_ms = 1e3 * (time.perf_counter() - self.t0)
        if self.start is not None:
            import torch

            self.stop = torch.cuda.Event(enable_timing=True)
            self.stop.record()

    def waited(self):
        """{"earth_host", "earth_gpu", "earth_wait"} (ms), its GPU work waited for now."""
        out = {"earth_host": round(self.host_ms, 3)}
        if self.stop is not None:
            t = time.perf_counter()
            self.stop.synchronize()
            out["earth_wait"] = round(1e3 * (time.perf_counter() - t), 3)
            out["earth_gpu"] = round(self.start.elapsed_time(self.stop), 3)
        return out


class Session:
    """The requests of one client served by a renderer (`render.EarthRenderer`)."""

    def __init__(self, renderer, keep_earths=4, meter_previous=True, skip_hidden=True,
                 hide_margin=HIDE_MARGIN):  # fmt: skip
        import torch

        self.renderer = renderer
        # a sequence's metering made aside, used by its next frame: key -> log2 white or a
        # future of it (False: every frame metered in its own request)
        self.meter_previous, self.metering = meter_previous, {}
        # an "earth" leaves out what the sequence's target hid in its frame before, eroded by
        # hide_margin pixels: key -> (H, W) bool on the device (False: everything rendered)
        self.skip_hidden, self.hide_margin, self.hidden = skip_hidden, int(hide_margin), {}
        self.hidden_host = {}  # the same on the host: key -> (the box's bool, its (x0, y0))
        self._meter_pool = self._meter_stream = None
        self._look_pool = self._look_stream = self._looking = None  # (_look_aside's)
        self.k_default = np.array(renderer.camera_model.k, np.float64)
        self.device = torch.device(getattr(renderer, "device", "cpu"))
        self.whites = {}
        self.sensors = OrderedDict()  # sequence -> [what it was made of, its Sensor]
        self.sensors_full = False  # MAX_SENSORS passed, and said
        self.earths, self.keep_earths = OrderedDict(), keep_earths  # id -> (key, tensor)
        self.files = Files()
        self.env_files = Files(workers=1, backlog=4)  # never blocked behind PNG backlog
        self._out_ring = None  # pinned host buffers for async D2H of composed sRGB
        self._out_idx = 0
        # the requests' bytes on their way to the device: pinned buffers in turn, [the tensor, its
        # NumPy view, the event after its copy]
        self.pinned, self.pinned_at = [[None, None, None] for _ in range(3)], 0
        self._shm = None
        self.rx = self.tx = None
        self.read_ms = 0.0  # the last request's bytes read (ms)
        self._pixels = None  # (the camera's size and K, its pixels' rays): _grazing's
        self.views = OrderedDict()  # sequence -> [its camera's renderer, its last request]
        self.asked = 0  # (the requests that drew the Earth)
        self.names = 0  # (the cameras made)
        self.lost = OrderedDict()  # sequence whose camera another took -> its last request
        self.drawn = renderer  # the camera of the last request

    # --- the channel ---------------------------------------------------------------------------

    def reply(self, message, payload=None):
        errors = self.files.take_errors() + self.env_files.take_errors()
        if errors:
            message = {**message, "write_errors": errors}
        if payload is not None:
            payload = memoryview(payload).cast("B") if isinstance(payload, np.ndarray) else (
                payload)
            message = {**message, "payload": len(payload)}
        self.tx.write(json.dumps(message).encode("utf-8") + b"\n")
        if payload is not None:
            self.tx.write(payload)
        self.tx.flush()

    def read_payload(self, n):
        """The request's `n` bytes: on a CUDA device into a pinned buffer (a uint8 tensor;
        its copy to the device runs without staging), else a bytearray."""

        if self.device.type != "cuda":
            buf = bytearray(n)
            _read_into(self.rx, memoryview(buf))
            return buf
        staging, view = self._staging(n)
        _read_into(self.rx, memoryview(view)[:n])
        return staging[:n]

    def _staging(self, n):
        """The next pinned buffer, of `n` bytes at least: (its tensor, its NumPy view). The copy
        out of it (`_staged`) is ordered after the work the GPU has queued, the Earth's: with a
        buffer alone the next request would wait for it all."""
        import torch

        self.pinned_at = (self.pinned_at + 1) % len(self.pinned)
        slot = self.pinned[self.pinned_at]
        if slot[2] is not None:  # its last copy
            slot[2].synchronize()
            slot[2] = None
        if slot[0] is None or slot[0].numel() < n:
            slot[0] = torch.empty(n + (1 << 20), dtype=torch.uint8, pin_memory=True)
            slot[1] = slot[0].numpy()
        return slot[0], slot[1]

    def _staged(self, staged, dtype, shape):
        """The last `_staging` buffer's bytes `staged` on the device, without waiting."""
        import torch

        t = staged.view(dtype).reshape(shape).to(self.device, non_blocking=True)
        event = self.pinned[self.pinned_at][2] = torch.cuda.Event()
        event.record()
        return t

    def upload(self, payload, dtype, shape):
        """The request's bytes as a float32 tensor of `shape` on the renderer's device."""
        import torch

        dtype = np.dtype(dtype)
        if torch.is_tensor(payload):  # pinned
            types = {np.dtype("float16"): torch.float16, np.dtype("float32"): torch.float32}
            if dtype not in types:
                raise ValueError(f"unsupported dtype {dtype}")
            t = self._staged(payload, types[dtype], shape)
        elif isinstance(payload, memoryview) and self.device.type == "cuda":
            # Zero-copy view of local SharedMemory -> copy into pinned staging -> async H2D
            types = {np.dtype("float16"): torch.float16, np.dtype("float32"): torch.float32}
            if dtype not in types:
                raise ValueError(f"unsupported dtype {dtype}")
            n = len(payload)
            staging, view = self._staging(n)
            view[:n] = np.frombuffer(payload, dtype=np.uint8)
            t = self._staged(staging[:n], types[dtype], shape)
        else:
            t = torch.as_tensor(np.frombuffer(payload, dtype).reshape(shape), device=self.device)
        return t.float()

    # --- the loop ------------------------------------------------------------------------------

    def run(self, requests, reply_to):
        self.rx, self.tx = requests, reply_to
        self.reply({"ready": True, "k_rgb": self.k_default.tolist(), "protocol": PROTOCOL,
                    "platform": sys.platform})  # fmt: skip
        try:
            while True:
                line = self.rx.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                if not self.handle(line):
                    break
        except EOFError:  # the client went away in the middle of a request
            traceback.print_exc()
        finally:
            self.files.flush()
            self.env_files.flush()
            if self._shm is not None:
                with contextlib.suppress(Exception):
                    self._shm.close()
                self._shm = None

    def handle(self, line):
        """One request; False after "quit"."""
        try:
            req = json.loads(line)
            t = time.perf_counter()
            if req.get("payload"):
                payload = self.read_payload(int(req["payload"]))
            elif req.get("shm") and self._shm is not None:
                off, n = int(req["shm"][0]), int(req["shm"][1])
                payload = memoryview(self._shm.buf)[off : off + n]
            else:
                payload = None
            self.read_ms = round(1e3 * (time.perf_counter() - t), 3)
            op = req.get("op")
            if op == "quit":
                self.files.flush()
                self.env_files.flush()
                self.reply({"ok": True})
                return False
            if op == "environment":
                self.reply(*self.environment(req))
            elif op == "compose":
                self.reply(*self.compose(req, payload))
            elif op == "earth":
                self.reply(self.earth(req))
            elif op == "flush":
                self.files.flush()
                self.env_files.flush()
                self.reply({"ok": True})
            elif op == "tcp":
                self.tcp(req)
            elif op == "shm":
                self.reply(self.shm(req))
            else:
                self.reply({"error": f"unknown op {op!r}"})
        except EOFError:
            raise
        except Exception as e:  # the engine gets the error, the server keeps serving
            traceback.print_exc()
            self.reply({"error": repr(e)})
        return True

    def view_of(self, req):
        """The renderer that draws a request's Earth: the server's, or one of its cameras
        (`EarthRenderer.for_camera`) for each other sequence whose requests come in turn with the
        others': each keeps its own history, and they share the scene's patch and samples."""
        r = self.renderer
        if getattr(r, "_fast", None) is None:
            return r
        self.asked += 1
        name = str(req.get("sequence", ""))
        mine = self.views.get(name)
        if mine is None:
            mine = self.views[name] = [self._camera_for(name), self.asked]
        mine[1] = self.asked
        self.views.move_to_end(name)
        for other, (view, last) in list(self.views.items()):  # (the one longest idle first)
            if self.asked - last <= IDLE_REQUESTS:
                break
            if view is not r and r.drop_camera(view.name):
                del self.views[other]
        self.drawn = mine[0]
        return mine[0]

    def _camera_for(self, name):
        """The camera of a sequence that has none: that of the one longest idle, as one clip
        follows another, unless both are in turn (that one's Earth waits for its compose, or
        `name` lost its own to another a few requests ago): then one more."""
        if not self.views:
            return self.renderer
        other, (view, last) = next(iter(self.views.items()))
        back = self.lost.pop(name, None)
        turn = back is not None and self.asked - back <= TURN_ROUNDS * (1 + len(self.views))
        waiting = any(kept[4] == other for kept in self.earths.values())
        if (turn or waiting) and len(self.views) < CAMERAS_MAX:
            if all(v is not self.renderer for v, _ in self.views.values()):
                return self.renderer
            self.names += 1
            return self.renderer.for_camera(f"sequence {self.names}")
        del self.views[other]
        self.lost[other] = last
        while len(self.lost) > 4 * CAMERAS_MAX:
            self.lost.popitem(last=False)
        return view

    # --- the requests --------------------------------------------------------------------------

    def environment(self, req):
        """The answer and its bytes (None without "raw")."""
        mode = req.get("reply", "none")
        if mode not in ("none", "raw"):
            raise ValueError(f"unknown reply {mode!r} for an environment (raw or none)")
        if mode == "none" and not req.get("out"):
            raise ValueError("an environment needs an 'out' or reply 'raw'")
        env = self.drawn.environment(np.asarray(req["position_ecef"], np.float64), req["utc"],
                                     axes=np.asarray(req["axes"], np.float64),
                                     width=int(req.get("width", 512)))  # fmt: skip
        env = np.ascontiguousarray(env, np.float32)
        answer = {"out": req.get("out"), "k_rgb": self.k_default.tolist()}
        if req.get("out"):
            meta = {"k_rgb": self.k_default.tolist(), "utc": req["utc"],
                    "position_ecef": req["position_ecef"], "axes": req["axes"],
                    "width": int(req.get("width", 512)),
                    "layout": "orbital_worlds.frames.latlong_directions"}  # fmt: skip
            out = local_path(req["out"])
            if mode == "raw":  # (the map is not changed after: the thread reads it as it is)
                self.env_files.submit(write_environment, out, env, meta)
            else:
                write_environment(out, env, meta)
        if mode == "raw":
            return {**answer, "shape": list(env.shape), "dtype": "float32"}, env
        return answer, None

    @staticmethod
    def camera(req):
        from .frames import Camera

        c = req["camera"]
        return Camera.from_usd(c["world_from_camera"], np.asarray(c["K"]), c["width"],
                               c["height"], np.asarray(c["world_to_ecef"]))  # fmt: skip

    @staticmethod
    def earth_key(req):
        """What an Earth's render depends on in a request."""
        return (json.dumps(req["camera"], sort_keys=True), str(req["utc"]),
                float(req.get("scale", 1.0)), int(req.get("supersample", 1)),
                str(req.get("supersample_where", "all")))  # fmt: skip

    def render(self, camera, req):
        if self._where(req) != "all":
            one, _, merge = self._render_where(camera, req, None)
            return merge(one)
        return self.view_of(req).render(camera, req["utc"], scale=float(req.get("scale", 1.0)),
                                    supersample=int(req.get("supersample", 1)),
                                    as_tensor=True)  # fmt: skip

    def _where(self, req):
        """Where a request's supersampling is spent: "all" (every pixel), or "grazing" (see the
        module's docstring); "all" where the renderer cannot leave pixels out (scale < 1, a
        backend other than warp: the same as asking for "all")."""
        where = str(req.get("supersample_where", "all"))
        if where not in ("all", "grazing"):
            raise ValueError(f"unknown supersample_where {where!r} (all or grazing)")
        if (where == "all" or int(req.get("supersample", 1)) <= 1
                or float(req.get("scale", 1.0)) != 1.0
                or getattr(self.renderer, "_fast", None) is None
                or getattr(self.renderer, "reuse", None) is not None):  # fmt: skip
            return "all"  # (the reuse places its own rays)
        return where

    def _render_where(self, camera, req, hidden):
        """The Earth with one ray a pixel, and `supersample` x `supersample` where the Earth is
        seen grazing (`_grazing`): (the one-ray image, fill(need) for the supersampled pixels
        `hidden` left out (as render_behind's), merge(image): the image with them in). Both
        renders are launched without waiting for the GPU; the second not at all when no pixel
        of the view is grazing."""
        import torch

        r, turns = self.view_of(req), self.renderer.turns
        ss = int(req.get("supersample", 1))
        shared = turns.serves()
        if shared:  # (one frame, not each of its renders)
            turns.begin(r, req["utc"], True)
            made = turns.take(r, camera, req["utc"], ss, True, hidden, grazing=True)
            if made is not None:

                def as_it_is(image):
                    return image

                as_it_is.mask = None
                return *made, as_it_is
            if turns.lends(r):
                hidden = None
        fine_mask = self._grazing(camera)
        if fine_mask is None:  # (from above: the one ray everywhere)

            def merge(image):
                return image

            merge.mask = None
            one = r._render(camera, req["utc"], supersample=1, as_tensor=True)
            if shared:
                turns.keep(r, camera, req["utc"], ss, one, grazing=True)
            return one, None, merge
        # the one ray where the rays to come are not (0 there), then those
        one, _ = r._render_behind(camera, req["utc"], fine_mask, supersample=1)
        skip = ~fine_mask if hidden is None else ~fine_mask | hidden
        fine, later = r._render_behind(camera, req["utc"], skip, supersample=ss)
        parts = {"fine": fine}

        def fill(need, listed=None):  # (its pixels listed: not all of them are drawn here)
            if later is None or later(need & fine_mask):
                return True
            parts["fine"], _ = r._render_behind(camera, req["utc"], ~fine_mask, supersample=ss)
            return True

        def merge(image):
            return torch.where(fine_mask[..., None], parts["fine"], image)

        merge.mask = fine_mask
        if shared:
            turns.keep(r, camera, req["utc"], ss, merge(one),
                       None if hidden is None else hidden & fine_mask, grazing=True)  # fmt: skip
        return one, fill, merge

    def _grazing(self, camera):
        """The pixels (H, W, bool, on the device) whose centre ray meets the Earth (the
        renderer's ellipsoid) at an incidence whose cosine is under GRAZING_COS, or passes it
        lower than GRAZING_MISS_M: where one ray a pixel aliases (the ground seen grazing is
        squeezed into few pixels, the limb's edge), grown by a pixel; None when there is none
        (the frame's corners, a pixel out, all within the cone about the nadir that holds
        the rest: the whole frame then, the cone being convex)."""
        import torch
        import torch.nn.functional as F

        from .constants import EARTH_RADIUS

        # in the space where the ellipsoid is the sphere of EARTH_RADIUS (z scaled by the
        # stretch) the incidence depends on the ray's angle nu from the nadir alone: the ray
        # passes the centre at rho sin(nu), meets the sphere with cos(incidence) =
        # sqrt(1 - (rho sin(nu) / R)^2): the pixels wanted are those with sin(nu) between
        # sqrt(1 - GRAZING_COS^2) R / rho and (R + GRAZING_MISS_M) / rho (towards the nadir)
        position, rotation = camera.in_ecef(None)
        stretch = np.array([1.0, 1.0, float(getattr(self.renderer, "stretch", 1.0))])
        origin = stretch * np.asarray(position, np.float64)
        rho = float(np.linalg.norm(origin))
        nadir = -origin / rho
        sin_in = min(1.0, math.sqrt(1.0 - GRAZING_COS**2) * EARTH_RADIUS / rho)
        sin_out = min(1.0, (EARTH_RADIUS + GRAZING_MISS_M) / rho)
        cos_in, cos_out = math.sqrt(1.0 - sin_in**2), math.sqrt(1.0 - sin_out**2)
        to_rays = np.diag(stretch) @ rotation @ np.linalg.inv(np.asarray(camera.K, np.float64))
        w, h = camera.width, camera.height
        corners = np.array([[-1.5, -1.5, 1.0], [w + 1.5, -1.5, 1.0], [-1.5, h + 1.5, 1.0],
                            [w + 1.5, h + 1.5, 1.0]]) @ to_rays.T  # fmt: skip
        corners /= np.linalg.norm(corners, axis=1, keepdims=True)
        if (corners @ nadir > cos_in).all():
            return None
        dev = self.device
        key = (w, h, np.asarray(camera.K, np.float64).tobytes())
        if self._pixels is None or self._pixels[0] != key:  # the pixels' (u, v, 1)
            v, u = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32) + 0.5,
                                  torch.arange(w, device=dev, dtype=torch.float32) + 0.5,
                                  indexing="ij")  # fmt: skip
            self._pixels = (key, torch.stack([u, v, torch.ones_like(u)], -1))
        rays = self._pixels[1] @ torch.as_tensor(to_rays.T, dtype=torch.float32, device=dev)
        cos_nu = (rays @ torch.as_tensor(nadir, dtype=torch.float32, device=dev)) / rays.norm(
            dim=-1)
        mask = (cos_nu <= cos_in) & (cos_nu > cos_out)
        return F.max_pool2d(mask[None, None].to(torch.float16), 3, 1, 1)[0, 0] > 0

    def earth(self, req):
        stages = _Stages(bool(req.get("profile")), self.device)
        name = str(req["id"])
        self.earths.pop(name, None)
        marks = _Marks(self.device)
        camera = self.camera(req)
        hidden = self.hidden.get(req.get("sequence", "")) if self.skip_hidden else None
        if hidden is not None and (float(req.get("scale", 1.0)) != 1.0
                                   or tuple(hidden.shape) != (camera.height, camera.width)):
            hidden = None  # fmt: skip
        merge = None
        if self._where(req) != "all":
            earth, fill, merge = self._render_where(camera, req, hidden)
        elif hidden is not None:
            earth, fill = self.view_of(req).render_behind(
                camera, req["utc"], hidden, supersample=int(req.get("supersample", 1)))
        else:
            earth, fill = self.render(camera, req), None
        marks.end()
        on_host = self.hidden_host.get(req.get("sequence", "")) if hidden is not None else None
        self.earths[name] = (self.earth_key(req), earth, marks, (hidden, fill, merge, on_host),
                             str(req.get("sequence", "")))  # fmt: skip
        while len(self.earths) > max(self.keep_earths, 2 * len(self.views)):
            self.earths.popitem(last=False)
        stages("render")
        answer = {"id": name}
        if stages.on:
            answer["profile"] = stages.times
        return answer

    def compose(self, req, payload):
        import torch

        from . import look

        stages = _Stages(bool(req.get("profile")), self.device)
        camera = self.camera(req)
        earth, reused, marks, (hidden, fill, merge) = None, False, None, (None, None, None)
        hidden_host = None
        if req.get("earth") is not None:  # rendered ahead for this very view
            key, kept, marks, left_out, _ = self.earths.pop(str(req["earth"]), (None,) * 5)
            if key == self.earth_key(req):
                earth, reused, (hidden, fill, merge, hidden_host) = kept, True, left_out
                if stages.on:
                    stages.extra.update(marks.waited())
            elif key is not None:
                print(f"earth {req['earth']!r} was rendered for another view: rendered again",
                      file=sys.stderr, flush=True)  # fmt: skip
        if earth is None:
            earth = self.render(camera, req)
        stages("earth")
        height, width = camera.height, camera.width
        listed = opaque = None
        box = req.get("bbox")
        x0, y0, x1, y1 = (0, 0, width, height) if box is None else (int(v) for v in box)
        if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
            raise ValueError(f"bbox {box} outside the {width} x {height} frame")
        if payload is not None:
            if self.skip_hidden and earth.is_cuda:  # (before the upload: the same bytes)
                opaque = _opaque(payload, req.get("dtype", "float32"), req["shape"])
                if hidden is not None and hidden_host is not None:
                    listed = _seen(hidden_host, opaque, (x0, y0), width)
                    listed = torch.from_numpy(listed).pin_memory().to(self.device,
                                                                      non_blocking=True)
            rgba = self.upload(payload, req.get("dtype", "float32"), req["shape"])
        elif req.get("target"):
            rgba = np.ascontiguousarray(np.load(local_path(req["target"])))
            rgba = torch.as_tensor(rgba, device=earth.device).float()
        elif box is not None:
            rgba = None  # the Earth alone
        else:
            raise ValueError("compose without the engine's frame (bytes, target or bbox)")
        if rgba is not None and tuple(rgba.shape) != (y1 - y0, x1 - x0, 4):
            raise ValueError(f"the frame's shape {tuple(rgba.shape)} is not the bbox's "
                             f"{(y1 - y0, x1 - x0, 4)}")  # fmt: skip
        if fill is not None and hidden is not None:  # the pixels left out that this frame's
            # target does not hide
            need = hidden.clone()
            if rgba is not None and rgba.numel():
                need[y0:y1, x0:x1] &= ~(rgba[..., 3] >= 1)
            if not fill(need, listed):  # another view rendered since: this one again, whole
                earth, merge = self.render(camera, req), None
        if merge is not None:  # (supersample_where: the supersampled pixels in)
            if stages.on:
                stages.extra["fine_pixels"] = (0.0 if merge.mask is None else
                                               round(float(merge.mask.float().mean()), 4))
            earth = merge(earth)
        stages("upload")
        # the engine's units into the renderer's, its exposure gain undone
        # (non_blocking: a blocking copy, however small, waits for the whole queue, that is for
        # the Earth's kernel)
        to_default = torch.as_tensor(
            self.k_default / np.asarray(req.get("k_rgb", self.k_default), np.float64)
            / float(req.get("gain", 1.0)), dtype=torch.float32,
        ).to(earth.device, non_blocking=True)
        premultiplied = bool(req.get("premultiplied", False))

        def over(earth, rgba):
            alpha = rgba[..., 3].clamp(0, 1)
            colour = rgba[..., :3] if premultiplied else rgba[..., :3] * alpha[..., None]
            return earth * (1 - alpha[..., None]) + colour * (to_default), alpha

        if box is None:  # the whole frame
            composed, alpha = over(earth, rgba)
        else:  # the box over the Earth, the Earth alone elsewhere (as with a zero alpha there)
            # `earth` is exclusively owned (popped/rendered): mutate in place (no 25 MB clone)
            composed = earth
            alpha = torch.zeros((height, width), dtype=torch.float32, device=earth.device)
            if rgba is not None and rgba.numel():
                composed[y0:y1, x0:x1], alpha[y0:y1, x0:x1] = over(earth[y0:y1, x0:x1], rgba)
        stages("compose")
        r = self.renderer
        key = req.get("sequence", "")
        if self.skip_hidden and rgba is not None and rgba.numel() and composed.is_cuda:
            # for this sequence's next "earth"
            self.hidden[key] = self._hidden(rgba[..., 3] >= 1, (x0, y0), (height, width))
            self.hidden_host[key] = (None if opaque is None else
                                     (_eroded(opaque, self.hide_margin), (x0, y0)))  # fmt: skip
        else:
            self.hidden.pop(key, None)
            self.hidden_host.pop(key, None)
        if req.get("sensor") is not None:
            answer, image = self._sense(req, composed, camera, alpha)
            answer["earth_reused"] = reused
            stages("sensor")
            payload = self._sent(req, answer, image)
            stages("encode")
            if stages.on:
                answer["profile"] = {"read": self.read_ms, **stages.times, **stages.extra}
            return answer, payload
        dt, (meter, lags) = float(req.get("dt", 0.0)), self._exposure(req)
        follow = key in self.whites and dt > 0 and max(lags) > 0
        previous = self.metering.pop(key, None) if follow and self.meter_previous else None
        if previous is not None:  # the frame before's, made aside
            metered = previous if not isinstance(previous, Future) else previous.result()
        else:
            metered = meter(composed, camera, req["utc"], alpha)
        if metered is None:  # nothing to meter on: the exposure kept (or the still's)
            metered = (self.whites[key] if key in self.whites else
                       math.log2(r.white(composed, camera, req["utc"], alpha)))  # fmt: skip
        if follow:
            self.whites[key] = look.follow_exposure(self.whites[key], metered, dt, *lags)
        else:
            self.whites[key] = metered
        if self.meter_previous and max(lags) > 0:  # for this sequence's next frame
            self.metering[key] = (self._meter_aside(meter, composed, camera, req["utc"], alpha)
                                  if previous is not None else metered)  # fmt: skip
        stages("metering")
        answer = {"out": req.get("out"), "white": 2.0 ** self.whites[key], "earth_reused": reused}
        mode = req.get("reply", "png")
        out = Path(local_path(req["out"])) if req.get("out") else None
        if mode == "none" and out is not None and composed.is_cuda:
            # nothing of the image goes with the answer: made and written behind it, so that the
            # next Earth is launched at once and the GPU does not wait for this thread
            self._look_aside(out, composed, camera, req["utc"], alpha, 2.0 ** self.whites[key])
            stages("look")
            if stages.on:
                answer["profile"] = {"read": self.read_ms, **stages.times, **stages.extra}
            return answer, None
        if self._looking is not None:  # (camera_look's buffers are one per size)
            wait_futures([self._looking])
        srgb = r.to_srgb(composed, camera, req["utc"], alpha=alpha,
                         white=2.0 ** self.whites[key])  # fmt: skip
        stages("look")
        srgb = srgb.cpu().numpy() if torch.is_tensor(srgb) else np.asarray(srgb)
        stages("download")
        if mode == "png":
            import cv2

            ok, png = cv2.imencode(".png", cv2.cvtColor(srgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("PNG encoding failed")
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(png.tobytes())
            payload = png
        elif mode in ("raw", "none"):
            if out is not None:  # behind the answer
                self.files.submit(write_png, out, srgb)
            payload = srgb if mode == "raw" else None
            if mode == "raw":
                answer.update(format="rgb8", shape=list(srgb.shape))
        else:
            raise ValueError(f"unknown reply {mode!r} (png, raw or none)")
        stages("encode")
        if stages.on:
            answer["profile"] = {"read": self.read_ms, **stages.times, **stages.extra}
        return answer, payload

    def _sense(self, req, composed, camera, alpha):
        """What the sensor of the request's camera reads of the composition: (the answer, the DN
        (H, W, C) on the host)."""
        import torch

        from .sensor import Sensor, batch_of, body_seen, profile_of, sun_seen

        spec = req["sensor"]
        spec = {"profile": spec} if isinstance(spec, str) else dict(spec)
        known = {"profile", "changes", "seed", "omega_cam", "exposure_s", "sun_light",
                 "body_light", "target_mask"}  # fmt: skip
        if set(spec) - known:
            raise ValueError(f"sensor: unknown {sorted(set(spec) - known)}")
        name = str(req.get("sequence", ""))
        made = json.dumps([spec.get("profile", "navcam"), spec.get("changes"), spec.get("seed", 0),
                           np.asarray(camera.K).tolist(), camera.width, camera.height],
                          sort_keys=True)  # fmt: skip
        kept = self.sensors.get(name)
        if kept is None or kept[0] != made:
            # (each camera its own noise, whatever the seed)
            sensor = Sensor(profile_of(spec.get("profile", "navcam"), **spec.get("changes") or {}),
                            1, camera.K, device=composed.device, k_rgb=self.k_default,
                            seed=int(spec.get("seed", 0)),
                            first_env=zlib.crc32(name.encode("utf-8")) & 0x3FFFFFFF)  # fmt: skip
            kept = [made, sensor]
        elif float(req.get("dt", 0.0)) <= 0:
            kept[1].reset()
        self.sensors[name] = kept
        self.sensors.move_to_end(name)
        while len(self.sensors) > MAX_SENSORS:
            self.sensors.popitem(last=False)
            if not self.sensors_full:  # once: many cameras in turn would say it at every image
                self.sensors_full = True
                print(f"over {MAX_SENSORS} sequences with a sensor: the one unused for longest "
                      "starts again if it is asked for", file=sys.stderr, flush=True)  # fmt: skip
        sensor, given = kept[1], {}
        if spec.get("omega_cam") is not None:
            given["omega_cam"] = torch.tensor([spec["omega_cam"]], dtype=torch.float32)
        if spec.get("exposure_s") is not None:
            given["exposure_s"] = float(spec["exposure_s"])
        if spec.get("target_mask"):
            given["target_mask"] = (alpha >= 0.5)[None]
        sun, light = sun_seen(self.renderer, camera, req["utc"])
        light = light * float(spec.get("sun_light", 1.0))
        given["sun_dir"], given["sun_light"] = (torch.tensor(np.float32(v[None]))
                                                for v in (sun, light))  # fmt: skip
        share = float(spec.get("body_light", 1.0))
        if share and sensor.profile.stray_light:
            parts, light = body_seen(self.renderer, camera, req["utc"])
            given["earth_dir"], given["earth_light"] = (torch.tensor(np.float32(v[None]))
                                                        for v in (parts, share * light))
        frame = sensor.capture(batch_of(composed), **given)
        image = frame.image[0].permute(1, 2, 0)
        if sensor.profile.quantise and sensor.profile.bits <= 16:
            image = image.to(torch.int32).cpu().numpy().astype(np.uint16)
        else:
            image = image.contiguous().cpu().numpy()
        limit = frame.saturation_dn
        about = {"exposure_s": float(frame.exposure_s), "black_level_dn": frame.black_level_dn,
                 "saturation_dn": limit if math.isfinite(limit) else None,
                 "saturated_share": float(frame.saturated_share), "e_per_dn": frame.e_per_dn,
                 "episode": int(sensor.episode), "step": int(sensor.step) - 1}  # fmt: skip
        if frame.level is not None:
            about.update(level=float(frame.level), lit_share=float(frame.lit_share))
        return {"out": req.get("out"), "sensor": about}, image

    def _sent(self, req, answer, image):
        """The sensor's image as the request asks for it (see "reply"): the answer's bytes."""
        mode = req.get("reply", "png")
        out = Path(local_path(req["out"])) if req.get("out") else None
        if mode not in ("png", "raw", "none"):
            raise ValueError(f"unknown reply {mode!r} (png, raw or none)")
        if image.dtype != np.uint16 and (mode == "png" or out is not None):
            raise ValueError("a PNG needs a sensor with `quantise` and 16 bits at most: ask for "
                             "reply \"raw\"")
        if mode == "png":
            png = _png(image)
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(png.tobytes())
            return png
        if out is not None:
            self.files.submit(write_png, out, image)
        if mode == "none":
            return None
        answer.update(format="dn16" if image.dtype == np.uint16 else "dn32f",
                      shape=list(image.shape))  # fmt: skip
        return np.ascontiguousarray(image)

    def _hidden(self, opaque, origin, size):
        """The frame's pixels (`size`, bool) at least `hide_margin` pixels inside the opaque
        part of its box (`opaque`, the box's bool at `origin` = (x0, y0)): on the device."""
        import torch
        import torch.nn.functional as F

        m = self.hide_margin
        if m > 0:  # eroded: a pixel with any pixel not opaque within m (the box's outside too)
            seen = F.pad((~opaque).to(torch.float16)[None, None], (m, m, m, m), value=1.0)
            seen = F.max_pool2d(F.max_pool2d(seen, (1, 2 * m + 1), 1), (2 * m + 1, 1), 1)
            opaque = seen[0, 0] == 0
        out = torch.zeros(size, dtype=torch.bool, device=opaque.device)
        x0, y0 = origin
        out[y0 : y0 + opaque.shape[0], x0 : x0 + opaque.shape[1]] = opaque
        return out

    def _exposure(self, req):
        """The request's exposure: its metering, (composed, camera, utc, alpha) -> log2 of a
        white or None, and the follower's (lag, lag_steps, lag_steps_up), see the module's
        docstring."""
        from . import look

        r = self.renderer
        mode = req.get("exposure", "sequence")
        if mode == "sequence":
            settings = dict(req.get("metering") or {})

            def meter(composed, camera, utc, alpha):
                white = r.sequence_white(composed, camera, utc, alpha, **settings)
                return None if white is None else math.log2(white)

            if hasattr(r, "sequence_white_later"):
                meter.start = functools.partial(r.sequence_white_later, **settings)

            steps = (look.SEQUENCE_LAG_STEPS, look.SEQUENCE_LAG_STEPS_UP)
        elif mode == "frame":

            def meter(composed, camera, utc, alpha):
                return math.log2(r.white(composed, camera, utc, alpha))

            steps = (0.0, 0.0)
        else:
            raise ValueError(f"unknown exposure {mode!r} (sequence or frame)")
        lag_steps = float(req.get("lag_steps", steps[0]))
        lags = (float(req.get("lag", 0.3)), lag_steps, float(req.get("lag_steps_up", steps[1])))
        return meter, lags

    def _meter_aside(self, meter, composed, camera, utc, alpha):
        """A future of log2 of the white of this composition (`meter`'s), metered in a worker
        thread (on its own CUDA stream, after the composition's work) while the request goes
        on. Where the meter can be launched whole (`start`), its GPU work is queued here, before
        the next Earth's, and only its host part is the thread's."""
        import torch

        from ._core import GPU_SHORT_LOCK

        if self._meter_pool is None:
            self._meter_pool = ThreadPoolExecutor(1, thread_name_prefix="metering")
        if composed.is_cuda and hasattr(meter, "start"):
            finish = meter.start(composed, camera, utc, alpha)

            def finished():
                white = finish()
                return None if white is None else math.log2(white)

            return self._meter_pool.submit(finished)
        ready = None
        if composed.is_cuda:
            if self._meter_stream is None:
                self._meter_stream = torch.cuda.Stream(composed.device)
            ready = torch.cuda.Event()
            ready.record()

        def aside():
            with contextlib.ExitStack() as scope:
                if ready is not None:
                    scope.enter_context(GPU_SHORT_LOCK)  # (not during a CUDA graph's capture)
                    scope.enter_context(torch.cuda.stream(self._meter_stream))
                    self._meter_stream.wait_event(ready)
                ev = meter(composed, camera, utc, alpha)
                if ready is not None:  # its work done before the composition's memory is freed
                    self._meter_stream.synchronize()
                return ev

        return self._meter_pool.submit(aside)

    def _look_aside(self, out, composed, camera, utc, alpha, white):
        """The composition's 8-bit image made in a worker thread (on its own CUDA stream, after
        the composition's work), brought to a ring of pinned host buffers and written as the
        PNG `out` by the files' threads. A new one waits while the ring is full."""
        import torch

        from ._core import GPU_SHORT_LOCK

        if self._look_pool is None:
            self._look_pool = ThreadPoolExecutor(1, thread_name_prefix="look")
            self._look_stream = torch.cuda.Stream(composed.device)
        shape = tuple(composed.shape)
        if self._out_ring is None or tuple(self._out_ring[0][0].shape) != shape:
            self.files.flush()
            self._out_ring = [[torch.empty(shape, dtype=torch.uint8, pin_memory=True), None]
                              for _ in range(self.files.backlog + 2)]  # fmt: skip
            self._out_idx = 0
        slot = self._out_ring[self._out_idx]
        self._out_idx = (self._out_idx + 1) % len(self._out_ring)
        if slot[1] is not None:
            slot[1].result()  # wait only if this ring slot is still being written
        host = slot[0]
        ready = torch.cuda.Event()
        ready.record()

        def aside():
            with GPU_SHORT_LOCK, torch.cuda.stream(self._look_stream):  # (not during a capture)
                self._look_stream.wait_event(ready)
                srgb = self.renderer.to_srgb(composed, camera, utc, alpha=alpha, white=white)
                host.copy_(srgb, non_blocking=True)
                self._look_stream.synchronize()  # (before the composition's memory is freed)

        def write(path, looked):
            looked.result()
            write_png(path, host.numpy())

        self._looking = self._look_pool.submit(aside)
        self.files.submit(write, out, self._looking)
        slot[1] = self.files.pending[-1]

    def tcp(self, req):
        """Move to a TCP connection (see the module's docstring)."""
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # native Windows: the client is on this machine (loopback alone, see _addresses);
            # elsewhere (WSL) a Windows client reaches the VM's address: every interface, the
            # connection then checked by the request's one-off token
            default = "127.0.0.1" if sys.platform == "win32" else "0.0.0.0"
            listener.bind((req.get("bind", default), 0))
            listener.listen(4)
            self.reply({"port": listener.getsockname()[1], "hosts": _addresses(),
                        "platform": sys.platform})  # fmt: skip
            token = str(req["token"]).encode("utf-8")
            deadline = time.monotonic() + float(req.get("timeout", 10.0))
            conn, watch = None, [listener, self.rx]  # a line from the client: it gave up
            while conn is None and time.monotonic() < deadline:
                left = max(deadline - time.monotonic(), 0.01)
                try:
                    ready = select.select(watch, [], [], left)[0]
                except (OSError, ValueError):  # not a pipe select can watch (Windows)
                    watch, ready = [listener], [listener]
                if not ready:
                    break
                if listener not in ready:
                    self.rx.readline()
                    break
                listener.settimeout(left)
                try:
                    c, _ = listener.accept()
                except TimeoutError:
                    break
                c.settimeout(5.0)
                try:
                    hello = c.makefile("rb").readline(256).strip()
                except OSError:
                    hello = b""
                if hello == token:
                    conn = c
                else:
                    c.close()
        finally:
            listener.close()
        if conn is None:
            self.reply({"tcp": False})
            return
        conn.settimeout(None)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
            with contextlib.suppress(OSError):
                conn.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
        self.reply({"tcp": True})  # the last answer where the request came from
        self.rx = conn.makefile("rb", buffering=1 << 20)
        self.tx = conn.makefile("wb", buffering=1 << 20)
        self.conn = conn

    def shm(self, req):
        """Attach to a local SharedMemory ring created by a same-host client."""
        from multiprocessing import shared_memory

        old, self._shm = self._shm, None
        if old is not None:
            with contextlib.suppress(Exception):
                old.close()
        self._shm = shared_memory.SharedMemory(name=str(req["name"]), create=False)
        return {"shm": True}
