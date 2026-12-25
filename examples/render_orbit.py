"""A whole low orbit as a video: a camera on a circular orbit looking ahead and down past the
horizon (as from a station's window), one frame every `--step` seconds of the orbit.

    python examples/render_orbit.py --globe <globe> --output <folder> [--frames 1800]

The orbit: circular at `--altitude` km above the equatorial radius, inclined `--inclination`
deg, its ascending node over longitude `--node-lon` at `--start` (UTC). The camera looks
along the velocity pitched `--pitch` deg below the local horizontal (the horizon, 20.4 deg below
it from 420 km, then sits in the top quarter of a 24 mm frame). The exposure is the automatic
one planned over the whole sequence (`look.plan_exposure`, from a fast metering pass of every
frame at `--meter-scale` of the size): smooth, without the lag of a camera that follows it,
the night darker than the day (`--night-white`), metered on the ground only (an Earth
camera: the limb's glow and the rising Sun burn out rather than black out the ground) and
with its brightest 3 % kept below 1.2 times the white (`look.sequence_meter`).

Nothing but the render waits on the GPU's loop: each frame's 8-bit image is copied to the host
asynchronously and handed to writer threads, which save it (`--images`, JPEG by default, one
by one with frames.json, so an interrupted run resumes) and feed it raw to ffmpeg, encoding
the video while the next frames render (`--video stream`): in segments of `--segment` frames
(video/seg_*.mp4, each finished on its own: a resumed run only redoes the unfinished one), joined
into orbit.mp4 at the end without encoding again. `--encoder`: libx264 (default, `--crf`,
`--x264-preset`) or NVIDIA's encoder (h264_nvenc, hevc_nvenc; `--qp`), much faster on the CPU.
`--video end`: as before, the video encoded from the saved images once they are all there.
`--images none` (with `--video stream`): only the video (a run then works in whole segments).
`--renderer fast`: the monolithic GPU kernel (orbital_worlds.fast) for the frames and the
metering, instead of the PyTorch renderer; `--quality realtime` with it: its real-time tier
(`orbital_worlds.fast.RealtimeOptions`).
"""

import argparse
import contextlib
import json
import math
import queue
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch

from orbital_worlds import Camera, EarthRenderer, look
from orbital_worlds.frames import as_utc, eci_to_ecef

MU = 3.986004418e14  # m^3 s^-2
EQUATORIAL_RADIUS = 6378137.0
POLAR_RADIUS = 6356752.314245


def orbit_state(t, a, inclination, raan, u0):
    """ECI position and velocity (m, m/s) at t seconds on the circular orbit."""
    n = math.sqrt(MU / a**3)
    u = u0 + n * t
    ci, si, co, so = math.cos(inclination), math.sin(inclination), math.cos(raan), math.sin(raan)
    p = np.array([co * math.cos(u) - so * math.sin(u) * ci,
                  so * math.cos(u) + co * math.sin(u) * ci,
                  math.sin(u) * si])  # fmt: skip
    q = np.array([-co * math.sin(u) - so * math.cos(u) * ci,
                  -so * math.sin(u) + co * math.cos(u) * ci,
                  math.cos(u) * si])  # fmt: skip
    return a * p, a * n * q


def camera_at(position, velocity, pitch, width, height, hfov):
    """A camera (ECI) at `position` looking along `velocity` pitched down by `pitch` (rad)."""
    up = position / np.linalg.norm(position)
    ahead = velocity - (velocity @ up) * up
    ahead /= np.linalg.norm(ahead)
    z = math.cos(pitch) * ahead - math.sin(pitch) * up
    down = -(up - (up @ z) * z)
    down /= np.linalg.norm(down)
    x = np.cross(down, z)
    f = width / 2 / math.tan(math.radians(hfov) / 2)
    k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    return Camera(position, np.stack([x, down, z], axis=1), k, width, height, frame="eci")


def ground_mask(cam, when):
    """Pixels (H, W) whose ray meets the WGS84 ellipsoid (the limb's glow and the Sun just
    above the horizon are not ground)."""
    position, rotation = cam.in_ecef(when)
    v, u = np.mgrid[0 : cam.height, 0 : cam.width] + 0.5
    rays = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1],
                     np.ones_like(u)], axis=-1) @ rotation.T  # fmt: skip
    squash = np.array([1.0, 1.0, EQUATORIAL_RADIUS / POLAR_RADIUS])  # the ellipsoid: a sphere
    o, d = position * squash, rays * squash
    a2 = (d * d).sum(-1)
    b = (d @ o) / a2
    return (b * b - (o @ o - EQUATORIAL_RADIUS**2) / a2 > 0) & (b < 0)


ENCODERS = ("libx264", "h264_nvenc", "hevc_nvenc")


def encoder_args(a, raw):
    """ffmpeg's output options of the video's encoder (yuv420p, as the JPEGs' video was).
    `raw`: fed the frames themselves rather than their JPEGs: x264 at crf 16 by default there
    (crf 18 from the JPEGs spends more bits on their noise: crf 16 on the frames matches its
    PSNR against the frames at the same bitrate)."""
    if a.encoder == "libx264":
        crf = a.crf if a.crf is not None else (16 if raw else 18)
        out = ["-c:v", "libx264", "-crf", str(crf), "-preset", a.preset]
    else:  # constant quantiser, the slowest (best) preset: still far above real time
        out = ["-c:v", a.encoder, "-preset", "p7", "-tune", "hq", "-rc", "constqp", "-qp",
               str(a.qp), "-bf", "3"]  # fmt: skip
        out += ["-tag:v", "hvc1"] if a.encoder == "hevc_nvenc" else []
    out += ["-threads", str(a.encoder_threads)] if a.encoder_threads else []
    return out + ["-pix_fmt", "yuv420p"]


def encoder_works(ffmpeg, a):
    """Whether ffmpeg encodes with `a.encoder` here (NVENC needs the driver's library)."""
    test = subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i",
                           "testsrc=size=256x256:rate=1", "-frames:v", "2",
                           *encoder_args(a, True), "-f", "null", "-"],
                          capture_output=True)  # fmt: skip
    return test.returncode == 0


class Segments:
    """The video in segments of `size` frames (video/seg_<first frame>.mp4), each encoded by an
    ffmpeg fed raw BGR frames on its standard input; finished when its file is there. `args`:
    the encoder's options for raw frames, `args_images` for the saved images."""

    def __init__(self, folder, size, frames, fps, ffmpeg, args, args_images, width, height):
        self.folder, self.size, self.frames, self.fps = folder, size, frames, fps
        self.ffmpeg, self.args, self.args_images = ffmpeg, args, args_images
        self.shape = (height, width, 3)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.proc = None  # (segment, process, next frame expected)
        self.closing = []  # threads finishing segments (the encoder's last frames, the file)
        self.feed_s = 0.0

    def of(self, i):
        return i // self.size

    def span(self, k):
        return range(k * self.size, min((k + 1) * self.size, self.frames))

    def path(self, k):
        return self.folder / f"seg_{k * self.size:05d}.mp4"

    def done(self, k):
        return self.path(k).exists()

    def open(self, k):
        self.abort()
        h, w, _ = self.shape
        part = self.path(k).with_suffix(".mp4.part")
        cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-framerate", str(self.fps), "-i", "-", *self.args,
               "-f", "mp4", str(part)]  # fmt: skip
        self.proc = (k, subprocess.Popen(cmd, stdin=subprocess.PIPE), self.span(k).start)

    def feed(self, i, bgr):
        """Frame i (H, W, 3 uint8 BGR) to the open segment, if it is the one it expects; the
        segment is finished after its last frame."""
        if self.proc is None or self.proc[2] != i:
            return
        k, proc, _ = self.proc
        t = time.perf_counter()
        try:
            proc.stdin.write(memoryview(np.ascontiguousarray(bgr)).cast("B"))
        except (BrokenPipeError, OSError):
            print(f"the encoder of segment {k} stopped: it will be encoded again", flush=True)
            self.abort()
            return
        self.feed_s += time.perf_counter() - t
        self.proc = (k, proc, i + 1)
        if i + 1 == self.span(k).stop:  # finished while the next segment's frames come
            proc.stdin.close()

            def finish(k=k, proc=proc):
                if proc.wait() == 0:
                    self.path(k).with_suffix(".mp4.part").replace(self.path(k))

            self.closing.append(threading.Thread(target=finish))
            self.closing[-1].start()
            self.proc = None

    def abort(self):
        """The open segment left unfinished (encoded again on resuming)."""
        if self.proc is not None:
            _, proc, _ = self.proc
            proc.stdin.close()
            proc.wait()
            self.proc = None

    def wait(self):
        """Until the finished segments are written."""
        for thread in self.closing:
            thread.join()
        self.closing = []

    def from_images(self, k, pattern):
        """Segment k encoded from the saved images (`pattern`: ffmpeg's, frame_%05d.jpg)."""
        part = self.path(k).with_suffix(".mp4.part")
        span = self.span(k)
        subprocess.run([self.ffmpeg, "-y", "-loglevel", "error", "-framerate", str(self.fps),
                        "-start_number", str(span.start), "-i", pattern, "-frames:v",
                        str(len(span)), *self.args_images, "-f", "mp4", str(part)],
                       check=True)  # fmt: skip
        part.replace(self.path(k))

    def join(self, out):
        """The segments joined into `out` (no encoding)."""
        listing = self.folder / "segments.txt"
        n = self.of(self.frames - 1) + 1
        listing.write_text("".join(f"file '{self.path(k).name}'\n" for k in range(n)),
                           encoding="utf-8")  # fmt: skip
        subprocess.run([self.ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out)],
                       check=True)  # fmt: skip


class Sink:
    """Frames off the render loop: each frame's image (a uint8 tensor on the GPU, RGB) is copied
    into one of a few pinned host buffers without waiting, then a thread takes them in order
    (once the copy is done), saves the images with `writers` threads and feeds the video. A
    frame already saved is fed from its file. Waits only when every buffer is in use."""

    def __init__(self, shape, writers, save, segments, on_saved, pinned):
        self.save, self.segments, self.on_saved = save, segments, on_saved
        self.slots = queue.Queue()
        for _ in range(writers + 3):
            self.slots.put(torch.empty(shape, dtype=torch.uint8, pin_memory=pinned))
        self.pool = ThreadPoolExecutor(writers)
        self.items = queue.Queue(maxsize=writers + 3)
        self.error = None
        self.stats = {"wait_slot_s": 0.0, "save_s": 0.0}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def frame(self, i, image, extra):
        """Frame i: `image` (H, W, 3 uint8 tensor, RGB) of the current CUDA stream."""
        self._check()
        t = time.perf_counter()
        slot = self.slots.get()
        self.stats["wait_slot_s"] += time.perf_counter() - t
        slot.copy_(image.flip(-1), non_blocking=True)  # BGR, as OpenCV and the encoder take
        done = None
        if image.is_cuda:
            done = torch.cuda.Event()
            done.record()
        self.items.put(("frame", i, slot, done, extra))

    def saved(self, i, path):
        """Frame i, already saved at `path`: to the video only."""
        self._check()
        self.items.put(("saved", i, path))

    def open_segment(self, k):
        """Start encoding segment k (its frames follow in order)."""
        self._check()
        self.items.put(("open", k))

    def close(self):
        self.items.put(None)
        self.thread.join()
        self.pool.shutdown()
        self._check()

    def _check(self):
        if self.error is not None:
            raise RuntimeError("a frame's writer failed") from self.error

    def _run(self):
        try:
            while (item := self.items.get()) is not None:
                if item[0] == "open":
                    self.segments.open(item[1])
                    continue
                if item[0] == "saved":
                    if self.segments is not None:
                        self.segments.feed(item[1], cv2.imread(str(item[2])))
                    continue
                _, i, slot, done, extra = item
                if done is not None:
                    done.synchronize()
                image = slot.numpy()
                left = [1]
                lock = threading.Lock()

                def release(slot=slot, left=left, lock=lock):
                    with lock:
                        left[0] -= 1
                        if left[0] == 0:
                            self.slots.put(slot)

                if self.save is not None:
                    left[0] += 1

                    def write(i=i, image=image, extra=extra, release=release):
                        try:
                            t = time.perf_counter()
                            self.save(i, image)
                            self.stats["save_s"] += time.perf_counter() - t
                            self.on_saved(i, extra)
                        except BaseException as e:  # noqa: BLE001 (reported by the loop)
                            self.error = e
                        finally:
                            release()

                    self.pool.submit(write)
                else:
                    self.on_saved(i, extra)
                if self.segments is not None:
                    self.segments.feed(i, image)
                release()
            if self.segments is not None:
                self.segments.abort()  # an unfinished segment: encoded again on resuming
                self.segments.wait()
        except BaseException as e:  # noqa: BLE001
            self.error = e


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--tiles", help="a tiled product (data.tiles): full resolution where the "
                   "camera looks, instead of a patch")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", default="2026-09-22T21:34:00Z", help="UTC at the ascending node")
    p.add_argument("--altitude", type=float, default=420.0, help="km")
    p.add_argument("--inclination", type=float, default=50.0, help="deg")
    p.add_argument("--node-lon", type=float, default=-150.0, help="deg, the ascending node")
    p.add_argument("--frames", type=int, default=1800)
    p.add_argument("--step-s", type=float,
                   help="orbit seconds between frames (default: the period / frames, a whole "
                   "orbit); 1 / fps for the real speed")
    p.add_argument("--offset-s", type=float, default=0.0,
                   help="orbit seconds after the ascending node of the first frame")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--hfov", type=float, default=73.7, help="deg (24 mm on full frame)")
    p.add_argument("--pitch", type=float, default=32.0, help="deg below the horizontal")
    p.add_argument("--sigma", type=float, default=2.0,
                   help="frames over which the planned exposure is smoothed")
    p.add_argument("--night-white", type=float, default=look.SEQUENCE_NIGHT_WHITE,
                   help="the exposure's floor at night (lower: brighter nights)")
    p.add_argument("--dusk", type=float, default=look.SEQUENCE_DUSK,
                   help="share of a twilight's darkening the exposure follows (1: all of it)")
    p.add_argument("--meter-scale", type=float, default=0.2,
                   help="the metering pass's image size relative to the frames'")
    p.add_argument("--vram", type=float, help="GPU memory budget, GB")
    p.add_argument("--scale", type=float, default=1.0,
                   help="rays at this fraction of the resolution, resampled up (render's scale)")
    p.add_argument("--renderer", choices=("exact", "fast"), default="exact",
                   help="exact: the PyTorch renderer; fast: its monolithic GPU kernel "
                   "(orbital_worlds.fast, needs NVIDIA Warp)")
    p.add_argument("--quality", choices=("exact", "realtime"), default="exact",
                   help="with --renderer fast: its estimator, exact or realtime")
    p.add_argument("--images", choices=("jpg", "png", "none"), default="jpg",
                   help="the frames saved one by one (none: only the video)")
    p.add_argument("--video", choices=("stream", "end", "none"), default="stream",
                   help="stream: encoded while rendering, in segments; end: from the saved "
                   "images once they are all there")
    p.add_argument("--segment", type=int, default=300, help="frames a video segment")
    p.add_argument("--encoder", choices=ENCODERS, default="libx264")
    p.add_argument("--encoder-threads", type=int, default=0, help="0: ffmpeg's choice")
    p.add_argument("--writers", type=int, default=3, help="threads saving the images")
    p.add_argument("--jpeg-quality", type=int, default=92, help="of the frames")
    p.add_argument("--crf", type=int,
                   help="x264 quality (lower: better; default 16 fed the frames, 18 the JPEGs)")
    p.add_argument("--x264-preset", "--preset", dest="preset", default="medium",
                   help="libx264's preset (slow: smaller, better; NVENC takes its own, p7); "
                   "--preset is its former name, still accepted")
    p.add_argument("--qp", type=int, default=18, help="NVENC's quantiser (lower: better)")
    p.add_argument("--prefetch", type=int, default=8,
                   help="frames ahead whose tiled patch is assembled meanwhile (with --tiles and "
                   "--renderer exact; the fast one foresees its patches by itself)")
    p.add_argument("--only", help="frames to render now (a smoke test): 'a:b' or 'i,j,k'")
    a = p.parse_args()
    if a.images == "none" and a.video != "stream":
        p.error("--images none needs --video stream")
    a.output.mkdir(parents=True, exist_ok=True)
    start = as_utc(a.start)
    radius = EQUATORIAL_RADIUS + 1000.0 * a.altitude
    period = 2 * math.pi * math.sqrt(radius**3 / MU)
    step = period / a.frames if a.step_s is None else a.step_s
    # the ascending node over node_lon at the start: its ECI direction
    node_ecef = np.array([math.cos(math.radians(a.node_lon)),
                          math.sin(math.radians(a.node_lon)), 0.0])  # fmt: skip
    node = eci_to_ecef(start).T @ node_ecef
    raan = math.atan2(node[1], node[0])
    inclination = math.radians(a.inclination)
    log_path = a.output / "frames.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log_lock = threading.Lock()
    here = Path(__file__).resolve().parent
    git = ["git", "-C", str(here)]
    meta = {"start": str(start), "period_s": period, "step_s": step, "frames": a.frames,
            "fps": a.fps, "args": {k: str(v) for k, v in vars(a).items()},
            "commit": subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
            "git_dirty": bool(subprocess.run(git + ["status", "--porcelain"],
                                             capture_output=True, text=True).stdout.strip()),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
    (a.output / "run.json").write_text(json.dumps(meta, indent=1))
    ffmpeg = shutil.which("ffmpeg")
    if a.video != "none" and ffmpeg and not encoder_works(ffmpeg, a):
        print(f"ffmpeg cannot encode with {a.encoder} here: libx264 instead", flush=True)
        a.encoder = "libx264"
    t0 = time.time()
    # fast: the warp backend, which prefetches its tiled patches by itself (auto_prefetch)
    fast = a.renderer == "fast"
    r = EarthRenderer(a.globe, a.patch, vram_gb=a.vram, tiles=a.tiles,
                      backend="warp" if fast else "torch", quality=a.quality if fast else "exact")
    render = r.render
    print(f"loaded in {time.time() - t0:.1f} s; plan {r.memory_plan}; period {period / 60:.1f} "
          f"min, a frame every {step:.2f} s", flush=True)  # fmt: skip
    wanted = list(range(a.frames))
    if a.only:
        wanted = (list(range(*(int(x) for x in a.only.split(":")))) if ":" in a.only
                  else [int(x) for x in a.only.split(",")])  # fmt: skip

    def view(i, scale=1.0):
        t = a.offset_s + i * step
        when = start + timedelta(seconds=t)
        pos, vel = orbit_state(t, radius, inclination, raan, 0.0)
        w, h = max(16, round(a.width * scale)), max(16, round(a.height * scale))
        return when, pos, camera_at(pos, vel, math.radians(a.pitch), w, h, a.hfov)

    # the exposure planned over the whole sequence from a fast metering pass of every frame
    # (look.plan_exposure): no lag, so no black dusk nor burnt dawn
    meter_path = a.output / "metering.json"
    metering = json.loads(meter_path.read_text()) if meter_path.exists() else {}
    t0 = time.time()
    tiled, r.tiled = r.tiled, None  # small frames: the global layer is enough to meter
    todo = [i for i in range(a.frames) if str(i) not in metering]

    # what depends on the view only is prepared a few frames ahead by threads (the GPU's part
    # on a stream of their own: its checks do not wait for the renders)
    side = torch.cuda.Stream(r.device) if r.device.type == "cuda" else None

    def meter_view(i):
        when, _, cam = view(i, a.meter_scale)
        ground = ground_mask(cam, when)
        with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
            cosine = r.sun_cosine(cam, when)  # EarthRenderer.white's, without the image
        return when, cam, ground, cosine

    if todo:  # once here first: PyTorch's lazy initialisations are not for threads
        meter_view(todo[0])
    with ThreadPoolExecutor(2) as cpu:
        ahead = [cpu.submit(meter_view, i) for i in todo[:4]]
        for n, i in enumerate(todo):
            if n + 4 < len(todo):
                ahead.append(cpu.submit(meter_view, todo[n + 4]))
            when, cam, ground, cosine = ahead[n].result()
            ahead[n] = None
            rad = render(cam, when, as_tensor=True)
            # metered on the ground only: the limb's glow and the Sun do not set the exposure
            # of an Earth camera (at dawn the ground stays seen, the rising Sun burns out)
            on_ground = rad[torch.as_tensor(ground, device=rad.device)]
            if ground.any():  # EarthRenderer.white of the ground's radiance
                white = look.earth_white(on_ground, cosine,
                                         k_luminance=r.camera_model.k_luminance,
                                         balance=r.balance(on_ground))  # fmt: skip
                metering[str(i)] = look.sequence_meter(on_ground, white)
            else:
                metering[str(i)] = None
            if i % 100 == 0:
                meter_path.write_text(json.dumps(metering))
    meter_path.write_text(json.dumps(metering))
    r.tiled = tiled
    whites = look.plan_exposure([metering[str(i)] for i in range(a.frames)], a.sigma,
                                a.night_white, a.dusk)  # fmt: skip
    print(f"metered in {time.time() - t0:.1f} s", flush=True)

    # what is there already: the images (logged in frames.json) and the video's segments
    def image_path(i):
        return a.output / f"frame_{i:05d}.{a.images}"

    segments = None
    if a.video == "stream" and ffmpeg:
        segments = Segments(a.output / "video", a.segment, a.frames, a.fps, ffmpeg,
                            encoder_args(a, True), encoder_args(a, False), a.width,
                            a.height)  # fmt: skip
    if a.images == "none":
        if segments is None:
            raise SystemExit("--images none: no ffmpeg found to encode the video")
        # only whole segments can be made: those of the frames asked for
        wanted = sorted({j for i in wanted for j in segments.span(segments.of(i))})

    def done(i):
        if a.images == "none":
            return segments.done(segments.of(i))
        return image_path(i).exists() and str(i) in log

    todo = [i for i in wanted if not done(i)]
    # the segments fed while rendering: unfinished, each of their frames rendered now or saved
    streamed = set()
    if segments is not None:
        now = set(todo)
        for k in sorted({segments.of(i) for i in todo}):
            if not segments.done(k) and all(j in now or (a.images != "none" and done(j))
                                            for j in segments.span(k)):  # fmt: skip
                streamed.add(k)
        order = sorted(now | {j for k in streamed for j in segments.span(k)})
    else:
        order = todo

    def save(i, image):
        params = ([cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality] if a.images == "jpg"
                  else [cv2.IMWRITE_PNG_COMPRESSION, 1])  # fmt: skip
        if not cv2.imwrite(str(image_path(i)), image, params):
            raise OSError(f"could not write {image_path(i)}")

    def on_saved(i, extra):
        when, white, metered, pos = extra
        ecef = eci_to_ecef(when) @ pos
        lat = math.degrees(math.asin(ecef[2] / np.linalg.norm(ecef)))
        with log_lock:
            log[str(i)] = {"utc": str(when), "white": white, "metered": metered,
                           "lat": round(lat, 2),
                           "lon": round(math.degrees(math.atan2(ecef[1], ecef[0])), 2)}
            if i % 20 == 0:
                log_path.write_text(json.dumps(log))

    sink = Sink((a.height, a.width, 3), a.writers, None if a.images == "none" else save,
                segments, on_saved, pinned=r.device.type == "cuda")  # fmt: skip
    # the tiled patch of `prefetch` frames ahead, assembled while this one renders. Asked for
    # after a frame's render and before the next one's, as the patch a frame takes depends on
    # the order of these calls: asked meanwhile by a thread on the side stream, while the GPU
    # renders (its checks wait for their own work only)
    helper = ThreadPoolExecutor(1)

    def prefetch_for(i):
        ahead = min(i + a.prefetch, a.frames - 1)
        if r.tiled is None or r.auto_prefetch or a.prefetch <= 0 or ahead <= i:
            return  # (two prefetches would take turns: one patch is assembled at a time)
        when_ahead, _, cam_ahead = view(ahead)
        if side is None:
            r.prefetch(cam_ahead, when_ahead)
            return
        with torch.cuda.stream(side):
            r.prefetch(cam_ahead, when_ahead)
        side.synchronize()

    times = []
    last = order[-1] if order else None
    rendered = set(todo)
    following = dict(zip(todo, todo[1:], strict=False))  # the next frame rendered
    asked = None
    for i in order:
        if segments is not None and segments.of(i) in streamed and i % a.segment == 0:
            sink.open_segment(segments.of(i))
        if i not in rendered:
            sink.saved(i, image_path(i))
            continue
        when, pos, cam = view(i)
        t = time.time()
        if asked is None:
            prefetch_for(i)
        else:
            asked.result()
        rad = render(cam, when, as_tensor=True, scale=a.scale)  # on the GPU for the look
        asked = helper.submit(prefetch_for, following[i]) if i in following else None
        white, metered = whites[i], metering[str(i)]
        image = r.to_srgb(rad, cam, when, white=white)
        del rad
        sink.frame(i, image, (when, white, metered, pos))
        del image
        times.append(time.time() - t)
        if i % 20 == 0 or i == last:
            mean = sum(times[-20:]) / len(times[-20:])
            left = len(todo) - len(times)
            print(f"frame {i}/{last}  {mean:.2f} s/frame  ~{mean * left / 60:.1f} min left",
                  flush=True)  # fmt: skip
    helper.shutdown()
    sink.close()
    log_path.write_text(json.dumps(log))
    stats = {k: round(v, 2) for k, v in sink.stats.items()}
    if segments is not None:
        stats["video_feed_s"] = round(segments.feed_s, 2)
    print("writers:", stats, flush=True)
    if not a.only and a.video != "none" and ffmpeg:
        complete = a.images != "none" and all(image_path(i).exists() for i in range(a.frames))
        video = a.output / "orbit.mp4"
        if a.video == "end" and complete:
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                            str(a.output / f"frame_%05d.{a.images}"), *encoder_args(a, False),
                            str(video)], check=True)  # fmt: skip
            print("video", video)
        elif segments is not None:
            n = segments.of(a.frames - 1) + 1
            for k in range(n):  # segments not streamed (frames from an earlier run)
                if not segments.done(k) and complete:
                    segments.from_images(k, str(a.output / f"frame_%05d.{a.images}"))
            if all(segments.done(k) for k in range(n)):
                segments.join(video)
                print("video", video)
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (a.output / "run.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
