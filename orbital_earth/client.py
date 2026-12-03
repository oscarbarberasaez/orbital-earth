"""Clients, with the standard library and NumPy alone:

- `EarthServer`: `orbital-earth serve` (orbital_earth.server), the Earth's light and the Earth
  itself made in the loop for an engine without PyTorch (Blender, MuJoCo);
- `EngineSession`: an engine example run as a subprocess by your simulation, fed one step at a
  time (orbital_earth.steps) and answering with what it rendered: a closed loop.

    from orbital_earth.client import EarthServer

    server = EarthServer(EarthServer.wsl_command("~/venv/bin/python", "~/earth/globe"))
    server.environment(frame, utc, width=512, out="C:/runs/sim/env/env00003.hdr")
    server.compose(world_from_camera, K, width, height, frame, utc, rgba, k_rgb,
                   out="frame.png", gain=1.0, dt=0.1, scale=0.5)
    server.close()
"""

import contextlib
import json
import os
import secrets
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

__all__ = ["EarthServer", "EarthLightLoop", "EngineSession"]


def _check_quality(quality):
    if quality not in (None, "exact", "realtime"):
        raise ValueError(f"quality: exact or realtime, not {quality!r}")


class EarthServer:
    """`orbital-earth serve` started as a subprocess (`command`: a list, or a command line).
    Requests go out in order and their answers come back in order; a request can be sent ahead
    and its answer collected later (`environment_async`, `earth`), so the server works while
    the engine renders. Frames travel through the pipe, not through files; with `transport`
    "tcp" (or "auto") through a TCP connection to the server's address instead when one can be
    made (through WSL: the VM's, several times faster than the pipe through wsl.exe), else
    through the pipe (`self.transport` says which)."""

    def __init__(self, command, transport="pipe"):
        if isinstance(command, str):
            command = command if os.name == "nt" else shlex.split(command)
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._rx, self._tx, self._sock = self.proc.stdout, self.proc.stdin, None
        self._next, self._pending, self._done, self._arrived = 0, [], {}, {}
        self._earths, self._earth_count = {}, 0
        self.write_errors = []  # files the server could not write
        ready = self._read_one()
        self.k_rgb = ready["k_rgb"]  # the units of its maps
        self.protocol = int(ready.get("protocol", 1))
        self.transport = "pipe"
        if transport in ("tcp", "auto") and self.protocol >= 2:
            self._connect_tcp()
        elif transport not in ("pipe", "tcp", "auto"):
            raise ValueError(f"unknown transport {transport!r} (pipe, tcp or auto)")

    @classmethod
    def start(cls, globe, python="python3", tiles=None, vram=None, wsl=None, transport=None,
              quality=None, tiled_px=None):  # fmt: skip
        """Serve `globe` (and `tiles`: paths as the server sees them) with `python`: through WSL
        on Windows (`wsl` default True there), else a local subprocess. `transport` (default:
        "auto" through WSL, else "pipe"): see the class. `quality`: the warp backend's
        estimator, "exact" (the server's default) or "realtime". `tiled_px`: the side (texels)
        of the patch assembled from `tiles` (default: the server's, at most 4096)."""
        _check_quality(quality)
        wsl = os.name == "nt" if wsl is None else wsl
        transport = transport or ("auto" if wsl else "pipe")
        if wsl:
            return cls(cls.wsl_command(python, globe, tiles=tiles, vram=vram, quality=quality,
                                       tiled_px=tiled_px), transport)  # fmt: skip
        command = [python, "-m", "orbital_earth", "serve", "--globe", str(globe)]
        command += ["--tiles", str(tiles)] if tiles else []
        command += ["--vram", str(vram)] if vram else []
        command += ["--quality", quality] if quality else []
        command += ["--tiled-px", str(int(tiled_px))] if tiled_px else []
        return cls(command, transport)

    def _connect_tcp(self, timeout=1.5):
        """Move to a TCP connection to the server (its "tcp" request); the pipe if none."""
        token = secrets.token_hex(16)
        try:
            offer = self.request(op="tcp", token=token, timeout=10.0)
        except RuntimeError as e:
            print(f"orbital-earth serve: no TCP ({e}); through the pipe", file=sys.stderr)
            return
        hosts = offer.get("hosts", [])
        if os.name == "nt" and offer.get("platform") != "win32":
            # Windows' localhost forwarding into WSL stalls tens of ms: the VM's address only
            hosts = [h for h in hosts if not h.startswith("127.")]
        sock = None
        for host in hosts[:3]:
            try:
                sock = socket.create_connection((host, int(offer["port"])), timeout=timeout)
                sock.sendall(token.encode("utf-8") + b"\n")
                break
            except OSError:
                sock = None
        if sock is None:  # an empty line: the server stops waiting for a connection
            self._tx.write(b"\n")
            self._tx.flush()
        verdict = self._read_one()  # on the pipe, whatever happened
        if sock is not None and verdict.get("tcp"):
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._sock = sock
            self._rx = sock.makefile("rb", buffering=1 << 20)
            self._tx = sock.makefile("wb", buffering=1 << 20)
            self.transport = f"tcp {sock.getpeername()[0]}"
        else:
            if sock is not None:
                sock.close()
            print("orbital-earth serve: no TCP connection; through the pipe", file=sys.stderr)

    @staticmethod
    def wsl_command(python, globe, repo=None, tiles=None, vram=None, quality=None,
                    tiled_px=None):
        """The command line that serves from WSL, for an engine on Windows: `python` the WSL
        Python with orbital-earth's requirements, `globe` (and `tiles`) WSL paths, `repo` this
        repository (default: where this module is, as WSL sees it), `quality` and `tiled_px` as
        in start."""
        _check_quality(quality)
        if repo is None:
            repo = Path(__file__).resolve().parents[1]
            drive, rest = str(repo)[0].lower(), str(repo)[2:].replace("\\", "/")
            repo = f"/mnt/{drive}{rest}"
        serve = f"PYTHONPATH={repo} {python} -m orbital_earth serve --globe {globe}"
        if tiles:
            serve += f" --tiles {tiles}"
        if vram:
            serve += f" --vram {vram}"
        if quality:
            serve += f" --quality {quality}"
        if tiled_px:
            serve += f" --tiled-px {int(tiled_px)}"
        return ["wsl", "bash", "-lc", f"cd {repo} && {serve}"]

    # the protocol: a JSON line, then `payload` bytes if it says so; answers the same way

    def _read_exact(self, n):
        buf = bytearray(n)
        view, pos = memoryview(buf), 0
        while pos < n:
            k = self._rx.readinto(view[pos:])
            if not k:
                raise RuntimeError(f"orbital-earth serve ended (exit {self.proc.poll()})")
            pos += k
        return bytes(buf) if n < (1 << 16) else buf

    def _read_one(self):
        line = self._rx.readline()
        if not line:
            raise RuntimeError(f"orbital-earth serve ended (exit {self.proc.poll()})")
        message = json.loads(line)
        if message.get("payload"):
            message["_payload"] = self._read_exact(int(message["payload"]))
        if message.get("write_errors"):
            self.write_errors += message["write_errors"]
            print("orbital-earth serve could not write:", *message["write_errors"],
                  file=sys.stderr, flush=True)  # fmt: skip
        return message

    def send(self, payload=None, **req):
        """Send a request (and its bytes: bytes, a memoryview or a C-contiguous array) without
        waiting: a ticket for `wait`."""
        if isinstance(payload, np.ndarray):
            payload = memoryview(np.ascontiguousarray(payload)).cast("B")
        if payload is not None:
            req["payload"] = len(payload)
        self._tx.write(json.dumps(req).encode("utf-8") + b"\n")
        if payload is not None:
            self._tx.write(payload)
        self._tx.flush()
        ticket, self._next = self._next, self._next + 1
        self._pending.append(ticket)
        return ticket

    def _collect(self, ticket):
        while ticket not in self._done:
            t = self._pending.pop(0)
            self._done[t] = message = self._read_one()
            arrived = self._arrived.pop(t, None)
            if arrived is not None:
                arrived(message)
        return self._done.pop(ticket)

    def on_answer(self, ticket, fn):
        """Call `fn(answer)` (in this thread) as soon as the answer to `ticket` is read, while
        waiting for this or a later request: a map's answer arrives while the client waits
        for its frame's composition, and can be put to use from there."""
        if ticket in self._done:
            fn(self._done[ticket])
        else:
            self._arrived[ticket] = fn

    def wait(self, ticket):
        """The answer to a request sent before (the earlier ones read and kept on the way)."""
        message = self._collect(ticket)
        if "error" in message:
            raise RuntimeError(f"orbital-earth serve: {message['error']}")
        return message

    def request(self, payload=None, **req):
        return self.wait(self.send(payload, **req))

    def _environment_request(self, frame, utc, width, out, raw=False):
        req = {"op": "environment", "position_ecef": np.asarray(frame.origin).tolist(),
               "axes": np.asarray(frame.axes).tolist(), "utc": str(utc), "width": int(width),
               "out": str(out)}  # fmt: skip
        if raw:  # the map's floats in the answer too (a server that cannot ignores it)
            req["reply"] = "raw"
        return req

    @staticmethod
    def environment_map(answer):
        """The map an "environment" answer carries ((H, W, 3) float32, its rows top first, in
        the server's units), None if it carries none (read its file: stage.read_hdr)."""
        data = answer.get("_payload")
        if data is None:
            return None
        dtype = np.dtype(answer.get("dtype", "float32"))
        return np.frombuffer(data, dtype).reshape(answer["shape"]).astype(np.float32, copy=False)

    def environment(self, frame, utc, width, out):
        """The Earth's light at the stage `frame`'s origin and in its axes at `utc`, written to
        `out` (.hdr, its .json beside it, in this server's units k_rgb)."""
        return self.request(**self._environment_request(frame, utc, width, out))["out"]

    def environment_async(self, frame, utc, width, out, raw=False):
        """`environment` sent ahead: its `.result()` waits for the map (the server makes it
        while the engine renders), its `.on_ready(fn)` calls `fn(path, map)` as soon as its
        answer is read (`map`: with `raw`, the map's floats if the server sends them, else
        None)."""
        server = self
        ticket = self.send(**self._environment_request(frame, utc, width, out, raw))

        class Pending:
            def result(self):
                return server.wait(ticket)["out"]

            def on_ready(self, fn):
                def arrived(answer):
                    if "error" not in answer:  # (result() raises it)
                        fn(answer["out"], server.environment_map(answer))

                server.on_answer(ticket, arrived)

        return Pending()

    @staticmethod
    def _camera(world_from_camera, K, width, height, frame):
        return {"world_from_camera": np.asarray(world_from_camera).tolist(),
                "K": np.asarray(K).tolist(), "width": int(width), "height": int(height),
                "world_to_ecef": frame.world_to_ecef.tolist()}  # fmt: skip

    def earth(self, world_from_camera, K, width, height, frame, utc, scale=0.5, supersample=1,
              sequence="", supersample_where="all"):  # fmt: skip
        """The Earth for a camera rendered ahead, while the engine renders its frame: send it
        as soon as the step's state is known and pass what it returns as `compose`'s `earth`
        (with the same camera, instant, `scale`, `supersample` and `supersample_where`). None
        from a server that cannot (`compose` then renders it). At scale 1 the server leaves out
        what the target of the `sequence`'s frame before hid, and renders what of it the new
        frame shows at the compose: the same image, to the bit."""
        if self.protocol < 2:
            return None
        name = f"earth{self._earth_count}"
        self._earth_count += 1
        req = {"op": "earth", "id": name, "utc": str(utc), "scale": float(scale),
               "supersample": int(supersample), "sequence": sequence,
               "camera": self._camera(world_from_camera, K, width, height, frame)}  # fmt: skip
        if supersample_where != "all":
            req["supersample_where"] = supersample_where
        self._earths[name] = self.send(**req)
        return name

    def compose(self, world_from_camera, K, width, height, frame, utc, rgba, k_rgb, out=None,
                gain=1.0, sequence="", dt=0.0, lag=0.3, scale=0.5, supersample=1, earth=None,
                bbox="auto", premultiplied=False, reply="png", profile=False,
                supersample_where="all", exposure=None):  # fmt: skip
        """The Earth behind an engine's frame (`rgba`: linear RGBA, straight colour, in the
        units `k_rgb`, raised by `gain`; sent as half floats) for its camera, its rays at
        `scale` of the resolution (0.5: 4 x fewer, the fastest; for a video 1, with
        `supersample` 2: 2 x 2 rays a pixel averaged, no blocks nor stair steps where the view
        grazes the clouds near the limb), the camera look with an automatic exposure following
        the sequence: an 8-bit image. `supersample_where` "grazing": the supersampling only
        where the Earth is seen grazing, one ray elsewhere (the server's docstring).

        - `earth`: what `earth` returned for this camera: its render, made while the engine
          rendered, is used;
        - `bbox`: the part of the frame sent, (x0, y0, x1, y1) in pixels (the ends excluded),
          the rest of the frame the Earth alone (as a zero alpha there gives, to the bit);
          "auto" (default): the box of what the alpha (and with `premultiplied` the colour)
          covers; None: the whole frame. `rgba` is the whole frame, or the box alone;
        - `premultiplied`: the colour already multiplied by the alpha;
        - `reply`: "png" (default: its bytes come back and `out`, if given, is written before
          this returns), "raw" (the RGB, (H, W, 3) uint8, comes back as "rgb") or "none"; with
          "raw" or "none" the server writes `out` (a path as it sees it: Windows paths are
          read under /mnt) behind the answer, off the step's time: `flush` waits for them;
        - `profile`: the server's time per stage in the answer's "profile" (ms);
        - `exposure`: {key: value} added to the request to tune the automatic exposure (the
          server's docstring: "exposure", "lag_steps", "lag_steps_up", "metering"), e.g.
          {"metering": {"open_ev": 0.5}}; None: the server's defaults.

        Returns {"png": bytes or None, "rgb": array or None, "white", "out", ...}."""
        t_in = time.perf_counter()
        if self.protocol < 2:  # a server of the first protocol: the whole frame, a PNG
            earth, bbox, reply, premultiplied = None, None, "png", False
        earth_ticket = self._earths.pop(earth, None) if earth is not None else None
        if rgba is not None:
            rgba = np.asarray(rgba)
            if bbox is not None and rgba.shape[:2] == (int(height), int(width)):
                if isinstance(bbox, str):
                    bbox = covered_box(rgba, premultiplied)
                x0, y0, x1, y1 = bbox
                rgba = rgba[y0:y1, x0:x1]
            elif isinstance(bbox, str):
                raise ValueError(f"rgba {rgba.shape[:2]} is not the frame's ({height}, {width}): "
                                 "give the bbox it is cut to")  # fmt: skip
            if bbox is not None and tuple(bbox) == (0, 0, int(width), int(height)):
                bbox = None  # the whole frame: the first protocol's request
        elif bbox is None or isinstance(bbox, str):
            bbox = (0, 0, 0, 0)
        req = {"op": "compose", "camera": self._camera(world_from_camera, K, width, height,
                                                      frame),
               "utc": str(utc), "k_rgb": [float(k) for k in k_rgb], "gain": float(gain),
               "sequence": sequence, "dt": float(dt), "lag": float(lag), "scale": float(scale),
               "supersample": int(supersample)}  # fmt: skip
        if supersample_where != "all":
            req["supersample_where"] = supersample_where
        if exposure:
            req.update(exposure)
        if rgba is not None and rgba.size:
            rgba = np.ascontiguousarray(rgba, np.float16)
            req.update(shape=list(rgba.shape), dtype="float16")
        else:
            rgba = None
        if bbox is not None:
            req["bbox"] = [int(v) for v in bbox]
        if premultiplied:
            req["premultiplied"] = True
        if earth_ticket is not None:
            req["earth"] = earth
        if reply != "png":
            req["reply"] = reply
            if out is not None:  # absolute: the server's working directory is not ours
                req["out"] = str(Path(out).resolve())
        if profile:
            req["profile"] = True
        t0 = time.perf_counter()
        ticket = self.send(rgba, **req)
        t1 = time.perf_counter()
        if earth_ticket is not None:
            self._collect(earth_ticket)  # its answer (an error there: rendered by compose)
        answer = self.wait(ticket)
        if profile:  # and the client's: the request made (its box cut, half floats), sent, the
            # answer back
            answer["profile"] = {**answer.get("profile", {}), "client_prep": 1e3 * (t0 - t_in),
                                 "client_send": 1e3 * (t1 - t0),
                                 "client_wait": 1e3 * (time.perf_counter() - t1)}  # fmt: skip
        data = answer.pop("_payload", None)
        png = rgb = None
        if reply == "png":
            png = bytes(data)
            if out is not None:
                out = Path(out)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(png)
        elif reply == "raw":
            rgb = np.frombuffer(data, np.uint8).reshape(answer["shape"])
        return {**answer, "png": png, "rgb": rgb, "out": str(out) if out else None}

    def flush(self):
        """Wait for the files the server still writes (`compose` with `reply` "raw" or
        "none", `environment_async` with `raw`); an error if some could not be written."""
        if self.protocol >= 2:
            self.request(op="flush")
        if self.write_errors:
            raise RuntimeError(f"orbital-earth serve could not write: {self.write_errors}")

    def close(self):
        """Quit the server once it has written its files; an error if some could not be."""
        with contextlib.suppress(Exception):
            self.request(op="quit")
        for f in (self._tx, self._rx) if self._sock is not None else ():
            with contextlib.suppress(Exception):
                f.close()
        if self._sock is not None:
            self._sock.close()
        with contextlib.suppress(Exception):
            self.proc.stdin.close()
        self.proc.wait(timeout=30)
        if self.write_errors:
            raise RuntimeError(f"orbital-earth serve could not write: {self.write_errors}")


def covered_box(rgba, premultiplied=False):
    """The box (x0, y0, x1, y1; the ends excluded) of what a frame's alpha covers (with
    `premultiplied`, also its colour where the alpha is zero); (0, 0, 0, 0) if nothing."""
    covered = np.asarray(rgba[..., 3]) > 0
    if premultiplied:
        covered |= (np.asarray(rgba[..., :3]) != 0).any(axis=-1)
    rows, cols = np.flatnonzero(covered.any(axis=1)), np.flatnonzero(covered.any(axis=0))
    if not len(rows):
        return (0, 0, 0, 0)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


class EngineSession:
    """An engine example (`command`, with `--steps -`) fed one step at a time on its standard
    input; `render(step)` sends a step (a dict, orbital_earth.steps) and returns the engine's
    answer: the paths of what it wrote for it (its frame, depth, composed image). The engine's
    own log on its standard output is passed to `log` (default: dropped)."""

    def __init__(self, command, log=None):
        if isinstance(command, str):
            command = command if os.name == "nt" else shlex.split(command)
        self.log = log
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace",
                                     bufsize=1)  # fmt: skip

    def render(self, step):
        from .steps import REPLY

        self.proc.stdin.write(json.dumps(step) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine ended (exit {self.proc.poll()})")
            if line.startswith(REPLY):
                message = json.loads(line[len(REPLY):])
                if "error" in message:
                    raise RuntimeError(f"the engine: {message['error']}")
                return message
            if self.log:
                self.log(line.rstrip("\n"))

    def close(self, timeout=120):
        try:
            self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.proc.stdin.close()
        except OSError:
            pass
        return self.proc.wait(timeout=timeout)


class EarthLightLoop:
    """The Earth's light in a loop fed step by step: a map made for the step's own state (the
    stage's place and axes, its instant), kept for `every` seconds of the steps' time (0: a
    map every step), the maps written in `folder`.

    `make(frame, utc, width, out)` makes one (an EarthServer's `environment`). With `start`
    (an EarthServer's `environment_async`) the maps after the first are made in parallel with
    the engine: asked for at the step that is due, collected at the next one and used from
    there, one step late (at 10 steps a second, 0.1 s of the steps' time against the second a
    map is kept).

    `prepare(path, map)`: what the engine makes of a map (its lights fitted to it, its dome
    texture), kept in `prepared` from the step that uses the map. `map`: the map's floats when
    the server sent them (`start` called with `raw=True`), else None (read the file). With a
    `start` whose answer says when it arrives (an EarthServer's: `on_ready`), it runs in a
    worker thread as soon as the map's answer is read (while the engine waits for its frame's
    composition), else when the map is used.

    `wait`: at the step after a map's request, wait for its `prepare` in the worker (the
    default: every map is used from that step). False: keep the map before it until the
    worker is done, and switch at the first step that finds it done (usually one step later),
    so that no step waits for it; a step at which the next map is due still waits for it."""

    def __init__(self, make, folder, every=1.0, width=512, start=None, prepare=None, raw=False,
                 wait=True):  # fmt: skip
        self.make, self.start, self.prepare, self.raw = make, start, prepare, raw
        self.folder, self.every, self.width, self.wait = Path(folder), every, width, wait
        self.folder.mkdir(parents=True, exist_ok=True)
        self.when, self.path, self.count, self.pending = None, None, 0, None
        self.prepared, self._preparing, self._pool, self._aside = None, None, None, False

    def _start(self, step, out):
        pending = (self.start(step.stage, step.utc, self.width, out, raw=True) if self.raw else
                   self.start(step.stage, step.utc, self.width, out))  # fmt: skip
        self._aside = self.prepare is not None and hasattr(pending, "on_ready")
        if self._aside:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self._pool = ThreadPoolExecutor(1, thread_name_prefix="earth-light")

            def ready(path, radiance):
                self._preparing = self._pool.submit(self._prepare_aside, Path(path), radiance)

            pending.on_ready(ready)
        return pending

    def _prepare_aside(self, path, radiance):
        """`prepare` in the worker, handing the interpreter back to the engine's thread within
        0.2 ms when it asks (a fit's many small NumPy calls keep it otherwise, 5 ms at a time:
        measured +15-30 ms on the step it overlaps)."""
        interval = sys.getswitchinterval()
        sys.setswitchinterval(min(interval, 2e-4))
        try:
            return self.prepare(path, radiance)
        finally:
            sys.setswitchinterval(interval)

    def at(self, step):
        """The map for this step (its path) and whether it is a new one (then `prepared` is
        what `prepare` made of it)."""
        new = False
        when = step.when
        due = self.when is None or abs((when - self.when).total_seconds()) >= self.every
        if self.pending is not None and (self.wait or due or not self._aside or
                                         (self._preparing is not None and
                                          self._preparing.done())):  # fmt: skip
            # the map asked for at the step before (or later: not waiting for its fit)
            self.path, self.pending, new = Path(self.pending.result()), None, True
            if self.prepare is not None:
                preparing, self._preparing = self._preparing, None
                self.prepared = (preparing.result() if preparing is not None else
                                 self.prepare(self.path, None))  # fmt: skip
        if self.pending is None and due:
            out = self.folder / f"env{self.count:05d}.hdr"
            if self.start is None or self.path is None:
                self.make(step.stage, step.utc, self.width, out)
                self.path, new = out, True
                if self.prepare is not None:
                    self.prepared = self.prepare(out, None)
            else:
                self.pending = self._start(step, out)
            self.when, self.count = when, self.count + 1
        return self.path, new

    def close(self):
        """Collect a map still being made (before the server is closed)."""
        if self.pending is not None:
            self.pending.result()
            self.pending = None
        if self._preparing is not None:
            self._preparing.result()
            self._preparing = None
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
