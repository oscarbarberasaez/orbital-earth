"""Clients, with the standard library and NumPy alone:

- `EarthServer`: `orbital-worlds serve` (orbital_worlds.server), the Earth's light and the Earth
  itself made in the loop for an engine without PyTorch (Blender, MuJoCo);
- `EngineSession`: an engine example run as a subprocess by your simulation, fed one step at a
  time (orbital_worlds.steps) and answering with what it rendered: a closed loop.

    from orbital_worlds.client import EarthServer

    server = EarthServer(EarthServer.wsl_command("~/venv/bin/python", "~/earth/globe"))
    server.environment(frame, utc, width=512, out="C:/runs/sim/env/env00003.hdr")
    server.compose(world_from_camera, K, width, height, frame, utc, rgba, k_rgb,
                   out="frame.png", gain=1.0, dt=0.1, scale=0.5)
    server.close()
"""

import contextlib
import json
import os
import queue
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ._host import ask_full_speed

__all__ = ["EarthServer", "EarthLightLoop", "EngineSession"]


def _check_quality(quality):
    if quality not in (None, "exact", "realtime"):
        raise ValueError(f"quality: exact or realtime, not {quality!r}")


def _check_handover(handover):
    if handover not in (None, "prefetch", "single"):
        raise ValueError(f"handover: prefetch or single, not {handover!r}")


def _check_reuse(reuse):
    if reuse not in (None, "none", "world"):
        raise ValueError(f"reuse: none or world, not {reuse!r}")


def _check_reanchor(reanchor):
    if reanchor not in (None, "spread", "whole"):
        raise ValueError(f"reanchor: spread or whole, not {reanchor!r}")


def _is_windows_python(python):
    """True when `python` points to a Windows executable rather than a WSL path."""
    s = str(python)
    if s.startswith("/") or s.startswith("~"):
        return False
    if (len(s) >= 2 and s[1] == ":") or "\\" in s:
        return True
    return s.lower().endswith((".exe", ".bat", ".cmd"))


_SHM_SLOTS = 4
_SHM_MIN_SLOT = 18 << 20  # 18 MiB: holds a full 1920x1080x4 float16 frame (16.59 MiB)


class EarthServer:
    """`orbital-worlds serve` started as a subprocess (`command`: a list, or a command line).
    Requests go out in order and their answers come back in order; a request can be sent ahead
    and its answer collected later (`environment_async`, `earth`), so the server works while
    the engine renders. Frames travel through the pipe, not through files; with `transport`
    "tcp" (or "auto") through a TCP connection to the server's address instead when one can be
    made (through WSL: the VM's, several times faster than the pipe through wsl.exe), else
    through the pipe (`self.transport` says which).

    While a request is written, the answers owed to the ones before are read by a thread: a
    long answer (a map's floats) and a long request (a frame) sent while it is owed would
    otherwise each wait for the other, the server writing its answer before it reads, the
    client writing its request before it reads."""

    def __init__(self, command, transport="pipe"):
        ask_full_speed()  # (the engine's process: the steps wait for it as for the server)
        if isinstance(command, str):
            command = command if os.name == "nt" else shlex.split(command)
        is_wsl = (isinstance(command, (list, tuple)) and bool(command)
                  and os.path.basename(str(command[0])).lower() in ("wsl", "wsl.exe"))  # fmt: skip
        is_local_serve = (not is_wsl and isinstance(command, (list, tuple))
                          and len(command) >= 3 and command[1] == "-m"
                          and command[2] in ("orbital_worlds", "orbital_earth"))
        if is_local_serve:
            repo = str(Path(__file__).resolve().parents[1])
            env = os.environ.copy()
            prev = env.get("PYTHONPATH", "")
            parts = prev.split(os.pathsep) if prev else []
            if repo not in parts:
                env["PYTHONPATH"] = os.pathsep.join([repo, *parts]) if parts else repo
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         env=env)  # fmt: skip
        else:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._rx, self._tx, self._sock = self.proc.stdout, self.proc.stdin, None
        self._next, self._pending, self._done, self._arrived = 0, [], {}, {}
        self._earths, self._earth_count = {}, 0
        # the answers read aside (_read_aside): the first `_aside` of `_pending` are its, in
        # `_ahead` in their order once read; `_owed` of them still to read, by `_reader` while
        # `_reading`; `_ended`: why an answer could not be read (none read after it);
        # `_given_up`: the taking of an answer interrupted (none handed out after it, _collect),
        # or the sending of a request (send); `_sending`: a send neither done nor undone yet
        self._aside, self._owed, self._ended, self._given_up = 0, 0, None, False
        self._sending = False
        self._reader, self._reading, self._starting = None, False, None
        self._ahead, self._lock = queue.SimpleQueue(), threading.Lock()
        self.write_errors = []  # files the server could not write
        ready = self._read_one()
        self.k_rgb = ready["k_rgb"]  # the units of its maps
        self.protocol = int(ready.get("protocol", 1))
        self._same_host = (not is_wsl and ready.get("platform") == sys.platform
                           and self.protocol >= 2)  # fmt: skip
        self._shm = None
        self._shm_slot_bytes = 0
        self._shm_slot = 0
        self._shm_owners = [None] * _SHM_SLOTS
        self.transport = "pipe"
        if transport in ("tcp", "auto") and self.protocol >= 2:
            self._connect_tcp()
        elif transport not in ("pipe", "tcp", "auto"):
            raise ValueError(f"unknown transport {transport!r} (pipe, tcp or auto)")

    @classmethod
    def start(cls, globe, python="python3", tiles=None, vram=None, wsl=None, transport=None,
              quality=None, tiled_px=None, handover=None, reuse=None,
              reanchor=None, sky_earth=None):  # fmt: skip
        """Serve `globe` (and `tiles`: paths as the server sees them) with `python`: through WSL
        on Windows (`wsl` default True there), else a local subprocess. `transport` (default:
        "auto" through WSL, else "pipe"): see the class. `quality`: the warp backend's
        estimator, "exact" (the server's default) or "realtime". `tiled_px`: the side (texels)
        of the patch assembled from `tiles` (default: the server's, at most 4096). `handover`:
        how the server gets the next patch, "prefetch" (its default) or "single" (see
        EarthRenderer). `reuse`: the server's reuse of the Earth's samples from frame to frame,
        "none" (its default) or "world" (see EarthRenderer); `reanchor`: how its lattice is
        anchored again, "spread" (its default) or "whole" (see EarthRenderer). `sky_earth`:
        with the Moon's product as `globe`, the Earth's for its disc in the sky."""
        _check_quality(quality)
        _check_handover(handover)
        _check_reuse(reuse)
        _check_reanchor(reanchor)
        if wsl is None:
            wsl = os.name == "nt" and not _is_windows_python(python)
        transport = transport or ("auto" if (wsl or os.name == "nt") else "pipe")
        if wsl:
            return cls(cls.wsl_command(python, globe, tiles=tiles, vram=vram, quality=quality,
                                       tiled_px=tiled_px, handover=handover, reuse=reuse,
                                       reanchor=reanchor, sky_earth=sky_earth),
                       transport)  # fmt: skip
        command = [python, "-m", "orbital_worlds", "serve", "--globe", str(globe)]
        command += ["--tiles", str(tiles)] if tiles else []
        command += ["--vram", str(vram)] if vram else []
        command += ["--quality", quality] if quality else []
        command += ["--tiled-px", str(int(tiled_px))] if tiled_px else []
        command += ["--handover", handover] if handover else []
        command += ["--reuse", reuse] if reuse else []
        command += ["--reanchor", reanchor] if reanchor else []
        command += ["--sky-earth", str(sky_earth)] if sky_earth else []
        return cls(command, transport)

    def _connect_tcp(self, timeout=1.5):
        """Move to a TCP connection to the server (its "tcp" request); the pipe if none."""
        token = secrets.token_hex(16)
        try:
            offer = self.request(op="tcp", token=token, timeout=10.0)
        except RuntimeError as e:
            print(f"orbital-worlds serve: no TCP ({e}); through the pipe", file=sys.stderr)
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
            for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
                with contextlib.suppress(OSError):
                    sock.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
            self._sock = sock
            self._rx = sock.makefile("rb", buffering=1 << 20)
            self._tx = sock.makefile("wb", buffering=1 << 20)
            self.transport = f"tcp {sock.getpeername()[0]}"
        else:
            if sock is not None:
                sock.close()
            print("orbital-worlds serve: no TCP connection; through the pipe", file=sys.stderr)

    @staticmethod
    def wsl_command(python, globe, repo=None, tiles=None, vram=None, quality=None,
                    tiled_px=None, handover=None, reuse=None, reanchor=None, sky_earth=None):
        """The command line that serves from WSL, for an engine on Windows: `python` the WSL
        Python with orbital-worlds's requirements, `globe` (and `tiles`) WSL paths, `repo` this
        repository (default: where this module is, as WSL sees it), `quality`, `tiled_px`,
        `handover`, `reuse` and `reanchor` as in start."""
        _check_quality(quality)
        _check_handover(handover)
        _check_reuse(reuse)
        _check_reanchor(reanchor)
        if repo is None:
            repo = Path(__file__).resolve().parents[1]
            drive, rest = str(repo)[0].lower(), str(repo)[2:].replace("\\", "/")
            repo = f"/mnt/{drive}{rest}"
        serve = f"PYTHONPATH={repo} {python} -m orbital_worlds serve --globe {globe}"
        if tiles:
            serve += f" --tiles {tiles}"
        if vram:
            serve += f" --vram {vram}"
        if quality:
            serve += f" --quality {quality}"
        if tiled_px:
            serve += f" --tiled-px {int(tiled_px)}"
        if handover:
            serve += f" --handover {handover}"
        if reuse:
            serve += f" --reuse {reuse}"
        if reanchor:
            serve += f" --reanchor {reanchor}"
        if sky_earth:
            serve += f" --sky-earth {sky_earth}"
        return ["wsl", "bash", "-lc", f"cd {repo} && {serve}"]

    # the protocol: a JSON line, then `payload` bytes if it says so; answers the same way

    def _read_exact(self, n):
        buf = bytearray(n)
        view, pos = memoryview(buf), 0
        while pos < n:
            k = self._rx.readinto(view[pos:])
            if not k:
                raise RuntimeError(f"orbital-worlds serve ended (exit {self.proc.poll()})")
            pos += k
        return bytes(buf) if n < (1 << 16) else buf

    def _read_message(self):
        line = self._rx.readline()
        if not line:
            raise RuntimeError(f"orbital-worlds serve ended (exit {self.proc.poll()})")
        message = json.loads(line)
        if message.get("payload"):
            message["_payload"] = self._read_exact(int(message["payload"]))
        return message

    def _read_one(self):
        return self._noted(self._read_message())

    def _noted(self, message):
        if message.get("write_errors"):
            self.write_errors += message["write_errors"]
            print("orbital-worlds serve could not write:", *message["write_errors"],
                  file=sys.stderr, flush=True)  # fmt: skip
        return message

    def send(self, payload=None, **req):
        """Send a request (and its bytes: bytes, a memoryview or a C-contiguous array) without
        waiting: a ticket for `wait`."""
        if isinstance(payload, np.ndarray):
            payload = memoryview(np.ascontiguousarray(payload)).cast("B")
        if payload is not None:
            req["payload"] = len(payload)
        line = json.dumps(req).encode("utf-8") + b"\n"  # (an error here: nothing changed)
        if self._broken() is not None:  # its answer could not be told from another's
            raise self._unreadable()
        unread = len(self._pending) - self._aside
        # what this changes, as one step: a failure (an error, a Ctrl+C anywhere in it) undoes
        # it where what it did is known for certain, else gives the session up (_send_failed);
        # `_sending` stays set if even that is cut short, and gives it up at its next use
        stage, before, token, start = "nothing", self._reader, object(), False
        try:
            self._sending = True
            # Tiny JSON-only writes over local SHM TCP (<=4 KiB, <=4 unread) cannot fill the
            # 1 MiB socket buffer; skipping the per-send reader thread avoids ~4 ms/call OS
            # thread-spawn stalls under heavy host runtimes (e.g. Isaac Sim Kit).
            need_aside = unread and not (self._shm is not None and payload is None
                                         and len(line) < 4096 and unread <= 4)  # fmt: skip
            if need_aside:  # read aside while this one is written (see the class)
                stage = "counting"  # (from here, before each step: a step perhaps done)
                with self._lock:  # (a thread reading reads these too before it ends)
                    self._owed += unread
                    start, self._reading = not self._reading, True
                    if start:  # the thread's token, claimed by it as it begins (_read_aside)
                        self._starting = token
                self._aside += unread
                if start:
                    stage = "counted"
                    reader = threading.Thread(target=self._read_aside, args=(token,), daemon=True,
                                              name="orbital-worlds-answers")  # fmt: skip
                    self._reader = reader
                    stage = "starting"
                    reader.start()
            stage = "writing"
            self._tx.write(line)
            if payload is not None:
                self._tx.write(payload)
            self._tx.flush()
            ticket, self._next = self._next, self._next + 1
            self._pending.append(ticket)
            self._sending = False
        except BaseException as e:
            self._send_failed(e, stage, unread, before, token, start)
            raise
        return ticket

    def _send_failed(self, e, stage, unread, before, token, start):
        """Undo a send that failed at `stage` where nothing was written and what it changed is
        known: nothing yet; or a reading thread that was to start, not begun (it will not read:
        the answers read where waited for) or begun (it reads them, as counted). Else (counters
        perhaps half changed, a thread already reading them; a request perhaps partly written,
        or written and not ticketed) the session is given up: nothing more is sent (its quit
        neither: the server would take it for the rest of the request) nor handed out."""
        if stage == "nothing":
            self._sending = False
            return
        if stage in ("counted", "starting") and start:
            with self._lock:
                undo = self._starting is token
                if undo:
                    self._starting = None
                    self._owed, self._reading = self._owed - unread, False
            if undo:
                self._aside -= unread
                self._reader = before
            self._sending = False
            return
        self._give_up(e)

    def _give_up(self, e):
        with self._lock:  # (the reading thread stops after its read)
            if self._ended is None:  # (else the first reason kept)
                self._ended = e
        self._given_up = True

    def _broken(self):
        """Why the session serves no more (None if it serves): an answer that could not be read
        or taken, a request that could not be wholly sent (a send cut short even in its undoing
        counts)."""
        if self._sending and self._ended is None:
            self._give_up(RuntimeError("a request's sending was cut short"))
        return self._ended

    def _read_aside(self, token):
        """The thread reading the answers owed when a request was sent, in order; it ends with
        them (they come, or the server's end does, or one cannot be read). It reads nothing if
        its start was undone before it began (send)."""
        with self._lock:
            if self._starting is not token:
                return
            self._starting = None
        while True:
            with self._lock:
                if not self._owed or self._ended is not None:
                    self._reading = False
                    return
                self._owed -= 1
            try:
                message = self._read_message()
            except BaseException as e:  # raised where the answer is waited for
                # published before it is put: whoever takes it from the queue finds the end
                # for the answers after it, owed but never to come (_next_answer)
                with self._lock:
                    if self._ended is None:  # (else the first reason kept)
                        self._ended = e
                    self._reading = False
                self._ahead.put(e)
                return
            self._ahead.put(message)

    def _unreadable(self):
        """The error once an answer could not be read (the server's end, a line that is not
        one, an interrupt in the middle of one) or taken (an interrupted wait, _collect), or a
        request could not be wholly sent (send): where the next one begins, or whose the next
        one is, is unknown, the answers after it never told apart from another request's. The
        session serves no more: start another."""
        e = self._ended
        error = RuntimeError("orbital-worlds serve: no answer can be read after one that could "
                             "not be, nor a request sent after one that could not be wholly "
                             f"sent ({type(e).__name__}: {e}); start another "
                             "EarthServer")  # fmt: skip
        error.__cause__ = e
        return error

    def _next_answer(self):
        if not self._aside:
            if self._ended is not None:
                raise self._unreadable()
            try:
                return self._read_one()
            except BaseException as e:
                with self._lock:
                    if self._ended is None:
                        self._ended = e
                raise
        self._aside -= 1
        # the reading ended before it: the end once the answers read before it are taken (in
        # the queue before `_ended` is set; the end put just after, perhaps not yet); given up:
        # those left in the queue are no longer known to be whose they look (_collect)
        if self._given_up or (self._ended is not None and self._ahead.empty()):
            raise self._unreadable()
        message = self._ahead.get()
        if isinstance(message, BaseException):
            raise self._unreadable()
        return self._noted(message)

    def _collect(self, ticket):
        self._read_to(ticket)
        return self._done.pop(ticket)

    def _read_out(self, ticket):
        """Read the answers up to `ticket`'s, if it is still owed, each kept for whoever waits for
        it: what its request had in the shared memory has been read by the server then."""
        if ticket in self._pending:
            self._read_to(ticket)

    def _read_to(self, ticket):
        self._broken()  # (a send cut short: given up)
        while ticket not in self._done:
            if not self._pending:  # (nothing taken: the session serves on, unless given up)
                if self._given_up:  # (the ticket's answer perhaps the one lost, below)
                    raise self._unreadable()
                raise IndexError(f"orbital-worlds serve: no answer is owed to ticket {ticket!r}")
            try:
                t = self._pending.pop(0)
                self._done[t] = message = self._next_answer()
            except BaseException as e:
                # the ticket taken, its answer perhaps not (a Ctrl+C in the queue's get, or
                # between it and here: the answer left in the queue, or lost): the next would be
                # handed to the wrong ticket, so none is (an end already met: nothing changes)
                self._give_up(e)
                raise
            arrived = self._arrived.pop(t, None)
            if arrived is not None:
                arrived(message)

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
            raise RuntimeError(f"orbital-worlds serve: {message['error']}")
        return message

    def request(self, payload=None, **req):
        return self.wait(self.send(payload, **req))

    def _environment_request(self, frame, utc, width, out, raw=False):
        req = {"op": "environment", "position_ecef": np.asarray(frame.origin).tolist(),
               "axes": np.asarray(frame.axes).tolist(), "utc": str(utc), "width": int(width)}
        if out is not None:
            req["out"] = str(out)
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

    def _ensure_shm(self, nbytes):
        """Lazily allocate or grow the local SharedMemory ring for same-host payloads."""
        if not self._same_host:
            return False
        if self._shm is not None and self._shm_slot_bytes >= nbytes:
            return True
        from multiprocessing import shared_memory

        # Drain any in-flight tickets that still reference the old ring before replacing it
        for owner in list(self._shm_owners):
            if owner is not None:
                self._read_out(owner)
        self._shm_owners = [None] * _SHM_SLOTS
        slot_bytes = max(int(nbytes), _SHM_MIN_SLOT)
        # Align each slot to 64 bytes
        slot_bytes = (slot_bytes + 63) & ~63
        old = self._shm
        sm = None
        try:
            sm = shared_memory.SharedMemory(create=True, size=slot_bytes * _SHM_SLOTS)
            ans = self.request(op="shm", name=sm.name, size=sm.size)
            if not ans.get("shm"):
                raise RuntimeError("server declined shm")
            self._shm = sm
            self._shm_slot_bytes = slot_bytes
            self._shm_slot = 0
            if old is not None:
                with contextlib.suppress(Exception):
                    old.close()
                with contextlib.suppress(Exception):
                    old.unlink()
            return True
        except Exception:
            self._same_host = False
            if sm is not None:
                with contextlib.suppress(Exception):
                    sm.close()
                with contextlib.suppress(Exception):
                    sm.unlink()
            return False

    def _close_shm(self):
        sm, self._shm = self._shm, None
        if sm is not None:
            with contextlib.suppress(Exception):
                sm.close()
            with contextlib.suppress(Exception):
                sm.unlink()

    def compose_async(self, world_from_camera, K, width, height, frame, utc, rgba, k_rgb, out=None,
                      gain=1.0, sequence="", dt=0.0, lag=0.3, scale=0.5, supersample=1, earth=None,
                      bbox="auto", premultiplied=False, reply="png", profile=False,
                      supersample_where="all", exposure=None, sensor=None):  # fmt: skip
        """Send a `compose` request without waiting for its answer; call `.result()` on the
        returned handle to collect the composed result (same dict as `compose`). Allows 1-frame
        pipelining where the engine renders the next frame while the server finishes composing."""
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
        if sensor is not None:
            if self.protocol < 2:
                raise RuntimeError("sensor: this server is too old for it")
            req["sensor"] = sensor
        shm_slot = None
        payload = None
        if rgba is not None and rgba.size:
            req.update(shape=list(rgba.shape), dtype="float16")
            nbytes = int(rgba.size) * 2
            if self._ensure_shm(nbytes):
                slot = self._shm_slot
                self._shm_slot = (slot + 1) % _SHM_SLOTS
                owner = self._shm_owners[slot]
                if owner is not None:
                    self._read_out(owner)
                    self._shm_owners[slot] = None
                offset = slot * self._shm_slot_bytes
                dst = np.frombuffer(self._shm.buf, dtype=np.float16, count=rgba.size,
                                    offset=offset).reshape(rgba.shape)  # fmt: skip
                np.copyto(dst, rgba, casting="unsafe")
                req["shm"] = [offset, nbytes]
                shm_slot = slot
            else:
                payload = np.ascontiguousarray(rgba, np.float16)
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
        ticket = self.send(payload, **req)
        t1 = time.perf_counter()
        if shm_slot is not None:
            self._shm_owners[shm_slot] = ticket
        server = self

        class PendingCompose:
            def result(self):
                t_w0 = time.perf_counter()
                if earth_ticket is not None:
                    server._collect(earth_ticket)
                answer = server.wait(ticket)
                if shm_slot is not None and server._shm_owners[shm_slot] == ticket:
                    server._shm_owners[shm_slot] = None
                if profile:
                    answer["profile"] = {
                        **answer.get("profile", {}),
                        "client_prep": 1e3 * (t0 - t_in),
                        "client_send": 1e3 * (t1 - t0),
                        "client_wait": 1e3 * (time.perf_counter() - t_w0),
                    }
                data = answer.pop("_payload", None)
                png = rgb = dn = None
                if sensor is not None and "sensor" not in answer:
                    raise RuntimeError("sensor: this server is too old for it")
                out_p = out
                if reply == "png":
                    png = bytes(data)
                    if out_p is not None:
                        out_p = Path(out_p)
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        out_p.write_bytes(png)
                elif reply == "raw":
                    if sensor is None:
                        rgb = np.frombuffer(data, np.uint8).reshape(answer["shape"])
                    else:
                        kind = np.uint16 if answer["format"] == "dn16" else np.float32
                        dn = np.frombuffer(data, kind).reshape(answer["shape"])
                if sensor is not None:
                    answer["dn"] = dn
                return {**answer, "png": png, "rgb": rgb, "out": str(out_p) if out_p else None}

        return PendingCompose()

    def compose(self, world_from_camera, K, width, height, frame, utc, rgba, k_rgb, out=None,
                gain=1.0, sequence="", dt=0.0, lag=0.3, scale=0.5, supersample=1, earth=None,
                bbox="auto", premultiplied=False, reply="png", profile=False,
                supersample_where="all", exposure=None, sensor=None):  # fmt: skip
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
          {"metering": {"open_ev": 0.5}}; None: the server's defaults;
        - `sensor`: for a camera that stands for a real one: what its sensor reads instead of the
          picture, e.g. "navcam" or {"profile": "navcam", "omega_cam": [0, 0.01, 0]} (the server's
          docstring, docs/sensor.md). With "raw" it comes back as "dn", (H, W, 1 or 3) uint16
          (float32 without `quantise`), and its exposure, black level and saturation in "sensor";
          there is no "white". None: the picture.

        Returns {"png": bytes or None, "rgb": array or None, "white", "out", ...}."""
        return self.compose_async(
            world_from_camera, K, width, height, frame, utc, rgba, k_rgb, out=out, gain=gain,
            sequence=sequence, dt=dt, lag=lag, scale=scale, supersample=supersample, earth=earth,
            bbox=bbox, premultiplied=premultiplied, reply=reply, profile=profile,
            supersample_where=supersample_where, exposure=exposure, sensor=sensor,
        ).result()

    def flush(self):
        """Wait for the files the server still writes (`compose` with `reply` "raw" or
        "none", `environment_async` with `raw`); an error if some could not be written."""
        if self.protocol >= 2:
            self.request(op="flush")
        if self.write_errors:
            raise RuntimeError(f"orbital-worlds serve could not write: {self.write_errors}")

    _grace = 5.0  # s a server given up has to end by itself at close before it is killed

    def _drop_stdin(self):
        """The server's stdin closed without writing what is still buffered there (a request
        partly written: the server sees its requests' end in the middle of it, not the rest)."""
        stdin = self.proc.stdin
        with contextlib.suppress(Exception):
            getattr(stdin, "raw", stdin).close()
        with contextlib.suppress(Exception):
            stdin.close()  # (its raw end closed: nothing flushed)

    def _end_process(self):
        """The server this client started, told its requests' end, killed if it has not ended
        within `_grace` s (no other process is touched)."""
        self._drop_stdin()
        try:
            self.proc.wait(timeout=self._grace)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                self.proc.kill()

    def _end_pipe(self):
        """The server through the pipe, no quit sent (the session ended or given up): its
        answers unread would hold a server writing them, its stdin's end unseen, so the pipe
        they come through is closed first. A thread still reading aside holds that pipe (closing
        it would wait for the thread's read, perhaps for ever): it is closed once the server
        has ended, and the thread then has seen its answers' end. Either way the server is
        told its requests' end and killed if it has not ended within `_grace` s."""
        reader = self._reader
        alive = reader is not None and reader.is_alive()
        if not alive:
            with contextlib.suppress(Exception):
                self._rx.close()
        self._end_process()
        if alive:
            reader.join(timeout=5.0)
            if not reader.is_alive():
                with contextlib.suppress(Exception):
                    self._rx.close()

    def close(self):
        """Quit the server once it has written its files; an error if some could not be. After
        an interrupted wait or send (the session given up) the server is stopped without its
        quit: it is killed if it does not end by itself within a few seconds (`_grace`)."""
        if self._broken() is None:
            with contextlib.suppress(Exception):
                self.request(op="quit")
        given_up = self._ended is not None  # no quit sent, or none answered
        if self._sock is not None:  # (a thread still reading aside sees the end: on Windows
            # not always at the shutdown, at the server's end then)
            with contextlib.suppress(OSError):
                self._sock.shutdown(socket.SHUT_RDWR)
            if given_up:
                self._end_process()
        elif given_up:
            self._end_pipe()
        reader = self._reader
        if reader is not None:
            reader.join(timeout=5.0)
        reading = reader is not None and reader.is_alive()  # (its file not closed under it)
        for f in (self._tx, self._rx)[:1 if reading else 2] if self._sock is not None else ():
            with contextlib.suppress(Exception):
                f.close()  # (shut down: a request partly written is not sent on)
        if self._sock is not None:
            self._sock.close()
        with contextlib.suppress(Exception):
            self.proc.stdin.close()
        self.proc.wait(timeout=30)
        self._close_shm()
        if self.write_errors:
            raise RuntimeError(f"orbital-worlds serve could not write: {self.write_errors}")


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
    input; `render(step)` sends a step (a dict, orbital_worlds.steps) and returns the engine's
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
    so that no step waits for it; a step at which the next map is due still waits for it.

    `delay`: the steps from a map's request to its use (1: the next step). With a few, its
    `prepare` runs meanwhile and no step waits for it, and, unlike `wait=False`, the step that
    switches does not depend on the machine: the same steps give the same images. A step at
    which the next map is due takes the one on its way, whatever `delay`."""

    def __init__(self, make, folder, every=1.0, width=512, start=None, prepare=None, raw=False,
                 wait=True, delay=1):  # fmt: skip
        if delay < 1:
            raise ValueError("EarthLightLoop: a delay of at least 1 step")
        self.delay, self._since = int(delay), 0  # (the steps since the pending map's request)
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
        self._since += 1
        if self.pending is not None and (due or (
                self._since >= self.delay if self.wait else not self._aside or (
                    self._preparing is not None and self._preparing.done()))):  # fmt: skip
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
                self.pending, self._since = self._start(step, out), 0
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
