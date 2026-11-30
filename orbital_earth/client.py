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
import shlex
import subprocess
from pathlib import Path

import numpy as np

__all__ = ["EarthServer", "EarthLightLoop", "EngineSession"]


class EarthServer:
    """`orbital-earth serve` started as a subprocess (`command`: a list, or a command line).
    Requests go out in order and their answers come back in order; a request can be sent ahead
    and its answer collected later (`environment_async`), so the server works while the engine
    renders. Frames travel through the pipe, not through files."""

    def __init__(self, command):
        if isinstance(command, str):
            command = command if os.name == "nt" else shlex.split(command)
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._next, self._pending, self._done = 0, [], {}
        ready = self._read_one()
        self.k_rgb = ready["k_rgb"]  # the units of its maps

    @classmethod
    def start(cls, globe, python="python3", tiles=None, vram=None, wsl=None):
        """Serve `globe` (and `tiles`: paths as the server sees them) with `python`: through WSL
        on Windows (`wsl` default True there), else a local subprocess."""
        wsl = os.name == "nt" if wsl is None else wsl
        if wsl:
            return cls(cls.wsl_command(python, globe, tiles=tiles, vram=vram))
        command = [python, "-m", "orbital_earth", "serve", "--globe", str(globe)]
        command += ["--tiles", str(tiles)] if tiles else []
        command += ["--vram", str(vram)] if vram else []
        return cls(command)

    @staticmethod
    def wsl_command(python, globe, repo=None, tiles=None, vram=None):
        """The command line that serves from WSL, for an engine on Windows: `python` the WSL
        Python with orbital-earth's requirements, `globe` (and `tiles`) WSL paths, `repo` this
        repository (default: where this module is, as WSL sees it)."""
        if repo is None:
            repo = Path(__file__).resolve().parents[1]
            drive, rest = str(repo)[0].lower(), str(repo)[2:].replace("\\", "/")
            repo = f"/mnt/{drive}{rest}"
        serve = f"PYTHONPATH={repo} {python} -m orbital_earth serve --globe {globe}"
        if tiles:
            serve += f" --tiles {tiles}"
        if vram:
            serve += f" --vram {vram}"
        return ["wsl", "bash", "-lc", f"cd {repo} && {serve}"]

    # the protocol: a JSON line, then `payload` bytes if it says so; answers the same way

    def _read_exact(self, n):
        chunks, left = [], n
        while left:
            chunk = self.proc.stdout.read(left)
            if not chunk:
                raise RuntimeError(f"orbital-earth serve ended (exit {self.proc.poll()})")
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)

    def _read_one(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"orbital-earth serve ended (exit {self.proc.poll()})")
        message = json.loads(line)
        if message.get("payload"):
            message["_payload"] = self._read_exact(int(message["payload"]))
        return message

    def send(self, payload=None, **req):
        """Send a request (and its bytes) without waiting: a ticket for `wait`."""
        if payload is not None:
            req["payload"] = len(payload)
        self.proc.stdin.write(json.dumps(req).encode("utf-8") + b"\n")
        if payload is not None:
            self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        ticket, self._next = self._next, self._next + 1
        self._pending.append(ticket)
        return ticket

    def wait(self, ticket):
        """The answer to a request sent before (the earlier ones read and kept on the way)."""
        while ticket not in self._done:
            self._done[self._pending.pop(0)] = self._read_one()
        message = self._done.pop(ticket)
        if "error" in message:
            raise RuntimeError(f"orbital-earth serve: {message['error']}")
        return message

    def request(self, payload=None, **req):
        return self.wait(self.send(payload, **req))

    def _environment_request(self, frame, utc, width, out):
        return {"op": "environment", "position_ecef": np.asarray(frame.origin).tolist(),
                "axes": np.asarray(frame.axes).tolist(), "utc": str(utc), "width": int(width),
                "out": str(out)}  # fmt: skip

    def environment(self, frame, utc, width, out):
        """The Earth's light at the stage `frame`'s origin and in its axes at `utc`, written to
        `out` (.hdr, its .json beside it, in this server's units k_rgb)."""
        return self.request(**self._environment_request(frame, utc, width, out))["out"]

    def environment_async(self, frame, utc, width, out):
        """`environment` sent ahead: its `.result()` waits for the map (the server makes it
        while the engine renders)."""
        server, ticket = self, self.send(**self._environment_request(frame, utc, width, out))

        class Pending:
            def result(self):
                return server.wait(ticket)["out"]

        return Pending()

    def compose(self, world_from_camera, K, width, height, frame, utc, rgba, k_rgb, out=None,
                gain=1.0, sequence="", dt=0.0, lag=0.3, scale=0.5, supersample=1):
        """The Earth behind an engine's frame (`rgba`: linear RGBA, straight colour, in the
        units `k_rgb`, raised by `gain`; sent through the pipe as half floats) for its camera,
        its rays at `scale` of the resolution (0.5: 4 x fewer, the fastest; for a video 1, with
        `supersample` 2: 2 x 2 rays a pixel averaged, no blocks nor stair steps where the view
        grazes the clouds near the limb), the camera
        look with an automatic exposure following the sequence: an 8-bit PNG, written to `out`
        if given. Returns {"png": bytes, "white", "out"}."""
        rgba = np.ascontiguousarray(np.asarray(rgba, np.float16))
        camera = {"world_from_camera": np.asarray(world_from_camera).tolist(),
                  "K": np.asarray(K).tolist(), "width": int(width), "height": int(height),
                  "world_to_ecef": frame.world_to_ecef.tolist()}  # fmt: skip
        answer = self.request(rgba.tobytes(), op="compose", camera=camera, utc=str(utc),
                              shape=list(rgba.shape), dtype="float16",
                              k_rgb=[float(k) for k in k_rgb], gain=float(gain),
                              sequence=sequence, dt=float(dt), lag=float(lag),
                              scale=float(scale), supersample=int(supersample))  # fmt: skip
        png = answer.pop("_payload")
        if out is not None:
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(png)
        return {**answer, "png": png, "out": str(out) if out else None}

    def close(self):
        with contextlib.suppress(Exception):
            self.request(op="quit")
        self.proc.wait(timeout=30)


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
    map is kept)."""

    def __init__(self, make, folder, every=1.0, width=512, start=None):
        self.make, self.start = make, start
        self.folder, self.every, self.width = Path(folder), every, width
        self.folder.mkdir(parents=True, exist_ok=True)
        self.when, self.path, self.count, self.pending = None, None, 0, None

    def at(self, step):
        """The map for this step (its path) and whether it is a new one."""
        new = False
        if self.pending is not None:  # the map asked for at the step before
            self.path, self.pending, new = Path(self.pending.result()), None, True
        when = step.when
        if self.when is None or abs((when - self.when).total_seconds()) >= self.every:
            out = self.folder / f"env{self.count:05d}.hdr"
            if self.start is None or self.path is None:
                self.make(step.stage, step.utc, self.width, out)
                self.path, new = out, True
            else:
                self.pending = self.start(step.stage, step.utc, self.width, out)
            self.when, self.count = when, self.count + 1
        return self.path, new

    def close(self):
        """Collect a map still being made (before the server is closed)."""
        if self.pending is not None:
            self.pending.result()
            self.pending = None
