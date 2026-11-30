"""orbital-earth as a server for render engines without PyTorch (Blender, MuJoCo, your own):
`orbital-earth serve --globe <globe>` reads one JSON request per line on its standard input
and answers one JSON line on its standard output (its log goes to the standard error). An
engine starts it as a subprocess (`orbital_earth.client.EarthServer`), anywhere PyTorch runs: in
WSL for an engine on Windows, where it runs several times faster than PyTorch on Windows.

Requests ("op"):

- "environment": the Earth's light at a point (position_ecef, utc, axes: 3 x 3 columns,
  width, out: an .hdr path, its .json beside it): `EarthRenderer.environment`. Answer:
  {"out", "k_rgb"}.
- "compose": the Earth for an engine's camera (camera: world_from_camera, K, width, height,
  world_to_ecef; utc), its rays at `scale` of the resolution (0.5: the fastest) and
  `supersample` x `supersample` a pixel (1; for a video: scale 1, supersample 2), behind the
  engine's frame (its bytes after the request: linear RGBA of `shape` and `dtype`, straight
  colour, in the engine's units k_rgb, raised by its gain), with the camera look and an
  automatic exposure that follows the sequence (sequence: a name, dt: s since its last frame,
  lag: s). Answer: {"white"} and the 8-bit PNG's bytes.
- "quit".

A request or an answer with bytes says how many in its "payload" field; the bytes follow its
line. Answers come in the order of the requests, so a client can send a request ahead (a map
while its engine renders) and collect the answer later.

Windows paths (C:\\... or C:/...) are read as /mnt/c/... when the server runs on Linux.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np


def local_path(path):
    """A path as this machine names it: a Windows drive path under /mnt on Linux."""
    path = str(path)
    if sys.platform != "win32":
        m = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
        if m:
            return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return path


def serve(globe, patch=None, tiles=None, vram=None):
    import cv2
    import torch

    from .frames import Camera
    from .render import EarthRenderer, write_hdr

    reply_to = sys.stdout.buffer
    requests = sys.stdin.buffer
    sys.stdout = sys.stderr  # the protocol alone on the standard output

    def reply(message, payload=None):
        if payload is not None:
            message = {**message, "payload": len(payload)}
        reply_to.write(json.dumps(message).encode("utf-8") + b"\n")
        if payload is not None:
            reply_to.write(payload)
        reply_to.flush()

    renderer = EarthRenderer(local_path(globe), patch and local_path(patch),
                             tiles=tiles and local_path(tiles), vram_gb=vram)  # fmt: skip
    k_default = np.array(renderer.camera_model.k, np.float64)
    reply({"ready": True, "k_rgb": k_default.tolist()})
    whites = {}
    while True:
        line = requests.readline()
        if not line:
            break
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            payload = requests.read(int(req["payload"])) if req.get("payload") else None
            op = req.get("op")
            if op == "quit":
                reply({"ok": True})
                break
            if op == "environment":
                env = renderer.environment(np.asarray(req["position_ecef"], np.float64),
                                           req["utc"], axes=np.asarray(req["axes"], np.float64),
                                           width=int(req.get("width", 512)))  # fmt: skip
                out = Path(local_path(req["out"]))
                out.parent.mkdir(parents=True, exist_ok=True)
                meta = {"k_rgb": k_default.tolist(), "utc": req["utc"],
                        "position_ecef": req["position_ecef"], "axes": req["axes"],
                        "width": int(req.get("width", 512)),
                        "layout": "orbital_earth.frames.latlong_directions"}  # fmt: skip
                out.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
                write_hdr(out, env)
                reply({"out": req["out"], "k_rgb": k_default.tolist()})
            elif op == "compose":
                c = req["camera"]
                camera = Camera.from_usd(c["world_from_camera"], np.asarray(c["K"]), c["width"],
                                         c["height"], np.asarray(c["world_to_ecef"]))  # fmt: skip
                # on the GPU from the render to the 8 bits: the composition, the metering and
                # the camera look (on the CPU these take ~0.9 s at 1080p)
                earth = renderer.render(camera, req["utc"], scale=float(req.get("scale", 1.0)),
                                        supersample=int(req.get("supersample", 1)),
                                        as_tensor=True)  # fmt: skip
                if payload is not None:
                    dtype = np.dtype(req.get("dtype", "float32"))
                    rgba = np.frombuffer(bytearray(payload), dtype).reshape(req["shape"])
                else:
                    rgba = np.load(local_path(req["target"]))
                rgba = torch.as_tensor(np.ascontiguousarray(rgba), device=earth.device).float()
                alpha = rgba[..., 3].clamp(0, 1)
                # the engine's units into the renderer's, its exposure gain undone
                to_default = torch.as_tensor(
                    k_default / np.asarray(req.get("k_rgb", k_default), np.float64)
                    / float(req.get("gain", 1.0)), dtype=torch.float32, device=earth.device)
                composed = earth * (1 - alpha[..., None]) + rgba[..., :3] * alpha[..., None] * (
                    to_default)
                metered = math.log2(renderer.white(composed, camera, req["utc"], alpha))
                key = req.get("sequence", "")
                dt, lag = float(req.get("dt", 0.0)), float(req.get("lag", 0.3))
                if key in whites and dt > 0 and lag > 0:
                    whites[key] += (1 - math.exp(-dt / lag)) * (metered - whites[key])
                else:
                    whites[key] = metered
                srgb = renderer.to_srgb(composed, camera, req["utc"], alpha=alpha,
                                        white=2.0 ** whites[key])  # fmt: skip
                srgb = srgb.cpu().numpy() if torch.is_tensor(srgb) else srgb
                ok, png = cv2.imencode(".png", cv2.cvtColor(srgb, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise RuntimeError("PNG encoding failed")
                if req.get("out"):
                    out = Path(local_path(req["out"]))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(png.tobytes())
                reply({"out": req.get("out"), "white": 2.0 ** whites[key]}, png.tobytes())
            else:
                reply({"error": f"unknown op {op!r}"})
        except Exception as e:  # the engine gets the error, the server keeps serving
            import traceback

            traceback.print_exc()
            reply({"error": repr(e)})
