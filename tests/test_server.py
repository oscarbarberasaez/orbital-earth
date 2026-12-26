"""The server's second protocol (orbital_worlds.server, orbital_worlds.client.EarthServer) on a
small synthetic Earth (tests/test_render.py's): every new way of asking for a frame gives the
first protocol's frame to the bit."""

import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from orbital_worlds.client import EarthServer, covered_box  # noqa: E402
from orbital_worlds.stage import StageFrame, look_at_gl  # noqa: E402

TESTS = Path(__file__).resolve().parent
WHEN = "2026-09-22T12:00:00Z"
WIDTH, HEIGHT = 32, 24
K = np.array([[60.0, 0, WIDTH / 2], [0, 60.0, HEIGHT / 2], [0, 0, 1]])
STAGE = StageFrame.enu(5.0, 10.0, 400e3)  # by day, the Sun over 0 N 0 E
POSE = look_at_gl((0.0, 0.0, 0.0), (0.3, 0.2, -1.0))  # looking down at the Earth

SERVER = """
import sys
sys.path[:0] = [{repo!r}, {tests!r}]
from test_render import renderer
from orbital_worlds.server import Session
out = sys.stdout.buffer
sys.stdout = sys.stderr
Session(renderer({device!r})).run(sys.stdin.buffer, out)
"""

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def start(tmp_path, device="cpu", transport="pipe"):
    script = tmp_path / f"server_{device}.py"
    script.write_text(SERVER.format(repo=str(TESTS.parent), tests=str(TESTS), device=device),
                      encoding="utf-8")  # fmt: skip
    return EarthServer([sys.executable, str(script)], transport=transport)


def target(premultiplied=False):
    """A target in the middle of the frame: dyadic values, exact in half floats and when
    premultiplied by its alpha (0, 0.5 or 1)."""
    rgba = np.zeros((HEIGHT, WIDTH, 4), np.float32)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    rgba[6:15, 9:21, 0] = 0.25 + (xx[6:15, 9:21] % 4) / 8
    rgba[6:15, 9:21, 1] = 0.5
    rgba[6:15, 9:21, 2] = (yy[6:15, 9:21] % 3) / 4
    rgba[6:15, 9:21, 3] = 1.0
    rgba[6:15, 9, 3] = rgba[14, 9:21, 3] = 0.5  # a soft edge
    if premultiplied:
        rgba[..., :3] *= rgba[..., 3:]
    return rgba


def compose(server, rgba, **kw):
    kw = {"scale": 1.0, "supersample": 1, "gain": 2.0, "dt": 0.0, **kw}
    return server.compose(POSE, K, WIDTH, HEIGHT, STAGE, WHEN, rgba, [0.5, 0.6, 0.7], **kw)


def first_protocol(server, rgba):
    """The request as the first protocol's client made it: the whole frame, a PNG back."""
    rgba = np.asarray(rgba, np.float16)
    camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
              "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
    answer = server.request(rgba.tobytes(), op="compose", camera=camera, utc=WHEN,
                            shape=list(rgba.shape), dtype="float16", k_rgb=[0.5, 0.6, 0.7],
                            gain=2.0, sequence="", dt=0.0, lag=0.3, scale=1.0,
                            supersample=1)  # fmt: skip
    return bytes(answer["_payload"])


@pytest.mark.parametrize("device", DEVICES)
def test_every_new_way_gives_the_first_protocols_frame(tmp_path, device):
    server = start(tmp_path, device)
    try:
        assert server.protocol == 2
        reference = first_protocol(server, target())
        image = cv2.imdecode(np.frombuffer(reference, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        assert image.shape == (HEIGHT, WIDTH, 3) and image.std() > 0
        # the client's default: the box the target covers alone, a PNG back
        a = compose(server, target(), bbox=None)
        b = compose(server, target())
        assert a["png"] == reference and b["png"] == reference
        assert covered_box(target()) == (9, 6, 21, 15)
        # the box given, the frame already cut to it
        c = compose(server, target()[6:15, 9:21], bbox=(9, 6, 21, 15))
        assert c["png"] == reference
        # premultiplied colour
        d = compose(server, target(premultiplied=True), premultiplied=True)
        assert d["png"] == reference
        # float32 bytes (exact in half floats here)
        camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
                  "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
        f32 = server.request(target().tobytes(), op="compose", camera=camera, utc=WHEN,
                             shape=[HEIGHT, WIDTH, 4], dtype="float32", k_rgb=[0.5, 0.6, 0.7],
                             gain=2.0, scale=1.0)  # fmt: skip
        assert bytes(f32["_payload"]) == reference
        # the raw 8-bit image back
        e = compose(server, target(), reply="raw")
        assert e["png"] is None and np.array_equal(e["rgb"], image)
        # the Earth rendered ahead, while "the engine renders", then used
        earth = server.earth(POSE, K, WIDTH, HEIGHT, STAGE, WHEN, scale=1.0)
        f = compose(server, target(), earth=earth, reply="raw")
        assert f["earth_reused"] and np.array_equal(f["rgb"], image)
        # rendered ahead for another view: rendered again, still the right frame
        other = server.earth(look_at_gl((0, 0, 0), (0, 0, -1)), K, WIDTH, HEIGHT, STAGE, WHEN,
                             scale=1.0)  # fmt: skip
        g = compose(server, target(), earth=other)
        assert not g["earth_reused"] and g["png"] == reference
        # nothing covered: the Earth alone, as with a zero alpha everywhere
        alone = first_protocol(server, np.zeros((HEIGHT, WIDTH, 4), np.float32))
        h = compose(server, np.zeros((HEIGHT, WIDTH, 4), np.float32))
        assert h["png"] == alone and h["png"] != reference
        # no answer's bytes, the PNG written behind it
        out = tmp_path / "frames" / "f0.png"
        i = compose(server, target(), reply="none", out=out)
        assert i["png"] is None and i["rgb"] is None
        server.flush()
        assert out.read_bytes() == reference
        assert not list(out.parent.glob("*.part"))
        j = compose(server, target(), reply="png", profile=True)
        assert j["png"] == reference and set(j["profile"]) >= {"earth", "look", "encode"}
        # the Earth rendered ahead: its host time and its own wait in the profile
        earth = server.earth(POSE, K, WIDTH, HEIGHT, STAGE, WHEN, scale=1.0)
        k = compose(server, target(), earth=earth, reply="png", profile=True)
        assert k["earth_reused"] and k["png"] == reference
        assert k["profile"]["earth_host"] >= 0.0
        if device == "cuda":
            assert k["profile"]["earth_wait"] >= 0.0 and k["profile"]["earth_gpu"] >= 0.0
    finally:
        server.close()


def test_more_frames_in_flight_than_the_shared_memory_holds_all_get_their_answers(tmp_path,
                                                                                 monkeypatch):
    """Several cameras' frames sent before any image is collected: the ring's slots used again,
    and the ring made anew for a larger frame, while answers are owed."""
    from orbital_worlds import client

    monkeypatch.setattr(client, "_SHM_MIN_SLOT", 64)  # (each larger frame makes it anew)
    server = start(tmp_path)
    try:
        frames = []
        for i in range(7):
            rgba = np.zeros((HEIGHT, WIDTH, 4), np.float32)
            rgba[2 : 6 + 2 * min(i, 2), 3:9] = (0.1 * i, 0.5, 0.2, 1.0)
            frames.append(rgba)
        ask = {"scale": 1.0, "supersample": 1, "gain": 2.0, "reply": "raw"}
        sent = [server.compose_async(POSE, K, WIDTH, HEIGHT, STAGE, WHEN, rgba, [0.5, 0.6, 0.7],
                                     sequence=f"camera {i}", **ask)
                for i, rgba in enumerate(frames)]  # fmt: skip
        assert server._shm is not None
        images = [pending.result()["rgb"] for pending in sent]
        for rgba, image in zip(frames, images, strict=True):
            np.testing.assert_array_equal(image, compose(server, rgba, reply="raw")["rgb"])
        assert not server._done and not server._pending
    finally:
        server.close()


@pytest.mark.parametrize("device", DEVICES)
def test_a_sequence_follows_the_metering_of_the_frame_before(device):
    # (the "frame" exposure, the first one: test_a_live_sequence_is_followed_by_steps has the
    # default "sequence" one)
    import math

    sys.path.insert(0, str(TESTS))
    from orbital_worlds.server import Session
    from test_render import renderer

    r = renderer(device)
    # a metering that follows the frame: the composition's mean (the target's gain changes it);
    # "frame": the still's metering (EarthRenderer.white) followed with the lag alone
    r.white = lambda radiance, camera, when, alpha=None, sun=None: 1e-3 + 10 * float(
        radiance.float().mean())
    exposure = {"exposure": "frame"}
    camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
              "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
    gains = [2.0, 0.25, 0.25, 4.0, 1.0]

    def run(session, dts):
        whites = []
        for gain, dt in zip(gains, dts, strict=True):
            req = {"op": "compose", "camera": camera, "utc": WHEN, "shape": [HEIGHT, WIDTH, 4],
                   "dtype": "float32", "k_rgb": [0.5, 0.6, 0.7], "gain": gain, "sequence": "s",
                   "dt": dt, "lag": 0.3, "scale": 1.0, "reply": "none", **exposure}  # fmt: skip
            answer, _ = session.compose(req, bytearray(target().tobytes()))
            whites.append(math.log2(answer["white"]))
        return whites

    metered = run(Session(r), [0.0] * len(gains))  # each frame alone: its own metering
    k = 1 - math.exp(-0.1 / 0.3)
    dts = [0.0] + [0.1] * (len(gains) - 1)
    for previous, lagged in ((False, metered), (True, [metered[0]] + metered[:-1])):
        expected = [metered[0]]
        for m in lagged[1:]:
            expected.append(expected[-1] + k * (m - expected[-1]))
        assert run(Session(r, meter_previous=previous), dts) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_a_live_sequence_is_followed_by_steps(device):
    # the default exposure: the frame's EarthRenderer.sequence_white, the frame before's
    # followed with a time constant of max(lag, steps x dt): 6 steps as the white falls, 2 as it
    # rises at 0.774 s a step (a time-lapse), the lag of 0.3 s at 30 steps a second
    import math

    sys.path.insert(0, str(TESTS))
    from orbital_worlds.server import Session
    from test_render import renderer

    r = renderer(device)
    r.sequence_white = lambda radiance, camera, when, alpha=None, sun=None, **kw: 1e-3 + 10 * (
        float(radiance.float().mean()))  # fmt: skip
    # (its two halves, as the server asks for it on CUDA)
    r.sequence_white_later = lambda *a, **kw: functools.partial(
        float, r.sequence_white(*a, **kw))  # fmt: skip
    camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
              "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
    gains = [2.0, 0.25, 0.25, 4.0, 1.0]

    def run(session, dts):
        whites = []
        for gain, dt in zip(gains, dts, strict=True):
            req = {"op": "compose", "camera": camera, "utc": WHEN, "shape": [HEIGHT, WIDTH, 4],
                   "dtype": "float32", "k_rgb": [0.5, 0.6, 0.7], "gain": gain, "sequence": "s",
                   "dt": dt, "scale": 1.0, "reply": "none"}  # fmt: skip
            answer, _ = session.compose(req, bytearray(target().tobytes()))
            whites.append(math.log2(answer["white"]))
        return whites

    metered = run(Session(r), [0.0] * len(gains))
    for dt, k_down, k_up in ((0.774, 1 - math.exp(-1 / 6), 1 - math.exp(-1 / 2)),
                             (1 / 30, 1 - math.exp(-1 / 9), 1 - math.exp(-1 / 9))):  # fmt: skip
        expected = [metered[0]]
        for m in metered[:-1]:  # the frame before's metering
            k = k_up if m > expected[-1] else k_down
            expected.append(expected[-1] + k * (m - expected[-1]))
        got = run(Session(r), [0.0] + [dt] * (len(gains) - 1))
        assert got == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_an_earth_without_what_the_target_hid_gives_the_same_frames(device):
    # an "earth" leaves out what the sequence's target hid in its frame before (eroded by the
    # margin) and the compose renders what of it the new frame shows: the same 8-bit frames
    # as rendering everything, the target moving, gone, back, with a map between and with
    # two earths sent before their composes (the first then rendered again, whole)
    sys.path.insert(0, str(TESTS))
    from orbital_worlds.server import Session
    from test_render import renderer

    r = renderer(device)
    camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
              "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
    shifts = [0, 1, 3, None, 2, -2, 0, 4]  # columns the target moved by; None: no target
    position = (STAGE.world_to_ecef @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]

    def run(session):
        frames, left_out = [], 0

        def earth(i):
            nonlocal left_out
            session.earth({"camera": camera, "utc": WHEN, "id": f"e{i}", "scale": 1.0,
                           "sequence": "s"})  # fmt: skip
            left_out += session.earths[f"e{i}"][3][1] is not None

        def compose(i):
            rgba = None if shifts[i] is None else np.roll(target(), shifts[i], axis=1)
            req = {"camera": camera, "utc": WHEN, "k_rgb": [0.5, 0.6, 0.7], "gain": 2.0,
                   "sequence": "s", "dt": 0.1 if i else 0.0, "scale": 1.0, "reply": "raw",
                   "earth": f"e{i}"}  # fmt: skip
            if rgba is None:
                answer, rgb = session.compose({**req, "bbox": [0, 0, 0, 0]}, None)
            else:
                answer, rgb = session.compose({**req, "shape": [HEIGHT, WIDTH, 4],
                                               "dtype": "float32"},
                                              bytearray(rgba.tobytes()))  # fmt: skip
            assert answer["earth_reused"]
            frames.append(np.array(rgb))

        for i in range(6):
            earth(i)
            if i == 2:
                session.environment({"position_ecef": position.tolist(), "utc": WHEN,
                                     "axes": np.eye(3).tolist(), "width": 32,
                                     "reply": "raw"})  # fmt: skip
            compose(i)
        earth(6), earth(7), compose(6), compose(7)
        return frames, left_out

    full, none = run(Session(r, skip_hidden=False))
    behind, left_out = run(Session(r, hide_margin=1))
    assert none == 0 and all(np.array_equal(a, b) for a, b in zip(full, behind, strict=True))
    if device == "cuda" and r.backend == "warp":
        assert left_out >= 5  # (after a frame with a target, at scale 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_the_requests_bytes_on_their_way_are_not_overwritten():
    # each request's bytes copied to the device behind the work it has queued: the next ones, read
    # meanwhile, go to other buffers (and a buffer is taken again once its copy is done)
    import io

    sys.path.insert(0, str(TESTS))
    from orbital_worlds.server import Session
    from test_render import renderer

    session = Session(renderer("cuda"))
    shape, got = (540, 960, 4), []  # (8 MB: a small copy is made at once)
    sent = [np.random.default_rng(i).random(shape, np.float32) for i in range(8)]
    streams = [io.BytesIO(rgba.tobytes()) for rgba in sent]
    busy = torch.rand((3000, 3000), device="cuda")
    for session.rx in streams:
        for _ in range(20):
            busy = busy @ busy / 3000.0  # (the GPU's queue: longer than the reads to come)
        payload = session.read_payload(sent[0].nbytes)
        got.append(session.upload(payload, "float32", shape))
    for a, b in zip(sent, got, strict=True):
        assert np.array_equal(a, b.cpu().numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pixels left out: the warp backend")
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("margin", [0, 1, 3])
def test_the_pixels_seen_again_counted_on_the_host_are_the_devices(dtype, margin):
    # what the target hid (eroded) and hides no more, from the frames' bytes alone: the pixels
    # Session's masks give, whichever way the target's box moved, one emptied included
    from orbital_worlds.server import Session, _eroded, _opaque, _seen

    rng = np.random.default_rng(3)
    size, session = (40, 56), Session.__new__(Session)
    session.hide_margin = margin
    boxes = [(5, 4, 45, 34), (9, 2, 50, 30), (0, 0, 56, 40), (30, 20, 56, 40), (0, 0, 8, 6),
             (12, 12, 12, 12), (3, 3, 33, 33)]  # fmt: skip
    before, counted = None, []
    for x0, y0, x1, y1 in boxes:
        rgba = np.zeros((y1 - y0, x1 - x0, 4), dtype)
        solid = cv2.blur(rng.random(size), (7, 7))[y0:y1, x0:x1] > 0.47
        rgba[..., 3] = np.where(solid, 1.0, 0.75)
        if rgba.size:
            rgba[0, :3, 3] = np.nan, np.inf, 2.0
        opaque = _opaque(bytearray(rgba.tobytes()), dtype, rgba.shape)
        assert np.array_equal(opaque, rgba[..., 3] >= 1)
        if before is not None:
            hidden, on_host = before
            need = hidden.clone()
            need[y0:y1, x0:x1] &= ~torch.from_numpy(opaque)
            got = _seen(on_host, opaque, (x0, y0), size[1])
            assert got.dtype == np.int32
            assert np.array_equal(got, torch.nonzero(need.reshape(-1)).reshape(-1).numpy())
            counted.append(len(got))
        if rgba.size:
            before = (session._hidden(torch.from_numpy(opaque), (x0, y0), size),
                      (_eroded(opaque, margin), (x0, y0)))  # fmt: skip
    assert max(counted) > 0


@pytest.mark.parametrize("device", DEVICES)
def test_the_images_made_behind_the_answers_are_the_ones_in_them(tmp_path, device):
    # reply "none" with a file: the image made, brought and written after the answer, the
    # requests going on (more frames than its ring holds): each file its own frame's image, as
    # an answer brings it, and the same exposure
    sys.path.insert(0, str(TESTS))
    from orbital_worlds.server import Session
    from test_render import renderer

    r = renderer(device)
    camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
              "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip

    def run(reply):
        session, frames, whites = Session(r, hide_margin=1), [], []
        for i in range(session.files.backlog + 9):
            rgba = np.roll(target(), i % 5, axis=1)
            session.earth({"camera": camera, "utc": WHEN, "id": f"e{i}", "scale": 1.0,
                           "sequence": "s"})  # fmt: skip
            req = {"camera": camera, "utc": WHEN, "k_rgb": [0.5, 0.6, 0.7],
                   "gain": 2.0 ** (i % 3), "sequence": "s", "dt": 0.1 if i else 0.0,
                   "scale": 1.0, "earth": f"e{i}", "shape": [HEIGHT, WIDTH, 4],
                   "dtype": "float32", "reply": reply}  # fmt: skip
            if reply == "none":
                req["out"] = str(tmp_path / f"{i}.png")
            answer, rgb = session.compose(req, bytearray(rgba.tobytes()))
            whites.append(answer["white"])
            if reply == "raw":
                frames.append(np.array(rgb).reshape(HEIGHT, WIDTH, 3))
        session.files.flush()
        if reply == "none":
            frames = [cv2.imread(str(tmp_path / f"{i}.png"))[..., ::-1]
                      for i in range(len(whites))]  # fmt: skip
        return frames, whites

    (raw, whites), (files, same) = run("raw"), run("none")
    assert whites == same
    assert all(np.array_equal(a, b) for a, b in zip(raw, files, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("exposure", ["sequence", "frame"])
def test_the_work_behind_the_answers_is_not_during_a_capture(tmp_path, exposure):
    # the image (and the "frame" metering) made in a thread waits while a CUDA graph is
    # captured, which work from another thread invalidates; not while a patch is assembled
    sys.path.insert(0, str(TESTS))
    from orbital_worlds._core import GPU_SHORT_LOCK, GPU_THREADS_LOCK
    from orbital_worlds.server import Session
    from test_render import renderer

    r = renderer("cuda")
    look, locked = r.to_srgb, []
    r.to_srgb = lambda *a, **kw: locked.append(GPU_SHORT_LOCK.locked()) or look(*a, **kw)
    camera = {"world_from_camera": POSE.tolist(), "K": K.tolist(), "width": WIDTH,
              "height": HEIGHT, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
    session = Session(r)

    def compose(i):
        session.compose({"camera": camera, "utc": WHEN, "k_rgb": [0.5, 0.6, 0.7], "gain": 2.0,
                         "sequence": "s", "dt": 0.1 if i else 0.0, "scale": 1.0,
                         "exposure": exposure, "shape": [HEIGHT, WIDTH, 4], "dtype": "float32",
                         "reply": "none", "out": str(tmp_path / f"{i}.png")},
                        bytearray(target().tobytes()))  # fmt: skip

    with GPU_THREADS_LOCK:  # (this thread's: another's work goes on)
        compose(0), compose(1)
        session.files.flush()
    assert locked == [True, True]
    with GPU_SHORT_LOCK:
        compose(2)
        time.sleep(0.2)
        assert len(locked) == 2 and not (tmp_path / "2.png").exists()
    session.files.flush()
    assert locked == [True] * 3 and (tmp_path / "2.png").exists()


def test_supersampled_where_the_earth_is_seen_grazing():
    # "supersample_where": "grazing": 2 x 2 rays in the pixels near the limb (the band of
    # incidences the cone test gives, checked against each ray met with the ellipsoid in
    # float64), the one ray elsewhere, to the bit; the same frames with the Earth rendered
    # ahead, what the target hid left out; looking down, no pixel grazing: the one ray
    import importlib.util

    import torch.nn.functional as F

    from orbital_worlds import CameraModel, EarthRenderer
    from orbital_worlds import server as srv
    from orbital_worlds.atmosphere import Atmosphere
    from orbital_worlds.constants import EARTH_RADIUS
    from orbital_worlds.globe import Globe, Texture
    from orbital_worlds.server import Session

    if importlib.util.find_spec("warp") is None:
        pytest.skip("pixels left out: the warp backend")
    # tests/test_render.py's synthetic Earth in the products' half floats (the warp kernel's)
    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8}, "cuda")
    image = np.empty((90, 180, 3), np.uint8)
    image[:, :90], image[:, 90:] = (2, 18, 60), (150, 120, 80)
    lat = 90 - (np.arange(90) + 0.5) * 2
    own = np.zeros((90, 180, 3), np.float32)
    own[(lat > 30) & (lat < 40)] = 0.7
    own = torch.as_tensor(own, device=atm.device)
    alpha = (torch.clamp((own[..., 1] - 0.03) / 0.05, 0, 1) * 255).to(torch.uint8)
    globe = Globe(Texture.from_srgb(image, atm.device, torch.float16), own, alpha, 2000.0, atm,
                  {"volume_steps": 16}, dtype=torch.float16)  # fmt: skip
    r = EarthRenderer.from_parts(globe, None, atm, CameraModel(), backend="warp")
    width, height = 48, 32
    k = np.array([[40.0, 0, width / 2], [0, 40.0, height / 2], [0, 0, 1]])
    pose = look_at_gl((0.0, 0.0, 0.0), (1.0, 0.0, -0.36))  # the limb across the frame
    camera = {"world_from_camera": pose.tolist(), "K": k.tolist(), "width": width,
              "height": height, "world_to_ecef": STAGE.world_to_ecef.tolist()}  # fmt: skip
    base = {"camera": camera, "utc": WHEN, "scale": 1.0}
    grazing = {**base, "supersample": 2, "supersample_where": "grazing"}
    session = Session(r)
    cam = session.camera(base)
    mask = session._grazing(cam)
    assert mask is not None and 0.05 < float(mask.float().mean()) < 0.5

    # the band, ray by ray: incidence cosine under GRAZING_COS, or a miss lower than
    # GRAZING_MISS_M (in the space where the ellipsoid is a sphere)
    position, rotation = cam.in_ecef(None)
    s = np.array([1.0, 1.0, r.stretch])
    v, u = np.mgrid[0:height, 0:width] + 0.5
    rays = np.stack([u, v, np.ones_like(u)], -1) @ (rotation @ np.linalg.inv(k)).T * s
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    o = np.asarray(position) * s
    b = rays @ o
    disc = b * b - (o @ o - EARTH_RADIUS**2)
    hit = (disc > 0) & (b < 0)
    t = -b - np.sqrt(np.maximum(disc, 0))
    cos_inc = -np.einsum("hwc,hwc->hw", rays, o + t[..., None] * rays) / EARTH_RADIUS
    closest = np.linalg.norm(o + np.maximum(-b, 0)[..., None] * rays, axis=-1) - EARTH_RADIUS
    exact = np.where(hit, cos_inc < srv.GRAZING_COS, closest < srv.GRAZING_MISS_M)
    grown = F.max_pool2d(torch.as_tensor(exact, dtype=torch.float32)[None, None], 3, 1, 1)
    got = mask.cpu().numpy()
    assert exact.any() and not (exact & ~got).any()
    assert (got & ~(grown[0, 0].numpy() > 0)).sum() <= 2  # (float32 at the band's edges)

    one = session.render(cam, {**base, "supersample": 1})
    two = session.render(cam, {**base, "supersample": 2})
    mixed = session.render(cam, grazing)
    assert torch.equal(mixed[mask], two[mask]) and torch.equal(mixed[~mask], one[~mask])
    assert not torch.equal(one[mask], two[mask])
    assert torch.equal(session.render(cam, {**grazing, "supersample_where": "all"}), two)
    with pytest.raises(ValueError, match="supersample_where"):
        session.render(cam, {**grazing, "supersample_where": "edges"})
    down = {**base, "camera": {**camera, "world_from_camera": POSE.tolist()}}
    assert session._grazing(session.camera(down)) is None
    assert torch.equal(session.render(session.camera(down), {**grazing, **down}),
                       session.render(session.camera(down), {**down, "supersample": 1}))

    assert mask[6:20, 14:35].any() and not mask[6:20, 14:35].all()  # (the target across both)

    def run(session):
        frames, left_out = [], 0
        for i, shift in enumerate([0, 2, 5, None, 1, 0]):
            req = {**grazing, "k_rgb": [0.5, 0.6, 0.7], "gain": 2.0, "sequence": "s",
                   "dt": 0.1 if i else 0.0, "reply": "raw", "earth": f"e{i}"}  # fmt: skip
            session.earth({**grazing, "id": f"e{i}", "sequence": "s"})
            left_out += session.earths[f"e{i}"][3][0] is not None
            if shift is None:
                answer, rgb = session.compose({**req, "bbox": [0, 0, 0, 0]}, None)
            else:
                rgba = np.zeros((height, width, 4), np.float32)
                rgba[6:20, 14 + shift:30 + shift] = [0.5, 0.25, 0.75, 1.0]
                answer, rgb = session.compose({**req, "shape": [height, width, 4],
                                               "dtype": "float32"},
                                              bytearray(rgba.tobytes()))  # fmt: skip
            assert answer["earth_reused"]
            frames.append(np.array(rgb))
        return frames, left_out

    full, none = run(Session(r, skip_hidden=False))
    behind, left_out = run(Session(r, hide_margin=1))
    assert none == 0 and left_out >= 4  # (after a frame with a target)
    assert all(np.array_equal(a, b) for a, b in zip(full, behind, strict=True))


def test_a_file_the_server_cannot_write_is_an_error_at_close(tmp_path):
    server = start(tmp_path)
    blocked = tmp_path / "not-a-folder"
    blocked.write_text("a file", encoding="utf-8")
    compose(server, target(), reply="none", out=blocked / "f0.png")
    compose(server, target(), reply="none", out=tmp_path / "ok" / "f1.png")
    with pytest.raises(RuntimeError, match="could not write"):
        server.close()
    assert (tmp_path / "ok" / "f1.png").exists()  # the others written all the same


def test_the_files_are_all_written_when_the_server_quits(tmp_path):
    server = start(tmp_path)
    outs = [tmp_path / "frames" / f"f{i}.png" for i in range(12)]
    for out in outs:
        compose(server, target(), reply="none", out=out)
    server.close()  # no flush: quitting waits for them
    assert len({o.read_bytes() for o in outs}) == 1


def test_an_environment_map_in_the_answer_and_its_files_written_behind_it(tmp_path):
    from orbital_worlds.stage import read_hdr

    server = start(tmp_path)
    try:
        before = tmp_path / "env" / "a.hdr"
        assert server.environment(STAGE, WHEN, 16, before) == str(before)
        assert before.exists() and before.with_suffix(".json").exists()  # before the answer
        behind = tmp_path / "env" / "b.hdr"
        got = []
        pending = server.environment_async(STAGE, WHEN, 16, behind, raw=True)
        pending.on_ready(lambda path, env: got.append((path, env)))
        assert pending.result() == str(behind)
        server.flush()
        (path, env), = got
        assert path == str(behind) and env.shape == (8, 16, 3) and env.dtype == np.float32
        assert env.max() > 0
        # the same map, in its file (RGBE: 8 bits of mantissa) and in the first one's
        assert behind.read_bytes() == before.read_bytes()
        meta = [json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
                for p in (before, behind)]  # fmt: skip
        assert meta[0] == meta[1] and meta[0]["width"] == 16
        stored = read_hdr(behind)
        assert np.all(np.abs(stored - env) <= env.max(axis=-1, keepdims=True) / 128 + 1e-30)
        assert not list(behind.parent.glob("*.part*"))
        # the map alone, no file
        answer = server.request(op="environment", position_ecef=np.asarray(STAGE.origin).tolist(),
                                axes=np.asarray(STAGE.axes).tolist(), utc=WHEN, width=16,
                                reply="raw")  # fmt: skip
        assert answer["out"] is None
        assert np.array_equal(server.environment_map(answer), env)
    finally:
        server.close()


def test_tcp_carries_the_same_frames_as_the_pipe(tmp_path):
    pipe = start(tmp_path)
    try:
        reference = compose(pipe, target(), reply="raw")["rgb"]
    finally:
        pipe.close()
    tcp = start(tmp_path, transport="tcp")
    try:
        assert tcp.transport.startswith("tcp")
        earth = tcp.earth(POSE, K, WIDTH, HEIGHT, STAGE, WHEN, scale=1.0)
        a = compose(tcp, target(), earth=earth, reply="raw")
        assert a["earth_reused"] and np.array_equal(a["rgb"], reference)
        b = compose(tcp, target())
        assert np.array_equal(cv2.imdecode(np.frombuffer(b["png"], np.uint8),
                                           cv2.IMREAD_COLOR)[..., ::-1], reference)
    finally:
        tcp.close()


def test_no_tcp_connection_leaves_the_pipe(tmp_path, monkeypatch):
    import orbital_worlds.client as client

    def refuse(*args, **kwargs):
        raise OSError("refused")

    monkeypatch.setattr(client.socket, "create_connection", refuse)
    server = start(tmp_path, transport="auto")
    try:
        assert server.transport == "pipe"
        assert compose(server, target())["png"] == first_protocol(server, target())
    finally:
        server.close()


def test_a_first_protocol_server_gets_first_protocol_requests(tmp_path):
    # a server without "protocol" in its ready line: no "earth", the whole frame, a PNG
    script = tmp_path / "old_server.py"
    script.write_text("""
import json, sys
inp, out = sys.stdin.buffer, sys.stdout.buffer
out.write(json.dumps({"ready": True, "k_rgb": [1, 1, 1]}).encode() + b"\\n"); out.flush()
while True:
    line = inp.readline()
    if not line:
        break
    req = json.loads(line)
    payload = inp.read(req["payload"]) if req.get("payload") else b""
    if req["op"] == "quit":
        out.write(b'{"ok": true}\\n'); out.flush(); break
    body = json.dumps(sorted(req)).encode()
    out.write(json.dumps({"white": len(payload), "payload": len(body)}).encode() + b"\\n")
    out.write(body); out.flush()
""", encoding="utf-8")
    server = EarthServer([sys.executable, str(script)], transport="auto")
    try:
        assert server.protocol == 1 and server.transport == "pipe"
        assert server.earth(POSE, K, WIDTH, HEIGHT, STAGE, WHEN) is None
        answer = compose(server, target(), reply="raw", earth="earth0")
        assert answer["white"] == HEIGHT * WIDTH * 4 * 2  # the whole frame, half floats
        assert "bbox" not in json.loads(answer["png"]) and "reply" not in json.loads(
            answer["png"])
    finally:
        server.close()


@pytest.mark.parametrize("device", DEVICES)
def test_a_sensor_is_its_cameras_alone(tmp_path, device):
    server = start(tmp_path, device)

    def four(sensors, steps=3):
        """The answers of four cameras of a scene, some with a sensor."""
        got = []
        for i in range(steps):
            sent = {name: server.compose_async(
                POSE, K, WIDTH, HEIGHT, STAGE, WHEN, target(), [0.5, 0.6, 0.7], scale=1.0,
                gain=2.0, sequence=name, dt=0.1 * (i > 0), reply="raw", sensor=sensors.get(name))
                for name in ("exterior", "wrist0", "wrist1", "approach")}  # fmt: skip
            got.append({name: pending.result() for name, pending in sent.items()})
        return got

    try:
        plain = four({})
        sensors = {"wrist0": "navcam", "wrist1": {"profile": "navcam"},
                   "approach": {"profile": "navcam-rgb", "changes": {"auto_exposure": None},
                                "omega_cam": [0.0, 0.1, 0.0], "target_mask": True}}  # fmt: skip
        mixed, again = four(sensors), four(sensors)
        for a, b, c in zip(plain, mixed, again, strict=True):
            # the view to look at is the one it was, to the bit
            assert np.array_equal(a["exterior"]["rgb"], b["exterior"]["rgb"])
            assert a["exterior"]["white"] == b["exterior"]["white"]
            assert "dn" not in b["exterior"] and b["wrist0"]["rgb"] is None
            assert b["wrist0"]["dn"].dtype == np.uint16
            assert b["wrist0"]["dn"].shape == (HEIGHT, WIDTH, 1)
            assert b["approach"]["dn"].shape == (HEIGHT, WIDTH, 3)
            assert not np.array_equal(b["wrist0"]["dn"], b["wrist1"]["dn"])  # its own noise
            # each its own exposure, that it follows or not; a frame with dt 0 is a new episode
            assert b["approach"]["sensor"]["exposure_s"] == pytest.approx(2e-4)
            assert c["wrist0"]["sensor"]["episode"] == b["wrist0"]["sensor"]["episode"] + 1
            assert not np.array_equal(b["wrist0"]["dn"], c["wrist0"]["dn"])
        times = [m["wrist0"]["sensor"]["exposure_s"] for m in mixed]
        assert times[0] == pytest.approx(2e-4) and times[1] != times[0]
        # its file has 16 bits, and what is not known is refused
        out = tmp_path / "wrist.png"
        a = compose(server, target(), sensor="navcam", out=out)
        image = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
        assert image.dtype == np.uint16 and image.shape == (HEIGHT, WIDTH)
        assert image.max() > 255 and bytes(a["png"]) == out.read_bytes()
        # the stray light of the Earth out of the image, by default; none of either source
        lens = {"changes": {"stray_light": True, "pst": [[0.0, 0.01], [180.0, 0.01]]},
                "profile": "ideal"}  # fmt: skip
        veils = [compose(server, target(), reply="raw", sensor={**lens, **kw})["dn"].min()
                 for kw in ({"sun_light": 0}, {"sun_light": 0, "body_light": 0.5},
                            {"sun_light": 0, "body_light": 0})]  # fmt: skip
        assert veils[0] - veils[2] == pytest.approx(2 * (veils[1] - veils[2]), rel=0.01)
        assert veils[0] > veils[2]
        ideal = compose(server, target(), sensor="ideal", reply="raw")
        assert ideal["dn"].dtype == np.float32 and ideal["sensor"]["saturation_dn"] is None
        # a wrong request does not take the camera's sensor away; a name may be a number
        for step in range(3):
            got = compose(server, target(), sequence=5, dt=0.1, reply="raw", sensor="navcam")
            assert got["sensor"]["step"] == step
            with pytest.raises(RuntimeError, match="zoom"):
                compose(server, target(), sequence=5, dt=0.1, sensor={"changes": {"zoom": 1}})
        with pytest.raises(RuntimeError, match="unknown"):
            compose(server, target(), sensor={"profile": "navcam", "noise": 3})
    finally:
        server.close()
